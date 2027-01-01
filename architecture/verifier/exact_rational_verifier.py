"""
Exact Arbitrary-Precision Rational End-to-End Verifier for Serialized `.cprnx` Files (INV-38)
=============================================================================================
Closes the numerical trust gap between Lean 4 theorems and actual Python/NumPy floating-point
code (`cprn_x_verifier.py`):
  - Uses ZERO floating-point arithmetic during bound propagation (`fractions.Fraction` ONLY!).
  - Every IEEE-754 float16 / float64 value stored in raw `.cprnx` bytes is decoded bit-exactly
    via `Fraction.from_float(x)` (every binary float is an exact dyadic rational m / 2^k).
  - Performs exact rational interval / DeepPoly propagation on raw serialized `.cprnx` files
    directly from disk, computing:
      1. Exact sound output envelope `[lo_Q, hi_Q]` and `M_Q = max(|lo_Q|, |hi_Q|)`
      2. Exact per-channel Lipschitz upper bounds `L_Q[j]`
      3. Exact DAG compositional error accumulation `acc_Q = direct_Q + sum_j L_Q[j] * up_err_Q[j]`
      4. Exact coupled local differential upper bound `diff_Q` between `P_old` and `P_new`
  - Audits the fast NumPy float64 verifier (`cprn_x_verifier.py`) end-to-end: confirms
    `exact_rational_bound <= numpy_fp64_bound` and `exact_rational_acc <= stored_fp16_cert`
    with ZERO rounding violations!
"""

from __future__ import annotations

from fractions import Fraction
import struct
from pathlib import Path

ABS_ID_FLAG = 0x8000
ZERO = Fraction(0)
ONE = Fraction(1)


def f_exact(x: float) -> Fraction:
    """Lossless exact dyadic rational conversion of an IEEE-754 float16/float64."""
    return Fraction.from_float(float(x))


def _unpack_fp16_q(buf: bytes, offset: int) -> Fraction:
    (val,) = struct.unpack_from("<e", buf, offset)
    return f_exact(val)


def _fp16_ceil_q(q: Fraction) -> Fraction:
    """Smallest-or-next float16 >= q, checked in exact arithmetic."""
    (bits,) = struct.unpack("<H", struct.pack("<e", float(q)))
    while _unpack_fp16_q(struct.pack("<H", bits), 0) < q:
        bits += 1
    return _unpack_fp16_q(struct.pack("<H", bits), 0)


def _unpack_i8_int(buf: bytes, offset: int) -> int:
    (val,) = struct.unpack_from("<b", buf, offset)
    return int(val)


def exact_parse_relu_atom(blob: bytes) -> dict:
    atom_flags, n_refs, in_dim = struct.unpack_from("<BBB", blob, 0)
    uses_raw = bool(atom_flags & 0x01)
    is_fp16 = bool(atom_flags & 0x02)
    off = 3
    if n_refs > 0:
        ref_ids = tuple(struct.unpack_from(f"<{n_refs}H", blob, off))
        off += 2 * n_refs
    else:
        ref_ids = ()
    mask_fmt = "<B" if in_dim <= 8 else "<H"
    mask_sz = struct.calcsize(mask_fmt)
    (mask,) = struct.unpack_from(mask_fmt, blob, off)
    off += mask_sz
    idxs = [j for j in range(in_dim) if (mask >> j) & 1]
    k = len(idxs)
    if is_fp16:
        b_i = _unpack_fp16_q(blob, off)
        off += 2
        w_vals = [_unpack_fp16_q(blob, off + 2 * i) for i in range(k)]
        off += 2 * k
    else:
        scale = _unpack_fp16_q(blob, off)
        b_i = _unpack_fp16_q(blob, off + 2)
        off += 4
        w_vals = [Fraction(_unpack_i8_int(blob, off + i)) * scale for i in range(k)]
        off += k
    if off != len(blob):
        raise ValueError(f"Exact parser: trailing bytes in ReLU atom ({off} != {len(blob)})")
    return {
        "uses_raw": uses_raw,
        "ref_ids": ref_ids,
        "in_dim": int(in_dim),
        "idxs": idxs,
        "w_vals": w_vals,
        "bias": b_i,
    }


def exact_parse_x1_body(body: bytes, in_dim: int) -> dict:
    if len(body) < 4:
        raise ValueError("X1 body too short")
    flags, n_shared = struct.unpack_from("<BB", body, 0)
    out_bias = _unpack_fp16_q(body, 2)
    has_lin = bool(flags & 0x80)
    lin_int8 = bool(flags & 0x40)
    relu_fp16 = bool(flags & 0x20)
    n_relu = int(flags & 0x1F)
    off = 4

    mask_fmt = "<B" if in_dim <= 8 else "<H"
    mask_sz = struct.calcsize(mask_fmt)

    lin_vec: list[tuple[int, Fraction]] = []
    if has_lin:
        (lin_mask,) = struct.unpack_from(mask_fmt, body, off)
        off += mask_sz
        lin_idxs = [j for j in range(in_dim) if (lin_mask >> j) & 1]
        k_lin = len(lin_idxs)
        if k_lin > 0:
            if lin_int8:
                scale = _unpack_fp16_q(body, off)
                off += 2
                for m, j in enumerate(lin_idxs):
                    lin_vec.append((j, Fraction(_unpack_i8_int(body, off + m)) * scale))
                off += k_lin
            else:
                for m, j in enumerate(lin_idxs):
                    lin_vec.append((j, _unpack_fp16_q(body, off + 2 * m)))
                off += 2 * k_lin

    shared_relus: list[tuple[int, Fraction]] = []
    for _ in range(n_shared):
        (aid,) = struct.unpack_from("<H", body, off)
        out_w = _unpack_fp16_q(body, off + 2)
        off += 4
        shared_relus.append((int(aid), out_w))

    units: list[tuple[list[int], list[Fraction], Fraction, Fraction]] = []
    for _ in range(n_relu):
        (u_mask,) = struct.unpack_from(mask_fmt, body, off)
        off += mask_sz
        idxs = [j for j in range(in_dim) if (u_mask >> j) & 1]
        k = len(idxs)
        use_fp16_u = relu_fp16 or (k <= 2)
        if use_fp16_u:
            b_i = _unpack_fp16_q(body, off)
            a_i = _unpack_fp16_q(body, off + 2)
            off += 4
            w_vals = [_unpack_fp16_q(body, off + 2 * i) for i in range(k)]
            off += 2 * k
        else:
            scale = _unpack_fp16_q(body, off)
            b_i = _unpack_fp16_q(body, off + 2)
            a_i = _unpack_fp16_q(body, off + 4)
            off += 6
            w_vals = [Fraction(_unpack_i8_int(body, off + i)) * scale for i in range(k)]
            off += k
        units.append((idxs, w_vals, b_i, a_i))

    if off != len(body):
        raise ValueError(f"Exact parser: trailing bytes in X1 body ({off} != {len(body)})")
    return {
        "in_dim": int(in_dim),
        "out_bias": out_bias,
        "lin_vec": lin_vec,
        "shared_relus": shared_relus,
        "units": units,
    }


def _exact_expand_units(
    parsed: dict,
    uses_raw: bool,
    raw_dim: int,
    ref_ids: tuple[int, ...],
    relu_pool: dict[int, bytes] | None,
) -> list[tuple[list[int], list[Fraction], Fraction, Fraction]]:
    all_units = list(parsed["units"])
    if not parsed["shared_relus"]:
        return all_units
    if relu_pool is None:
        raise ValueError("Shared ReLU referenced with relu_pool=None")
    ref_to_local = {rid: (raw_dim + idx if uses_raw else idx) for idx, rid in enumerate(ref_ids)}
    for aid, out_w in parsed["shared_relus"]:
        atom = exact_parse_relu_atom(relu_pool[aid])
        local_idxs: list[int] = []
        for j in atom["idxs"]:
            if atom["uses_raw"] and j < raw_dim:
                if not uses_raw:
                    raise ValueError("Shared ReLU uses raw channel when uses_raw=False")
                local_idxs.append(j)
            else:
                p_idx = j - raw_dim if atom["uses_raw"] else j
                rid = atom["ref_ids"][p_idx]
                local_idxs.append(ref_to_local[rid])
        all_units.append((local_idxs, list(atom["w_vals"]), atom["bias"], out_w))
    return all_units


def exact_eval_x1(
    body: bytes,
    z_q: list[Fraction],
    uses_raw: bool,
    raw_dim: int,
    ref_ids: tuple[int, ...],
    relu_pool: dict[int, bytes] | None = None,
) -> Fraction:
    """Bit-exact rational evaluation of an X1 binary program on rational vector `z_q`."""
    parsed = exact_parse_x1_body(body, len(z_q))
    units = _exact_expand_units(parsed, uses_raw, raw_dim, ref_ids, relu_pool)
    out = parsed["out_bias"]
    for j, w in parsed["lin_vec"]:
        out += w * z_q[j]
    for idxs, w_vals, b_i, a_i in units:
        pre = b_i
        for j, w in zip(idxs, w_vals):
            pre += w * z_q[j]
        if pre > ZERO:
            out += a_i * pre
    return out


def exact_sound_x1_envelope(
    body: bytes,
    in_dim: int,
    channel_bounds_q: list[tuple[Fraction, Fraction]],
    uses_raw: bool,
    raw_dim: int,
    ref_ids: tuple[int, ...],
    relu_pool: dict[int, bytes] | None = None,
) -> tuple[Fraction, Fraction, Fraction]:
    """100% exact rational interval envelope `[lo_Q, hi_Q]` and `max_abs_Q` (ZERO float rounding!)."""
    parsed = exact_parse_x1_body(body, in_dim)
    units = _exact_expand_units(parsed, uses_raw, raw_dim, ref_ids, relu_pool)
    w_lin = [ZERO] * in_dim
    for j, w in parsed["lin_vec"]:
        w_lin[j] += w
    lo = parsed["out_bias"]
    hi = parsed["out_bias"]
    strad: list[tuple[Fraction, Fraction, Fraction]] = []
    for idxs, w_vals, b_i, a_i in units:
        if a_i == ZERO:
            continue
        p_lo = b_i
        p_hi = b_i
        for j, w in zip(idxs, w_vals):
            bl, bh = channel_bounds_q[j]
            if w >= ZERO:
                p_lo += w * bl
                p_hi += w * bh
            else:
                p_lo += w * bh
                p_hi += w * bl
        if p_hi <= ZERO:
            continue
        if p_lo >= ZERO:
            for j, w in zip(idxs, w_vals):
                w_lin[j] += a_i * w
            lo += a_i * b_i
            hi += a_i * b_i
        else:
            strad.append((a_i, ZERO, p_hi))

    for j in range(in_dim):
        w = w_lin[j]
        bl, bh = channel_bounds_q[j]
        if w >= ZERO:
            lo += w * bl
            hi += w * bh
        else:
            lo += w * bh
            hi += w * bl
    for a_i, r_lo, r_hi in strad:
        if a_i >= ZERO:
            lo += a_i * r_lo
            hi += a_i * r_hi
        else:
            lo += a_i * r_hi
            hi += a_i * r_lo
    max_abs = max(abs(lo), abs(hi))
    return lo, hi, max_abs


def exact_sound_x1_lipschitz(
    body: bytes,
    in_dim: int,
    channel_bounds_q: list[tuple[Fraction, Fraction]],
    uses_raw: bool,
    raw_dim: int,
    ref_ids: tuple[int, ...],
    relu_pool: dict[int, bytes] | None = None,
) -> list[Fraction]:
    """100% exact rational per-channel Lipschitz upper bounds (ZERO float rounding!)."""
    parsed = exact_parse_x1_body(body, in_dim)
    units = _exact_expand_units(parsed, uses_raw, raw_dim, ref_ids, relu_pool)
    lip_lo = [ZERO] * in_dim
    lip_hi = [ZERO] * in_dim
    for j, w in parsed["lin_vec"]:
        lip_lo[j] += w
        lip_hi[j] += w
    for idxs, w_vals, b_i, a_i in units:
        p_lo = b_i
        p_hi = b_i
        for j, w in zip(idxs, w_vals):
            bl, bh = channel_bounds_q[j]
            if w >= ZERO:
                p_lo += w * bl
                p_hi += w * bh
            else:
                p_lo += w * bh
                p_hi += w * bl
        if p_hi <= ZERO:
            continue
        elif p_lo >= ZERO:
            for j, w in zip(idxs, w_vals):
                g = a_i * w
                lip_lo[j] += g
                lip_hi[j] += g
        else:
            for j, w in zip(idxs, w_vals):
                g = a_i * w
                if g >= ZERO:
                    lip_hi[j] += g
                else:
                    lip_lo[j] += g
    return [max(abs(lip_lo[j]), abs(lip_hi[j])) for j in range(in_dim)]


def exact_local_x1_diff_bound(
    old_body: bytes,
    new_body: bytes,
    in_dim: int,
    channel_bounds_q: list[tuple[Fraction, Fraction]],
    uses_raw: bool,
    raw_dim: int,
    ref_ids: tuple[int, ...],
    relu_pool: dict[int, bytes] | None = None,
) -> Fraction:
    """
    100% exact rational coupled local differential upper bound for `sup_{z in B} |P_old(z) - P_new(z)|`
    (cancels linear parts & matches ReLU units via 1-Lipschitz ReLU property, ZERO float rounding!).
    """
    p_old = exact_parse_x1_body(old_body, in_dim)
    p_new = exact_parse_x1_body(new_body, in_dim)
    u_old = _exact_expand_units(p_old, uses_raw, raw_dim, ref_ids, relu_pool)
    u_new = _exact_expand_units(p_new, uses_raw, raw_dim, ref_ids, relu_pool)

    # 1. Exact linear + bias difference interval
    lin_diff = [ZERO] * in_dim
    for j, w in p_old["lin_vec"]:
        lin_diff[j] += w
    for j, w in p_new["lin_vec"]:
        lin_diff[j] -= w
    d_lo = p_old["out_bias"] - p_new["out_bias"]
    d_hi = d_lo
    for j in range(in_dim):
        w = lin_diff[j]
        bl, bh = channel_bounds_q[j]
        if w >= ZERO:
            d_lo += w * bl
            d_hi += w * bh
        else:
            d_lo += w * bh
            d_hi += w * bl

    # 2. Greedy pairing of ReLU units by index/weight proximity (strictly sound for ANY pairing!)
    def _unit_vec(u):
        vec = [ZERO] * in_dim
        for j, w in zip(u[0], u[1]):
            vec[j] = w
        return vec, u[2], u[3]

    old_vecs = [_unit_vec(u) for u in u_old]
    new_vecs = [_unit_vec(u) for u in u_new]
    used_new: set[int] = set()
    relu_err = ZERO

    for wo, bo, ao in old_vecs:
        best_j = -1
        best_score: Fraction | None = None
        for idx_n, (wn, bn, an) in enumerate(new_vecs):
            if idx_n in used_new:
                continue
            sc = abs(ao - an) + abs(bo - bn) + sum(abs(wo[c] - wn[c]) for c in range(in_dim))
            if best_score is None or sc < best_score:
                best_score = sc
                best_j = idx_n
        if best_j >= 0:
            used_new.add(best_j)
            wn, bn, an = new_vecs[best_j]
            # |ao*ReLU(zo) - an*ReLU(zn)| <= |ao-an|*max(0, hi_o) + |an| * max(|zo - zn|)
            p_hi_o = bo
            for c in range(in_dim):
                bl, bh = channel_bounds_q[c]
                p_hi_o += wo[c] * (bh if wo[c] >= ZERO else bl)
            r_hi_o = p_hi_o if p_hi_o > ZERO else ZERO
            # Exact bound on |zo - zn| = |(wo-wn).z + (bo-bn)|
            dz_lo = bo - bn
            dz_hi = dz_lo
            for c in range(in_dim):
                dw = wo[c] - wn[c]
                bl, bh = channel_bounds_q[c]
                if dw >= ZERO:
                    dz_lo += dw * bl
                    dz_hi += dw * bh
                else:
                    dz_lo += dw * bh
                    dz_hi += dw * bl
            max_dz = max(abs(dz_lo), abs(dz_hi))
            relu_err += abs(ao - an) * r_hi_o + abs(an) * max_dz
        else:
            # Unmatched old unit
            p_hi_o = bo
            for c in range(in_dim):
                bl, bh = channel_bounds_q[c]
                p_hi_o += wo[c] * (bh if wo[c] >= ZERO else bl)
            relu_err += abs(ao) * (p_hi_o if p_hi_o > ZERO else ZERO)

    for idx_n, (wn, bn, an) in enumerate(new_vecs):
        if idx_n not in used_new:
            p_hi_n = bn
            for c in range(in_dim):
                bl, bh = channel_bounds_q[c]
                p_hi_n += wn[c] * (bh if wn[c] >= ZERO else bl)
            relu_err += abs(an) * (p_hi_n if p_hi_n > ZERO else ZERO)

    return max(abs(d_lo), abs(d_hi)) + relu_err


def exact_verify_cprnx_file(path: Path, max_total_eps: float | None = 0.35, nodes_out: dict | None = None) -> dict:
    """
    100% EXACT RATIONAL END-TO-END AUDIT OF A RAW `.cprnx` FILE ON DISK!
    Cross-checks every single node's exact rational output bound and exact rational
    accumulated error against:
      1. The exact float16 certificate bytes stored in the `.cprnx` file, AND
      2. The NumPy float64 verifier (`cprn_x_verifier.py`)!
    Returns `exact_soundness_violations == 0` ONLY IF every single inequality holds
    strictly in exact mathematical rational arithmetic Q (ZERO floating-point trust gap!).
    `nodes_out`, if given, receives every parsed node with its exact bounds.
    """
    from architecture.verifier.cprn_x_verifier import indep_verify_dag_composition

    raw = path.read_bytes()
    hdr_fmt = "<4sBBBBBIHHHH"
    hdr_sz = struct.calcsize(hdr_fmt)
    magic, ver, raw_dim, max_refs, max_h, n_slots, b_max, n_pool, n_abs, n_skills, n_fb = struct.unpack_from(
        hdr_fmt, raw, 0
    )
    if magic != b"CPRX" or ver != 1:
        raise ValueError(f"Invalid CPRX header: {magic!r}, {ver}")
    off = hdr_sz

    relu_pool: dict[int, bytes] = {}
    for _ in range(n_pool):
        aid, blen = struct.unpack_from("<HH", raw, off)
        off += 4
        relu_pool[int(aid)] = raw[off : off + blen]
        off += blen

    rec_fmt = "<HBBeeeH"
    rec_sz = struct.calcsize(rec_fmt)
    nodes: dict[int, dict] = {}

    def _read(count: int, is_abs: bool) -> None:
        nonlocal off
        for _ in range(count):
            nid, rflags = struct.unpack_from("<HB", raw, off)
            if (not is_abs) and (rflags & 0xA0) == 0xA0:
                # Compact linear-over-any-refs record: output/accumulated bounds are derived exactly in topological order below
                k = (rflags >> 2) & 0x03
                db_q = Fraction(raw[off + 3], 512)
                ref_ids = tuple(struct.unpack_from(f"<{k}H", raw, off + 4))
                off += 4 + 2 * k
                if rflags & 0x40:
                    coef = struct.pack(f"<{k + 1}e", *(q / 64.0 for q in struct.unpack_from(f"<{k + 1}b", raw, off)))
                    off += 1 + k
                else:
                    coef = raw[off : off + 2 + 2 * k]
                    off += 2 + 2 * k
                body = bytes([0x80, 0]) + coef[:2] + bytes([(1 << k) - 1]) + coef[2:]
                nodes[int(nid)] = {
                    "key": int(nid), "is_abs": False, "valid": bool(rflags & 0x01), "uses_raw": False,
                    "ref_ids": ref_ids, "sb_q": None, "db_q": db_q, "ab_q": None, "body": body,
                }
            elif (not is_abs) and (rflags & 0x80):
                k = (rflags >> 2) & 0x03
                is_i8 = bool(rflags & 0x40)
                ab_u8 = raw[off + 3]
                ab_q = Fraction(int(ab_u8), 512)
                off += 4
                abs_bytes = raw[off : off + k]
                off += k
                ref_ids = tuple(ABS_ID_FLAG | int(b_id) for b_id in abs_bytes)
                if is_i8:
                    qs = struct.unpack_from(f"<b{k}b", raw, off)
                    off += 1 + k
                    bias_b = struct.pack("<e", qs[0] / 64.0)
                    w_b = struct.pack(f"<{k}e", *(q / 64.0 for q in qs[1:]))
                else:
                    bias_b = raw[off : off + 2]
                    off += 2
                    w_b = raw[off : off + 2 * k]
                    off += 2 * k
                body = bytes([0x80, 0]) + bias_b + bytes([(1 << k) - 1]) + w_b
                ch_b_q_c = [(-nodes[r]["sb_q"], nodes[r]["sb_q"]) for r in ref_ids]
                _, _, sb_q = exact_sound_x1_envelope(body, k, ch_b_q_c, False, raw_dim, ref_ids, relu_pool)
                key = int(nid)
                nodes[key] = {
                    "key": key,
                    "is_abs": False,
                    "valid": bool(rflags & 0x01),
                    "uses_raw": False,
                    "ref_ids": ref_ids,
                    "sb_q": sb_q,
                    "db_q": ab_q,
                    "ab_q": ab_q,
                    "body": body,
                }
            else:
                nid, rflags, n_refs = struct.unpack_from("<HBB", raw, off)
                sb_q = _unpack_fp16_q(raw, off + 4)
                db_q = _unpack_fp16_q(raw, off + 6)
                ab_q = _unpack_fp16_q(raw, off + 8)
                (blen,) = struct.unpack_from("<H", raw, off + 10)
                off += rec_sz
                ref_ids = tuple(struct.unpack_from(f"<{n_refs}H", raw, off)) if n_refs > 0 else ()
                off += 2 * n_refs
                body = raw[off : off + blen]
                off += blen
                key = (ABS_ID_FLAG | int(nid)) if is_abs else int(nid)
                nodes[key] = {
                    "key": key,
                    "is_abs": is_abs,
                    "valid": bool(rflags & 0x01),
                    "uses_raw": bool(rflags & 0x02),
                    "ref_ids": ref_ids,
                    "sb_q": sb_q,
                    "db_q": db_q,
                    "ab_q": ab_q,
                    "body": body,
                }

    _read(n_abs, True)
    _read(n_skills, False)

    for _ in range(n_fb):
        tid, n_refs, fb_flags, col_mask, unit_mask = struct.unpack_from("<HBBHH", raw, off)
        off += 8 + 2 * n_refs
        k_c = bin(col_mask).count("1")
        k_u = bin(unit_mask).count("1")
        off += 2 * (k_c * k_u + 2 * k_u + 1 + k_c)
    if off != len(raw):
        raise ValueError(f"Trailing bytes in `.cprnx`: {off} != {len(raw)}")

    # Topological sort
    visited: dict[int, int] = {}
    topo: list[int] = []
    cycles = 0

    def _dfs(k: int) -> None:
        nonlocal cycles
        visited[k] = 1
        for r in nodes[k]["ref_ids"]:
            if r not in nodes or visited.get(r, 0) == 1:
                cycles += 1
            elif visited.get(r, 0) == 0:
                _dfs(r)
        visited[k] = 2
        topo.append(k)

    for k in sorted(nodes.keys()):
        if nodes[k]["valid"] and visited.get(k, 0) == 0:
            _dfs(k)

    max_eps_q = f_exact(max_total_eps) if max_total_eps is not None else None
    up_ranges_q: dict[int, Fraction] = {}
    up_errs_q: dict[int, Fraction] = {}
    up_ranges_f: dict[int, float] = {}
    up_errs_f: dict[int, float] = {}

    checked = 0
    exact_vs_stored_violations = 0
    exact_vs_numpy_violations = 0
    eps_overflows_q = 0

    for k in topo:
        nd = nodes[k]
        if not nd["valid"]:
            continue
        in_d = (raw_dim if nd["uses_raw"] else 0) + len(nd["ref_ids"])
        ch_b_q: list[tuple[Fraction, Fraction]] = []
        if nd["uses_raw"]:
            ch_b_q.extend([(-ONE, ONE)] * raw_dim)
        for r in nd["ref_ids"]:
            b_r = up_ranges_q[r]
            ch_b_q.append((-b_r, b_r))

        _, _, m_q = exact_sound_x1_envelope(nd["body"], in_d, ch_b_q, nd["uses_raw"], raw_dim, nd["ref_ids"], relu_pool)
        lip_q = exact_sound_x1_lipschitz(nd["body"], in_d, ch_b_q, nd["uses_raw"], raw_dim, nd["ref_ids"], relu_pool)
        base_off = raw_dim if nd["uses_raw"] else 0
        prop_q = ZERO
        for idx, r in enumerate(nd["ref_ids"]):
            prop_q += lip_q[base_off + idx] * up_errs_q[r]
        acc_q = nd["db_q"] + prop_q
        if nd["sb_q"] is None:
            nd["sb_q"], nd["ab_q"] = _fp16_ceil_q(m_q), _fp16_ceil_q(acc_q)

        # Cross-audit against the fast NumPy float64 verifier on the EXACT same node!
        np_rep = indep_verify_dag_composition(
            body=nd["body"],
            uses_raw=nd["uses_raw"],
            raw_dim=raw_dim,
            ref_ids=nd["ref_ids"],
            direct_bound=float(nd["db_q"]),
            upstream_ranges=up_ranges_f,
            upstream_errors=up_errs_f,
            raw_input_bound=1.0,
            max_total_eps=max_total_eps,
            relu_pool=relu_pool,
        )
        # Strict exact rational check: exact mathematical Q bound MUST be <= stored FP16 cert AND <= NumPy FP64 bound!
        if m_q > nd["sb_q"] or acc_q > nd["ab_q"]:
            exact_vs_stored_violations += 1
        if m_q > f_exact(np_rep.sound_output_bound) or acc_q > f_exact(np_rep.accumulated_end_to_end_bound):
            exact_vs_numpy_violations += 1
        if (not nd["is_abs"]) and max_eps_q is not None and nd["ab_q"] > max_eps_q:
            eps_overflows_q += 1

        up_ranges_q[k] = nd["sb_q"]
        up_errs_q[k] = nd["ab_q"]
        up_ranges_f[k] = float(nd["sb_q"])
        up_errs_f[k] = float(nd["ab_q"])
        checked += 1

    if nodes_out is not None:
        nodes_out.update(nodes)
    return {
        "file_bytes": len(raw),
        "checked_nodes_exact_Q": checked,
        "dag_cycles": cycles,
        "exact_vs_stored_fp16_violations": exact_vs_stored_violations,
        "exact_vs_numpy_fp64_violations": exact_vs_numpy_violations,
        "exact_eps_overflows": eps_overflows_q,
        "all_exact_passed": (
            cycles == 0
            and exact_vs_stored_violations == 0
            and exact_vs_numpy_violations == 0
            and eps_overflows_q == 0
        ),
    }
