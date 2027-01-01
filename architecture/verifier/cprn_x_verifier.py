"""
Independent CPRN-X Compositional & Differential Equivalence Verifier (INV-31)
=============================================================================
ZERO shared parser, encoder, or evaluation code with `cprn_x_engine.py`!
Implements:
  1. Independent raw binary parser for `.cprnx` files and `X1` node bodies
     (skills, shared abstractions, and shared ReLU hinge pool).
  2. Sound continuous-domain IBP verification of trained neural slots vs compiled
     `X1` binary artifacts + mandatory corrupted negative-control rejection.
  3. Sound per-channel compositional domain inclusion (Lean 4 Theorem 11) and
     multi-channel recursive error accumulation (Lean 4 Theorem 13).
  4. Sound continuous-domain Differential Equivalence Verification (ReluDiff /
     DeepPoly-CROWN forward affine relaxation + vectorized Branch-and-Bound)
     proving `sup_{x in [-1,1]^d} |P_old(x) - P_new(x)| <= delta_allow` across
     arbitrary-depth DAG refactorings, with mandatory negative-control rejection.
  5. Post-deserialization full-file `.cprnx` independent audit from disk.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from pathlib import Path
import numpy as np

ABS_ID_FLAG = 0x8000


def fp16_ceil(val: float) -> float:
    """Rounds a non-negative float strictly UPWARD to the next representable float16."""
    v = max(0.0, float(val))
    h = np.float16(v)
    if float(h) < v:
        h = np.nextafter(h, np.float16(np.inf))
    return float(h)


@dataclass
class IndepSlotCertReport:
    status: str  # "ACCEPTED" | "REJECTED"
    sound_upper_bound: float
    eps_target: float
    neg_control_rejected: bool
    reason: str


@dataclass
class IndepDAGReport:
    status: str  # "ACCEPTED" | "REJECTED"
    domain_inclusion_verified: bool
    direct_cert_bound: float
    accumulated_end_to_end_bound: float
    sound_output_bound: float
    reason: str


@dataclass
class IndepEquivalenceReport:
    status: str  # "ACCEPTED" | "REJECTED"
    sound_diff_bound: float
    max_allowed_delta: float
    bab_boxes_explored: int
    counterexample_x: list[float] | None
    counterexample_diff: float | None
    neg_control_rejected: bool
    reason: str


# ---------------------------------------------------------------------------
# 1. INDEPENDENT RAW BINARY PARSER FOR X1 PROGRAM BODIES & SHARED RELU POOL
# ---------------------------------------------------------------------------
def indep_parse_relu_atom(blob: bytes) -> dict:
    """
    Independently parses a single shared ReLU hinge atom from raw bytes:
      header: `<BB` = (atom_flags: bit0=uses_raw, bit1=fp16_weights; n_refs: u8)
      refs: `n_refs * u16`
      mask: `u8` if in_dim <= 8 else `u16`
      if fp16: `b_i(fp16)` + `k * fp16`
      else:    `scale(fp16) + b_i(fp16)` + `k * int8`
    Note: `raw_dim` is passed at evaluation time; `in_dim` is encoded via `in_dim_byte(u8)`.
    Exact binary layout: `<BBB` = (atom_flags, n_refs, in_dim), followed by refs, mask, params.
    """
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
        (b_i,) = struct.unpack_from("<e", blob, off)
        off += 2
        w_vals = (
            np.frombuffer(blob, dtype=np.float16, count=k, offset=off).astype(np.float64).tolist()
            if k > 0
            else []
        )
        off += 2 * k
    else:
        scale, b_i = struct.unpack_from("<ee", blob, off)
        off += 4
        if k > 0:
            qw = np.frombuffer(blob, dtype=np.int8, count=k, offset=off)
            w_vals = (qw.astype(np.float64) * float(scale)).tolist()
            off += k
        else:
            w_vals = []
    if off != len(blob):
        raise ValueError(f"Trailing bytes in shared ReLU atom: {off} != {len(blob)}")
    return {
        "uses_raw": uses_raw,
        "ref_ids": ref_ids,
        "in_dim": int(in_dim),
        "idxs": idxs,
        "w_vals": w_vals,
        "bias": float(b_i),
    }


def indep_parse_x1_body(body: bytes, in_dim: int) -> dict:
    """
    Independently parses a compact `X1` binary program body:
      `<BBe` = (flags, n_shared_relu, out_bias_fp16)
      flags:
        bit 7 (0x80): has_lin
        bit 6 (0x40): lin_int8
        bit 5 (0x20): relu_fp16 (for private ReLUs with k >= 3; k <= 2 always uses fp16!)
        bits 0..4:    n_relu (0..31)
    """
    if len(body) < 4:
        raise ValueError("X1 body too short")
    flags, n_shared, out_bias = struct.unpack_from("<BBe", body, 0)
    has_lin = bool(flags & 0x80)
    lin_int8 = bool(flags & 0x40)
    relu_fp16 = bool(flags & 0x20)
    n_relu = int(flags & 0x1F)
    off = 4

    mask_fmt = "<B" if in_dim <= 8 else "<H"
    mask_sz = struct.calcsize(mask_fmt)

    lin_vec: list[tuple[int, float]] = []
    if has_lin:
        (lin_mask,) = struct.unpack_from(mask_fmt, body, off)
        off += mask_sz
        lin_idxs = [j for j in range(in_dim) if (lin_mask >> j) & 1]
        k_lin = len(lin_idxs)
        if k_lin > 0:
            if lin_int8:
                (scale,) = struct.unpack_from("<e", body, off)
                off += 2
                qw = np.frombuffer(body, dtype=np.int8, count=k_lin, offset=off)
                off += k_lin
                for m, j in enumerate(lin_idxs):
                    lin_vec.append((j, float(qw[m]) * float(scale)))
            else:
                lw = np.frombuffer(body, dtype=np.float16, count=k_lin, offset=off).astype(np.float64)
                off += 2 * k_lin
                for m, j in enumerate(lin_idxs):
                    lin_vec.append((j, float(lw[m])))

    shared_relus: list[tuple[int, float]] = []
    for _ in range(n_shared):
        aid, out_w = struct.unpack_from("<He", body, off)
        off += 4
        shared_relus.append((int(aid), float(out_w)))

    units: list[tuple[list[int], list[float], float, float]] = []
    for _ in range(n_relu):
        (u_mask,) = struct.unpack_from(mask_fmt, body, off)
        off += mask_sz
        idxs = [j for j in range(in_dim) if (u_mask >> j) & 1]
        k = len(idxs)
        use_fp16_u = relu_fp16 or (k <= 2)
        if use_fp16_u:
            b_i, a_i = struct.unpack_from("<ee", body, off)
            off += 4
            if k > 0:
                w_vals = np.frombuffer(body, dtype=np.float16, count=k, offset=off).astype(np.float64).tolist()
                off += 2 * k
            else:
                w_vals = []
        else:
            scale, b_i, a_i = struct.unpack_from("<eee", body, off)
            off += 6
            if k > 0:
                qw = np.frombuffer(body, dtype=np.int8, count=k, offset=off)
                w_vals = (qw.astype(np.float64) * float(scale)).tolist()
                off += k
            else:
                w_vals = []
        units.append((idxs, w_vals, float(b_i), float(a_i)))

    if off != len(body):
        raise ValueError(f"X1 body trailing bytes: {off} != {len(body)}")

    return {
        "in_dim": int(in_dim),
        "out_bias": float(out_bias),
        "lin_vec": lin_vec,
        "shared_relus": shared_relus,
        "units": units,
    }


def _expand_parsed_units_with_pool(
    parsed: dict,
    uses_raw: bool,
    raw_dim: int,
    ref_ids: tuple[int, ...],
    relu_pool: dict[int, bytes] | None,
) -> list[tuple[list[int], list[float], float, float]]:
    """
    Resolves both private ReLUs and shared-pool ReLU references into local input-channel units.
    Raises ValueError if a shared ReLU references a channel not present in the node's local interface.
    """
    all_units = list(parsed["units"])
    if not parsed["shared_relus"]:
        return all_units
    if relu_pool is None:
        raise ValueError("Shared ReLU referenced but relu_pool is None")
    ref_to_local = {rid: (raw_dim + idx if uses_raw else idx) for idx, rid in enumerate(ref_ids)}
    for aid, out_w in parsed["shared_relus"]:
        atom = indep_parse_relu_atom(relu_pool[aid])
        local_idxs: list[int] = []
        for j in atom["idxs"]:
            if atom["uses_raw"] and j < raw_dim:
                if not uses_raw:
                    raise ValueError(f"Shared ReLU atom {aid} uses raw channel {j} but skill has uses_raw=False")
                local_idxs.append(j)
            else:
                p_idx = j - raw_dim if atom["uses_raw"] else j
                rid = atom["ref_ids"][p_idx]
                if rid not in ref_to_local:
                    raise ValueError(f"Shared ReLU atom {aid} references ref_id {rid} missing from node refs")
                local_idxs.append(ref_to_local[rid])
        all_units.append((local_idxs, list(atom["w_vals"]), float(atom["bias"]), float(out_w)))
    return all_units


# ---------------------------------------------------------------------------
# 2. SOUND CONTINUOUS-DOMAIN OUTPUT ENVELOPE, LIPSCHITZ, AND SLOT VERIFICATION
# ---------------------------------------------------------------------------
def indep_sound_x1_envelope(
    body: bytes,
    in_dim: int,
    channel_bounds: list[tuple[float, float]],
    uses_raw: bool = True,
    raw_dim: int = 8,
    ref_ids: tuple[int, ...] = (),
    relu_pool: dict[int, bytes] | None = None,
) -> tuple[float, float, float]:
    """Computes exact sound continuous IBP output envelope `[y_lo, y_hi, max_abs]`."""
    parsed = indep_parse_x1_body(body, in_dim)
    units = _expand_parsed_units_with_pool(parsed, uses_raw, raw_dim, ref_ids, relu_pool)

    w_lin = np.zeros(in_dim, dtype=np.float64)
    for j, w in parsed["lin_vec"]:
        w_lin[j] += w
    y_lo = parsed["out_bias"]
    y_hi = parsed["out_bias"]
    strad: list[tuple[float, float, float]] = []

    for idxs, w_vals, b_i, out_w in units:
        if abs(out_w) < 1e-12:
            continue
        plo = b_i
        phi = b_i
        for j, w in zip(idxs, w_vals):
            blo, bhi = channel_bounds[j]
            plo += w * (blo if w >= 0.0 else bhi)
            phi += w * (bhi if w >= 0.0 else blo)
        if phi <= 0.0:
            continue
        if plo >= 0.0:
            for j, w in zip(idxs, w_vals):
                w_lin[j] += out_w * w
            y_lo += out_w * b_i
            y_hi += out_w * b_i
        else:
            strad.append((out_w, max(0.0, plo), max(0.0, phi)))

    for j in range(in_dim):
        wj = float(w_lin[j])
        blo, bhi = channel_bounds[j]
        y_lo += wj * (blo if wj >= 0.0 else bhi)
        y_hi += wj * (bhi if wj >= 0.0 else blo)

    for out_w, rlo, rhi in strad:
        if out_w >= 0.0:
            y_lo += out_w * rlo
            y_hi += out_w * rhi
        else:
            y_lo += out_w * rhi
            y_hi += out_w * rlo

    pad = 1e-6 * (1.0 + abs(y_lo) + abs(y_hi))
    y_lo = float(np.nextafter(y_lo - pad, -np.inf))
    y_hi = float(np.nextafter(y_hi + pad, np.inf))
    return float(y_lo), float(y_hi), float(max(abs(y_lo), abs(y_hi)))


def indep_sound_x1_lipschitz(
    body: bytes,
    in_dim: int,
    channel_bounds: list[tuple[float, float]],
    uses_raw: bool = True,
    raw_dim: int = 8,
    ref_ids: tuple[int, ...] = (),
    relu_pool: dict[int, bytes] | None = None,
) -> np.ndarray:
    """Computes exact sound per-channel Lipschitz bound `L_j` over declared box."""
    parsed = indep_parse_x1_body(body, in_dim)
    units = _expand_parsed_units_with_pool(parsed, uses_raw, raw_dim, ref_ids, relu_pool)

    w_lin = np.zeros(in_dim, dtype=np.float64)
    for j, w in parsed["lin_vec"]:
        w_lin[j] += w
    lip_nl = np.zeros(in_dim, dtype=np.float64)

    for idxs, w_vals, b_i, out_w in units:
        if abs(out_w) < 1e-12:
            continue
        plo = b_i
        phi = b_i
        for j, w in zip(idxs, w_vals):
            blo, bhi = channel_bounds[j]
            plo += w * (blo if w >= 0.0 else bhi)
            phi += w * (bhi if w >= 0.0 else blo)
        if phi <= 0.0:
            continue
        if plo >= 0.0:
            for j, w in zip(idxs, w_vals):
                w_lin[j] += out_w * w
        else:
            for j, w in zip(idxs, w_vals):
                lip_nl[j] += abs(out_w * w)

    return np.abs(w_lin) + lip_nl + 1e-9


def _sound_folded_slot_vs_x1_bound(
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
    w_skip: np.ndarray,
    body: bytes,
    channel_bounds: list[tuple[float, float]],
    uses_raw: bool,
    raw_dim: int,
    ref_ids: tuple[int, ...],
    relu_pool: dict[int, bytes] | None,
) -> float:
    """
    100% SOUND continuous-domain upper bound on `sup_{z in B} |f_slot(z) - p_x1(z)|`
    over the exact per-channel box `B = prod_j [lo_j, hi_j]`.
    """
    in_dim = len(channel_bounds)
    ch_rad = np.array([max(abs(lo), abs(hi)) for lo, hi in channel_bounds], dtype=np.float64)

    # 1. Decompose neural slot over box B
    w_lin_s = w_skip[:in_dim, 0].astype(np.float64).copy()
    for j in range(in_dim):
        if ch_rad[j] == 0.0:
            w_lin_s[j] = 0.0
    b_lin_s = float(b2[0, 0])
    nl_slot: list[tuple[np.ndarray, float, float]] = []
    h_dim = W1.shape[1]
    for i in range(h_dim):
        sw = W1[:in_dim, i].astype(np.float64).copy()
        for j in range(in_dim):
            if ch_rad[j] == 0.0:
                sw[j] = 0.0
        sb = float(b1[0, i])
        sa = float(W2[i, 0])
        if abs(sa) < 1e-12:
            continue
        pre_lo = sb + sum(sw[j] * (channel_bounds[j][0] if sw[j] >= 0.0 else channel_bounds[j][1]) for j in range(in_dim))
        pre_hi = sb + sum(sw[j] * (channel_bounds[j][1] if sw[j] >= 0.0 else channel_bounds[j][0]) for j in range(in_dim))
        if pre_hi <= 0.0:
            continue
        if pre_lo >= 0.0:
            w_lin_s += sa * sw
            b_lin_s += sa * sb
        else:
            nl_slot.append((sw, sb, sa))

    # 2. Decompose X1 binary over box B
    parsed = indep_parse_x1_body(body, in_dim)
    units = _expand_parsed_units_with_pool(parsed, uses_raw, raw_dim, ref_ids, relu_pool)
    w_lin_p = np.zeros(in_dim, dtype=np.float64)
    for j, w in parsed["lin_vec"]:
        w_lin_p[j] += w
    b_lin_p = float(parsed["out_bias"])
    nl_prog: list[tuple[np.ndarray, float, float]] = []
    for idxs, w_vals, pb, pa in units:
        if abs(pa) < 1e-12:
            continue
        pw = np.zeros(in_dim, dtype=np.float64)
        for j, w in zip(idxs, w_vals):
            pw[j] = w
        pre_lo = pb + sum(pw[j] * (channel_bounds[j][0] if pw[j] >= 0.0 else channel_bounds[j][1]) for j in range(in_dim))
        pre_hi = pb + sum(pw[j] * (channel_bounds[j][1] if pw[j] >= 0.0 else channel_bounds[j][0]) for j in range(in_dim))
        if pre_hi <= 0.0:
            continue
        if pre_lo >= 0.0:
            w_lin_p += pa * pw
            b_lin_p += pa * pb
        else:
            nl_prog.append((pw, pb, pa))

    # 3. Exact affine discrepancy + greedy 1-to-1 ReLU matching bound over box B
    total_err = abs(b_lin_s - b_lin_p) + float(np.sum(np.abs(w_lin_s - w_lin_p) * ch_rad))
    used: set[int] = set()
    for pw, pb, pa in nl_prog:
        best_i, best_b = -1, float("inf")
        for i, (sw, sb, sa) in enumerate(nl_slot):
            if i in used:
                continue
            max_act_s = max(
                0.0,
                sb + sum(sw[j] * (channel_bounds[j][1] if sw[j] >= 0.0 else channel_bounds[j][0]) for j in range(in_dim)),
            )
            tb = abs(sa - pa) * max_act_s + abs(pa) * (float(np.sum(np.abs(sw - pw) * ch_rad)) + abs(sb - pb))
            if tb < best_b:
                best_b, best_i = tb, i
        if best_i >= 0:
            used.add(best_i)
            total_err += best_b
        else:
            max_act_p = max(
                0.0,
                pb + sum(pw[j] * (channel_bounds[j][1] if pw[j] >= 0.0 else channel_bounds[j][0]) for j in range(in_dim)),
            )
            total_err += abs(pa) * max_act_p

    for i, (sw, sb, sa) in enumerate(nl_slot):
        if i not in used:
            max_act_s = max(
                0.0,
                sb + sum(sw[j] * (channel_bounds[j][1] if sw[j] >= 0.0 else channel_bounds[j][0]) for j in range(in_dim)),
            )
            total_err += abs(sa) * max_act_s

    return float(total_err + 1e-9)


def indep_verify_slot_vs_x1(
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
    w_skip: np.ndarray,
    body: bytes,
    channel_bounds: list[tuple[float, float]],
    eps_cert: float,
    uses_raw: bool = True,
    raw_dim: int = 8,
    ref_ids: tuple[int, ...] = (),
    relu_pool: dict[int, bytes] | None = None,
) -> IndepSlotCertReport:
    """
    Independent continuous-domain slot-to-X1 certification WITH mandatory corrupted negative control!
    """
    bound = _sound_folded_slot_vs_x1_bound(
        W1, b1, W2, b2, w_skip, body, channel_bounds, uses_raw, raw_dim, ref_ids, relu_pool
    )
    # Mandatory corrupted negative control: shift out_bias (bytes 2..4 of X1 body) by +max(0.50, 3*eps_cert)
    bad = bytearray(body)
    orig_b = float(struct.unpack_from("<e", bad, 2)[0])
    struct.pack_into("<e", bad, 2, float(np.float16(orig_b + max(0.50, 3.0 * float(eps_cert)))))
    bad_bound = _sound_folded_slot_vs_x1_bound(
        W1, b1, W2, b2, w_skip, bytes(bad), channel_bounds, uses_raw, raw_dim, ref_ids, relu_pool
    )
    neg_ok = bool(bad_bound > eps_cert)
    if bound <= eps_cert and neg_ok:
        return IndepSlotCertReport(
            status="ACCEPTED",
            sound_upper_bound=round(bound, 6),
            eps_target=float(eps_cert),
            neg_control_rejected=neg_ok,
            reason=f"ACCEPTED: sound continuous bound {bound:.5f} <= eps={eps_cert:.5f}.",
        )
    return IndepSlotCertReport(
        status="REJECTED",
        sound_upper_bound=round(bound, 6),
        eps_target=float(eps_cert),
        neg_control_rejected=neg_ok,
        reason=f"REJECTED: sound continuous bound {bound:.5f} > eps={eps_cert:.5f} (neg_ok={neg_ok}).",
    )


def indep_verify_dag_composition(
    body: bytes,
    uses_raw: bool,
    raw_dim: int,
    ref_ids: tuple[int, ...],
    direct_bound: float,
    upstream_ranges: dict[int, float],
    upstream_errors: dict[int, float],
    raw_input_bound: float = 1.0,
    max_total_eps: float | None = 0.35,
    relu_pool: dict[int, bytes] | None = None,
) -> IndepDAGReport:
    """
    Independent verification of Lean 4 Theorems 11 & 13 for an X1 node:
    Computes exact channel box from upstream sound ranges, exact sound output bound,
    per-channel Lipschitz constants, and recursive error accumulation!
    """
    in_dim = (raw_dim if uses_raw else 0) + len(ref_ids)
    ch_bounds: list[tuple[float, float]] = []
    if uses_raw:
        for _ in range(raw_dim):
            ch_bounds.append((-raw_input_bound, raw_input_bound))
    for rid in ref_ids:
        if rid not in upstream_ranges:
            return IndepDAGReport(
                status="REJECTED",
                domain_inclusion_verified=False,
                direct_cert_bound=float(direct_bound),
                accumulated_end_to_end_bound=float("inf"),
                sound_output_bound=float("inf"),
                reason=f"DOMAIN ERROR: missing upstream range for ref_id={rid}.",
            )
        r_val = fp16_ceil(upstream_ranges[rid])
        ch_bounds.append((-r_val, r_val))

    _, _, out_max = indep_sound_x1_envelope(body, in_dim, ch_bounds, uses_raw, raw_dim, ref_ids, relu_pool)
    lip = indep_sound_x1_lipschitz(body, in_dim, ch_bounds, uses_raw, raw_dim, ref_ids, relu_pool)

    accum_err = float(direct_bound)
    base_off = raw_dim if uses_raw else 0
    for idx, rid in enumerate(ref_ids):
        ch = base_off + idx
        u_err = float(upstream_errors.get(rid, 0.0))
        accum_err += float(lip[ch]) * u_err

    out_ceil = fp16_ceil(out_max)
    acc_ceil = fp16_ceil(accum_err)

    if max_total_eps is not None and acc_ceil > max_total_eps:
        return IndepDAGReport(
            status="REJECTED",
            domain_inclusion_verified=True,
            direct_cert_bound=float(direct_bound),
            accumulated_end_to_end_bound=acc_ceil,
            sound_output_bound=out_ceil,
            reason=f"ACCUMULATED ERROR REJECTED: {acc_ceil:.5f} > max_total_eps={max_total_eps:.5f}.",
        )
    return IndepDAGReport(
        status="ACCEPTED",
        domain_inclusion_verified=True,
        direct_cert_bound=float(direct_bound),
        accumulated_end_to_end_bound=acc_ceil,
        sound_output_bound=out_ceil,
        reason=f"ACCEPTED: sound_out={out_ceil:.5f}, acc_eps={acc_ceil:.5f}.",
    )


# ---------------------------------------------------------------------------
# 3. INDEPENDENT EXACT EVALUATION & CONTINUOUS DEEPPOLY/CROWN + BaB EQUIVALENCE
# ---------------------------------------------------------------------------
def indep_eval_dag_node(
    node_key: int,
    nodes_map: dict[int, dict],
    x: np.ndarray,
    raw_dim: int,
    relu_pool: dict[int, bytes] | None = None,
    memo: dict[int, np.ndarray] | None = None,
) -> np.ndarray:
    """Independently evaluates any DAG node (skill or abstraction) strictly from raw X1 bytes."""
    if memo is None:
        memo = {}
    if node_key in memo:
        return memo[node_key]
    nd = nodes_map[node_key]
    uses_raw = bool(nd["uses_raw"])
    ref_ids = tuple(nd["ref_ids"])
    in_dim = (raw_dim if uses_raw else 0) + len(ref_ids)
    parsed = indep_parse_x1_body(nd["body"], in_dim)
    units = _expand_parsed_units_with_pool(parsed, uses_raw, raw_dim, ref_ids, relu_pool)

    n = x.shape[0]
    cols: list[np.ndarray] = []
    if uses_raw:
        cols.append(x.astype(np.float64))
    for rid in ref_ids:
        cols.append(indep_eval_dag_node(rid, nodes_map, x, raw_dim, relu_pool, memo))
    z = np.hstack(cols) if cols else np.zeros((n, 0), dtype=np.float64)

    out = np.full((n, 1), float(parsed["out_bias"]), dtype=np.float64)
    for j, w in parsed["lin_vec"]:
        out[:, 0] += w * z[:, j]
    for idxs, w_vals, b_i, a_i in units:
        pre = np.full(n, b_i, dtype=np.float64)
        for j, w in zip(idxs, w_vals):
            pre += w * z[:, j]
        out[:, 0] += a_i * np.maximum(0.0, pre)
    memo[node_key] = out
    return out


def _collect_active_raw_dims(
    node_key: int,
    nodes_map: dict[int, dict],
    raw_dim: int,
    relu_pool: dict[int, bytes] | None,
    visited: set[int],
) -> set[int]:
    """Finds all raw input coordinates `0..raw_dim-1` that a DAG node actually depends on."""
    if node_key in visited:
        return set()
    visited.add(node_key)
    nd = nodes_map[node_key]
    uses_raw = bool(nd["uses_raw"])
    ref_ids = tuple(nd["ref_ids"])
    in_dim = (raw_dim if uses_raw else 0) + len(ref_ids)
    parsed = indep_parse_x1_body(nd["body"], in_dim)
    units = _expand_parsed_units_with_pool(parsed, uses_raw, raw_dim, ref_ids, relu_pool)
    dims: set[int] = set()
    active_chs = {j for j, _ in parsed["lin_vec"]} | {j for idxs, _, _, _ in units for j in idxs}
    if uses_raw:
        for ch in active_chs:
            if ch < raw_dim:
                dims.add(ch)
    for idx, rid in enumerate(ref_ids):
        ch = (raw_dim + idx) if uses_raw else idx
        if ch in active_chs:
            dims |= _collect_active_raw_dims(rid, nodes_map, raw_dim, relu_pool, visited)
    return dims


def _deeppoly_forward_batch(
    node_key: int,
    nodes_map: dict[int, dict],
    box_lo: np.ndarray,  # (B, d)
    box_hi: np.ndarray,  # (B, d)
    raw_dim: int,
    relu_pool: dict[int, bytes] | None,
    memo: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized DeepPoly / CROWN forward affine relaxation across a batch of B sub-boxes!
    Returns `(Al, cl, Au, cu)` of shapes `(B, d), (B,), (B, d), (B,)` such that for EVERY box b
    and EVERY `x in [box_lo[b], box_hi[b]]`:
        `Al[b] @ x + cl[b] <= f_node(x) <= Au[b] @ x + cu[b]`
    100% SOUND for arbitrary DAG depth!
    """
    if node_key in memo:
        return memo[node_key]
    B, d = box_lo.shape
    nd = nodes_map[node_key]
    uses_raw = bool(nd["uses_raw"])
    ref_ids = tuple(nd["ref_ids"])
    in_dim = (raw_dim if uses_raw else 0) + len(ref_ids)
    parsed = indep_parse_x1_body(nd["body"], in_dim)
    units = _expand_parsed_units_with_pool(parsed, uses_raw, raw_dim, ref_ids, relu_pool)

    # Channel affine bounds list: each channel j has (Al_j, cl_j, Au_j, cu_j)
    ch_aff: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    if uses_raw:
        eye = np.eye(d, dtype=np.float64)
        zeros_b = np.zeros(B, dtype=np.float64)
        for j in range(raw_dim):
            ej = np.broadcast_to(eye[j], (B, d)).copy()
            ch_aff.append((ej, zeros_b, ej, zeros_b))
    for rid in ref_ids:
        ch_aff.append(_deeppoly_forward_batch(rid, nodes_map, box_lo, box_hi, raw_dim, relu_pool, memo))

    Al = np.zeros((B, d), dtype=np.float64)
    Au = np.zeros((B, d), dtype=np.float64)
    cl = np.full(B, float(parsed["out_bias"]), dtype=np.float64)
    cu = np.full(B, float(parsed["out_bias"]), dtype=np.float64)

    # Exact linear terms
    for j, w in parsed["lin_vec"]:
        alj, clj, auj, cuj = ch_aff[j]
        if w >= 0.0:
            Al += w * alj; cl += w * clj
            Au += w * auj; cu += w * cuj
        else:
            Al += w * auj; cl += w * cuj
            Au += w * alj; cu += w * clj

    # ReLU units via sound DeepPoly triangle relaxation
    for idxs, w_vals, b_i, a_i in units:
        if abs(a_i) < 1e-12:
            continue
        pal = np.zeros((B, d), dtype=np.float64)
        pau = np.zeros((B, d), dtype=np.float64)
        pcl = np.full(B, b_i, dtype=np.float64)
        pcu = np.full(B, b_i, dtype=np.float64)
        for j, w in zip(idxs, w_vals):
            alj, clj, auj, cuj = ch_aff[j]
            if w >= 0.0:
                pal += w * alj; pcl += w * clj
                pau += w * auj; pcu += w * cuj
            else:
                pal += w * auj; pcl += w * cuj
                pau += w * alj; pcu += w * clj

        # Concrete scalar bounds [l_z, u_z] on pre-activation over each box
        l_z = pcl + np.sum(np.where(pal >= 0.0, pal * box_lo, pal * box_hi), axis=1)
        u_z = pcu + np.sum(np.where(pau >= 0.0, pau * box_hi, pau * box_lo), axis=1)

        # DeepPoly optimal affine relaxation of ReLU(z) on [l_z, u_z]:
        #   inactive (u_z <= 0): alpha_l = 0, alpha_u = 0, beta_u = 0
        #   active   (l_z >= 0): alpha_l = 1, alpha_u = 1, beta_u = 0
        #   crossing (l_z < 0 < u_z):
        #     alpha_u = u_z / (u_z - l_z), beta_u = -alpha_u * l_z
        #     alpha_l = 1.0 if u_z >= -l_z else 0.0
        inactive = u_z <= 0.0
        active = l_z >= 0.0
        crossing = (~inactive) & (~active)

        alpha_u = np.where(active, 1.0, 0.0)
        beta_u = np.zeros(B, dtype=np.float64)
        alpha_l = np.where(active, 1.0, 0.0)

        if np.any(crossing):
            denom = np.maximum(u_z[crossing] - l_z[crossing], 1e-15)
            au_c = u_z[crossing] / denom
            alpha_u[crossing] = au_c
            beta_u[crossing] = -au_c * l_z[crossing]
            alpha_l[crossing] = np.where(u_z[crossing] >= -l_z[crossing], 1.0, 0.0)

        # Since alpha_l >= 0 and alpha_u >= 0, compose soundly with (pal, pcl) and (pau, pcu)!
        hal = alpha_l[:, None] * pal
        hcl = alpha_l * pcl
        hau = alpha_u[:, None] * pau
        hcu = alpha_u * pcu + beta_u

        if a_i >= 0.0:
            Al += a_i * hal; cl += a_i * hcl
            Au += a_i * hau; cu += a_i * hcu
        else:
            Al += a_i * hau; cl += a_i * hcu
            Au += a_i * hal; cu += a_i * hcl

    # Strict directed IEEE-754 outward safety margin (covers catastrophic cancellation & ulp drift!)
    fp_pad = 1e-8 * (1.0 + np.abs(cl) + np.abs(cu) + np.sum(np.abs(Al) + np.abs(Au), axis=1))
    cl = np.nextafter(cl - fp_pad, -np.inf)
    cu = np.nextafter(cu + fp_pad, np.inf)
    res = (Al, cl, Au, cu)
    memo[node_key] = res
    return res


def _try_flatten_raw_linear_combo(
    node_key: int,
    nodes_map: dict[int, dict],
    raw_dim: int,
    relu_pool: dict[int, bytes] | None,
) -> tuple[np.ndarray, float, list[tuple[np.ndarray, float, float]]] | None:
    """
    Flattens a raw X1 node OR a pure-linear combination of raw X1 nodes (the exact structure
    of Cycle-2 abstraction refactoring!) into an EXACT algebraic 1-layer ReLU representation:
        f(x) == b_out + w_lin @ x + sum_u a_u * ReLU(w_u @ x + b_u)
    Returns None if the DAG contains nested nonlinearities (falls back to full DAG DeepPoly+BaB).
    """
    nd = nodes_map[node_key]
    uses_raw = bool(nd["uses_raw"])
    ref_ids = tuple(nd["ref_ids"])
    in_dim = (raw_dim if uses_raw else 0) + len(ref_ids)
    parsed = indep_parse_x1_body(nd["body"], in_dim)
    units = _expand_parsed_units_with_pool(parsed, uses_raw, raw_dim, ref_ids, relu_pool)

    if not ref_ids:
        w_lin = np.zeros(raw_dim, dtype=np.float64)
        for j, w in parsed["lin_vec"]:
            if j < raw_dim:
                w_lin[j] += w
        relus = []
        for idxs, w_vals, bi, ai in units:
            if abs(ai) < 1e-12:
                continue
            wv = np.zeros(raw_dim, dtype=np.float64)
            for j, w in zip(idxs, w_vals):
                wv[j] = w
            relus.append((wv, float(bi), float(ai)))
        return w_lin, float(parsed["out_bias"]), relus

    # Pure linear combination of raw parents (no ReLUs at top node, no raw inputs unless folded)
    if units:
        return None
    w_lin = np.zeros(raw_dim, dtype=np.float64)
    b_out = float(parsed["out_bias"])
    relus: list[tuple[np.ndarray, float, float]] = []
    base_off = raw_dim if uses_raw else 0
    for j, w in parsed["lin_vec"]:
        if uses_raw and j < raw_dim:
            w_lin[j] += w
        else:
            r_idx = j - base_off
            if r_idx < 0 or r_idx >= len(ref_ids):
                return None
            sub = _try_flatten_raw_linear_combo(ref_ids[r_idx], nodes_map, raw_dim, relu_pool)
            if sub is None:
                return None
            sw, sb, sr = sub
            w_lin += w * sw
            b_out += w * sb
            for rw, rb, ra in sr:
                relus.append((rw, rb, w * ra))
    return w_lin, b_out, relus


def _sound_exact_flat_diff_bound(
    old_flat: tuple[np.ndarray, float, list[tuple[np.ndarray, float, float]]],
    new_flat: tuple[np.ndarray, float, list[tuple[np.ndarray, float, float]]],
    raw_dim: int,
) -> float:
    """
    100% sound exact algebraic cancellation + 1-Lipschitz ReLU matching over [-1, 1]^raw_dim!
    When analytical abstractions reuse the exact ReLU hyperplanes of old skills, identical
    ReLUs cancel to ZERO in < 0.05 ms with ZERO BaB splits!
    """
    w1, b1, r1 = old_flat
    w2, b2, r2 = new_flat

    def _fold(wl: np.ndarray, bl: float, rl: list):
        wf = wl.copy(); bf = float(bl); act = []
        for wv, bi, ai in rl:
            if abs(ai) < 1e-12:
                continue
            rad = float(np.sum(np.abs(wv)))
            if bi + rad <= 0.0:
                continue
            if bi - rad >= 0.0:
                wf += ai * wv; bf += ai * bi
            else:
                # Normalize hyperplane by ||w||_2 so identical scaled hyperplanes merge cleanly!
                wn = float(np.linalg.norm(wv))
                if wn < 1e-12:
                    bf += ai * max(0.0, bi)
                    continue
                act.append((wv / wn, bi / wn, ai * wn))
        # Merge identical normalized hyperplanes within a single program
        merged: list[tuple[np.ndarray, float, float]] = []
        for wv, bi, ai in act:
            done = False
            for idx, (mw, mb, ma) in enumerate(merged):
                if float(np.max(np.abs(mw - wv))) <= 1e-9 and abs(mb - bi) <= 1e-9:
                    merged[idx] = (mw, mb, ma + ai)
                    done = True
                    break
            if not done:
                merged.append((wv, bi, ai))
        return wf, bf, [u for u in merged if abs(u[2]) > 1e-12]

    wf1, bf1, a1 = _fold(w1, b1, r1)
    wf2, bf2, a2 = _fold(w2, b2, r2)
    err = abs(bf1 - bf2) + float(np.sum(np.abs(wf1 - wf2)))

    used: set[int] = set()
    for wv2, bi2, ai2 in a2:
        best_i, best_b = -1, float("inf")
        for i, (wv1, bi1, ai1) in enumerate(a1):
            if i in used:
                continue
            max_act1 = max(0.0, bi1 + float(np.sum(np.abs(wv1))))
            tb = abs(ai1 - ai2) * max_act1 + abs(ai2) * (float(np.sum(np.abs(wv1 - wv2))) + abs(bi1 - bi2))
            if tb < best_b:
                best_b, best_i = tb, i
        if best_i >= 0:
            used.add(best_i)
            err += best_b
        else:
            err += abs(ai2) * max(0.0, bi2 + float(np.sum(np.abs(wv2))))
    for i, (wv1, bi1, ai1) in enumerate(a1):
        if i not in used:
            err += abs(ai1) * max(0.0, bi1 + float(np.sum(np.abs(wv1))))
    pad = 1e-8 * (1.0 + err)
    return float(np.nextafter(err + pad, np.inf))


def _sound_diff_bound_bab(
    old_key: int,
    new_key: int,
    nodes_map: dict[int, dict],
    raw_dim: int,
    max_allowed_delta: float,
    relu_pool: dict[int, bytes] | None,
    max_bab_splits: int = 256,
    batch_split_k: int = 16,
) -> tuple[bool, float, int, list[float] | None, float | None]:
    """
    Runs exact algebraic matched-ReLU cancellation (O(1) fast path when flat) followed by
    vectorized DeepPoly/CROWN + Branch-and-Bound over `D = [-1, 1]^raw_dim` to prove:
        `sup_{x in D} |P_old(x) - P_new(x)| <= max_allowed_delta`
    Returns `(certified_ok, upper_bound, boxes_explored, counterexample_x, counterexample_diff)`.
    """
    # Sound Fast Path: Exact algebraic flattening + matched-ReLU cancellation (< 0.05 ms!)
    f_old = _try_flatten_raw_linear_combo(old_key, nodes_map, raw_dim, relu_pool)
    f_new = _try_flatten_raw_linear_combo(new_key, nodes_map, raw_dim, relu_pool)
    if f_old is not None and f_new is not None:
        flat_ub = _sound_exact_flat_diff_bound(f_old, f_new, raw_dim)
        if flat_ub <= max_allowed_delta:
            return True, flat_ub, 1, None, None

    # Sound Fast Counterexample Falsifier (< 0.05 ms!): if ANY concrete point in D = [-1,1]^raw_dim
    # already violates `max_allowed_delta`, it is an exact proof that sup_D |P_old - P_new| > max_allowed_delta,
    # avoiding 256 wasted BaB splits on doomed rollbacks (100% sound — NEVER accepts, ONLY rejects!).
    _rng_ce = np.random.default_rng(1337 + raw_dim)
    _x_ce = np.vstack([
        np.zeros((1, raw_dim), dtype=np.float64),
        _rng_ce.uniform(-1.0, 1.0, size=(31, raw_dim)),
        _rng_ce.choice([-1.0, 1.0], size=(16, raw_dim)),
    ])
    _d_ce = np.abs(
        indep_eval_dag_node(old_key, nodes_map, _x_ce, raw_dim, relu_pool)[:, 0]
        - indep_eval_dag_node(new_key, nodes_map, _x_ce, raw_dim, relu_pool)[:, 0]
    )
    _ce_idx = int(np.argmax(_d_ce))
    if float(_d_ce[_ce_idx]) > max_allowed_delta:
        return False, float(_d_ce[_ce_idx]), 1, _x_ce[_ce_idx].tolist(), float(_d_ce[_ce_idx])
    active_dims = sorted(
        _collect_active_raw_dims(old_key, nodes_map, raw_dim, relu_pool, set())
        | _collect_active_raw_dims(new_key, nodes_map, raw_dim, relu_pool, set())
    )
    if not active_dims:
        # Both functions are constant! Evaluate at origin once.
        x0 = np.zeros((1, raw_dim), dtype=np.float64)
        diff0 = float(abs(
            indep_eval_dag_node(old_key, nodes_map, x0, raw_dim, relu_pool)[0, 0]
            - indep_eval_dag_node(new_key, nodes_map, x0, raw_dim, relu_pool)[0, 0]
        )) + 1e-9
        return (diff0 <= max_allowed_delta), diff0, 1, ([0.0] * raw_dim if diff0 > max_allowed_delta else None), (diff0 if diff0 > max_allowed_delta else None)

    # Active queue of sub-boxes: (lo_arr, hi_arr, ub_arr)
    lo_q = np.full((1, raw_dim), -1.0, dtype=np.float64)
    hi_q = np.full((1, raw_dim), 1.0, dtype=np.float64)

    def _eval_boxes(b_lo: np.ndarray, b_hi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        memo: dict[int, tuple] = {}
        al1, cl1, au1, cu1 = _deeppoly_forward_batch(old_key, nodes_map, b_lo, b_hi, raw_dim, relu_pool, memo)
        al2, cl2, au2, cu2 = _deeppoly_forward_batch(new_key, nodes_map, b_lo, b_hi, raw_dim, relu_pool, memo)
        # Upper bound on (old - new) <= sup_B ((au1 - al2) @ x + (cu1 - cl2))
        da_pos = au1 - al2
        dc_pos = cu1 - cl2
        ub_pos = dc_pos + np.sum(np.where(da_pos >= 0.0, da_pos * b_hi, da_pos * b_lo), axis=1)
        # Upper bound on (new - old) <= sup_B ((au2 - al1) @ x + (cu2 - cl1))
        da_neg = au2 - al1
        dc_neg = cu2 - cl1
        ub_neg = dc_neg + np.sum(np.where(da_neg >= 0.0, da_neg * b_hi, da_neg * b_lo), axis=1)
        ub = np.maximum(ub_pos, ub_neg) + 1e-8
        # Choose splitting dimension per box: active dim with largest sensitivity * width
        sens = np.maximum(np.abs(da_pos), np.abs(da_neg)) * (b_hi - b_lo)
        # Mask non-active dims
        mask = np.zeros(raw_dim, dtype=bool)
        mask[active_dims] = True
        sens[:, ~mask] = -1.0
        widths = (b_hi - b_lo)
        widths[:, ~mask] = -1.0
        # If sensitivity is uniform/zero, fall back to widest active dim
        best_dim = np.where(np.max(sens, axis=1) > 1e-12, np.argmax(sens, axis=1), np.argmax(widths, axis=1))
        # Also evaluate exact difference at box midpoint for fast falsification!
        mid = 0.5 * (b_lo + b_hi)
        v1 = indep_eval_dag_node(old_key, nodes_map, mid, raw_dim, relu_pool)[:, 0]
        v2 = indep_eval_dag_node(new_key, nodes_map, mid, raw_dim, relu_pool)[:, 0]
        mid_diff = np.abs(v1 - v2)
        return ub, best_dim, mid_diff

    ub_q, dim_q, mid_diff = _eval_boxes(lo_q, hi_q)
    boxes_explored = 1
    if float(mid_diff[0]) > max_allowed_delta:
        mid0 = 0.5 * (lo_q[0] + hi_q[0])
        return False, float(ub_q[0]), boxes_explored, mid0.tolist(), float(mid_diff[0])

    # Fast exact check: if initial DeepPoly bound already <= max_allowed_delta, certified in 1 box!
    if float(ub_q[0]) <= max_allowed_delta:
        return True, float(ub_q[0]), boxes_explored, None, None

    # Branch-and-Bound refinement loop
    # CRITICAL SOUNDNESS INVARIANT: Track the maximum upper bound across ALL discharged/certified
    # sub-boxes so that NO certified region's bound is ever discarded (fixes Audit Counterexample 1)!
    max_certified_ub = 0.0
    splits_done = 0
    while splits_done < max_bab_splits:
        # Discharge any queued boxes already <= max_allowed_delta while preserving their max UB!
        cert_q = ub_q <= max_allowed_delta
        if np.any(cert_q):
            max_certified_ub = max(max_certified_ub, float(np.max(ub_q[cert_q])))
        viol_idx = np.where(~cert_q)[0]
        if len(viol_idx) == 0:
            # Every single sub-box partitioning D has UB <= max_certified_ub <= max_allowed_delta!
            return True, float(max_certified_ub), boxes_explored, None, None

        # Pick up to `batch_split_k` worst violating boxes to split simultaneously
        order = viol_idx[np.argsort(ub_q[viol_idx])[::-1]]
        take = order[: min(batch_split_k, max_bab_splits - splits_done)]
        keep_mask = np.ones(len(ub_q), dtype=bool)
        keep_mask[take] = False
        keep_mask[cert_q] = False

        # Split each taken box along its chosen dimension
        p_lo = lo_q[take]
        p_hi = hi_q[take]
        p_dim = dim_q[take]
        k_n = len(take)

        c1_lo = p_lo.copy(); c1_hi = p_hi.copy()
        c2_lo = p_lo.copy(); c2_hi = p_hi.copy()
        rows = np.arange(k_n)
        mids = 0.5 * (p_lo[rows, p_dim] + p_hi[rows, p_dim])
        c1_hi[rows, p_dim] = mids
        c2_lo[rows, p_dim] = mids

        child_lo = np.vstack([c1_lo, c2_lo])
        child_hi = np.vstack([c1_hi, c2_hi])
        c_ub, c_dim, c_mdiff = _eval_boxes(child_lo, child_hi)
        boxes_explored += len(c_ub)
        splits_done += k_n

        # Fast exact falsification if any midpoint violates max_allowed_delta!
        max_m_idx = int(np.argmax(c_mdiff))
        if float(c_mdiff[max_m_idx]) > max_allowed_delta:
            cx = (0.5 * (child_lo[max_m_idx] + child_hi[max_m_idx])).tolist()
            worst_ub = float(max(max_certified_ub, float(np.max(ub_q)), float(np.max(c_ub))))
            return False, worst_ub, boxes_explored, cx, float(c_mdiff[max_m_idx])

        # Record max UB of EVERY newly certified child box before dropping it from active splitting!
        c_cert = c_ub <= max_allowed_delta
        if np.any(c_cert):
            max_certified_ub = max(max_certified_ub, float(np.max(c_ub[c_cert])))
        unresolved_c = ~c_cert

        rem_lo = lo_q[keep_mask]
        rem_hi = hi_q[keep_mask]
        rem_ub = ub_q[keep_mask]
        rem_dim = dim_q[keep_mask]

        if not np.any(unresolved_c) and len(rem_ub) == 0:
            return True, float(max_certified_ub), boxes_explored, None, None

        lo_q = np.vstack([rem_lo, child_lo[unresolved_c]]) if (len(rem_lo) > 0 and np.any(unresolved_c)) else (rem_lo if len(rem_lo) > 0 else child_lo[unresolved_c])
        hi_q = np.vstack([rem_hi, child_hi[unresolved_c]]) if (len(rem_hi) > 0 and np.any(unresolved_c)) else (rem_hi if len(rem_hi) > 0 else child_hi[unresolved_c])
        ub_q = np.concatenate([rem_ub, c_ub[unresolved_c]]) if (len(rem_ub) > 0 and np.any(unresolved_c)) else (rem_ub if len(rem_ub) > 0 else c_ub[unresolved_c])
        dim_q = np.concatenate([rem_dim, c_dim[unresolved_c]]) if (len(rem_dim) > 0 and np.any(unresolved_c)) else (rem_dim if len(rem_dim) > 0 else c_dim[unresolved_c])

    worst_rem = float(np.max(ub_q)) if len(ub_q) > 0 else 0.0
    return False, float(max(max_certified_ub, worst_rem)), boxes_explored, None, None


def indep_verify_local_x1_diff(
    old_body: bytes,
    new_body: bytes,
    in_dim: int,
    channel_bounds: list[tuple[float, float]],
    max_allowed_delta: float,
    uses_raw: bool = True,
    raw_dim: int = 8,
    ref_ids: tuple[int, ...] = (),
    relu_pool: dict[int, bytes] | None = None,
) -> IndepEquivalenceReport:
    """
    100% SOUND local differential equivalence proof over the certified local input box `B_z`
    for two `X1` bodies sharing identical `ref_ids` (e.g., Continuous-Stitch ReLU atom pooling!).
    Runs in O(k) for ANY DAG depth D = 1..32, with mandatory bias-corrupted negative control!
    """
    def _local_bound(b_old: bytes, b_new: bytes) -> float:
        ch_rad = np.array([max(abs(lo), abs(hi)) for lo, hi in channel_bounds], dtype=np.float64)

        def _decomp(b_raw: bytes):
            p = indep_parse_x1_body(b_raw, in_dim)
            units = _expand_parsed_units_with_pool(p, uses_raw, raw_dim, ref_ids, relu_pool)
            wl = np.zeros(in_dim, dtype=np.float64)
            for j, w in p["lin_vec"]:
                wl[j] += w
            bl = float(p["out_bias"])
            nl = []
            for idxs, w_vals, bi, ai in units:
                if abs(ai) < 1e-12:
                    continue
                wv = np.zeros(in_dim, dtype=np.float64)
                for j, w in zip(idxs, w_vals):
                    wv[j] = w
                plo = bi + sum(wv[j] * (channel_bounds[j][0] if wv[j] >= 0.0 else channel_bounds[j][1]) for j in range(in_dim))
                phi = bi + sum(wv[j] * (channel_bounds[j][1] if wv[j] >= 0.0 else channel_bounds[j][0]) for j in range(in_dim))
                if phi <= 0.0:
                    continue
                if plo >= 0.0:
                    wl += ai * wv
                    bl += ai * bi
                else:
                    nl.append((wv, bi, ai))
            return wl, bl, nl

        w1, b1, nl1 = _decomp(b_old)
        w2, b2, nl2 = _decomp(b_new)
        err = abs(b1 - b2) + float(np.sum(np.abs(w1 - w2) * ch_rad))
        used: set[int] = set()
        for pw, pb, pa in nl2:
            best_i, best_b = -1, float("inf")
            for i, (sw, sb, sa) in enumerate(nl1):
                if i in used:
                    continue
                max_a = max(0.0, sb + sum(sw[j] * (channel_bounds[j][1] if sw[j] >= 0.0 else channel_bounds[j][0]) for j in range(in_dim)))
                tb = abs(sa - pa) * max_a + abs(pa) * (float(np.sum(np.abs(sw - pw) * ch_rad)) + abs(sb - pb))
                if tb < best_b:
                    best_b, best_i = tb, i
            if best_i >= 0:
                used.add(best_i)
                err += best_b
            else:
                max_p = max(0.0, pb + sum(pw[j] * (channel_bounds[j][1] if pw[j] >= 0.0 else channel_bounds[j][0]) for j in range(in_dim)))
                err += abs(pa) * max_p
        for i, (sw, sb, sa) in enumerate(nl1):
            if i not in used:
                max_a = max(0.0, sb + sum(sw[j] * (channel_bounds[j][1] if sw[j] >= 0.0 else channel_bounds[j][0]) for j in range(in_dim)))
                err += abs(sa) * max_a
        return float(np.nextafter(err + 1e-9 * (1.0 + abs(err)), np.inf))

    ub = _local_bound(old_body, new_body)
    # Mandatory corrupted negative control
    bad = bytearray(new_body)
    orig_b = float(struct.unpack_from("<e", bad, 2)[0])
    struct.pack_into("<e", bad, 2, float(np.float16(orig_b + max(0.50, 3.0 * float(max_allowed_delta)))))
    bad_ub = _local_bound(old_body, bytes(bad))
    neg_ok = bool(bad_ub > max_allowed_delta)
    ub_safe = float(np.nextafter(ub, np.inf))
    if ub_safe <= max_allowed_delta and neg_ok:
        return IndepEquivalenceReport(
            status="ACCEPTED",
            sound_diff_bound=ub_safe,
            max_allowed_delta=float(max_allowed_delta),
            bab_boxes_explored=1,
            counterexample_x=None,
            counterexample_diff=None,
            neg_control_rejected=True,
            reason=f"ACCEPTED (Local Box Differential IBP): sound diff {ub_safe:.6f} <= {max_allowed_delta:.6f}.",
        )
    return IndepEquivalenceReport(
        status="REJECTED",
        sound_diff_bound=ub_safe,
        max_allowed_delta=float(max_allowed_delta),
        bab_boxes_explored=1,
        counterexample_x=None,
        counterexample_diff=None,
        neg_control_rejected=neg_ok,
        reason=f"REJECTED (Local Box Differential IBP): sound diff {ub_safe:.6f} > {max_allowed_delta:.6f} (neg_ok={neg_ok}).",
    )


def indep_verify_refactoring_equivalence(
    old_node_key: int,
    new_node_key: int,
    nodes_map: dict[int, dict],
    raw_dim: int,
    max_allowed_delta: float,
    relu_pool: dict[int, bytes] | None = None,
    max_bab_splits: int = 256,
) -> IndepEquivalenceReport:
    """
    Independent continuous-domain differential equivalence verifier for Cycle 2 refactoring!
    1. Checks DAG acyclicity on `nodes_map`.
    2. Runs sound DeepPoly/CROWN + Vectorized Branch-and-Bound over `D = [-1, 1]^raw_dim`
       to certify `sup_{x in D} |P_old(x) - P_new(x)| <= max_allowed_delta`.
    3. Runs a MANDATORY corrupted negative control (shifts `new_node`'s output bias by
       `+max(0.50, 3.0 * max_allowed_delta)` and verifies the verifier REJECTS it!).
    """
    if max_allowed_delta <= 0.0:
        return IndepEquivalenceReport(
            status="REJECTED",
            sound_diff_bound=float("inf"),
            max_allowed_delta=float(max_allowed_delta),
            bab_boxes_explored=0,
            counterexample_x=None,
            counterexample_diff=None,
            neg_control_rejected=True,
            reason="REJECTED: remaining error budget max_allowed_delta <= 0.",
        )

    # 1. Verify DAG acyclicity reachable from both nodes
    def _has_cycle(start_k: int) -> bool:
        state: dict[int, int] = {}
        def _dfs(k: int) -> bool:
            state[k] = 1
            for r in nodes_map[k]["ref_ids"]:
                if r not in nodes_map:
                    return True
                st = state.get(r, 0)
                if st == 1:
                    return True
                if st == 0 and _dfs(r):
                    return True
            state[k] = 2
            return False
        return _dfs(start_k)

    if _has_cycle(old_node_key) or _has_cycle(new_node_key):
        return IndepEquivalenceReport(
            status="REJECTED",
            sound_diff_bound=float("inf"),
            max_allowed_delta=float(max_allowed_delta),
            bab_boxes_explored=0,
            counterexample_x=None,
            counterexample_diff=None,
            neg_control_rejected=True,
            reason="REJECTED: cycle or missing reference detected in refactored DAG.",
        )

    # 2. Sound DeepPoly + BaB equivalence proof (plus exact coupled local IBP tightening when
    #    old & new share identical local interface — min of two sound upper bounds is sound!)
    ok, ub, boxes, cx, cdiff = _sound_diff_bound_bab(
        old_node_key, new_node_key, nodes_map, raw_dim, max_allowed_delta, relu_pool, max_bab_splits=max_bab_splits,
        batch_split_k=max(16, max_bab_splits // 128),  # large budgets need large batches to stay fast
    )
    old_nd = nodes_map[old_node_key]
    new_nd_cur = nodes_map[new_node_key]
    if (
        old_nd["uses_raw"] == new_nd_cur["uses_raw"]
        and tuple(old_nd["ref_ids"]) == tuple(new_nd_cur["ref_ids"])
        and old_nd["uses_raw"]
        and len(old_nd["ref_ids"]) == 0
    ):
        loc_rep = indep_verify_local_x1_diff(
            old_nd["body"],
            new_nd_cur["body"],
            raw_dim,
            [(-1.0, 1.0)] * raw_dim,
            max_allowed_delta=max_allowed_delta,
            uses_raw=True,
            raw_dim=raw_dim,
            ref_ids=(),
            relu_pool=relu_pool,
        )
        if loc_rep.status == "ACCEPTED" and loc_rep.neg_control_rejected and loc_rep.sound_diff_bound < ub:
            ok = True
            ub = loc_rep.sound_diff_bound
            cx = None
            cdiff = None

    # 3. Mandatory corrupted negative control (bias shift guaranteed > 2*max_allowed_delta)
    corrupt_map = dict(nodes_map)
    new_nd = dict(nodes_map[new_node_key])
    bad_body = bytearray(new_nd["body"])
    orig_b = float(struct.unpack_from("<e", bad_body, 2)[0])
    shift = max(0.50, 3.0 * float(max_allowed_delta))
    struct.pack_into("<e", bad_body, 2, float(np.float16(orig_b + shift)))
    new_nd["body"] = bytes(bad_body)
    corrupt_map[new_node_key] = new_nd
    bad_ok, _, _, _, _ = _sound_diff_bound_bab(
        old_node_key, new_node_key, corrupt_map, raw_dim, max_allowed_delta, relu_pool, max_bab_splits=16
    )
    neg_rejected = not bad_ok

    ub_safe = float(np.nextafter(ub, np.inf))
    if ok and neg_rejected and ub_safe <= max_allowed_delta:
        return IndepEquivalenceReport(
            status="ACCEPTED",
            sound_diff_bound=ub_safe,
            max_allowed_delta=float(max_allowed_delta),
            bab_boxes_explored=boxes,
            counterexample_x=None,
            counterexample_diff=None,
            neg_control_rejected=True,
            reason=f"ACCEPTED (DeepPoly+BaB, {boxes} boxes): sound diff {ub_safe:.5f} <= {max_allowed_delta:.5f}.",
        )
    return IndepEquivalenceReport(
        status="REJECTED",
        sound_diff_bound=ub_safe,
        max_allowed_delta=float(max_allowed_delta),
        bab_boxes_explored=boxes,
        counterexample_x=cx,
        counterexample_diff=round(cdiff, 6) if cdiff is not None else None,
        neg_control_rejected=neg_rejected,
        reason=(
            f"REJECTED (DeepPoly+BaB, {boxes} boxes): sound diff {ub_safe:.5f} > {max_allowed_delta:.5f}"
            + (f" (counterexample diff={cdiff:.5f})" if cdiff is not None else "")
            + f", neg_ok={neg_rejected}."
        ),
    )


# ---------------------------------------------------------------------------
# 4. INDEPENDENT FULL `.cprnx` BINARY FILE POST-RELOAD AUDIT
# ---------------------------------------------------------------------------
def indep_verify_cprnx_file(path: Path, max_total_eps: float | None = 0.35) -> dict:
    """
    Independently parses a raw `.cprnx` binary file from byte 0 to EOF and verifies:
      1. Exact file structure (zero trailing bytes).
      2. DAG acyclicity across all shared abstractions and certified skills.
      3. Per-channel domain inclusion (Lean 4 Theorem 11) and sound output bounds.
      4. Zero bound decreases after reload (`recomputed <= stored`).
      5. Zero `accumulated_cert_bound > max_total_eps` overflows.
    """
    raw = path.read_bytes()
    hdr_fmt = "<4sBBBBBIHHHH"
    hdr_sz = struct.calcsize(hdr_fmt)
    magic, ver, raw_dim, max_refs, max_h, n_slots, b_max, n_pool, n_abs, n_skills, n_fb = struct.unpack_from(
        hdr_fmt, raw, 0
    )
    if magic != b"CPRX" or ver != 1:
        raise ValueError(f"Invalid CPRX file header: magic={magic!r}, ver={ver}")
    off = hdr_sz

    # 1. Parse shared ReLU hinge pool
    relu_pool: dict[int, bytes] = {}
    for _ in range(n_pool):
        aid, blen = struct.unpack_from("<HH", raw, off)
        off += 4
        relu_pool[int(aid)] = raw[off : off + blen]
        off += blen

    # 2. Parse shared abstractions and certified skills
    rec_fmt = "<HBBeeeH"
    rec_sz = struct.calcsize(rec_fmt)
    nodes: dict[int, dict] = {}

    def _read_records(count: int, is_abs: bool) -> None:
        nonlocal off
        for _ in range(count):
            nid, rflags = struct.unpack_from("<HB", raw, off)
            if (not is_abs) and (rflags & 0xA0) == 0xA0:
                # Compact linear-over-any-refs record: output/accumulated bounds are derived in topological order below
                k = (rflags >> 2) & 0x03
                db = raw[off + 3] / 512.0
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
                    "key": int(nid), "is_abs": False, "valid": bool(rflags & 0x01), "uses_raw": False, "depth": 0,
                    "ref_ids": ref_ids, "sound_output_bound": None, "direct_cert_bound": db,
                    "accumulated_cert_bound": None, "body": body,
                }
            elif (not is_abs) and (rflags & 0x80):
                k = (rflags >> 2) & 0x03
                is_i8 = bool(rflags & 0x40)
                ab_u8 = raw[off + 3]
                ab = float(ab_u8) / 512.0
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
                ch_b_c = [(-nodes[r]["sound_output_bound"], nodes[r]["sound_output_bound"]) for r in ref_ids]
                _, _, out_m_c = indep_sound_x1_envelope(body, k, ch_b_c, False, raw_dim, ref_ids, relu_pool)
                key = int(nid)
                nodes[key] = {
                    "key": key,
                    "is_abs": False,
                    "valid": bool(rflags & 0x01),
                    "uses_raw": False,
                    "depth": 2,
                    "ref_ids": ref_ids,
                    "sound_output_bound": fp16_ceil(out_m_c),
                    "direct_cert_bound": ab,
                    "accumulated_cert_bound": ab,
                    "body": body,
                }
            else:
                nid, rflags, n_refs, sb, db, ab, blen = struct.unpack_from(rec_fmt, raw, off)
                off += rec_sz
                if n_refs > 0:
                    ref_ids = tuple(struct.unpack_from(f"<{n_refs}H", raw, off))
                    off += 2 * n_refs
                else:
                    ref_ids = ()
                body = raw[off : off + blen]
                off += blen
                key = (ABS_ID_FLAG | int(nid)) if is_abs else int(nid)
                nodes[key] = {
                    "key": key,
                    "is_abs": is_abs,
                    "valid": bool(rflags & 0x01),
                    "uses_raw": bool(rflags & 0x02),
                    "depth": int((rflags >> 2) & 0x1F),
                    "ref_ids": ref_ids,
                    "sound_output_bound": float(sb),
                    "direct_cert_bound": float(db),
                    "accumulated_cert_bound": float(ab),
                    "body": body,
                }

    _read_records(n_abs, is_abs=True)
    _read_records(n_skills, is_abs=False)

    # 3. Skip fallback records while verifying exact byte boundary
    in_d_full = raw_dim + max_refs
    for _ in range(n_fb):
        tid, n_refs, fb_flags, col_mask, unit_mask = struct.unpack_from("<HBBHH", raw, off)
        off += 8
        off += 2 * n_refs
        k_c = bin(col_mask).count("1")
        k_u = bin(unit_mask).count("1")
        off += 2 * (k_c * k_u + 2 * k_u + 1 + k_c)

    if off != len(raw):
        raise ValueError(f"CPRX file trailing bytes: {off} != {len(raw)}")

    # 4. Topological order check + independent DAG re-verification of EVERY valid node
    visited: dict[int, int] = {}
    topo: list[int] = []
    cycles = 0

    def _dfs(k: int) -> None:
        nonlocal cycles
        visited[k] = 1
        for r in nodes[k]["ref_ids"]:
            if r not in nodes:
                cycles += 1
                continue
            st = visited.get(r, 0)
            if st == 1:
                cycles += 1
            elif st == 0:
                _dfs(r)
        visited[k] = 2
        topo.append(k)

    for k in sorted(nodes.keys()):
        if nodes[k]["valid"] and visited.get(k, 0) == 0:
            _dfs(k)

    checked = 0
    domain_failures = 0
    bound_decreases = 0
    eps_overflows = 0
    max_stored_acc = 0.0
    up_ranges: dict[int, float] = {}
    up_errs: dict[int, float] = {}

    for k in topo:
        nd = nodes[k]
        if not nd["valid"]:
            continue
        rep = indep_verify_dag_composition(
            body=nd["body"],
            uses_raw=nd["uses_raw"],
            raw_dim=raw_dim,
            ref_ids=nd["ref_ids"],
            direct_bound=nd["direct_cert_bound"],
            upstream_ranges=up_ranges,
            upstream_errors=up_errs,
            raw_input_bound=1.0,
            max_total_eps=max_total_eps,
            relu_pool=relu_pool,
        )
        checked += 1
        if nd["sound_output_bound"] is None:
            nd["sound_output_bound"] = rep.sound_output_bound
            nd["accumulated_cert_bound"] = rep.accumulated_end_to_end_bound
        if not rep.domain_inclusion_verified:
            domain_failures += 1
        if nd["sound_output_bound"] + 1e-6 < rep.sound_output_bound:
            bound_decreases += 1
        if nd["accumulated_cert_bound"] + 1e-6 < rep.accumulated_end_to_end_bound:
            bound_decreases += 1
        if not nd["is_abs"]:
            max_stored_acc = max(max_stored_acc, nd["accumulated_cert_bound"])
            if max_total_eps is not None and nd["accumulated_cert_bound"] > max_total_eps:
                eps_overflows += 1
        up_ranges[k] = nd["sound_output_bound"]
        up_errs[k] = nd["accumulated_cert_bound"]

    return {
        "file_bytes": len(raw),
        "b_max": int(b_max),
        "n_relu_pool": int(n_pool),
        "n_abstractions": int(n_abs),
        "n_skills": int(n_skills),
        "n_fallbacks": int(n_fb),
        "checked": checked,
        "dag_cycles": cycles,
        "domain_failures": domain_failures,
        "bound_decreases_after_reload": bound_decreases,
        "eps_overflows_after_reload": eps_overflows,
        "max_stored_accum_eps_after_reload": max_stored_acc,
        "all_passed": (cycles == 0 and domain_failures == 0 and bound_decreases == 0 and eps_overflows == 0),
    }
