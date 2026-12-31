"""
INV-44 — Integral Exact Rational Direct Certifier (Original Neural Weights -> Raw `.cprnx` Bytes)
=================================================================================================
Closes the remaining trust gap identified in INV-38:
  Previously, `exact_verify_cprnx_file` verified DAG propagation and rounding from disk in exact
  rational arithmetic Q, but trusted the stored direct equivalence bound `direct_cert_bound`.
  This module eliminates THAT trust assumption completely:
    1. `exact_certify_neural_vs_x1`: Independently converts EVERY original trained neural weight
       `(W1, b1, W2, b2, w_skip)` AND EVERY raw `X1` byte into exact dyadic rationals
       `fractions.Fraction`, proving `sup_{z in B} |f_neural(z) - P_X1(z)| <= eps_direct_Q`
       with ZERO floating-point arithmetic and ZERO trust in compiler outputs!
    2. `save_proof_bundle` / `verify_proof_bundle_from_disk`: Persists a self-contained binary
       proof bundle `.cprnx_proof` on disk and independently verifies the COMPLETE chain from
       original neural weights -> X1 binary -> DAG descendants -> stored FP16 certificates!
"""

from __future__ import annotations

from fractions import Fraction
import json
import struct
from pathlib import Path
import numpy as np

from architecture.verifier.exact_rational_verifier import (
    ONE,
    ZERO,
    f_exact,
    exact_eval_x1,
    exact_parse_x1_body,
    _exact_expand_units,
    exact_verify_cprnx_file,
    exact_sound_x1_envelope,
    exact_sound_x1_lipschitz,
)


def exact_eval_neural_q(
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
    w_skip: np.ndarray,
    z_q: list[Fraction],
) -> Fraction:
    """Bit-exact rational evaluation of original 1-hidden-layer ReLU+skip neural network."""
    in_d = len(z_q)
    h_d = W1.shape[1]
    out = f_exact(float(b2.reshape(-1)[0]))
    for j in range(in_d):
        out += f_exact(float(w_skip[j, 0])) * z_q[j]
    for u in range(h_d):
        a_u = f_exact(float(W2[u, 0]))
        if a_u == ZERO:
            continue
        pre = f_exact(float(b1.reshape(-1)[u]))
        for j in range(in_d):
            pre += f_exact(float(W1[j, u])) * z_q[j]
        if pre > ZERO:
            out += a_u * pre
    return out


def exact_certify_neural_vs_x1(
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
    w_skip: np.ndarray,
    x1_body: bytes,
    in_dim: int,
    channel_bounds_q: list[tuple[Fraction, Fraction]],
    uses_raw: bool = True,
    raw_dim: int = 6,
    ref_ids: tuple[int, ...] = (),
    relu_pool: dict[int, bytes] | None = None,
) -> Fraction:
    """
    100% EXACT RATIONAL direct equivalence bound between original neural weights
    `(W1, b1, W2, b2, w_skip)` and raw serialized `X1` program bytes `x1_body` over box
    `channel_bounds_q`! Uses ZERO floating-point arithmetic!
    """
    # 1. Decompose original neural network into exact linear part + active straddling ReLUs
    w_lin_n = [f_exact(float(w_skip[j, 0])) for j in range(in_dim)]
    b_lin_n = f_exact(float(b2.reshape(-1)[0]))
    nl_n: list[tuple[list[Fraction], Fraction, Fraction]] = []

    h_d = W1.shape[1]
    b1_flat = b1.reshape(-1)
    for u in range(h_d):
        a_u = f_exact(float(W2[u, 0]))
        if a_u == ZERO:
            continue
        wv = [f_exact(float(W1[j, u])) for j in range(in_dim)]
        bu = f_exact(float(b1_flat[u]))
        plo, phi = bu, bu
        for j in range(in_dim):
            bl, bh = channel_bounds_q[j]
            if wv[j] >= ZERO:
                plo += wv[j] * bl
                phi += wv[j] * bh
            else:
                plo += wv[j] * bh
                phi += wv[j] * bl
        if phi <= ZERO:
            continue
        if plo >= ZERO:
            for j in range(in_dim):
                w_lin_n[j] += a_u * wv[j]
            b_lin_n += a_u * bu
        else:
            nl_n.append((wv, bu, a_u))

    # 2. Decompose raw serialized X1 binary into exact linear part + active straddling ReLUs
    p = exact_parse_x1_body(x1_body, in_dim)
    units = _exact_expand_units(p, uses_raw, raw_dim, ref_ids, relu_pool)
    w_lin_p = [ZERO] * in_dim
    for j, w in p["lin_vec"]:
        w_lin_p[j] += w
    b_lin_p = p["out_bias"]
    nl_p: list[tuple[list[Fraction], Fraction, Fraction]] = []

    for idxs, w_vals, bi, ai in units:
        if ai == ZERO:
            continue
        wv = [ZERO] * in_dim
        for j, w in zip(idxs, w_vals):
            wv[j] = w
        plo, phi = bi, bi
        for j in range(in_dim):
            bl, bh = channel_bounds_q[j]
            if wv[j] >= ZERO:
                plo += wv[j] * bl
                phi += wv[j] * bh
            else:
                plo += wv[j] * bh
                phi += wv[j] * bl
        if phi <= ZERO:
            continue
        if plo >= ZERO:
            for j in range(in_dim):
                w_lin_p[j] += ai * wv[j]
            b_lin_p += ai * bi
        else:
            nl_p.append((wv, bi, ai))

    # 3. Exact rational linear difference interval
    d_lo = b_lin_n - b_lin_p
    d_hi = d_lo
    for j in range(in_dim):
        dw = w_lin_n[j] - w_lin_p[j]
        bl, bh = channel_bounds_q[j]
        if dw >= ZERO:
            d_lo += dw * bl
            d_hi += dw * bh
        else:
            d_lo += dw * bh
            d_hi += dw * bl
    lin_err = max(abs(d_lo), abs(d_hi))

    # 4. Exact rational coupled ReLU pairing (sound for ANY injective pairing via 1-Lipschitz ReLU!)
    used_n: set[int] = set()
    relu_err = ZERO

    def _max_relu_q(wv: list[Fraction], bu: Fraction) -> Fraction:
        phi = bu
        for j in range(in_dim):
            bl, bh = channel_bounds_q[j]
            phi += wv[j] * (bh if wv[j] >= ZERO else bl)
        return phi if phi > ZERO else ZERO

    for pw, pb, pa in nl_p:
        best_i = -1
        best_b: Fraction | None = None
        for i, (nw, nb, na) in enumerate(nl_n):
            if i in used_n:
                continue
            max_n = _max_relu_q(nw, nb)
            # Exact bound on |(nw - pw).z + (nb - pb)| over channel_bounds_q
            dz_lo = nb - pb
            dz_hi = dz_lo
            for j in range(in_dim):
                dw = nw[j] - pw[j]
                bl, bh = channel_bounds_q[j]
                if dw >= ZERO:
                    dz_lo += dw * bl
                    dz_hi += dw * bh
                else:
                    dz_lo += dw * bh
                    dz_hi += dw * bl
            tb = abs(na - pa) * max_n + abs(pa) * max(abs(dz_lo), abs(dz_hi))
            if best_b is None or tb < best_b:
                best_b = tb
                best_i = i
        if best_i >= 0:
            used_n.add(best_i)
            relu_err += best_b  # type: ignore[operator]
        else:
            relu_err += abs(pa) * _max_relu_q(pw, pb)

    for i, (nw, nb, na) in enumerate(nl_n):
        if i not in used_n:
            relu_err += abs(na) * _max_relu_q(nw, nb)

    return lin_err + relu_err


def save_verifiable_proof_bundle(
    bundle_path: Path,
    cprnx_bytes: bytes,
    neural_witnesses: dict[int, dict],
) -> int:
    """
    Saves a self-contained `.cprnx_proof` bundle pairing raw `.cprnx` bytes with the original
    neural weight snapshots needed to re-verify direct neural->program equivalence independently!
    """
    witness_json = json.dumps({
        str(tid): {
            "W1": np.asarray(w["W1"], dtype=np.float64).tolist(),
            "b1": np.asarray(w["b1"], dtype=np.float64).tolist(),
            "W2": np.asarray(w["W2"], dtype=np.float64).tolist(),
            "b2": np.asarray(w["b2"], dtype=np.float64).tolist(),
            "w_skip": np.asarray(w["w_skip"], dtype=np.float64).tolist(),
            "uses_raw": bool(w["uses_raw"]),
            "ref_ids": list(w["ref_ids"]),
            "in_dim": int(w["in_dim"]),
        }
        for tid, w in neural_witnesses.items()
    }).encode("utf-8")
    raw = b"CXPF" + struct.pack("<II", len(cprnx_bytes), len(witness_json)) + cprnx_bytes + witness_json
    bundle_path.write_bytes(raw)
    return len(raw)


def independently_verify_proof_bundle_from_disk(bundle_path: Path, max_total_eps: float = 0.35) -> dict:
    """
    100% INDEPENDENT FULL-CHAIN VERIFICATION FROM RAW DISK BYTES IN EXACT RATIONAL Q!
    Verifies:
      1. Raw `.cprnx` structure, DAG acyclicity, and exact rational propagation (`exact_verify_cprnx_file`), AND
      2. Direct neural-to-X1 equivalence in exact rational Q for EVERY witnessed skill without trusting
         the engine's stored `direct_cert_bound`!
    """
    raw = bundle_path.read_bytes()
    if len(raw) < 12 or raw[:4] != b"CXPF":
        raise ValueError("Invalid CXPF proof bundle magic")
    cprnx_len, wit_len = struct.unpack_from("<II", raw, 4)
    if 12 + cprnx_len + wit_len != len(raw):
        raise ValueError("Corrupted CXPF proof bundle length")
    cprnx_bytes = raw[12 : 12 + cprnx_len]
    witnesses = json.loads(raw[12 + cprnx_len :].decode("utf-8"))

    # Write temporary `.cprnx` for exact file audit + parse raw node records
    tmp_p = bundle_path.with_suffix(".tmp_verify.cprnx")
    try:
        tmp_p.write_bytes(cprnx_bytes)
        file_q = exact_verify_cprnx_file(tmp_p, max_total_eps=max_total_eps)
    finally:
        tmp_p.unlink(missing_ok=True)

    # Independently unpack node records from `cprnx_bytes` to verify direct neural->X1 bounds!
    hdr_fmt = "<4sBBBBBIHHHH"
    hdr_sz = struct.calcsize(hdr_fmt)
    _, _, raw_dim, _, _, _, _, n_pool, n_abs, n_skills, _ = struct.unpack_from(hdr_fmt, cprnx_bytes, 0)
    off = hdr_sz
    relu_pool: dict[int, bytes] = {}
    for _ in range(n_pool):
        aid, blen = struct.unpack_from("<HH", cprnx_bytes, off)
        off += 4
        relu_pool[int(aid)] = cprnx_bytes[off : off + blen]
        off += blen

    rec_fmt = "<HBBeeeH"
    rec_sz = struct.calcsize(rec_fmt)
    stored_bounds: dict[int, Fraction] = {}
    stored_nodes: dict[int, dict] = {}
    for is_abs, cnt in ((True, n_abs), (False, n_skills)):
        for _ in range(cnt):
            nid, rflags, n_refs = struct.unpack_from("<HBB", cprnx_bytes, off)
            (sb_f, db_f, ab_f, blen) = struct.unpack_from("<eeeH", cprnx_bytes, off + 4)
            off += rec_sz
            ref_ids = tuple(struct.unpack_from(f"<{n_refs}H", cprnx_bytes, off)) if n_refs > 0 else ()
            off += 2 * n_refs
            body = cprnx_bytes[off : off + blen]
            off += blen
            key = (0x8000 | int(nid)) if is_abs else int(nid)
            stored_bounds[key] = f_exact(sb_f)
            stored_nodes[key] = {
                "uses_raw": bool(rflags & 0x02),
                "ref_ids": ref_ids,
                "db_q": f_exact(db_f),
                "ab_q": f_exact(ab_f),
                "body": body,
            }

    direct_checked = 0
    direct_violations = 0
    for tid_s, wit in witnesses.items():
        tid = int(tid_s)
        if tid not in stored_nodes:
            direct_violations += 1
            continue
        nd = stored_nodes[tid]
        ch_b_q: list[tuple[Fraction, Fraction]] = []
        if nd["uses_raw"]:
            ch_b_q.extend([(-ONE, ONE)] * raw_dim)
        for r in nd["ref_ids"]:
            br = stored_bounds[r]
            ch_b_q.append((-br, br))
        eps_dir_q = exact_certify_neural_vs_x1(
            np.array(wit["W1"], dtype=np.float64),
            np.array(wit["b1"], dtype=np.float64),
            np.array(wit["W2"], dtype=np.float64),
            np.array(wit["b2"], dtype=np.float64),
            np.array(wit["w_skip"], dtype=np.float64),
            nd["body"],
            in_dim=len(ch_b_q),
            channel_bounds_q=ch_b_q,
            uses_raw=nd["uses_raw"],
            raw_dim=raw_dim,
            ref_ids=nd["ref_ids"],
            relu_pool=relu_pool,
        )
        direct_checked += 1
        # Stored direct certificate MUST dominate the exact rational neural->X1 bound!
        if eps_dir_q > nd["db_q"]:
            direct_violations += 1

    return {
        "bundle_bytes": len(raw),
        "file_exact_Q_passed": bool(file_q["all_exact_passed"]),
        "direct_neural_to_x1_checked_Q": direct_checked,
        "direct_neural_to_x1_violations": direct_violations,
        "full_chain_verified_from_disk": bool(file_q["all_exact_passed"] and direct_violations == 0 and direct_checked > 0),
    }
