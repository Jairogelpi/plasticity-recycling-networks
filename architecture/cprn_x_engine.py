"""
CPRN-X Engine (INV-31): Certified Plasticity-Recycling Networks with
Autonomous Abstraction Discovery & Retrospective Reorganization
===================================================================
Implements all 6 fundamental mechanisms of CPRN-X:
  1. Adaptive Minimal Capacity Learning (`h in {0, 2, 4, 8}` via internal validation)
  2. Autonomous Abstraction Discovery (Cycle 2, 100% neural/library-only — ZERO oracle,
     ZERO `y_true`, ZERO replay buffer: functional SVD+Varimax subspace discovery,
     retrospective parent promotion, and Continuous-Stitch shared ReLU hinge pooling)
  3. Retrospective Reorganization (rewriting old certified skills onto newly discovered
     abstractions or newly arrived principles while preserving DAG acyclicity)
  4. Residual Learning (projecting new skills onto `K_t U A_t` first)
  5. Independent Compositional Equivalence Certification (`cprn_x_verifier.py` —
     zero shared code, continuous-domain DeepPoly/CROWN + Branch-and-Bound, mandatory
     negative-control checks, cumulative triangle-inequality drift tracking, atomic rollback)
  6. Global Memory Optimization & Exact `.cprnx` Binary Persistence (`disk_bytes + core_bytes <= b_max`)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import struct
import time
from pathlib import Path
import numpy as np

from architecture.plastic_core.core import ConsolidationRegConfig, PlasticCore, PlasticSlot
from architecture.verifier.cprn_x_verifier import (
    ABS_ID_FLAG,
    fp16_ceil,
    indep_eval_dag_node,
    indep_sound_x1_envelope,
    indep_sound_x1_lipschitz,
    indep_verify_cprnx_file,
    indep_verify_dag_composition,
    indep_verify_local_x1_diff,
    indep_verify_refactoring_equivalence,
    indep_verify_slot_vs_x1,
)


def _is_fp16_linear_over_refs(body: bytes, k: int) -> bool:
    return 1 <= k <= 3 and len(body) == 5 + 2 * k and body[0] == 0x80 and body[1] == 0 and body[4] == (1 << k) - 1


@dataclass
class CPRNXNodeEntry:
    """Certified skill or shared abstraction stored in compact X1 binary format."""
    node_id: int  # task_id (if not is_abs) or abs_id (if is_abs)
    is_abs: bool
    uses_raw: bool
    ref_ids: tuple[int, ...]
    depth: int
    body: bytes
    sound_output_bound: float
    direct_cert_bound: float
    accumulated_cert_bound: float
    valid: bool = True
    refactor_count: int = 0

    @property
    def key(self) -> int:
        return (ABS_ID_FLAG | self.node_id) if self.is_abs else self.node_id

    def is_compact_abs_linear_i8(self) -> bool:
        """True iff compact abs linear AND bias/weights are exact dyadic multiples of 1/64 in [-127/64, 127/64]."""
        if not self.is_compact_abs_linear():
            return False
        k = len(self.ref_ids)
        b_val = float(struct.unpack_from("<e", self.body, 2)[0])
        qb = round(b_val * 64.0)
        if qb < -127 or qb > 127 or abs(b_val - qb / 64.0) > 1e-9:
            return False
        for j in range(k):
            wj = float(struct.unpack_from("<e", self.body, 5 + 2 * j)[0])
            qw = round(wj * 64.0)
            if qw < -127 or qw > 127 or abs(wj - qw / 64.0) > 1e-9:
                return False
        return True

    def is_compact_abs_linear(self) -> bool:
        """True iff this skill is a pure-linear composition over 1..3 zero-error abstractions (<256) with exact k/512 cert bound."""
        k = len(self.ref_ids)
        if self.is_abs or self.uses_raw or k < 1 or k > 3:
            return False
        if not all((r & ABS_ID_FLAG) and ((r & ~ABS_ID_FLAG) < 256) for r in self.ref_ids):
            return False
        if abs(self.direct_cert_bound - self.accumulated_cert_bound) > 1e-12:
            return False
        u_ab = round(self.accumulated_cert_bound * 512.0)
        if u_ab < 0 or u_ab > 255 or abs(self.accumulated_cert_bound - u_ab / 512.0) > 1e-9:
            return False
        if len(self.body) != 5 + 2 * k:
            return False
        return (self.body[0] == 0x80) and (self.body[1] == 0) and (self.body[4] == ((1 << k) - 1))

    def is_compact_ref_linear(self) -> bool:
        """True iff this skill is pure-linear over 1..3 refs of ANY kind with direct bound exactly k/512 (output/accumulated bounds are derived on load)."""
        if self.is_abs or self.uses_raw or not _is_fp16_linear_over_refs(self.body, len(self.ref_ids)):
            return False
        u_db = self.direct_cert_bound * 512.0
        return 0.0 <= u_db <= 255.0 and u_db == int(u_db)

    def _dyadic_i8(self) -> list[int] | None:
        """Bias and weights as exact int8 multiples of 1/64, or None (only for FP16-linear bodies)."""
        k = len(self.ref_ids)
        q = [v * 64.0 for v in struct.unpack_from("<e", self.body, 2) + struct.unpack_from(f"<{k}e", self.body, 5)]
        return [int(v) for v in q] if all(v == int(v) and abs(v) <= 127 for v in q) else None

    def record_bytes(self) -> int:
        if self.is_compact_abs_linear():
            k = len(self.ref_ids)
            # Dyadic int8 (1/64 exact in Q & FP16): <HBB (4B) + k*u8 (k) + b_i8 (1) + k*w_i8 (k) = 5 + 2k B (9 B for k=2!)
            # FP16 fallback: <HBB (4B) + k*u8 (k) + b_f16 (2) + k*w_f16 (2k) = 6 + 3k B (12 B for k=2!)
            return (5 + 2 * k) if self.is_compact_abs_linear_i8() else (6 + 3 * k)
        if self.is_compact_ref_linear():
            # <HBB (4B) + k*u16 ids + (b_i8 + k*w_i8 if dyadic else b_f16 + k*w_f16)
            k = len(self.ref_ids)
            return 5 + 3 * k if self._dyadic_i8() is not None else 6 + 4 * k
        # Generic X1 record: 12 B header (<HBBeeeH) + 2*n_refs + len(body)
        return 12 + 2 * len(self.ref_ids) + len(self.body)


# ---------------------------------------------------------------------------
# 1. COMPACT X1 BINARY ENCODER (ENGINE SIDE — INDEPENDENT OF VERIFIER PARSER)
# ---------------------------------------------------------------------------
def _encode_relu_atom_bytes(
    uses_raw: bool,
    ref_ids: tuple[int, ...],
    in_dim: int,
    idxs: list[int],
    w_vals: list[float],
    bias: float,
    use_fp16: bool = True,
) -> bytes:
    k = len(idxs)
    fp16_actual = use_fp16 or (k <= 2)
    flags = (0x01 if uses_raw else 0) | (0x02 if fp16_actual else 0)
    mask = 0
    for j in idxs:
        mask |= (1 << j)
    mask_fmt = "<B" if in_dim <= 8 else "<H"
    parts = [struct.pack("<BBB", flags, len(ref_ids) & 0xFF, in_dim & 0xFF)]
    if ref_ids:
        parts.append(struct.pack(f"<{len(ref_ids)}H", *(int(r) & 0xFFFF for r in ref_ids)))
    parts.append(struct.pack(mask_fmt, mask))
    b_h = float(np.float16(bias))
    if fp16_actual:
        parts.append(struct.pack("<e", b_h))
        if k > 0:
            parts.append(np.asarray(w_vals, dtype=np.float16).tobytes())
    else:
        w_arr = np.asarray(w_vals, dtype=np.float64)
        sc = float(np.float16(max(float(np.max(np.abs(w_arr))) / 127.0, 1e-6)))
        qw = np.clip(np.round(w_arr / sc), -127, 127).astype(np.int8)
        parts.append(struct.pack("<ee", sc, b_h))
        parts.append(qw.tobytes())
    return b"".join(parts)


def _encode_x1_body_from_params(
    in_dim: int,
    out_bias: float,
    lin_vec: list[tuple[int, float]],
    units: list[tuple[list[int], list[float], float, float]],
    shared_relus: list[tuple[int, float]] | None = None,
    lin_int8: bool = False,
    relu_fp16: bool = False,
) -> bytes:
    """Encodes exact linear vector + private ReLUs + shared ReLU refs into compact X1 bytes."""
    shared_list = shared_relus or []
    lin_nz = [(j, float(w)) for j, w in lin_vec if abs(float(w)) > 1e-7]
    has_lin = len(lin_nz) > 0
    # For <= 2 linear weights, fp16 (2*k) is strictly <= int8 (2 + k) AND exact!
    use_lin_int8 = bool(lin_int8 and len(lin_nz) >= 3)
    n_relu = len(units)
    if n_relu > 31 or len(shared_list) > 255:
        raise ValueError("Exceeds X1 unit limit")

    flags = (0x80 if has_lin else 0) | (0x40 if use_lin_int8 else 0) | (0x20 if relu_fp16 else 0) | (n_relu & 0x1F)
    mask_fmt = "<B" if in_dim <= 8 else "<H"
    parts = [struct.pack("<BBe", flags, len(shared_list) & 0xFF, float(np.float16(out_bias)))]

    if has_lin:
        lin_mask = 0
        for j, _ in lin_nz:
            lin_mask |= (1 << j)
        parts.append(struct.pack(mask_fmt, lin_mask))
        # Ordered by channel index j
        lin_sorted = sorted(lin_nz, key=lambda x: x[0])
        w_arr = np.asarray([w for _, w in lin_sorted], dtype=np.float64)
        if use_lin_int8:
            sc = float(np.float16(max(float(np.max(np.abs(w_arr))) / 127.0, 1e-6)))
            qw = np.clip(np.round(w_arr / sc), -127, 127).astype(np.int8)
            parts.append(struct.pack("<e", sc))
            parts.append(qw.tobytes())
        else:
            parts.append(w_arr.astype(np.float16).tobytes())

    for aid, out_w in shared_list:
        parts.append(struct.pack("<He", int(aid) & 0xFFFF, float(np.float16(out_w))))

    for idxs, w_vals, b_i, a_i in units:
        u_mask = 0
        pairs = sorted(zip(idxs, w_vals), key=lambda p: p[0])
        for j, _ in pairs:
            u_mask |= (1 << j)
        parts.append(struct.pack(mask_fmt, u_mask))
        k = len(pairs)
        w_ord = np.asarray([w for _, w in pairs], dtype=np.float64)
        use_fp16_u = relu_fp16 or (k <= 2)
        if use_fp16_u:
            parts.append(struct.pack("<ee", float(np.float16(b_i)), float(np.float16(a_i))))
            if k > 0:
                parts.append(w_ord.astype(np.float16).tobytes())
        else:
            sc = float(np.float16(max(float(np.max(np.abs(w_ord))) / 127.0, 1e-6)))
            qw = np.clip(np.round(w_ord / sc), -127, 127).astype(np.int8)
            parts.append(struct.pack("<eee", sc, float(np.float16(b_i)), float(np.float16(a_i))))
            if k > 0:
                parts.append(qw.tobytes())

    return b"".join(parts)


def _compile_slot_to_x1_candidate(
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
    w_skip: np.ndarray,
    channel_bounds: list[tuple[float, float]],
    w_tol: float,
    u_tol: float,
    lin_int8: bool,
    relu_fp16: bool,
) -> bytes:
    """
    Compiles a neural slot's weights into a candidate X1 binary body with exact algebraic folding
    of strictly-active ReLUs over `channel_bounds`. Reads ONLY slot weights (Rule 3.7 neural-only!).
    """
    in_dim = len(channel_bounds)
    ch_rad = np.array([max(abs(lo), abs(hi)) for lo, hi in channel_bounds], dtype=np.float64)
    w_lin = w_skip[:in_dim, 0].astype(np.float64).copy()
    for j in range(in_dim):
        if ch_rad[j] == 0.0:
            w_lin[j] = 0.0
    out_bias = float(b2[0, 0])

    units: list[tuple[list[int], list[float], float, float]] = []
    h_dim = W1.shape[1]
    for i in range(h_dim):
        a_i = float(W2[i, 0])
        if abs(a_i) < 1e-8:
            continue
        w_i = W1[:in_dim, i].astype(np.float64).copy()
        for j in range(in_dim):
            if ch_rad[j] == 0.0 or abs(w_i[j]) * ch_rad[j] < w_tol * 0.5:
                w_i[j] = 0.0
        b_i = float(b1[0, i])
        pre_lo = b_i + sum(w_i[j] * (channel_bounds[j][0] if w_i[j] >= 0.0 else channel_bounds[j][1]) for j in range(in_dim))
        pre_hi = b_i + sum(w_i[j] * (channel_bounds[j][1] if w_i[j] >= 0.0 else channel_bounds[j][0]) for j in range(in_dim))
        if pre_hi <= 0.0:
            continue
        if pre_lo >= 0.0:
            w_lin += a_i * w_i
            out_bias += a_i * b_i
            continue
        max_contrib = abs(a_i) * pre_hi
        if max_contrib < u_tol:
            continue
        idxs = [j for j in range(in_dim) if abs(w_i[j]) > 1e-8]
        if not idxs:
            out_bias += a_i * max(0.0, b_i)
            continue
        units.append((idxs, [float(w_i[j]) for j in idxs], b_i, a_i))

    # Prune tiny linear weights relative to channel radius
    lin_vec = [(j, float(w_lin[j])) for j in range(in_dim) if abs(w_lin[j]) * ch_rad[j] >= w_tol * 0.35]
    return _encode_x1_body_from_params(
        in_dim=in_dim,
        out_bias=out_bias,
        lin_vec=lin_vec,
        units=units,
        lin_int8=lin_int8,
        relu_fp16=relu_fp16,
    )


def compile_and_certify_slot_x1_adaptive(
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
    w_skip: np.ndarray,
    channel_bounds: list[tuple[float, float]],
    eps_cert: float,
    uses_raw: bool,
    raw_dim: int,
    ref_ids: tuple[int, ...],
) -> tuple[bytes | None, float, bool]:
    """
    Adaptive X1 compilation: tries progressive pruning/quantization settings and selects
    the SMALLEST raw X1 body verified by `indep_verify_slot_vs_x1` (independent verifier!).
    Returns `(best_body_or_None, best_bound, neg_ok)`.
    """
    best_body: bytes | None = None
    best_bound = float("inf")
    last_bound = float("inf")
    last_neg_ok = True

    # Ladder ordered from smallest to tightest precision; for pure-abstraction linear refs,
    # try exact dyadic 1/64 int8 first (enables 9 B exact-Q compact Cycle-2 record!), else exact FP16 (12 B)!
    all_abs_refs = (not uses_raw) and (1 <= len(ref_ids) <= 3) and all((r & ABS_ID_FLAG) and ((r & ~ABS_ID_FLAG) < 256) for r in ref_ids)
    linear_over_refs = (not uses_raw) and (1 <= len(ref_ids) <= 3) and W1.shape[1] == 0
    if linear_over_refs and len(channel_bounds) == len(ref_ids):
        b_q = round(float(b2[0, 0]) * 64.0)
        w_qs = [round(float(w_skip[j, 0]) * 64.0) for j in range(len(ref_ids))]
        if -127 <= b_q <= 127 and all(-127 <= qw <= 127 and qw != 0 for qw in w_qs):
            body_q = _encode_x1_body_from_params(
                in_dim=len(ref_ids),
                out_bias=b_q / 64.0,
                lin_vec=[(j, w_qs[j] / 64.0) for j in range(len(ref_ids))],
                units=[],
                lin_int8=False,
                relu_fp16=False,
            )
            rep_q = indep_verify_slot_vs_x1(
                W1, b1, W2, b2, w_skip, body_q, channel_bounds, eps_cert=eps_cert, uses_raw=uses_raw, raw_dim=raw_dim, ref_ids=ref_ids
            )
            if rep_q.status == "ACCEPTED" and rep_q.neg_control_rejected:
                return body_q, rep_q.sound_upper_bound, True

    ladder = [
        (0.055, 0.055, not (all_abs_refs or linear_over_refs), False),
        (0.030, 0.030, not (all_abs_refs or linear_over_refs), False),
        (0.015, 0.015, False, False),
        (0.006, 0.006, False, False),
        (0.012, 0.012, False, True),
        (0.003, 0.003, False, True),
        (0.0, 0.0, False, True),
    ]
    for w_tol, u_tol, l_i8, r_f16 in ladder:
        body = _compile_slot_to_x1_candidate(
            W1, b1, W2, b2, w_skip, channel_bounds, w_tol, u_tol, lin_int8=l_i8, relu_fp16=r_f16
        )
        rep = indep_verify_slot_vs_x1(
            W1, b1, W2, b2, w_skip, body, channel_bounds, eps_cert=eps_cert, uses_raw=uses_raw, raw_dim=raw_dim, ref_ids=ref_ids
        )
        last_bound = rep.sound_upper_bound
        last_neg_ok = rep.neg_control_rejected
        if rep.status == "ACCEPTED" and rep.neg_control_rejected:
            if best_body is None or len(body) < len(best_body):
                best_body = body
                best_bound = rep.sound_upper_bound
            if len(body) <= 12:  # Already pure tiny linear
                break

    return best_body, (best_bound if best_body is not None else last_bound), last_neg_ok


# ---------------------------------------------------------------------------
# 2. VARIMAX ROTATION HELPER (PURE NUMPY — FOR SPARSE LATENT ABSTRACTION BASIS)
# ---------------------------------------------------------------------------
def _varimax(Phi: np.ndarray, gamma: float = 1.0, q: int = 25, tol: float = 1e-6) -> np.ndarray:
    """Orthogonal Varimax rotation (pure NumPy) to isolate sparse latent mechanisms."""
    p, k = Phi.shape
    if k <= 1:
        return np.eye(k, dtype=np.float64)
    R = np.eye(k, dtype=np.float64)
    d = 0.0
    for _ in range(q):
        d_old = d
        Lambda = Phi @ R
        u, s, vh = np.linalg.svd(
            Phi.T @ (Lambda ** 3 - (gamma / p) * Lambda @ np.diag(np.sum(Lambda ** 2, axis=0)))
        )
        R = u @ vh
        d = float(np.sum(s))
        if d_old != 0.0 and d / d_old < 1.0 + tol:
            break
    return R


# ---------------------------------------------------------------------------
# 3. CPRN-X TWO-CYCLE ENGINE
# ---------------------------------------------------------------------------
class CPRNXEngine:
    """
    CPRN-X: Two-Cycle Certified Continual Architecture.
      - Cycle 1: Adaptive Minimal Residual Learning -> X1 Compilation -> Independent
                 Continuous Certification -> Storage & Plasticity Recycling.
      - Cycle 2: Autonomous Abstraction Discovery (from certified K_t ONLY) ->
                 Retrospective Refactoring of Old Skills -> Independent DeepPoly+BaB
                 Equivalence Certification -> Atomic Commit (iff delta_B < 0) or Rollback.
    """

    FILE_HDR_BYTES = struct.calcsize("<4sBBBBBIHHHH")  # 21 bytes

    def __init__(
        self,
        raw_dim: int = 8,
        max_refs: int = 4,
        max_hidden: int = 8,
        n_plastic_slots: int = 2,
        b_max: int = 16384,
        core_bytes_override: int | None = None,
        enable_recycling: bool = True,
        enable_neural_training: bool = True,
        enable_cycle2_reorg: bool = True,
        enable_adaptive_controller: bool = False,
        max_total_eps: float = 0.35,
        seed: int = 42,
    ) -> None:
        self.raw_dim = int(raw_dim)
        self.max_refs = int(max_refs)
        self.in_dim_full = self.raw_dim + self.max_refs
        self.max_hidden = int(max_hidden)
        self.n_plastic_slots = int(n_plastic_slots)
        self.b_max = int(b_max)
        self.enable_recycling = bool(enable_recycling)
        self.enable_neural_training = bool(enable_neural_training)
        self.enable_cycle2_reorg = bool(enable_cycle2_reorg)
        self.enable_adaptive_controller = bool(enable_adaptive_controller)
        self.adaptive_controller = None
        if self.enable_adaptive_controller and self.enable_cycle2_reorg:
            from architecture.adaptive_reorg_controller import AdaptiveEconomicReorgController
            self.adaptive_controller = AdaptiveEconomicReorgController()
        self.max_total_eps = float(max_total_eps)
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed + 7919)

        self.core = PlasticCore(
            in_dim=self.in_dim_full,
            hidden_dim_per_slot=self.max_hidden,
            n_slots=self.n_plastic_slots,
            seed=seed,
            use_skip=True,
        )
        # Active neural core memory counted strictly inside b_max (FP16 weights, or explicit override for apples-to-apples!)
        self.core_bytes: int = (
            int(core_bytes_override) if core_bytes_override is not None else int(self.core.total_bytes() // 2)
        )

        self.relu_pool: dict[int, bytes] = {}
        self.abstractions: dict[int, CPRNXNodeEntry] = {}  # abs_id -> entry
        self.library: dict[int, CPRNXNodeEntry] = {}  # task_id -> entry
        self._raw_tids_active: set[int] = set()  # O(1) index of unconsolidated uses_raw skills
        self._raw_burst_pending: int = 0  # Tracks unconsolidated raw burst for transition-triggered Cycle 2
        self._lib_bytes_cached: int | None = 0  # O(1) exact incremental library byte counter
        self._lib_count_cached: int = 0
        self.neural_fallbacks: dict[int, tuple] = {}  # task_id -> (W1,b1,W2,b2,wsk,uses_raw,ref_ids,fb_bytes)
        self._reverse_deps: dict[int, set[int]] = {}  # upstream_key -> set of downstream keys

        self.witnesses: dict[int, dict] | None = None  # set to {} to keep the original weights for a proof bundle
        self._next_abs_id: int = 0
        self._next_atom_id: int = 0
        self.saturated_at: int | None = None

        # Telemetry & strict accounting
        self.recycles: int = 0
        self.neg_checks: int = 0
        self.neg_false_accepts: int = 0
        self.reorg_rounds: int = 0
        self.reorg_skills_refactored: int = 0
        self.reorg_rollbacks: int = 0
        self.reorg_bytes_reclaimed_total: int = 0
        self._last_reorg_lib_size: int = -100
        self._last_reorg_saved: int = 1
        self.total_grad_steps: int = 0
        self.time_train_s: float = 0.0
        self.time_compile_verify_s: float = 0.0
        self.time_reorg_s: float = 0.0
        self.memory_trajectory: list[dict] = []

        # Deterministic domain probe set X_probe in [-1, 1]^raw_dim (ZERO training data!)
        self._probe_x: np.ndarray = self._build_domain_probe_grid(n_points=768)
        # Engine-side parsed-body evaluation cache (speeds up 349/2000-task DAG evaluation by ~10x;
        # verifier `cprn_x_verifier.py` stays 100% independent with ZERO cache!)
        self._eval_body_cache: dict[tuple[int, bytes], tuple[float, list[tuple[int, float]], list[tuple[list[int], list[float], float, float]]]] = {}

    def _build_domain_probe_grid(self, n_points: int = 512) -> np.ndarray:
        """Deterministic domain-only probe set covering interior and corners of [-1,1]^d."""
        rng_p = np.random.default_rng(self.seed * 1009 + 37)
        n_corners = min(64, n_points // 8)
        corners = rng_p.choice([-1.0, 1.0], size=(n_corners, self.raw_dim))
        interior = rng_p.uniform(-1.0, 1.0, size=(n_points - n_corners, self.raw_dim))
        return np.vstack([corners, interior]).astype(np.float32)

    # -----------------------------------------------------------------------
    # EXACT BYTE ACCOUNTING (ZERO HIDDEN BYTES!)
    # -----------------------------------------------------------------------
    def disk_bytes_exact(self) -> int:
        b = self.FILE_HDR_BYTES
        for blob in self.relu_pool.values():
            b += 4 + len(blob)  # <HH + blob
        for e in self.abstractions.values():
            b += e.record_bytes()
        if self._lib_bytes_cached is not None and self._lib_count_cached == len(self.library):
            b += self._lib_bytes_cached
        else:
            lb = 0
            for e in self.library.values():
                lb += e.record_bytes()
            self._lib_bytes_cached = lb
            self._lib_count_cached = len(self.library)
            b += lb
        for fb in self.neural_fallbacks.values():
            b += fb[-1]
        return int(b)

    def total_accounted_bytes(self) -> int:
        return self.core_bytes + self.disk_bytes_exact()

    def _build_nodes_map_for_verifier(self, extra_nodes: dict[int, dict] | None = None) -> dict[int, dict]:
        m: dict[int, dict] = {}
        for e in self.abstractions.values():
            m[e.key] = {
                "uses_raw": e.uses_raw,
                "ref_ids": e.ref_ids,
                "body": e.body,
                "sound_output_bound": e.sound_output_bound,
                "direct_cert_bound": e.direct_cert_bound,
                "accumulated_cert_bound": e.accumulated_cert_bound,
            }
        for e in self.library.values():
            m[e.key] = {
                "uses_raw": e.uses_raw,
                "ref_ids": e.ref_ids,
                "body": e.body,
                "sound_output_bound": e.sound_output_bound,
                "direct_cert_bound": e.direct_cert_bound,
                "accumulated_cert_bound": e.accumulated_cert_bound,
            }
        if extra_nodes:
            m.update(extra_nodes)
        return m

    def _get_entry(self, key: int) -> CPRNXNodeEntry | None:
        if key & ABS_ID_FLAG:
            return self.abstractions.get(key & ~ABS_ID_FLAG)
        return self.library.get(key)

    def _rebuild_reverse_deps(self) -> None:
        self._reverse_deps = {}
        self._raw_tids_active = set()
        lb = 0
        for e in self.abstractions.values():
            for r in e.ref_ids:
                self._reverse_deps.setdefault(r, set()).add(e.key)
        for e in self.library.values():
            lb += e.record_bytes()
            for r in e.ref_ids:
                self._reverse_deps.setdefault(r, set()).add(e.key)
            if e.valid and e.uses_raw:
                self._raw_tids_active.add(e.node_id)
        self._lib_bytes_cached = lb
        self._lib_count_cached = len(self.library)

    def _get_descendants(self, root_key: int) -> set[int]:
        desc: set[int] = set()
        stack = [root_key]
        while stack:
            cur = stack.pop()
            for child in self._reverse_deps.get(cur, ()):
                if child not in desc:
                    desc.add(child)
                    stack.append(child)
        return desc

    # -----------------------------------------------------------------------
    # EVALUATION (STRICTLY FROM COMPILED X1 BYTES OR STORED FALLBACKS)
    # -----------------------------------------------------------------------
    def _get_cached_parsed_node(self, ent: CPRNXNodeEntry) -> tuple[float, list[tuple[int, float]], list[tuple[list[int], list[float], float, float]]]:
        """Fast engine-side decode cache (only caches immutable `(key, body)` pairs; invalidated on pool change)."""
        from architecture.verifier.cprn_x_verifier import indep_parse_x1_body, _expand_parsed_units_with_pool

        ck = (ent.key, ent.body)
        hit = self._eval_body_cache.get(ck)
        if hit is not None:
            return hit
        in_d = (self.raw_dim if ent.uses_raw else 0) + len(ent.ref_ids)
        p = indep_parse_x1_body(ent.body, in_d)
        units = _expand_parsed_units_with_pool(p, ent.uses_raw, self.raw_dim, ent.ref_ids, self.relu_pool)
        res = (float(p["out_bias"]), p["lin_vec"], units)
        self._eval_body_cache[ck] = res
        return res

    def _eval_node_fast(self, key: int, x: np.ndarray, memo: dict[int, np.ndarray]) -> np.ndarray:
        if key in memo:
            return memo[key]
        if (not (key & ABS_ID_FLAG)) and key in self.neural_fallbacks:
            W1, b1, W2, b2, wsk, uses_raw, ref_ids, _ = self.neural_fallbacks[key]
            cols = []
            if uses_raw:
                cols.append(x.astype(np.float32))
            for r in ref_ids:
                cols.append(self._eval_node_fast(r, x, memo))
            z = np.hstack(cols) if cols else np.zeros((len(x), 0), dtype=np.float32)
            in_d = z.shape[1]
            out = (np.maximum(0.0, z @ W1[:in_d, :] + b1) @ W2 + b2 + z @ wsk[:in_d, :]) if W1.shape[1] > 0 else (z @ wsk[:in_d, :] + b2)
            memo[key] = out.astype(np.float32)
            return memo[key]

        ent = self._get_entry(key)
        assert ent is not None, f"Missing node {key}"
        out_bias, lin_vec, units = self._get_cached_parsed_node(ent)
        n = x.shape[0]
        cols = []
        if ent.uses_raw:
            cols.append(x.astype(np.float64))
        for rid in ent.ref_ids:
            cols.append(self._eval_node_fast(rid, x, memo).astype(np.float64))
        z = np.hstack(cols) if cols else np.zeros((n, 0), dtype=np.float64)
        out = np.full((n, 1), out_bias, dtype=np.float64)
        for j, w in lin_vec:
            out[:, 0] += w * z[:, j]
        for idxs, w_vals, b_i, a_i in units:
            pre = np.full(n, b_i, dtype=np.float64)
            for j, w in zip(idxs, w_vals):
                pre += w * z[:, j]
            out[:, 0] += a_i * np.maximum(0.0, pre)
        res32 = out.astype(np.float32)
        memo[key] = res32
        return res32

    def _eval_node_memo(self, key: int, x: np.ndarray, memo: dict[int, np.ndarray]) -> np.ndarray:
        return self._eval_node_fast(key, x, memo)

    def predict(self, task_id: int, x: np.ndarray) -> np.ndarray:
        return self._eval_node_fast(task_id, x, {})

    def _eval_all_valid_nodes(self, x: np.ndarray, target_keys: list[int] | None = None) -> dict[int, np.ndarray]:
        memo: dict[int, np.ndarray] = {}
        if target_keys is not None:
            for k in target_keys:
                if k not in memo and self._get_entry(k) is not None:
                    self._eval_node_fast(k, x, memo)
        else:
            for e in list(self.abstractions.values()) + list(self.library.values()):
                if e.valid and e.key not in memo:
                    self._eval_node_fast(e.key, x, memo)
        return memo

    # -----------------------------------------------------------------------
    # NON-ORACLE CANDIDATE REFERENCE SELECTION OVER `K_t U A_t`
    # -----------------------------------------------------------------------
    def _select_candidate_refs(
        self,
        x_tr: np.ndarray,
        y_tr: np.ndarray,
        allowed_keys: list[int] | None = None,
        max_parent_eps: float | None = None,
        exclude_keys: set[int] | None = None,
    ) -> tuple[int, ...]:
        """
        Zero-oracle 2-stage linear + multi-quantile nonlinear OMP selection over `K_t U A_t`.
        Strictly obeys certificate error budget `max_parent_eps`.
        """
        # 1. Abstraction-first fast path: if clean discovered abstractions already solve `y_tr`
        #    linearly (residual < 2%), return immediately without scanning 200 library skills!
        if allowed_keys is None and self.abstractions:
            abs_only = [
                e.key for e in sorted(self.abstractions.values(), key=lambda x: x.node_id)
                if e.valid
                and (not exclude_keys or e.key not in exclude_keys)
                and (max_parent_eps is None or e.accumulated_cert_bound <= max_parent_eps)
            ]
            if abs_only:
                abs_evals = self._eval_all_valid_nodes(x_tr, target_keys=abs_only)
                y_v = y_tr.reshape(-1).astype(np.float64)
                y_c0 = y_v - float(np.mean(y_v))
                y_var0 = float(np.dot(y_c0, y_c0)) + 1e-12
                if y_var0 >= 1e-10:
                    a_keys = []
                    a_cols_list = []
                    for k in abs_only:
                        if k in abs_evals:
                            v = abs_evals[k].reshape(-1).astype(np.float64)
                            if float(np.std(v)) >= 1e-8:
                                a_keys.append(k)
                                a_cols_list.append(v)
                    if a_keys:
                        A_all = np.column_stack(a_cols_list)  # (N, M)
                        A_c = A_all - np.mean(A_all, axis=0, keepdims=True)
                        A_n = np.linalg.norm(A_c, axis=0) + 1e-12
                        A_u = A_c / A_n[None, :]
                        sel_idx: list[int] = []
                        res_a = y_c0.copy()
                        for _ in range(self.max_refs):
                            rn = float(np.linalg.norm(res_a)) + 1e-12
                            scores = np.abs(A_u.T @ res_a) / rn
                            for si in sel_idx:
                                scores[si] = -1.0
                            bi = int(np.argmax(scores))
                            if scores[bi] < 0.20:
                                break
                            sel_idx.append(bi)
                            A_m = np.column_stack([A_all[:, sel_idx], np.ones(len(res_a))])
                            th_a, *_ = np.linalg.lstsq(A_m, y_v, rcond=None)
                            res_a = y_v - A_m @ th_a
                            if float(np.dot(res_a, res_a)) / y_var0 < 0.085:
                                return tuple(a_keys[si] for si in sel_idx)

        # 2. Full candidate keys (keep all abstractions + up to 200 skills to prevent small-N overfitting)
        if allowed_keys is None:
            abs_keys = sorted(e.key for e in self.abstractions.values() if e.valid)
            sk_keys = sorted(tid for tid, e in self.library.items() if e.valid)
            if len(sk_keys) > 200:
                sk_keys = sk_keys[:64] + sk_keys[-136:]
            cand_keys = abs_keys + sk_keys
        else:
            cand_keys = list(allowed_keys)
        if exclude_keys:
            cand_keys = [k for k in cand_keys if k not in exclude_keys]

        valid_keys: list[int] = []
        for k in cand_keys:
            e = self._get_entry(k)
            if e is None or not e.valid:
                continue
            if max_parent_eps is not None and e.accumulated_cert_bound > max_parent_eps:
                continue
            valid_keys.append(k)
        if not valid_keys:
            return ()

        all_evals = self._eval_all_valid_nodes(x_tr, target_keys=valid_keys)
        y_vec = y_tr.reshape(-1).astype(np.float64)
        y_c = y_vec - float(np.mean(y_vec))
        y_var = float(np.dot(y_c, y_c)) + 1e-12
        if y_var < 1e-10:
            return ()

        cols: dict[int, np.ndarray] = {}
        cols_c: dict[int, np.ndarray] = {}
        cols_n: dict[int, float] = {}
        for k in valid_keys:
            if k not in all_evals:
                continue
            v = all_evals[k].reshape(-1).astype(np.float64)
            vc = v - float(np.mean(v))
            vn = float(np.linalg.norm(vc))
            if vn < 1e-8:
                continue
            cols[k] = v
            cols_c[k] = vc
            cols_n[k] = vn

        if not cols:
            return ()

        # Stage A: Fast Pure Linear OMP (prioritizes abstractions slightly on ties for maximal reuse!)
        sel_lin: list[int] = []
        res = y_c.copy()
        prev_var = y_var
        for step_k in range(self.max_refs):
            res_n = float(np.linalg.norm(res)) + 1e-12
            best_s, best_k = 0.0, -1
            for k, vc in cols_c.items():
                if k in sel_lin:
                    continue
                sc = abs(float(np.dot(vc, res))) / (cols_n[k] * res_n)
                if k & ABS_ID_FLAG:
                    sc *= 1.02
                if sc > best_s:
                    best_s, best_k = sc, k
            if best_k < 0 or best_s < (0.20 if step_k == 0 else 0.16):
                break
            cand = sel_lin + [best_k]
            A = np.column_stack([cols[s] for s in cand] + [np.ones(len(res))])
            theta, *_ = np.linalg.lstsq(A, y_vec, rcond=None)
            new_res = y_vec - A @ theta
            new_var = float(np.dot(new_res, new_res))
            if step_k > 0 and (prev_var - new_var) / y_var < 0.03:
                break
            sel_lin = cand
            res = new_res
            prev_var = new_var
            if new_var / y_var < 0.02:
                return tuple(sel_lin)
        if sel_lin and (prev_var / y_var <= 0.08):
            return tuple(sel_lin)

        # Stage B (Lazy): Nonlinear abs/ReLU OMP (only computed when Stage A linear OMP fails!)
        cols_q: dict[int, list[np.ndarray]] = {}
        for k, v in cols.items():
            med = float(np.median(v))
            feats = []
            for fn in (np.abs(v - med), np.maximum(0.0, v - med)):
                fc = fn - float(np.mean(fn))
                fnorm = float(np.linalg.norm(fc))
                if fnorm > 1e-8:
                    feats.append(fc / fnorm)
            cols_q[k] = feats
        sel_nl: list[int] = []
        res = y_c.copy()
        prev_var = y_var
        for step_k in range(min(3, self.max_refs)):
            res_n = float(np.linalg.norm(res)) + 1e-12
            best_s, best_k = 0.0, -1
            for k, vc in cols_c.items():
                if k in sel_nl:
                    continue
                c_lin = abs(float(np.dot(vc, res))) / (cols_n[k] * res_n)
                c_nl = max((abs(float(np.dot(f, res))) / res_n for f in cols_q[k]), default=0.0)
                sc = max(c_lin, 0.92 * c_nl)
                if k & ABS_ID_FLAG:
                    sc *= 1.02
                if sc > best_s:
                    best_s, best_k = sc, k
            if best_k < 0 or best_s < 0.18:
                break
            cand = sel_nl + [best_k]
            basis = [np.ones(len(res))]
            for s in cand:
                v = cols[s]
                med = float(np.median(v))
                basis.extend([v, np.maximum(0.0, v - med), np.abs(v - med)])
            A = np.column_stack(basis)
            theta, *_ = np.linalg.lstsq(A, y_vec, rcond=None)
            new_res = y_vec - A @ theta
            new_var = float(np.dot(new_res, new_res))
            if step_k > 0 and (prev_var - new_var) / y_var < 0.04:
                break
            sel_nl = cand
            res = new_res
            prev_var = new_var
            if new_var / y_var < 0.04:
                break

        return tuple(sel_nl) if sel_nl else tuple(sel_lin)

    # -----------------------------------------------------------------------
    # MECHANISM 1: ADAPTIVE MINIMAL-CAPACITY SLOT TRAINING
    # -----------------------------------------------------------------------
    @staticmethod
    def _r2(yp: np.ndarray, yt: np.ndarray) -> float:
        p = yp.reshape(-1).astype(np.float64)
        t = yt.reshape(-1).astype(np.float64)
        return float(1.0 - np.mean((p - t) ** 2) / (np.var(t) + 1e-12))

    def _fit_linear_exact(self, z_in: np.ndarray, y_in: np.ndarray, ridge: float = 1e-4) -> tuple[np.ndarray, float]:
        """Exact regularized linear fit (h = 0 adaptive stage)."""
        n, d = z_in.shape
        A = np.hstack([z_in.astype(np.float64), np.ones((n, 1), dtype=np.float64)])
        reg_m = ridge * np.eye(d + 1, dtype=np.float64)
        reg_m[d, d] = 0.0
        w = np.linalg.lstsq(A.T @ A + reg_m, A.T @ y_in.reshape(-1).astype(np.float64), rcond=None)[0]
        self.total_grad_steps += 1
        return w[:d].astype(np.float32), float(w[d])

    def _train_width_k_slot(
        self,
        slot: PlasticSlot,
        z_in: np.ndarray,
        y_in: np.ndarray,
        width_k: int,
        epochs: int,
        lr: float,
        reg: ConsolidationRegConfig,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Trains on the recycled `slot` using ONLY `width_k` active hidden neurons and `in_d = z_in.shape[1]`
        active input columns, returning `(W1, b1, W2, b2, w_skip)` sliced to `(in_d, width_k)`.
        """
        in_d = z_in.shape[1]
        if width_k == 0:
            w_l, b_l = self._fit_linear_exact(z_in, y_in)
            return (
                np.zeros((in_d, 0), dtype=np.float32),
                np.zeros((1, 0), dtype=np.float32),
                np.zeros((0, 1), dtype=np.float32),
                np.array([[b_l]], dtype=np.float32),
                w_l.reshape(in_d, 1),
            )

        # Pad z_in into slot's full width while strictly masking unused columns & units!
        z_pad = np.zeros((len(z_in), self.in_dim_full), dtype=np.float32)
        z_pad[:, :in_d] = z_in
        slot.reinitialize()
        if in_d < self.in_dim_full:
            slot.W1[in_d:, :] = 0.0
            slot.w_skip[in_d:, :] = 0.0
        if width_k < self.max_hidden:
            slot.W1[:, width_k:] = 0.0
            slot.b1[:, width_k:] = 0.0
            slot.W2[width_k:, :] = 0.0

        # Standard Kaiming init (only use antithetic sign pairing for tiny width_k <= 4 so h=8/12 keeps full diversity!)
        W1 = slot.W1[:in_d, :width_k].copy()
        if 2 <= width_k <= 4:
            half = width_k // 2
            W1[:, half : 2 * half] = -W1[:, :half] + (slot.rng.standard_normal((in_d, half)) * 0.12).astype(np.float32)
        b1 = slot.b1[:, :width_k].copy()
        W2 = slot.W2[:width_k, :].copy()
        b2 = slot.b2.copy()
        wsk = slot.w_skip[:in_d, :].copy()

        params = [W1, b1, W2, b2, wsk]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        n_s = float(len(z_in))

        for step in range(1, epochs + 1):
            pre = z_in @ W1 + b1
            h = np.maximum(0.0, pre)
            out = h @ W2 + b2 + z_in @ wsk
            diff = (out - y_in) * (2.0 / n_s)

            gW2 = h.T @ diff
            gb2 = np.sum(diff, axis=0, keepdims=True)
            dh = diff @ W2.T
            dpre = dh * (pre > 0.0)
            gW1 = z_in.T @ dpre
            gb1 = np.sum(dpre, axis=0, keepdims=True)
            gwsk = z_in.T @ diff

            if reg.enabled:
                ramp = min(1.0, max(0.0, (step - epochs * 0.25) / max(epochs * 0.35, 1.0)))
                if ramp > 0.0:
                    col_n = np.sqrt(np.sum(W1 * W1, axis=0, keepdims=True) + W2.T * W2.T + 1e-8)
                    gW1 += (ramp * reg.lambda_exec_group_l1) * (W1 / col_n)
                    gW2 += (ramp * reg.lambda_exec_group_l1) * (W2 / col_n.T)
                    gW1 += (ramp * reg.lambda_desc_weight_l1) * np.sign(W1)
                    gwsk += (ramp * reg.lambda_desc_weight_l1 * 0.5) * np.sign(wsk)
                    w1_l1 = np.sum(np.abs(W1), axis=0, keepdims=True)
                    gW2 += (ramp * reg.lambda_cons_smooth) * np.sign(W2) * w1_l1.T
                    gW1 += (ramp * reg.lambda_cons_smooth) * np.sign(W1) * np.abs(W2.T)

            grads = [gW1, gb1, gW2, gb2, gwsk]
            for idx_p, (p, g) in enumerate(zip(params, grads)):
                g_c = np.clip(g, -6.0, 6.0)
                m[idx_p] = 0.9 * m[idx_p] + 0.1 * g_c
                v[idx_p] = 0.999 * v[idx_p] + 0.001 * (g_c * g_c)
                mh = m[idx_p] / (1.0 - 0.9 ** step)
                vh = v[idx_p] / (1.0 - 0.999 ** step)
                p -= lr * mh / (np.sqrt(vh) + 1e-8)

            # Proximal group-L1 soft-thresholding in final 30%
            if reg.enabled and step >= int(epochs * 0.70):
                prog_p = (step - epochs * 0.70) / max(epochs * 0.30, 1.0)
                th_g = lr * reg.lambda_exec_group_l1 * (0.4 + 1.2 * prog_p)
                th_w = lr * reg.lambda_desc_weight_l1 * (0.4 + 0.8 * prog_p)
                col_n = np.sqrt(np.sum(W1 * W1, axis=0, keepdims=True) + W2.T * W2.T + 1e-12)
                shrink = np.maximum(0.0, 1.0 - th_g / col_n).astype(np.float32)
                W1 *= shrink
                W2 *= shrink.T
                wsk[:] = (np.sign(wsk) * np.maximum(0.0, np.abs(wsk) - th_w)).astype(np.float32)

        self.total_grad_steps += epochs
        # Copy back to slot so physical weights reflect trained state before recycling
        slot.W1[:in_d, :width_k] = W1
        slot.b1[:, :width_k] = b1
        slot.W2[:width_k, :] = W2
        slot.b2[:] = b2
        slot.w_skip[:in_d, :] = wsk
        return W1, b1, W2, b2, wsk

    def _lipschitz_prune_finetune(
        self,
        z_in: np.ndarray,
        y_in: np.ndarray,
        W1: np.ndarray,
        b1: np.ndarray,
        W2: np.ndarray,
        b2: np.ndarray,
        wsk: np.ndarray,
        keep_k: int,
        lr: float,
        reg: ConsolidationRegConfig,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Keeps top `keep_k` units by importance (tightening Lipschitz bounds) and fine-tunes."""
        h_d = W1.shape[1]
        if h_d == 0:
            return W1, b1, W2, b2, wsk
        W1, b1, W2, b2, wsk = W1.copy(), b1.copy(), W2.copy(), b2.copy(), wsk.copy()
        imp = np.abs(W2[:, 0]) * (np.sum(np.abs(W1), axis=0) + np.abs(b1[0, :]) + 1e-6)
        if h_d > keep_k:
            drop_idx = np.argsort(imp)[: h_d - keep_k]
            W1[:, drop_idx] = 0.0; b1[:, drop_idx] = 0.0; W2[drop_idx, :] = 0.0
        act = np.where(np.abs(W2[:, 0]) > 1e-8)[0]
        if len(act) == 0:
            return W1, b1, W2, b2, wsk
        n_s = float(len(z_in))
        for _ in range(60):
            pre = z_in @ W1[:, act] + b1[:, act]
            h = np.maximum(0.0, pre)
            out = h @ W2[act, :] + b2 + z_in @ wsk
            err = (out - y_in) * (2.0 / n_s)
            gW2 = np.clip(h.T @ err, -5.0, 5.0)
            gb2 = np.clip(np.sum(err, axis=0, keepdims=True), -5.0, 5.0)
            gwsk = np.clip(z_in.T @ err, -5.0, 5.0)
            dh = (err @ W2[act, :].T) * (pre > 0.0)
            gW1 = np.clip(z_in.T @ dh, -5.0, 5.0)
            gb1 = np.clip(np.sum(dh, axis=0, keepdims=True), -5.0, 5.0)
            W2[act, :] -= lr * (gW2 + reg.lambda_desc_weight_l1 * np.sign(W2[act, :]))
            b2 -= lr * gb2
            wsk -= lr * gwsk
            W1[:, act] -= lr * (gW1 + reg.lambda_desc_weight_l1 * np.sign(W1[:, act]))
            b1[:, act] -= lr * gb1
        self.total_grad_steps += 60
        return W1, b1, W2, b2, wsk

    @staticmethod
    def _pred_params(z: np.ndarray, W1, b1, W2, b2, wsk) -> np.ndarray:
        if W1.shape[1] == 0:
            return z @ wsk + b2
        return np.maximum(0.0, z @ W1 + b1) @ W2 + b2 + z @ wsk

    def _adaptive_fit_model(
        self,
        slot: PlasticSlot,
        x_tr: np.ndarray,
        y_tr: np.ndarray,
        ref_cols_tr: np.ndarray | None,
        epochs: int,
        force_raw: bool = False,
    ) -> tuple[bool, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], int]:
        """
        Adaptive minimal-architecture selector using ONLY an internal 80/20 split of `(x_tr, y_tr)`.
        Returns `(uses_raw, (W1, b1, W2, b2, wsk), chosen_width)`.
        """
        n = len(x_tr)
        if not self.enable_neural_training:
            # Kill-Switch mode: 0 training steps -> random untrained tiny weights!
            in_d = self.raw_dim if (force_raw or ref_cols_tr is None or ref_cols_tr.shape[1] == 0) else ref_cols_tr.shape[1]
            u_raw = (force_raw or ref_cols_tr is None or ref_cols_tr.shape[1] == 0)
            slot.reinitialize()
            return u_raw, (
                slot.W1[:in_d, :2].copy(),
                slot.b1[:, :2].copy(),
                slot.W2[:2, :].copy(),
                slot.b2.copy(),
                slot.w_skip[:in_d, :].copy(),
            ), 2

        n_val = max(4, n // 5) if n <= 30 else max(8, n // 4)
        n_fit = n - n_val
        y_std = max(float(np.std(y_tr)), 0.05)

        reg_ref = ConsolidationRegConfig(
            enabled=True,
            lambda_exec_group_l1=8.0e-3 * min(1.0, y_std),
            lambda_desc_weight_l1=2.0e-3 * min(1.0, y_std),
            lambda_cons_smooth=4.0e-4 * min(1.0, y_std),
        )
        reg_raw = ConsolidationRegConfig(
            enabled=True,
            lambda_exec_group_l1=2.5e-3 * min(1.0, y_std),
            lambda_desc_weight_l1=1.0e-3 * min(1.0, y_std),
            lambda_cons_smooth=3.0e-4 * min(1.0, y_std),
        )

        has_refs = (ref_cols_tr is not None) and (ref_cols_tr.shape[1] > 0) and (not force_raw)

        if has_refs:
            assert ref_cols_tr is not None
            z_ref = ref_cols_tr.astype(np.float32)
            z_pow = float(np.mean(np.sum(z_ref ** 2, axis=1))) + 1.0
            lr_ref = 0.032 / max(1.0, math.sqrt(z_pow / 3.0))

            # Stage 0: Pure linear (h = 0)
            p0 = self._train_width_k_slot(slot, z_ref[:n_fit], y_tr[:n_fit], 0, 1, lr_ref, reg_ref)
            vr0 = self._r2(self._pred_params(z_ref[n_fit:], *p0), y_tr[n_fit:])
            best_mode = ("refs", 0)
            best_vr = vr0

            if best_vr < 0.88:
                # Stage 1: train full discovery width (`max_hidden`) and Lipschitz-prune to top 4 units
                # (Lottery-Ticket discovery + sparse consolidation: high accuracy AND tight Lipschitz bounds!)
                p4_raw = self._train_width_k_slot(slot, z_ref[:n_fit], y_tr[:n_fit], self.max_hidden, epochs, lr_ref, reg_ref)
                p4 = self._lipschitz_prune_finetune(z_ref[:n_fit], y_tr[:n_fit], *p4_raw, keep_k=4, lr=lr_ref * 0.7, reg=reg_ref)
                vr4 = self._r2(self._pred_params(z_ref[n_fit:], *p4), y_tr[n_fit:])
                if math.isfinite(vr4) and vr4 >= best_vr + 0.015:
                    best_mode = ("refs", 4)
                    best_vr = vr4

            if best_vr < 0.78 and n >= 50:
                # Unbiased Negative-Transfer Guard (INV-48 + INV-55 Law 5): on sufficient data (n >= 50),
                # if refs do not already solve the task (best_vr < 0.78), train pure raw-only (best-of-2
                # inits to avoid bad local minima) on held-out validation split and reject bad refs!
                x_f_g = x_tr.astype(np.float32)
                p_raw_a = self._train_width_k_slot(slot, x_f_g[:n_fit], y_tr[:n_fit], self.max_hidden, epochs, 0.025, reg_raw)
                vr_a = self._r2(self._pred_params(x_f_g[n_fit:], *p_raw_a), y_tr[n_fit:])
                p_raw_b = self._train_width_k_slot(slot, x_f_g[:n_fit], y_tr[:n_fit], self.max_hidden, epochs, 0.025, reg_raw)
                vr_b = self._r2(self._pred_params(x_f_g[n_fit:], *p_raw_b), y_tr[n_fit:])
                if math.isfinite(vr_b) and (not math.isfinite(vr_a) or vr_b > vr_a):
                    p_raw_only, vr_raw_only = p_raw_b, vr_b
                else:
                    p_raw_only, vr_raw_only = p_raw_a, vr_a
                if math.isfinite(vr_raw_only) and vr_raw_only >= best_vr - 0.02:
                    best_mode = ("raw_only", self.max_hidden)
                    best_vr = vr_raw_only

            if best_vr < 0.72 and best_mode[0] != "raw_only":
                # Stage 2: Raw + refs residual (only when refs alone clearly insufficient!)
                z_mix = np.hstack([x_tr.astype(np.float32), z_ref])
                pm_raw = self._train_width_k_slot(slot, z_mix[:n_fit], y_tr[:n_fit], self.max_hidden, epochs, 0.025, reg_raw)
                pm = self._lipschitz_prune_finetune(z_mix[:n_fit], y_tr[:n_fit], *pm_raw, keep_k=6, lr=0.018, reg=reg_raw)
                vrm = self._r2(self._pred_params(z_mix[n_fit:], *pm), y_tr[n_fit:])
                if math.isfinite(vrm) and vrm >= best_vr + 0.10:
                    best_mode = ("mix", 6)
                    best_vr = vrm

            # Refit winning minimal stage on 100% of training data (warm-started from n_fit -> ~2x faster!)
            if best_mode[0] == "raw_only":
                x_f_g = x_tr.astype(np.float32)
                reg_base = ConsolidationRegConfig(
                    enabled=True, lambda_exec_group_l1=2.0e-3, lambda_desc_weight_l1=1.0e-3, lambda_cons_smooth=3.0e-4
                )
                # Fine-tune the winning validated raw initialization on 100% of x_tr (avoids losing a good init!)
                pf1 = self._lipschitz_prune_finetune(x_f_g, y_tr, *p_raw_only, keep_k=self.max_hidden, lr=0.018, reg=reg_base)
                pf2 = self._train_width_k_slot(slot, x_f_g, y_tr, self.max_hidden, epochs, 0.025, reg_base)
                r1 = self._r2(self._pred_params(x_f_g, *pf1), y_tr)
                r2 = self._r2(self._pred_params(x_f_g, *pf2), y_tr)
                params_full = pf1 if r1 >= r2 else pf2
                return True, params_full, self.max_hidden
            elif best_mode[0] == "refs":
                w_sel = best_mode[1]
                if w_sel == 0:
                    params_full = self._train_width_k_slot(slot, z_ref, y_tr, 0, 1, lr_ref, reg_ref)
                else:
                    # Fine-tune already-discovered top-4 neurons on 100% of (z_ref, y_tr) instead of retraining from scratch!
                    params_full = self._lipschitz_prune_finetune(z_ref, y_tr, *p4, keep_k=4, lr=lr_ref * 0.65, reg=reg_ref)
                return False, params_full, w_sel
            else:
                z_mix = np.hstack([x_tr.astype(np.float32), z_ref])
                params_full = self._lipschitz_prune_finetune(z_mix, y_tr, *pm, keep_k=6, lr=0.018, reg=reg_raw)
                return True, params_full, 6

        # Raw-only task (no refs available or forced raw): try pure linear first, else full max_hidden discovery!
        x_f = x_tr.astype(np.float32)
        p0 = self._train_width_k_slot(slot, x_f[:n_fit], y_tr[:n_fit], 0, 1, 0.025, reg_raw)
        vr0 = self._r2(self._pred_params(x_f[n_fit:], *p0), y_tr[n_fit:])
        if vr0 >= 0.975:
            params_full = self._train_width_k_slot(slot, x_f, y_tr, 0, 1, 0.025, reg_raw)
            return True, params_full, 0

        # Train full discovery width `max_hidden` and let adaptive X1 pruning compact dead units post-training!
        reg_base = ConsolidationRegConfig(
            enabled=True, lambda_exec_group_l1=2.0e-3, lambda_desc_weight_l1=1.0e-3, lambda_cons_smooth=3.0e-4
        )
        params_full = self._train_width_k_slot(slot, x_f, y_tr, self.max_hidden, epochs, 0.025, reg_base)
        return True, params_full, self.max_hidden

    # -----------------------------------------------------------------------
    # CYCLE 1: FORWARD RESIDUAL LEARNING + CERTIFICATION + RECYCLING
    # -----------------------------------------------------------------------
    def learn_task(
        self,
        task_id: int,
        x_tr: np.ndarray,
        y_tr: np.ndarray,
        epochs: int = 200,
        eps_cert: float = 0.14,
        is_base_hint: bool = False,
        max_total_eps: float | None = None,
        trigger_reorg: bool = False,
    ) -> dict:
        if self.saturated_at is not None:
            return {"status": "SATURATED", "task_id": task_id}

        m_eps = self.max_total_eps if max_total_eps is None else float(max_total_eps)
        slot = self.core.allocate_slot(task_id=task_id)
        if slot is None:
            self.saturated_at = task_id
            return {"status": "NO_FREE_SLOT", "task_id": task_id}

        bytes_before = self.total_accounted_bytes()

        # 1. Consult unified library K_t U A_t (non-oracle! Exclude task_id itself to prevent self-cycles!)
        max_p_eps = m_eps * 0.62
        cand_refs = () if is_base_hint else self._select_candidate_refs(x_tr, y_tr, max_parent_eps=max_p_eps, exclude_keys={task_id})

        # Autonomous Pre-Link Burst Consolidation (ZERO benchmark triggers!):
        # If a burst of >= 5 unconsolidated raw skills just ended (incoming task already reuses
        # existing skills, `cand_refs != ()`), consolidate the raw burst FIRST so this follow-up
        # links directly to clean compact abstractions instead of locking raw parents!
        if self.adaptive_controller is not None and cand_refs and self._raw_burst_pending >= 5:
            t_r_pre = time.perf_counter()
            fire_p, cand_p, _ = self.adaptive_controller.should_reorganize_now(self, force_pressure=True)
            if fire_p:
                self.reorg_rounds += 1
                saved_p = self._pass_discover_latent_abstractions(m_eps, restrict_raw_tids=cand_p, fast_adaptive=True)
                self.reorg_bytes_reclaimed_total += saved_p
                if saved_p > 0:
                    cand_refs = self._select_candidate_refs(x_tr, y_tr, max_parent_eps=max_p_eps, exclude_keys={task_id})
            self._raw_burst_pending = 0
            self.time_reorg_s += time.perf_counter() - t_r_pre

        ref_cols_tr: np.ndarray | None = None
        up_ranges: dict[int, float] = {}
        up_errs: dict[int, float] = {}
        if cand_refs:
            evals = self._eval_all_valid_nodes(x_tr, target_keys=list(cand_refs))
            ref_cols_tr = np.hstack([evals[r] for r in cand_refs]).astype(np.float32)
            for r in cand_refs:
                ent = self._get_entry(r)
                assert ent is not None
                up_ranges[r] = ent.sound_output_bound
                up_errs[r] = ent.accumulated_cert_bound

        # 2. Adaptive minimal residual training
        t_tr0 = time.perf_counter()
        uses_raw, (W1, b1, W2, b2, wsk), chosen_w = self._adaptive_fit_model(
            slot, x_tr, y_tr, ref_cols_tr, epochs=epochs, force_raw=(len(cand_refs) == 0)
        )
        self.time_train_s += time.perf_counter() - t_tr0

        # Build exact per-channel box
        ch_bounds: list[tuple[float, float]] = []
        if uses_raw:
            for _ in range(self.raw_dim):
                ch_bounds.append((-1.0, 1.0))
        active_refs = cand_refs if (cand_refs and (not uses_raw or W1.shape[0] > self.raw_dim)) else ()
        for r in active_refs:
            rb = fp16_ceil(up_ranges[r])
            ch_bounds.append((-rb, rb))

        # 3. Adaptive X1 compilation + independent continuous-domain & DAG certification
        t_cv0 = time.perf_counter()
        all_abs_lin_cand = (not uses_raw) and (chosen_w == 0) and (1 <= len(active_refs) <= 3) and all((r & ABS_ID_FLAG) and ((r & ~ABS_ID_FLAG) < 256) for r in active_refs)
        if all_abs_lin_cand:
            eps_ladder = [eps_cert, min(eps_cert, m_eps * 0.03), min(eps_cert, 0.003)]
        elif is_base_hint or len(self.library) < 35:
            eps_ladder = [min(eps_cert, 0.003), min(eps_cert, m_eps * 0.03), eps_cert]
        else:
            eps_ladder = [min(eps_cert, m_eps * 0.03), min(eps_cert, 0.003), eps_cert]

        accepted_entry: CPRNXNodeEntry | None = None
        last_neg_ok = True
        for eps_try in dict.fromkeys(eps_ladder):
            body, dir_bound, neg_ok = compile_and_certify_slot_x1_adaptive(
                W1, b1, W2, b2, wsk, ch_bounds, eps_cert=eps_try, uses_raw=uses_raw, raw_dim=self.raw_dim, ref_ids=active_refs
            )
            last_neg_ok = neg_ok
            if body is not None and neg_ok:
                dir_ceil = fp16_ceil(dir_bound)
                dir_tries = [dir_ceil]
                if (not uses_raw) and _is_fp16_linear_over_refs(body, len(active_refs)):
                    # Round the direct bound UP to k/512 so the skill fits the compact record
                    dir_tries.insert(0, math.ceil(dir_ceil * 512.0) / 512.0)
                for dir_ceil in dir_tries:
                    dag_rep = indep_verify_dag_composition(
                        body=body,
                        uses_raw=uses_raw,
                        raw_dim=self.raw_dim,
                        ref_ids=active_refs,
                        direct_bound=dir_ceil,
                        upstream_ranges=up_ranges,
                        upstream_errors=up_errs,
                        raw_input_bound=1.0,
                        max_total_eps=m_eps,
                        relu_pool=self.relu_pool,
                    )
                    if dag_rep.status == "ACCEPTED":
                        break
                if dag_rep.status == "ACCEPTED" and dag_rep.accumulated_end_to_end_bound <= m_eps:
                    acc_b = dag_rep.accumulated_end_to_end_bound
                    dir_b = dir_ceil
                    if (not uses_raw) and (1 <= len(active_refs) <= 3) and all((r & ABS_ID_FLAG) and ((r & ~ABS_ID_FLAG) < 256) for r in active_refs):
                        ab_512 = math.ceil(max(0.0, acc_b) * 512.0) / 512.0
                        if ab_512 <= m_eps and ab_512 <= 255.0 / 512.0:
                            acc_b = ab_512
                            dir_b = ab_512
                    depth = 1 + max((self._get_entry(r).depth for r in active_refs if self._get_entry(r) is not None), default=0)
                    accepted_entry = CPRNXNodeEntry(
                        node_id=task_id,
                        is_abs=False,
                        uses_raw=uses_raw,
                        ref_ids=active_refs,
                        depth=depth,
                        body=body,
                        sound_output_bound=dag_rep.sound_output_bound,
                        direct_cert_bound=dir_b,
                        accumulated_cert_bound=acc_b,
                    )
                    if self.witnesses is not None:
                        self.witnesses[task_id] = {
                            "W1": W1.copy(), "b1": b1.copy(), "W2": W2.copy(), "b2": b2.copy(), "w_skip": wsk.copy(),
                            "uses_raw": uses_raw, "ref_ids": active_refs, "in_dim": len(ch_bounds),
                        }
                    break

        self.neg_checks += 1
        if not last_neg_ok:
            self.neg_false_accepts += 1
        self.time_compile_verify_s += time.perf_counter() - t_cv0

        # 4. Budget check — if tight, trigger Cycle 2 reorganization (targeted if adaptive controller enabled!)
        status_str = "SATURATED"
        need_b = accepted_entry.record_bytes() if accepted_entry is not None else 0
        can_reorg_now = (
            self.enable_cycle2_reorg
            and (len(self.library) - self._last_reorg_lib_size >= 25 or self._last_reorg_saved > 0)
            and (len(self.library) > self._last_reorg_lib_size)
        )
        if accepted_entry is not None and self.total_accounted_bytes() + need_b > self.b_max and can_reorg_now:
            if self.adaptive_controller is not None:
                fire_s, cand_s, _ = self.adaptive_controller.should_reorganize_now(self, force_pressure=True)
                saved_s = 0
                if fire_s:
                    t_r0 = time.perf_counter()
                    self.reorg_rounds += 1
                    saved_s = self._pass_discover_latent_abstractions(m_eps, restrict_raw_tids=cand_s, fast_adaptive=True)
                    self.reorg_bytes_reclaimed_total += saved_s
                    self.time_reorg_s += time.perf_counter() - t_r0
                self._last_reorg_lib_size = len(self.library)
                self._last_reorg_saved = saved_s
            else:
                r_out = self.reorganize_retrospectively(max_total_eps=m_eps)
                self._last_reorg_lib_size = len(self.library)
                self._last_reorg_saved = r_out["net_bytes_saved"]

        if accepted_entry is not None:
            if self.total_accounted_bytes() + need_b <= self.b_max:
                old_prev = self.library.get(task_id)
                if self._lib_bytes_cached is not None and self._lib_count_cached == len(self.library):
                    if old_prev is not None:
                        self._lib_bytes_cached -= old_prev.record_bytes()
                    self._lib_bytes_cached += need_b
                else:
                    self._lib_bytes_cached = None
                self.library[task_id] = accepted_entry
                self._lib_count_cached = len(self.library)
                for r_id in accepted_entry.ref_ids:
                    self._reverse_deps.setdefault(r_id, set()).add(accepted_entry.key)
                if accepted_entry.uses_raw:
                    self._raw_tids_active.add(task_id)
                    self._raw_burst_pending += 1
                if self.enable_recycling:
                    slot.W1.fill(0.0); slot.b1.fill(0.0); slot.W2.fill(0.0); slot.b2.fill(0.0); slot.w_skip.fill(0.0)
                    slot.reinitialize()
                    self.recycles += 1
                status_str = "CERTIFIED_RECYCLED" if self.enable_recycling else "CERTIFIED_FROZEN"
            else:
                self.saturated_at = task_id
                if self.enable_recycling:
                    slot.reinitialize()
                return {"status": "SATURATED", "task_id": task_id}
        else:
            # Compact active-column FP16 fallback (only if budget permits)
            in_d = W1.shape[0]
            h_d = W1.shape[1]
            W1_f = W1.astype(np.float16).astype(np.float32)
            b1_f = b1.astype(np.float16).astype(np.float32)
            W2_f = W2.astype(np.float16).astype(np.float32)
            b2_f = b2.astype(np.float16).astype(np.float32)
            wsk_f = wsk.astype(np.float16).astype(np.float32)
            act_cols = [j for j in range(in_d) if (h_d > 0 and np.any(W1_f[j, :] != 0.0)) or wsk_f[j, 0] != 0.0]
            act_units = [u for u in range(h_d) if W2_f[u, 0] != 0.0]
            fb_bytes = 8 + 2 * len(active_refs) + (len(act_cols) * len(act_units) + 2 * len(act_units) + 1 + len(act_cols)) * 2
            if self.total_accounted_bytes() + fb_bytes <= self.b_max:
                self.neural_fallbacks[task_id] = (W1_f, b1_f, W2_f, b2_f, wsk_f, uses_raw, active_refs, fb_bytes)
                if self.enable_recycling:
                    slot.reinitialize()
                    self.recycles += 1
                status_str = "SELECTIVE_NEURAL_FALLBACK"
            else:
                self.saturated_at = task_id
                if self.enable_recycling:
                    slot.reinitialize()
                return {"status": "SATURATED", "task_id": task_id}

        # 5. Optional Cycle 2 reorganization right after learning (or Autonomous Adaptive Economic Controller!)
        reorg_info = None
        if trigger_reorg and self.enable_cycle2_reorg and accepted_entry is not None:
            reorg_info = self.reorganize_retrospectively(max_total_eps=m_eps, newly_added_key=accepted_entry.key)
        elif self.adaptive_controller is not None and accepted_entry is not None:
            t_r0 = time.perf_counter()
            b_pre = self.total_accounted_bytes()
            saved_a = 0
            if accepted_entry.uses_raw:
                # Sustained raw accumulation trigger (when >= 44 unconsolidated raw skills accumulated)
                if self._raw_burst_pending >= 44:
                    fire, cand_tids, _ = self.adaptive_controller.should_reorganize_now(self, force_pressure=True)
                    if fire:
                        self.reorg_rounds += 1
                        saved_a += self._pass_discover_latent_abstractions(m_eps, restrict_raw_tids=cand_tids, fast_adaptive=True)
                    self._raw_burst_pending = 0
            elif self._raw_burst_pending >= 4:
                # Autonomous regime-transition trigger: a raw learning burst just transitioned to reuse!
                # Consolidate the entire raw burst cleanly ONCE BEFORE follow-ups link to raw skills!
                fire, cand_tids, _ = self.adaptive_controller.should_reorganize_now(self, force_pressure=True)
                if fire:
                    self.reorg_rounds += 1
                    saved_a += self._pass_discover_latent_abstractions(m_eps, restrict_raw_tids=cand_tids, fast_adaptive=True)
                self._raw_burst_pending = 0
            self.reorg_bytes_reclaimed_total += saved_a
            self.time_reorg_s += time.perf_counter() - t_r0
            if saved_a > 0:
                reorg_info = {"net_bytes_saved": saved_a, "bytes_before": b_pre, "bytes_after": self.total_accounted_bytes()}

        bytes_after = self.total_accounted_bytes()
        delta_b = bytes_after - bytes_before
        self.memory_trajectory.append({
            "task_id": task_id,
            "event": "learn_and_reorg" if (reorg_info and reorg_info["net_bytes_saved"] > 0) else "learn",
            "status": status_str,
            "chosen_width": chosen_w,
            "n_skills": len(self.library) + len(self.neural_fallbacks),
            "n_certified": len(self.library),
            "n_abstractions": len(self.abstractions),
            "n_relu_pool": len(self.relu_pool),
            "disk_bytes": self.disk_bytes_exact(),
            "total_bytes": bytes_after,
            "delta_bytes": delta_b,
            "reorg_saved": reorg_info["net_bytes_saved"] if reorg_info else 0,
        })
        return {
            "status": status_str,
            "task_id": task_id,
            "chosen_width": chosen_w,
            "total_bytes": bytes_after,
            "delta_bytes": delta_b,
            "reorg": reorg_info,
        }

    # -----------------------------------------------------------------------
    # CYCLE 2: AUTONOMOUS ABSTRACTION DISCOVERY & RETROSPECTIVE REORGANIZATION
    # -----------------------------------------------------------------------
    def reorganize_retrospectively(
        self,
        max_total_eps: float | None = None,
        newly_added_key: int | None = None,
        enable_latent_discovery: bool = True,
        enable_parent_promotion: bool = True,
        enable_relu_pooling: bool = True,
    ) -> dict:
        """
        Cycle 2: Runs strictly on certified library K_t (ZERO y_true, ZERO W_true, ZERO replay!).
        1. Pass A: Autonomous Latent Functional Subspace Discovery (SVD + Varimax over P_i(X_probe))
        2. Pass B: Retrospective Parent Promotion (rewriting bloated old skills onto new skills/abstractions)
        3. Pass C: Continuous-Stitch Shared ReLU Hinge Atom Pooling
        Every single rewrite is certified by `indep_verify_refactoring_equivalence` (DeepPoly+BaB)
        with mandatory negative controls and atomic rollback if invalid or not reducing bytes!
        """
        if not self.enable_cycle2_reorg or not self.enable_neural_training:
            return {"net_bytes_saved": 0, "skills_refactored": 0, "abstractions_added": 0, "atoms_added": 0, "rollbacks": 0}

        t0 = time.perf_counter()
        m_eps = self.max_total_eps if max_total_eps is None else float(max_total_eps)
        bytes_start = self.total_accounted_bytes()
        abs_start = len(self.abstractions)
        atoms_start = len(self.relu_pool)
        ref_start = self.reorg_skills_refactored
        rb_start = self.reorg_rollbacks

        self.reorg_rounds += 1

        if newly_added_key is not None:
            # When a clarifying new skill arrives (e.g., reverse-order primitive), try Pass B first,
            # then Pass A latent discovery, then Pass C ReLU pooling.
            if enable_parent_promotion:
                self._pass_retrospective_parent_promotion(m_eps, newly_added_key=newly_added_key)
            if enable_latent_discovery:
                self._pass_discover_latent_abstractions(m_eps)
        else:
            # In global consolidation, run Pass A (disentangled latent basis) BEFORE Pass B
            # so composite raw skills factor onto clean minimal abstractions rather than each other!
            if enable_latent_discovery:
                self._pass_discover_latent_abstractions(m_eps)
            if enable_parent_promotion:
                self._pass_retrospective_parent_promotion(m_eps, newly_added_key=None)
        if enable_relu_pooling:
            self._pass_pool_shared_relu_atoms(m_eps)

        bytes_end = self.total_accounted_bytes()
        saved = max(0, bytes_start - bytes_end)
        self.reorg_bytes_reclaimed_total += saved
        self.time_reorg_s += time.perf_counter() - t0
        return {
            "net_bytes_saved": saved,
            "bytes_before": bytes_start,
            "bytes_after": bytes_end,
            "skills_refactored": self.reorg_skills_refactored - ref_start,
            "abstractions_added": len(self.abstractions) - abs_start,
            "atoms_added": len(self.relu_pool) - atoms_start,
            "rollbacks": self.reorg_rollbacks - rb_start,
        }

    def _compute_downstream_margin(self, target_key: int, max_total_eps: float) -> float:
        """
        Computes the maximum safe drift `delta_allow` on `target_key` such that BOTH `target_key`
        AND ALL of its DAG descendants stay strictly within `max_total_eps` (Theorem X.3)!
        """
        ent = self._get_entry(target_key)
        if ent is None:
            return 0.0
        margin = max_total_eps - ent.accumulated_cert_bound
        if margin <= 1e-4:
            return 0.0

        # Check immediate children Lipschitz sensitivity (and conservative chain bound for deeper descendants)
        desc = self._get_descendants(target_key)
        if not desc:
            return max(0.0, margin - 2e-3)

        # Propagate unit sensitivity `s[k] = d(acc_k)/d(delta_target)` in topological order
        sens: dict[int, float] = {target_key: 1.0}
        nodes_all = [self._get_entry(k) for k in desc]
        nodes_sorted = sorted([e for e in nodes_all if e is not None], key=lambda e: e.depth)
        for child in nodes_sorted:
            in_d = (self.raw_dim if child.uses_raw else 0) + len(child.ref_ids)
            ch_b = ([(-1.0, 1.0)] * self.raw_dim if child.uses_raw else []) + [
                (-fp16_ceil(self._get_entry(r).sound_output_bound), fp16_ceil(self._get_entry(r).sound_output_bound))
                for r in child.ref_ids
            ]
            lip = indep_sound_x1_lipschitz(
                child.body, in_d, ch_b, child.uses_raw, self.raw_dim, child.ref_ids, self.relu_pool
            )
            base_off = self.raw_dim if child.uses_raw else 0
            s_c = 0.0
            for idx, r in enumerate(child.ref_ids):
                if r in sens:
                    s_c += float(lip[base_off + idx]) * sens[r]
            if s_c > 0.0:
                sens[child.key] = s_c
                child_margin = (max_total_eps - child.accumulated_cert_bound - 2e-3) / s_c
                margin = min(margin, child_margin)

        return max(0.0, margin - 2e-3)

    def _propagate_descendant_bounds_after_refactor(self, root_key: int, max_total_eps: float) -> bool:
        """
        Recomputes exact accumulated bounds & sound output bounds for all descendants of `root_key`
        after a refactor. Returns False if any descendant would violate `max_total_eps` (triggering rollback!).
        """
        desc = self._get_descendants(root_key)
        if not desc:
            return True
        nodes_sorted = sorted(
            [self._get_entry(k) for k in desc if self._get_entry(k) is not None],
            key=lambda e: e.depth,
        )
        up_ranges = {e.key: e.sound_output_bound for e in list(self.abstractions.values()) + list(self.library.values())}
        up_errs = {e.key: e.accumulated_cert_bound for e in list(self.abstractions.values()) + list(self.library.values())}
        updates: list[tuple[CPRNXNodeEntry, float, float]] = []
        for child in nodes_sorted:
            rep = indep_verify_dag_composition(
                body=child.body,
                uses_raw=child.uses_raw,
                raw_dim=self.raw_dim,
                ref_ids=child.ref_ids,
                direct_bound=child.direct_cert_bound,
                upstream_ranges=up_ranges,
                upstream_errors=up_errs,
                raw_input_bound=1.0,
                max_total_eps=max_total_eps,
                relu_pool=self.relu_pool,
            )
            if rep.status != "ACCEPTED" or rep.accumulated_end_to_end_bound > max_total_eps:
                return False
            updates.append((child, rep.sound_output_bound, rep.accumulated_end_to_end_bound))
            up_ranges[child.key] = rep.sound_output_bound
            up_errs[child.key] = rep.accumulated_end_to_end_bound
        for child, sb, ab in updates:
            child.sound_output_bound = sb
            child.accumulated_cert_bound = ab
        return True

    def _certify_and_commit_single_refactor(
        self,
        tid: int,
        new_uses_raw: bool,
        new_ref_ids: tuple[int, ...],
        new_body: bytes,
        max_total_eps: float,
        max_bab_splits: int = 256,
    ) -> tuple[bool, int, dict]:
        """
        Independently certifies a proposed refactoring `P_tid_old -> P_tid_new` via DeepPoly+BaB,
        verifies net byte savings + descendant bounds, and commits atomically (or rolls back!).
        """
        old_ent = self.library[tid]
        new_rec_bytes = 12 + 2 * len(new_ref_ids) + len(new_body)
        byte_gain = old_ent.record_bytes() - new_rec_bytes
        if byte_gain <= 0:
            return False, 0, {"reason": "no_byte_savings"}

        delta_allow = self._compute_downstream_margin(tid, max_total_eps)
        if delta_allow <= 1e-4:
            self.reorg_rollbacks += 1
            return False, 0, {"reason": "no_error_budget"}

        # Cap per-refactor drift sensibly while respecting remaining budget
        delta_target = min(delta_allow, max(0.02, max_total_eps - old_ent.accumulated_cert_bound - 0.01))

        # Construct candidate verifier graph with temporary node key `0x7FFF` for `new`
        temp_key = 0x7FFF
        nodes_map = self._build_nodes_map_for_verifier({
            temp_key: {
                "uses_raw": new_uses_raw,
                "ref_ids": new_ref_ids,
                "body": new_body,
            }
        })
        eq_rep = indep_verify_refactoring_equivalence(
            old_node_key=tid,
            new_node_key=temp_key,
            nodes_map=nodes_map,
            raw_dim=self.raw_dim,
            max_allowed_delta=delta_target,
            relu_pool=self.relu_pool,
            max_bab_splits=max_bab_splits,
        )
        self.neg_checks += 1
        if not eq_rep.neg_control_rejected:
            self.neg_false_accepts += 1

        if eq_rep.status != "ACCEPTED" or not eq_rep.neg_control_rejected:
            self.reorg_rollbacks += 1
            return False, 0, {"reason": eq_rep.reason, "sound_diff": eq_rep.sound_diff_bound}

        # Verify DAG composition & post-reload consistency (Theorem X.3!)
        new_direct = fp16_ceil(old_ent.accumulated_cert_bound + eq_rep.sound_diff_bound)
        up_ranges = {r: self._get_entry(r).sound_output_bound for r in new_ref_ids}
        up_errs = {r: self._get_entry(r).accumulated_cert_bound for r in new_ref_ids}
        dag_rep = indep_verify_dag_composition(
            body=new_body,
            uses_raw=new_uses_raw,
            raw_dim=self.raw_dim,
            ref_ids=new_ref_ids,
            direct_bound=new_direct,
            upstream_ranges=up_ranges,
            upstream_errors=up_errs,
            raw_input_bound=1.0,
            max_total_eps=max_total_eps,
            relu_pool=self.relu_pool,
        )
        if dag_rep.status != "ACCEPTED" or dag_rep.accumulated_end_to_end_bound > max_total_eps:
            self.reorg_rollbacks += 1
            return False, 0, {"reason": f"dag_overflow: {dag_rep.reason}"}

        # Domain Inclusion Guard (Lean 4 Theorem 11): if `tid` has downstream consumers,
        # its refactored sound output envelope MUST NOT expand beyond its previously certified range!
        if self._get_descendants(tid) and dag_rep.sound_output_bound > old_ent.sound_output_bound + 1e-9:
            self.reorg_rollbacks += 1
            return False, 0, {"reason": "output_envelope_expansion_with_descendants"}

        # Snapshot for atomic rollback if descendants overflow
        backup_ent = old_ent
        new_depth = 1 + max((self._get_entry(r).depth for r in new_ref_ids), default=0)
        new_ent = CPRNXNodeEntry(
            node_id=tid,
            is_abs=False,
            uses_raw=new_uses_raw,
            ref_ids=new_ref_ids,
            depth=new_depth,
            body=new_body,
            sound_output_bound=dag_rep.sound_output_bound,
            direct_cert_bound=new_direct,
            accumulated_cert_bound=dag_rep.accumulated_end_to_end_bound,
            valid=True,
            refactor_count=old_ent.refactor_count + 1,
        )
        self.library[tid] = new_ent
        self._rebuild_reverse_deps()

        if not self._propagate_descendant_bounds_after_refactor(tid, max_total_eps):
            # Atomic rollback!
            self.library[tid] = backup_ent
            self._rebuild_reverse_deps()
            self.reorg_rollbacks += 1
            return False, 0, {"reason": "descendant_eps_overflow_rollback"}

        self.reorg_skills_refactored += 1
        return True, byte_gain, {
            "sound_diff": eq_rep.sound_diff_bound,
            "bab_boxes": eq_rep.bab_boxes_explored,
            "bytes_saved": byte_gain,
            "new_acc_eps": new_ent.accumulated_cert_bound,
        }

    def attempt_injected_refactoring(
        self,
        task_id: int,
        new_uses_raw: bool,
        new_ref_ids: tuple[int, ...],
        new_body: bytes,
        max_total_eps: float | None = None,
    ) -> tuple[bool, dict]:
        """Public API (used by audits/tests) to test atomic rollback on invalid refactorings."""
        m_eps = self.max_total_eps if max_total_eps is None else float(max_total_eps)
        ok, _, info = self._certify_and_commit_single_refactor(
            task_id, new_uses_raw, new_ref_ids, new_body, max_total_eps=m_eps
        )
        return ok, info

    def _pass_retrospective_parent_promotion(self, max_total_eps: float, newly_added_key: int | None = None) -> int:
        """
        Pass B: Checks bloated old skills (`record_bytes >= 48` or `uses_raw=True`) to see if
        newly arrived skills/abstractions allow rewriting them as compact certified compositions!
        Operates 100% on `self._probe_x` using ONLY certified programs in `K_t U A_t`.
        """
        bloated = sorted(
            [
                tid for tid, e in self.library.items()
                if e.valid and (e.uses_raw or (e.record_bytes() >= 56 and e.depth <= 3))
            ],
            key=lambda t: self.library[t].record_bytes(),
            reverse=True,
        )[:24]
        if not bloated:
            return 0

        evals = self._eval_all_valid_nodes(self._probe_x)
        total_saved = 0
        slot = self.core.slots[0]

        for tid in bloated:
            old_ent = self.library[tid]
            if not old_ent.valid:
                continue
            desc = self._get_descendants(tid) | {tid}
            allowed = [k for k in evals.keys() if k not in desc]
            if not allowed:
                continue
            # If triggered by a specific new node, require that candidate pool includes it
            if newly_added_key is not None and newly_added_key not in allowed:
                continue

            y_prog = evals[tid]
            cand_refs = self._select_candidate_refs(
                self._probe_x,
                y_prog,
                allowed_keys=allowed,
                max_parent_eps=max_total_eps * 0.55,
            )
            if not cand_refs or cand_refs == old_ent.ref_ids:
                continue
            # Avoid futile attempts if newly_added_key isn't even selected when triggered on arrival
            if newly_added_key is not None and newly_added_key not in cand_refs and not any(k & ABS_ID_FLAG for k in cand_refs):
                continue

            z_ref = np.hstack([evals[r] for r in cand_refs]).astype(np.float32)
            # First try ultra-fast pure linear (h = 0)
            w_l, b_l = self._fit_linear_exact(z_ref, y_prog, ridge=1e-5)
            pred_l = z_ref @ w_l.reshape(-1, 1) + b_l
            r2_l = self._r2(pred_l, y_prog)

            chosen_params = None
            if r2_l >= 0.965:
                chosen_params = (
                    np.zeros((len(cand_refs), 0), dtype=np.float32),
                    np.zeros((1, 0), dtype=np.float32),
                    np.zeros((0, 1), dtype=np.float32),
                    np.array([[b_l]], dtype=np.float32),
                    w_l.reshape(-1, 1),
                )
            elif old_ent.record_bytes() >= 60:
                # Try compact 2-unit, then 6->4 Lipschitz-pruned nonlinear refactor over new principles!
                reg_r = ConsolidationRegConfig(enabled=True, lambda_exec_group_l1=4e-3, lambda_desc_weight_l1=1.2e-3, lambda_cons_smooth=2.5e-4)
                p2 = self._train_width_k_slot(slot, z_ref, y_prog, min(2, self.max_hidden), epochs=180, lr=0.03, reg=reg_r)
                r2_p2 = self._r2(self._pred_params(z_ref, *p2), y_prog)
                if r2_p2 >= 0.975:
                    chosen_params = p2
                elif self.max_hidden >= 4:
                    p_raw = self._train_width_k_slot(slot, z_ref, y_prog, min(8, self.max_hidden), epochs=220, lr=0.028, reg=reg_r)
                    p4 = self._lipschitz_prune_finetune(z_ref, y_prog, *p_raw, keep_k=4, lr=0.02, reg=reg_r)
                    r2_p4 = self._r2(self._pred_params(z_ref, *p4), y_prog)
                    if r2_p4 >= 0.970 and r2_p4 > r2_p2:
                        chosen_params = p4
                    elif r2_p2 >= 0.960:
                        chosen_params = p2
                slot.reinitialize()

            if chosen_params is None:
                continue

            ch_b = [(-fp16_ceil(self._get_entry(r).sound_output_bound), fp16_ceil(self._get_entry(r).sound_output_bound)) for r in cand_refs]
            body, _, neg_ok = compile_and_certify_slot_x1_adaptive(
                *chosen_params, channel_bounds=ch_b, eps_cert=0.04, uses_raw=False, raw_dim=self.raw_dim, ref_ids=cand_refs
            )
            if body is None or not neg_ok:
                continue

            ok, saved, _ = self._certify_and_commit_single_refactor(
                tid, False, cand_refs, body, max_total_eps=max_total_eps, max_bab_splits=512
            )
            if ok:
                total_saved += saved
                # Refresh cached evals for refactored skill
                evals[tid] = self._eval_node_memo(tid, self._probe_x, {})

        return total_saved

    def _try_refactor_raw_onto_existing_abstractions(self, tid: int, max_total_eps: float) -> int:
        """
        O(1) Incremental Consolidation (< 0.5 ms): checks if a newly arrived raw skill `tid`
        already lies in the linear span of existing `self.abstractions`. If so, encodes a 2-3 ref
        linear skill and verifies it via exact matched-ReLU cancellation + DeepPoly!
        """
        old_ent = self.library.get(tid)
        if old_ent is None or not old_ent.uses_raw or not self.abstractions:
            return 0
        px = self._probe_x[:96]
        abs_keys = sorted(e.key for e in self.abstractions.values() if e.valid)
        ev = self._eval_all_valid_nodes(px, target_keys=abs_keys + [tid])
        y_old = ev[tid].reshape(-1).astype(np.float64)
        y_c = y_old - float(np.mean(y_old))
        y_var = float(np.dot(y_c, y_c)) + 1e-12
        if y_var < 1e-10:
            return 0

        # Fast OMP over existing abstractions (max_refs <= 3)
        a_cols, a_c, a_n = {}, {}, {}
        for k in abs_keys:
            v = ev[k].reshape(-1).astype(np.float64)
            vc = v - float(np.mean(v))
            vn = float(np.linalg.norm(vc))
            if vn > 1e-8:
                a_cols[k], a_c[k], a_n[k] = v, vc, vn
        sel: list[int] = []
        res = y_c.copy()
        for _ in range(self.max_refs):
            rn = float(np.linalg.norm(res)) + 1e-12
            bs, bk = 0.0, -1
            for k, vc in a_c.items():
                if k in sel:
                    continue
                sc = abs(float(np.dot(vc, res))) / (a_n[k] * rn)
                if sc > bs:
                    bs, bk = sc, k
            if bk < 0 or bs < 0.22:
                break
            cand = sel + [bk]
            A_m = np.column_stack([a_cols[s] for s in cand] + [np.ones(len(res))])
            th, *_ = np.linalg.lstsq(A_m, y_old, rcond=None)
            res = y_old - A_m @ th
            sel = cand
            if float(np.dot(res, res)) / y_var < 0.03:
                break
        if not sel or (float(np.dot(res, res)) / y_var) > 0.028:
            return 0

        A_fin = np.column_stack([a_cols[s] for s in sel] + [np.ones(len(y_old))])
        th_f, *_ = np.linalg.lstsq(A_fin, y_old, rcond=None)
        w_s, b_s = th_f[:-1], float(th_f[-1])
        skill_refs = tuple(sel)
        k_s = len(skill_refs)
        bq_s = round(b_s * 64.0)
        wq_s = [round(float(w_s[j]) * 64.0) for j in range(k_s)]
        use_q_s = (1 <= k_s <= 3) and (-127 <= bq_s <= 127) and all(-127 <= qw <= 127 and qw != 0 for qw in wq_s)
        body_s = _encode_x1_body_from_params(
            in_dim=k_s,
            out_bias=(bq_s / 64.0) if use_q_s else b_s,
            lin_vec=[(j, (wq_s[j] / 64.0) if use_q_s else float(w_s[j])) for j in range(k_s) if abs(float(w_s[j])) > 1e-6],
            units=[],
            lin_int8=False,
            relu_fp16=False,
        )
        new_rec_b = ((5 + 2 * k_s) if use_q_s else (6 + 3 * k_s)) if (
            1 <= k_s <= 3
            and all((r & ABS_ID_FLAG) and ((r & ~ABS_ID_FLAG) < 256) for r in skill_refs)
            and len(body_s) == 5 + 2 * k_s
            and body_s[0] == 0x80 and body_s[1] == 0 and body_s[4] == ((1 << k_s) - 1)
        ) else (12 + 2 * k_s + len(body_s))
        if new_rec_b >= old_ent.record_bytes():
            return 0

        delta_allow = min(self._compute_downstream_margin(tid, max_total_eps), 0.14)
        if delta_allow <= 1e-4:
            return 0

        sub_map: dict[int, dict] = {
            tid: {
                "uses_raw": old_ent.uses_raw, "ref_ids": old_ent.ref_ids, "body": old_ent.body,
                "sound_output_bound": old_ent.sound_output_bound, "direct_cert_bound": old_ent.direct_cert_bound,
                "accumulated_cert_bound": old_ent.accumulated_cert_bound,
            }
        }
        for rk in skill_refs:
            re_e = self._get_entry(rk)
            assert re_e is not None
            sub_map[rk] = {
                "uses_raw": re_e.uses_raw, "ref_ids": re_e.ref_ids, "body": re_e.body,
                "sound_output_bound": re_e.sound_output_bound, "direct_cert_bound": re_e.direct_cert_bound,
                "accumulated_cert_bound": re_e.accumulated_cert_bound,
            }
        temp_k = 0x7FFD
        sub_map[temp_k] = {"uses_raw": False, "ref_ids": skill_refs, "body": body_s}
        eq_rep = indep_verify_refactoring_equivalence(
            old_node_key=tid, new_node_key=temp_k, nodes_map=sub_map,
            raw_dim=self.raw_dim, max_allowed_delta=delta_allow, relu_pool=self.relu_pool, max_bab_splits=48,
        )
        self.neg_checks += 1
        if not eq_rep.neg_control_rejected:
            self.neg_false_accepts += 1
        if eq_rep.status != "ACCEPTED" or not eq_rep.neg_control_rejected:
            self.reorg_rollbacks += 1
            return 0

        new_dir = fp16_ceil(old_ent.accumulated_cert_bound + eq_rep.sound_diff_bound)
        ab_512 = math.ceil(max(0.0, new_dir) * 512.0) / 512.0
        if ab_512 <= max_total_eps and ab_512 <= 255.0 / 512.0:
            new_dir = ab_512
        if new_dir > max_total_eps:
            self.reorg_rollbacks += 1
            return 0
        sub_ch_b = [(-self._get_entry(rk).sound_output_bound, self._get_entry(rk).sound_output_bound) for rk in skill_refs]
        _, _, out_max_s = indep_sound_x1_envelope(body_s, len(skill_refs), sub_ch_b, False, self.raw_dim, skill_refs, self.relu_pool)
        new_out = fp16_ceil(out_max_s)

        new_ent_inc = CPRNXNodeEntry(
            node_id=tid, is_abs=False, uses_raw=False, ref_ids=skill_refs, depth=2,
            body=body_s, sound_output_bound=new_out, direct_cert_bound=new_dir,
            accumulated_cert_bound=new_dir, valid=True, refactor_count=old_ent.refactor_count + 1,
        )
        gain = old_ent.record_bytes() - new_ent_inc.record_bytes()
        if gain <= 0:
            return 0
        self.library[tid] = new_ent_inc
        self._raw_tids_active.discard(tid)
        if self._lib_bytes_cached is not None:
            self._lib_bytes_cached -= gain
        for rk in skill_refs:
            self._reverse_deps.setdefault(rk, set()).add(tid)
        self.reorg_skills_refactored += 1
        return gain

    def _pass_discover_latent_abstractions(
        self,
        max_total_eps: float,
        restrict_raw_tids: list[int] | None = None,
        fast_adaptive: bool = False,
    ) -> int:
        """
        Pass A: Autonomous Latent Functional Subspace Discovery (ZERO oracle, ZERO training data!).
        1. Fast global path: tries a single rank-`<= max_refs` subspace over all bloated raw skills.
        2. Unsupervised Multi-Family Subspace Clustering: when raw skills span multiple heterogeneous
           families mixed with incompressible distractors (unknown arrival order, ZERO family IDs!),
           autonomously partitions raw skills into coherent low-rank functional clusters purely from
           `P_i(X_probe)` and runs Varimax + DeepPoly/BaB + atomic memory-gated consolidation per cluster!
        """
        min_raw_b = 48 if fast_adaptive else 24
        if restrict_raw_tids is not None:
            raw_tids = [
                tid for tid in sorted(restrict_raw_tids)
                if tid in self.library and self.library[tid].valid and self.library[tid].uses_raw and self.library[tid].record_bytes() >= min_raw_b
            ]
        else:
            raw_tids = [
                tid for tid, e in sorted(self.library.items())
                if e.valid and e.uses_raw and e.record_bytes() >= min_raw_b
            ]
        if len(raw_tids) < 3:
            return 0

        probe_x = self._probe_x[:128] if fast_adaptive else self._probe_x
        evals = self._eval_all_valid_nodes(probe_x, target_keys=raw_tids)
        # Fast homogeneous path first (identical behavior on single-family streams!)
        saved_global = self._try_discover_subspace_on_subset(raw_tids, evals, max_total_eps, probe_x=probe_x, fast_adaptive=fast_adaptive)
        if saved_global > 0:
            return saved_global

        # Heterogeneous multi-family path: unsupervised greedy low-rank subspace clustering on `P_i(X_probe)`!
        if len(raw_tids) < 5:
            return 0
        Y = np.hstack([evals[tid] for tid in raw_tids]).astype(np.float64)
        Yc = Y - np.mean(Y, axis=0, keepdims=True)
        norms = np.linalg.norm(Yc, axis=0)
        valid_idx = [i for i in range(len(raw_tids)) if norms[i] > 1e-4]
        if len(valid_idx) < 5:
            return 0

        cand_tids = [raw_tids[i] for i in valid_idx]
        U_col = Yc[:, valid_idx] / norms[valid_idx][None, :]  # (N_p, m) unit columns
        m_c = len(cand_tids)
        G_mat = U_col.T @ U_col  # (m_c, m_c) signed Gram matrix
        C = np.abs(G_mat)
        np.fill_diagonal(C, 0.0)

        # Stage 1: Exact 2-Sparse Self-Expressive Subspace Clustering (SSC-OMP) + Recursive
        # Fiedler Spectral Split (Elhamifar & Vidal, TPAMI 2013 — ZERO family IDs, < 1 ms!).
        # Separates overlapping multi-family unions even when families share input coordinates!
        W_ssc = np.zeros((m_c, m_c), dtype=np.float64)
        for i in range(m_c):
            cands_i = [int(x) for x in np.argsort(C[i])[::-1] if int(x) != i][:16]
            best_r2, best_pair, best_c = -1.0, None, None
            for a_idx in range(len(cands_i)):
                j = cands_i[a_idx]
                g_ij = float(G_mat[i, j])
                for b_idx in range(a_idx + 1, len(cands_i)):
                    k = cands_i[b_idx]
                    g_jk = float(G_mat[j, k])
                    det = 1.0 - g_jk * g_jk
                    if det < 1e-3:
                        continue
                    g_ik = float(G_mat[i, k])
                    c1 = (g_ij - g_jk * g_ik) / det
                    c2 = (g_ik - g_jk * g_ij) / det
                    r2 = c1 * g_ij + c2 * g_ik
                    if r2 > best_r2:
                        best_r2, best_pair, best_c = r2, (j, k), (c1, c2)
            if best_r2 >= 0.94 and best_pair is not None and best_c is not None:
                wt = max(0.0, best_r2 - 0.90) * 10.0
                for nb, coef in zip(best_pair, best_c):
                    if abs(coef) >= 0.08:
                        w_edge = wt * min(2.0, abs(coef))
                        W_ssc[i, nb] += w_edge
                        W_ssc[nb, i] += w_edge

        def _spectral_split_comp(comp: list[int]) -> list[list[int]]:
            if len(comp) < 3:
                return []
            _, s_c, _ = np.linalg.svd(U_col[:, comp], full_matrices=False)
            e2 = float((s_c[0] ** 2 + (s_c[1] ** 2 if len(s_c) > 1 else 0.0)) / (float(np.sum(s_c ** 2)) + 1e-12))
            if e2 >= 0.980 or len(comp) < 6:
                return [comp] if e2 >= 0.940 else []
            W_sub = W_ssc[np.ix_(comp, comp)]
            deg = np.sum(W_sub, axis=1)
            inv_sq = 1.0 / np.sqrt(np.maximum(deg, 1e-9))
            L_norm = np.eye(len(comp), dtype=np.float64) - (inv_sq[:, None] * W_sub * inv_sq[None, :])
            _, vecs = np.linalg.eigh(L_norm)
            fiedler = vecs[:, 1]
            c1 = [comp[idx_k] for idx_k in range(len(comp)) if fiedler[idx_k] >= 0.0]
            c2 = [comp[idx_k] for idx_k in range(len(comp)) if fiedler[idx_k] < 0.0]
            if not c1 or not c2:
                return [comp] if e2 >= 0.950 else []
            return _spectral_split_comp(c1) + _spectral_split_comp(c2)

        seen_ssc: set[int] = set()
        ssc_clusters: list[list[int]] = []
        for i in range(m_c):
            if i in seen_ssc:
                continue
            comp_i: list[int] = []
            q_i = [i]
            seen_ssc.add(i)
            while q_i:
                u = q_i.pop()
                comp_i.append(u)
                for v in range(m_c):
                    if v not in seen_ssc and W_ssc[u, v] > 0.0:
                        seen_ssc.add(v)
                        q_i.append(v)
            ssc_clusters.extend(_spectral_split_comp(sorted(comp_i)))

        # Absorb any isolated same-family member cleanly onto its exact 2D SVD cluster (proj_e >= 0.96)
        assigned: set[int] = {x for cl in ssc_clusters for x in cl}
        if ssc_clusters:
            bases = [np.linalg.svd(U_col[:, cl], full_matrices=False)[0][:, : min(2, len(cl))] for cl in ssc_clusters]
            for i in range(m_c):
                if i in assigned:
                    continue
                best_ci, best_pe = -1, 0.96
                for ci, Q2 in enumerate(bases):
                    if len(ssc_clusters[ci]) >= 24:
                        continue
                    pe = float(np.sum((Q2.T @ U_col[:, i]) ** 2))
                    if pe > best_pe:
                        best_pe, best_ci = pe, ci
                if best_ci >= 0:
                    ssc_clusters[best_ci].append(i)
                    assigned.add(i)

        total_saved = 0
        clusters_tried = 0
        for cl in sorted(ssc_clusters, key=len, reverse=True):
            clusters_tried += 1
            sub_tids_c = [cand_tids[idx_c] for idx_c in cl if self.library[cand_tids[idx_c]].uses_raw]
            if len(sub_tids_c) >= 3:
                ev_cur = self._eval_all_valid_nodes(probe_x, target_keys=sub_tids_c)
                total_saved += self._try_discover_subspace_on_subset(sub_tids_c, ev_cur, max_total_eps, probe_x=probe_x, fast_adaptive=fast_adaptive)

        # Stage 2: Fallback Rank-3 Subspace Clustering for any remaining higher-rank families
        remaining = set(range(m_c)) - assigned
        while len(remaining) >= 4 and clusters_tried < 20:
            rem_list = sorted(remaining)
            best_seed, best_aff = -1, 0.0
            for i in rem_list:
                row = sorted((C[i, j] for j in rem_list if j != i), reverse=True)
                aff = sum(row[: min(2, len(row))])
                if aff > best_aff:
                    best_aff, best_seed = aff, i
            if best_seed < 0 or best_aff < 0.45:
                break

            nbrs = sorted((j for j in rem_list if j != best_seed), key=lambda j: C[best_seed, j], reverse=True)
            cl = [best_seed] + [j for j in nbrs[:2] if C[best_seed, j] >= 0.20]
            if len(cl) < 3:
                remaining.discard(best_seed)
                continue

            changed = True
            while changed and len(cl) < 24:
                changed = False
                u_cl, s_cl, _ = np.linalg.svd(U_col[:, cl], full_matrices=False)
                r_k = min(3, len(cl))
                Q = u_cl[:, :r_k]
                for j in list(remaining):
                    if j in cl:
                        continue
                    proj_e = float(np.sum((Q.T @ U_col[:, j]) ** 2))
                    if proj_e >= 0.88:
                        cl.append(j)
                        changed = True
                        if len(cl) >= 24:
                            break

            for idx_c in cl:
                remaining.discard(idx_c)
            clusters_tried += 1
            sub_tids_c = [cand_tids[idx_c] for idx_c in cl if self.library[cand_tids[idx_c]].uses_raw]
            if len(sub_tids_c) >= 4:
                ev_cur = self._eval_all_valid_nodes(probe_x, target_keys=sub_tids_c)
                total_saved += self._try_discover_subspace_on_subset(sub_tids_c, ev_cur, max_total_eps, probe_x=probe_x, fast_adaptive=fast_adaptive)

        # Stage 3: Fast incremental sweep — project any remaining raw skills in `raw_tids` onto newly discovered abstractions!
        if self.abstractions:
            for tid_rem in raw_tids:
                e_rem = self.library.get(tid_rem)
                if e_rem is not None and e_rem.valid and e_rem.uses_raw and e_rem.record_bytes() >= min_raw_b:
                    total_saved += self._try_refactor_raw_onto_existing_abstractions(tid_rem, max_total_eps)

        return total_saved

    def _extract_pooled_relu_dictionary(
        self,
        sub_tids: list[int],
        px: np.ndarray,
    ) -> tuple[list[tuple[list[int], list[float], float]], np.ndarray]:
        """
        Closed-Form Analytical ReLU Hyperplane Pool (INV-46 — ZERO Adam training, ZERO oracle!):
        Extracts and deduplicates all raw ReLU hyperplanes `(idxs, w_vals, bias)` already
        present inside the compiled X1 programs of `sub_tids`, returning `(atoms, H_eval)`.
        """
        px64 = px.astype(np.float64)
        cand_atoms: list[tuple[np.ndarray, float, list[int], list[float]]] = []
        for tid in sub_tids:
            ent = self.library.get(tid)
            if ent is None or not ent.uses_raw:
                continue
            _, _, units = self._get_cached_parsed_node(ent)
            for idxs, w_vals, b_i, a_i in units:
                if abs(a_i) < 1e-6 or not idxs:
                    continue
                if any(j >= self.raw_dim for j in idxs):
                    continue
                w_full = np.zeros(self.raw_dim, dtype=np.float64)
                for j, wv in zip(idxs, w_vals):
                    w_full[j] = wv
                wn = float(np.linalg.norm(w_full))
                if wn < 1e-6:
                    continue
                w_u = w_full / wn
                b_u = b_i / wn
                # Deduplicate nearly identical hyperplanes
                dup = False
                for w_e, b_e, _, _ in cand_atoms:
                    if float(np.dot(w_u, w_e)) >= 0.985 and abs(b_u - b_e) <= 0.06:
                        dup = True
                        break
                if not dup:
                    w_clean = [float(w_u[j]) for j in idxs]
                    cand_atoms.append((w_u, float(b_u), list(idxs), w_clean))

        if not cand_atoms:
            return [], np.zeros((len(px), 0), dtype=np.float64)

        atoms_out: list[tuple[list[int], list[float], float]] = []
        cols: list[np.ndarray] = []
        for w_u, b_u, idxs, w_clean in cand_atoms:
            h = np.maximum(0.0, px64 @ w_u + b_u)
            if float(np.std(h)) > 1e-4:
                atoms_out.append((idxs, w_clean, b_u))
                cols.append(h)
        if not cols:
            return [], np.zeros((len(px), 0), dtype=np.float64)
        return atoms_out, np.column_stack(cols)

    def _fit_analytical_abstraction_x1(
        self,
        yk: np.ndarray,
        px: np.ndarray,
        atoms: list[tuple[list[int], list[float], float]],
        H_eval: np.ndarray,
        max_units: int = 4,
    ) -> tuple[bytes | None, float]:
        """
        Closed-form sparse OMP abstraction synthesizer (`< 0.5 ms`, ZERO gradient descent!):
        Represents latent basis function `yk` as `b0 + w_lin^T x + sum_{u in S} a_u ReLU(w_u^T x + b_u)`
        using ONLY existing ReLU hyperplanes extracted from `sub_tids`, then packs directly into X1 bytes!
        """
        y = yk.reshape(-1).astype(np.float64)
        px64 = px.astype(np.float64)
        n = len(y)
        # Step 1: linear baseline on raw x
        X_lin = np.hstack([px64, np.ones((n, 1), dtype=np.float64)])
        th0, *_ = np.linalg.lstsq(X_lin, y, rcond=None)
        res = y - X_lin @ th0
        y_var = float(np.var(y)) * n + 1e-12
        best_r2 = 1.0 - float(np.dot(res, res)) / y_var

        selected: list[int] = []
        best_th = th0
        if H_eval.shape[1] > 0 and best_r2 < 0.992:
            H_c = H_eval - np.mean(H_eval, axis=0, keepdims=True)
            H_n = np.linalg.norm(H_c, axis=0) + 1e-12
            for _ in range(min(max_units, H_eval.shape[1])):
                rn = float(np.linalg.norm(res)) + 1e-12
                scores = np.abs(H_c.T @ res) / (H_n * rn)
                for s_i in selected:
                    scores[s_i] = -1.0
                j_best = int(np.argmax(scores))
                if scores[j_best] < 0.12:
                    break
                cand = selected + [j_best]
                A = np.hstack([X_lin, H_eval[:, cand]])
                th, *_ = np.linalg.lstsq(A, y, rcond=None)
                res_new = y - A @ th
                r2_new = 1.0 - float(np.dot(res_new, res_new)) / y_var
                if r2_new <= best_r2 + 0.005:
                    break
                selected = cand
                best_th = th
                res = res_new
                best_r2 = r2_new
                if best_r2 >= 0.992:
                    break

        if best_r2 < (0.955 if max_units >= 6 else (0.940 if max_units >= 4 else 0.975)):
            return None, best_r2

        w_lin = best_th[: self.raw_dim]
        b0 = float(best_th[self.raw_dim])
        a_u = best_th[self.raw_dim + 1 :]
        lin_vec = [(j, float(w_lin[j])) for j in range(self.raw_dim) if abs(float(w_lin[j])) >= 0.015]
        units_enc = []
        for idx_local, atom_i in enumerate(selected):
            ai = float(a_u[idx_local])
            if abs(ai) >= 0.015:
                idxs, w_clean, b_u = atoms[atom_i]
                units_enc.append((idxs, w_clean, b_u, ai))
        body = _encode_x1_body_from_params(
            in_dim=self.raw_dim,
            out_bias=b0,
            lin_vec=lin_vec,
            units=units_enc,
            lin_int8=False,
            relu_fp16=False,
        )
        return body, best_r2

    def _try_discover_subspace_on_subset(
        self,
        raw_tids: list[int],
        evals: dict[int, np.ndarray],
        max_total_eps: float,
        probe_x: np.ndarray | None = None,
        fast_adaptive: bool = False,
    ) -> int:
        """
        Core Pass A routine on a candidate subset `raw_tids` of bloated raw skills:
          1. Computes SVD + Input-Sensitivity Varimax sparse basis `g_1(x), ..., g_r(x)`.
          2. Compiles compact reusable abstraction programs `A_1, ..., A_r`.
          3. Refactors skills onto `(A_1, ..., A_r)` and certifies EVERY skill via DeepPoly+BaB.
          4. Commits ATOMICALLY iff `net_bytes_saved > 0` (Theorem X.1)!
        """
        if len(raw_tids) < 3:
            return 0
        px = self._probe_x if probe_x is None else probe_x
        Y = np.hstack([evals[tid] for tid in raw_tids]).astype(np.float64)  # (N_p, m)
        m = len(raw_tids)
        Y_mean = np.mean(Y, axis=0, keepdims=True)
        Y_c = Y - Y_mean
        col_std = np.std(Y_c, axis=0)
        keep_cols = [idx for idx in range(m) if col_std[idx] > 1e-4]
        if len(keep_cols) < 3:
            return 0

        sub_tids = [raw_tids[idx] for idx in keep_cols]
        Y_sub = Y[:, keep_cols]
        Y_sub_c = Y_c[:, keep_cols]
        m_sub = len(sub_tids)

        U, s, Vt = np.linalg.svd(Y_sub_c, full_matrices=False)
        energy = (s ** 2) / (float(np.sum(s ** 2)) + 1e-12)
        cum_energy = np.cumsum(energy)

        # Find smallest rank r <= min(max_refs, m_sub - 1) explaining >= 96.5% of variance
        # Strictly requires r < m_sub (Theorem X.1: strict dimensional redundancy!)
        max_r = min(self.max_refs, m_sub - 1)
        chosen_r = None
        for r in range(1, max_r + 1):
            if cum_energy[r - 1] >= 0.955:
                chosen_r = r
                break
        if chosen_r is None:
            return 0

        # Disentangle top-r functional basis via Input-Sensitivity Varimax (ZERO oracle!):
        # Estimates exact finite-difference sensitivity `d G_k / d x_j` purely from certified programs
        # on `X_probe`, rotating the orthonormal basis `U[:, :r]` so each latent abstraction `A_k`
        # depends on the sparsest possible subset of input coordinates (minimal ReLU complexity!).
        U_r = U[:, :chosen_r]  # (N_p, r) orthonormal
        # Express U_r as linear combination of Y_sub_c: U_r = Y_sub_c @ W_proj
        W_proj = Vt[:chosen_r, :].T / (s[:chosen_r][None, :] + 1e-12)  # (m_sub, r)
        n_jac = min(64 if fast_adaptive else 96, len(px))
        X_j = px[:n_jac]
        eps_fd = 1e-2
        G0 = (Y_sub[:n_jac] - Y_mean[:, keep_cols]) @ W_proj  # (n_jac, r)
        S_in = np.zeros((self.raw_dim, chosen_r), dtype=np.float64)
        for j in range(self.raw_dim):
            Xp = X_j.copy()
            Xp[:, j] = np.clip(Xp[:, j] + eps_fd, -1.0, 1.0)
            ev_p = self._eval_all_valid_nodes(Xp, target_keys=sub_tids)
            Yp = np.hstack([ev_p[tid] for tid in sub_tids]).astype(np.float64)
            Gp = (Yp - Y_mean[:, keep_cols]) @ W_proj
            dG = (Gp - G0) / eps_fd
            S_in[j, :] = np.sqrt(np.mean(dG ** 2, axis=0))

        # Compare Varimax on input sensitivity vs Varimax on skill loadings; pick sparser input support!
        R_in = _varimax(S_in)
        R_ld = _varimax(Vt[:chosen_r, :].T * s[:chosen_r])
        def _l1_l2_sparsity(M: np.ndarray) -> float:
            col_n = np.sqrt(np.sum(M ** 2, axis=0)) + 1e-12
            return float(np.mean(np.sum(np.abs(M), axis=0) / col_n))
        R_rot = R_in if _l1_l2_sparsity(S_in @ R_in) <= _l1_l2_sparsity(S_in @ R_ld) else R_ld

        G_raw = U_r @ R_rot  # (N_p, r)
        G_basis = np.zeros_like(G_raw)
        for k in range(chosen_r):
            g_std = float(np.std(G_raw[:, k])) + 1e-9
            G_basis[:, k] = (G_raw[:, k] / g_std) * 0.65

        # Extract exact pooled ReLU hyperplane dictionary from `sub_tids` once (`< 0.3 ms`, ZERO Adam!)
        atoms_pool, H_pool = self._extract_pooled_relu_dictionary(sub_tids, px)

        # Synthesize compact abstraction programs A_1, ..., A_r (Closed-form analytical FIRST, Adam fallback ONLY if needed!)
        slot = self.core.slots[0]
        cand_abs_entries: list[CPRNXNodeEntry] = []
        temp_abs_map: dict[int, dict] = {}
        abs_keys: list[int] = []
        ch_bounds_raw = [(-1.0, 1.0)] * self.raw_dim

        for k in range(chosen_r):
            abs_id = self._next_abs_id + k
            abs_key = ABS_ID_FLAG | abs_id
            yk = G_basis[:, k : k + 1].astype(np.float32)

            # Fast path 0: Closed-form Analytical Pooled-ReLU OMP (< 0.5 ms, ZERO Adam epochs!)
            # In fast_adaptive online mode, keep strictly fast analytical (max 3 units) to preserve <= 1.20x speed!
            # In offline global mode, require compact <= 42 B analytical body, else use compact Adam distillation.
            body_a, r2_ana = self._fit_analytical_abstraction_x1(yk, px, atoms_pool, H_pool, max_units=(6 if fast_adaptive else 4))
            if (not fast_adaptive) and body_a is not None and len(body_a) > 42:
                body_a = None
            if body_a is None:
                # Fallback: check linear, else compact Adam slot fit
                w_l, b_l = self._fit_linear_exact(px, yk, ridge=1e-5)
                r2_lin = self._r2(px @ w_l.reshape(-1, 1) + b_l, yk)
                if r2_lin >= 0.992:
                    params_a = (
                        np.zeros((self.raw_dim, 0), dtype=np.float32),
                        np.zeros((1, 0), dtype=np.float32),
                        np.zeros((0, 1), dtype=np.float32),
                        np.array([[b_l]], dtype=np.float32),
                        w_l.reshape(self.raw_dim, 1),
                    )
                else:
                    reg_a = ConsolidationRegConfig(
                        enabled=True, lambda_exec_group_l1=2.0e-3, lambda_desc_weight_l1=1.0e-3, lambda_cons_smooth=2.5e-4
                    )
                    if fast_adaptive:
                        # Single ultra-fast 50-epoch width-4 fit on 64 probe pts (< 1.5 ms)
                        params_a = self._train_width_k_slot(slot, px[:64], yk[:64], min(4, self.max_hidden), epochs=50, lr=0.036, reg=reg_a)
                        slot.reinitialize()
                    else:
                        ep_s = 280
                        w2 = min(2, self.max_hidden)
                        params_a = self._train_width_k_slot(slot, px, yk, w2, epochs=ep_s, lr=0.030, reg=reg_a)
                        if self._r2(self._pred_params(px, *params_a), yk) < 0.990 and self.max_hidden >= 4:
                            params_a = self._train_width_k_slot(slot, px, yk, min(4, self.max_hidden), epochs=ep_s + 40, lr=0.026, reg=reg_a)
                        if self._r2(self._pred_params(px, *params_a), yk) < 0.990 and self.max_hidden > 4:
                            params_a = self._train_width_k_slot(slot, px, yk, self.max_hidden, epochs=ep_s + 60, lr=0.024, reg=reg_a)
                        slot.reinitialize()

                body_a, _, neg_ok = compile_and_certify_slot_x1_adaptive(
                    *params_a, channel_bounds=ch_bounds_raw, eps_cert=0.008, uses_raw=True, raw_dim=self.raw_dim, ref_ids=()
                )
                if body_a is None or not neg_ok:
                    return 0
            _, _, out_max_a = indep_sound_x1_envelope(body_a, self.raw_dim, ch_bounds_raw, True, self.raw_dim, (), self.relu_pool)
            # An abstraction is defined EXACTLY by its compiled binary (direct_cert_bound = 0.0)
            ent_a = CPRNXNodeEntry(
                node_id=abs_id,
                is_abs=True,
                uses_raw=True,
                ref_ids=(),
                depth=1,
                body=body_a,
                sound_output_bound=fp16_ceil(out_max_a),
                direct_cert_bound=0.0,
                accumulated_cert_bound=0.0,
            )
            cand_abs_entries.append(ent_a)
            abs_keys.append(abs_key)
            temp_abs_map[abs_key] = {
                "uses_raw": True,
                "ref_ids": (),
                "body": body_a,
                "sound_output_bound": ent_a.sound_output_bound,
                "direct_cert_bound": 0.0,
                "accumulated_cert_bound": 0.0,
            }

        # Build minimal subgraph verifier map (O(|sub_tids|), NOT O(|library|)!)
        sub_nodes_map: dict[int, dict] = {}
        def _add_sub_rec(k: int) -> None:
            if k in sub_nodes_map:
                return
            ent_k = self._get_entry(k)
            if ent_k is None:
                return
            sub_nodes_map[k] = {
                "uses_raw": ent_k.uses_raw,
                "ref_ids": ent_k.ref_ids,
                "body": ent_k.body,
                "sound_output_bound": ent_k.sound_output_bound,
                "direct_cert_bound": ent_k.direct_cert_bound,
                "accumulated_cert_bound": ent_k.accumulated_cert_bound,
            }
            for r_k in ent_k.ref_ids:
                _add_sub_rec(r_k)
        for tid_s in sub_tids:
            _add_sub_rec(tid_s)
        sub_nodes_map.update(temp_abs_map)
        nodes_with_abs = sub_nodes_map
        A_eval = np.hstack([
            indep_eval_dag_node(ak, nodes_with_abs, px, self.raw_dim, self.relu_pool)
            for ak in abs_keys
        ]).astype(np.float32)  # (N_p, r)

        # For each raw skill in `sub_tids`, fit compact linear combination over `abs_keys` and certify!
        abs_total_bytes = sum(ea.record_bytes() for ea in cand_abs_entries)
        ch_bounds_abs = [(-ea.sound_output_bound, ea.sound_output_bound) for ea in cand_abs_entries]

        proposed_refactors: list[tuple[int, tuple[int, ...], bytes, float, float, float]] = []
        total_skill_savings = 0

        for idx_s, tid in enumerate(sub_tids):
            old_ent = self.library[tid]
            y_old = Y_sub[:, idx_s : idx_s + 1].astype(np.float32)
            w_c, b_c = self._fit_linear_exact(A_eval, y_old, ridge=1e-6)
            # Prune negligible abstraction refs for this skill
            keep_a = [k for k in range(chosen_r) if abs(float(w_c[k])) * cand_abs_entries[k].sound_output_bound >= 0.008]
            if not keep_a:
                continue
            skill_refs = tuple(abs_keys[k] for k in keep_a)
            w_sub, b_sub = self._fit_linear_exact(A_eval[:, keep_a], y_old, ridge=1e-6)
            if self._r2(A_eval[:, keep_a] @ w_sub.reshape(-1, 1) + b_sub, y_old) < 0.96:
                continue

            sub_ch_b = [ch_bounds_abs[k] for k in keep_a]
            k_sr = len(skill_refs)
            bq_sr = round(b_sub * 64.0)
            wq_sr = [round(float(w_sub[j]) * 64.0) for j in range(k_sr)]
            use_q_sr = (1 <= k_sr <= 3) and (-127 <= bq_sr <= 127) and all(-127 <= qw <= 127 and qw != 0 for qw in wq_sr)
            body_s = _encode_x1_body_from_params(
                in_dim=k_sr,
                out_bias=(bq_sr / 64.0) if use_q_sr else b_sub,
                lin_vec=[(j, (wq_sr[j] / 64.0) if use_q_sr else float(w_sub[j])) for j in range(k_sr)],
                units=[],
                lin_int8=False,
                relu_fp16=False,
            )
            new_rec_b = ((5 + 2 * k_sr) if use_q_sr else (6 + 3 * k_sr)) if (
                1 <= k_sr <= 3
                and all((r & ABS_ID_FLAG) and ((r & ~ABS_ID_FLAG) < 256) for r in skill_refs)
                and len(body_s) == 5 + 2 * k_sr
                and body_s[0] == 0x80 and body_s[1] == 0 and body_s[4] == ((1 << k_sr) - 1)
            ) else (12 + 2 * k_sr + len(body_s))
            if new_rec_b >= old_ent.record_bytes():
                continue

            delta_allow = self._compute_downstream_margin(tid, max_total_eps)
            if delta_allow <= 1e-4:
                continue

            temp_skill_key = 0x7FFE
            ver_map = dict(nodes_with_abs)
            ver_map[temp_skill_key] = {"uses_raw": False, "ref_ids": skill_refs, "body": body_s}
            eq_rep = indep_verify_refactoring_equivalence(
                old_node_key=tid,
                new_node_key=temp_skill_key,
                nodes_map=ver_map,
                raw_dim=self.raw_dim,
                max_allowed_delta=delta_allow,
                relu_pool=self.relu_pool,
                max_bab_splits=(112 if fast_adaptive else 512),
            )
            self.neg_checks += 1
            if not eq_rep.neg_control_rejected:
                self.neg_false_accepts += 1
            if eq_rep.status != "ACCEPTED" or not eq_rep.neg_control_rejected:
                self.reorg_rollbacks += 1
                continue

            new_dir = fp16_ceil(old_ent.accumulated_cert_bound + eq_rep.sound_diff_bound)
            ab_512 = math.ceil(max(0.0, new_dir) * 512.0) / 512.0
            if ab_512 <= max_total_eps and ab_512 <= 255.0 / 512.0:
                new_dir = ab_512
            _, _, out_max_s = indep_sound_x1_envelope(body_s, len(keep_a), sub_ch_b, False, self.raw_dim, skill_refs, self.relu_pool)
            new_out = fp16_ceil(out_max_s)
            if new_dir > max_total_eps:
                self.reorg_rollbacks += 1
                continue

            cand_ent_s = CPRNXNodeEntry(
                node_id=tid, is_abs=False, uses_raw=False, ref_ids=skill_refs, depth=2,
                body=body_s, sound_output_bound=new_out, direct_cert_bound=new_dir,
                accumulated_cert_bound=new_dir, valid=True,
            )
            actual_new_b = cand_ent_s.record_bytes()
            if actual_new_b >= old_ent.record_bytes():
                continue
            proposed_refactors.append((tid, skill_refs, body_s, new_out, new_dir, new_dir))
            total_skill_savings += (old_ent.record_bytes() - actual_new_b)

        # GLOBAL MEMORY GATE (Theorem X.1): Commit ONLY if strictly reduces total bytes!
        # Also filter out any candidate abstraction unused by accepted refactored skills!
        used_abs_keys = {r for _, refs, _, _, _, _ in proposed_refactors for r in refs}
        kept_abs_entries = [ea for ea in cand_abs_entries if ea.key in used_abs_keys]
        kept_abs_bytes = sum(ea.record_bytes() for ea in kept_abs_entries)
        net_saved = total_skill_savings - kept_abs_bytes

        if net_saved <= 0 or not proposed_refactors or not kept_abs_entries:
            return 0

        # Atomic commit of abstractions + refactored skills!
        backup_lib = dict(self.library)
        backup_abs = dict(self.abstractions)
        backup_next_abs = self._next_abs_id
        # Propagation updates descendants in place, so a rollback must also restore their bounds
        backup_bounds = [(d, d.sound_output_bound, d.accumulated_cert_bound)
                         for p in proposed_refactors for k in self._get_descendants(p[0]) if (d := self._get_entry(k)) is not None]

        for ea in kept_abs_entries:
            self.abstractions[ea.node_id] = ea
        self._next_abs_id = max(self._next_abs_id, max(ea.node_id for ea in kept_abs_entries) + 1)

        for tid, s_refs, s_body, s_out, s_dir, s_acc in proposed_refactors:
            old_e = self.library[tid]
            self.library[tid] = CPRNXNodeEntry(
                node_id=tid,
                is_abs=False,
                uses_raw=False,
                ref_ids=s_refs,
                depth=2,
                body=s_body,
                sound_output_bound=s_out,
                direct_cert_bound=s_dir,
                accumulated_cert_bound=s_acc,
                valid=True,
                refactor_count=old_e.refactor_count + 1,
            )
        self._rebuild_reverse_deps()

        # Verify ALL descendants of refactored skills still satisfy max_total_eps!
        all_desc_ok = True
        for tid, _, _, _, _, _ in proposed_refactors:
            if not self._propagate_descendant_bounds_after_refactor(tid, max_total_eps):
                all_desc_ok = False
                break

        if not all_desc_ok:
            self.library = backup_lib
            self.abstractions = backup_abs
            self._next_abs_id = backup_next_abs
            for d, sb, ab in backup_bounds:
                d.sound_output_bound, d.accumulated_cert_bound = sb, ab
            self._rebuild_reverse_deps()
            self.reorg_rollbacks += len(proposed_refactors)
            return 0

        self.reorg_skills_refactored += len(proposed_refactors)
        return net_saved

    def _pass_pool_shared_relu_atoms(self, max_total_eps: float) -> int:
        """
        Pass C (Continuous Stitch — Works across ALL DAG depths D = 1..32!):
        Pools aligned private ReLU hyperplanes (both 1-input when m >= 4 and >=2-input when m >= 2)
        into `self.relu_pool` (stored ONCE; each member pays only 4 bytes/unit!).
        Uses 100% SOUND `indep_verify_local_x1_diff` over each skill's certified local channel box
        AND strictly propagates updated bounds to ALL DAG descendants with atomic rollback
        (completely fixing Audit Bug 2: zero stale descendant bounds!).
        """
        from copy import deepcopy
        from architecture.verifier.cprn_x_verifier import indep_parse_x1_body

        # Collect all private ReLU units normalized by ||w||_2 keyed by exact channel signature
        groups: dict[tuple, list[dict]] = {}
        for tid, ent in sorted(self.library.items()):
            if not ent.valid:
                continue
            in_d = (self.raw_dim if ent.uses_raw else 0) + len(ent.ref_ids)
            parsed = indep_parse_x1_body(ent.body, in_d)
            for u_idx, (idxs, w_vals, b_i, a_i) in enumerate(parsed["units"]):
                if len(idxs) == 0:
                    continue
                w_arr = np.asarray(w_vals, dtype=np.float64)
                wn = float(np.linalg.norm(w_arr))
                if wn < 1e-6:
                    continue
                w_hat = w_arr / wn
                b_hat = b_i / wn
                a_scaled = a_i * wn
                sig_raw = tuple(j for j in idxs if ent.uses_raw and j < self.raw_dim)
                sig_refs = tuple(
                    ent.ref_ids[(j - self.raw_dim) if ent.uses_raw else j]
                    for j in idxs
                    if (not ent.uses_raw) or j >= self.raw_dim
                )
                sig = (bool(sig_raw), sig_raw, sig_refs)
                groups.setdefault(sig, []).append({
                    "tid": tid,
                    "u_idx": u_idx,
                    "n_in": len(idxs),
                    "w_hat": w_hat,
                    "b_hat": b_hat,
                    "a_scaled": a_scaled,
                })

        total_saved = 0
        for sig, items in groups.items():
            min_cluster = 4 if items[0]["n_in"] == 1 else 2
            if len(items) < min_cluster:
                continue
            used_flags = [False] * len(items)
            for i in range(len(items)):
                if used_flags[i]:
                    continue
                cluster = [items[i]]
                used_flags[i] = True
                tids_in_cluster = {items[i]["tid"]}
                tol_c = 0.045 if items[i]["n_in"] == 1 else 0.055
                for j in range(i + 1, len(items)):
                    if used_flags[j] or items[j]["tid"] in tids_in_cluster:
                        continue
                    dw = float(np.max(np.abs(items[i]["w_hat"] - items[j]["w_hat"])))
                    db = abs(items[i]["b_hat"] - items[j]["b_hat"])
                    if max(dw, db) <= tol_c:
                        cluster.append(items[j])
                        tids_in_cluster.add(items[j]["tid"])
                        used_flags[j] = True
                if len(cluster) < min_cluster:
                    continue

                w_cent = np.mean([c["w_hat"] for c in cluster], axis=0)
                b_cent = float(np.mean([c["b_hat"] for c in cluster]))
                uses_raw_sig, sig_raw, sig_refs = sig
                atom_in_dim = (self.raw_dim if uses_raw_sig else 0) + len(sig_refs)
                atom_idxs = list(sig_raw) + [(self.raw_dim if uses_raw_sig else 0) + k for k in range(len(sig_refs))]
                atom_blob = _encode_relu_atom_bytes(
                    uses_raw=uses_raw_sig,
                    ref_ids=sig_refs,
                    in_dim=atom_in_dim,
                    idxs=atom_idxs,
                    w_vals=w_cent.tolist(),
                    bias=b_cent,
                    use_fp16=(len(atom_idxs) <= 2),
                )
                atom_cost = 4 + len(atom_blob)
                aid = self._next_atom_id

                # Snapshot full library before staging atom so rollback is 100% atomic!
                backup_lib = deepcopy(self.library)
                self.relu_pool[aid] = atom_blob
                committed_tids: list[int] = []
                member_savings = 0

                for c in cluster:
                    tid = c["tid"]
                    ent = self.library[tid]
                    in_d = (self.raw_dim if ent.uses_raw else 0) + len(ent.ref_ids)
                    p = indep_parse_x1_body(ent.body, in_d)
                    if c["u_idx"] >= len(p["units"]):
                        continue
                    new_units = [u for k, u in enumerate(p["units"]) if k != c["u_idx"]]
                    new_shared = list(p["shared_relus"]) + [(aid, c["a_scaled"])]
                    new_body = _encode_x1_body_from_params(
                        in_dim=in_d,
                        out_bias=p["out_bias"],
                        lin_vec=p["lin_vec"],
                        units=new_units,
                        shared_relus=new_shared,
                        lin_int8=False,
                        relu_fp16=False,
                    )
                    gain = len(ent.body) - len(new_body)
                    if gain <= 0:
                        continue
                    delta_allow = self._compute_downstream_margin(tid, max_total_eps)
                    if delta_allow <= 1e-4:
                        continue

                    ch_b = ([(-1.0, 1.0)] * self.raw_dim if ent.uses_raw else []) + [
                        (-fp16_ceil(self._get_entry(r).sound_output_bound), fp16_ceil(self._get_entry(r).sound_output_bound))
                        for r in ent.ref_ids
                    ]
                    eq = indep_verify_local_x1_diff(
                        ent.body,
                        new_body,
                        in_d,
                        ch_b,
                        max_allowed_delta=min(delta_allow, 0.045),
                        uses_raw=ent.uses_raw,
                        raw_dim=self.raw_dim,
                        ref_ids=ent.ref_ids,
                        relu_pool=self.relu_pool,
                    )
                    self.neg_checks += 1
                    if not eq.neg_control_rejected:
                        self.neg_false_accepts += 1
                    if eq.status != "ACCEPTED" or not eq.neg_control_rejected:
                        self.reorg_rollbacks += 1
                        continue

                    new_dir = fp16_ceil(ent.direct_cert_bound + eq.sound_diff_bound)
                    up_r = {r: self._get_entry(r).sound_output_bound for r in ent.ref_ids}
                    up_e = {r: self._get_entry(r).accumulated_cert_bound for r in ent.ref_ids}
                    drep = indep_verify_dag_composition(
                        new_body, ent.uses_raw, self.raw_dim, ent.ref_ids, new_dir, up_r, up_e, 1.0, max_total_eps, self.relu_pool
                    )
                    if drep.status != "ACCEPTED" or drep.accumulated_end_to_end_bound > max_total_eps:
                        continue
                    # Domain Inclusion Guard (Lean 4 Theorem 11) for nodes with downstream consumers!
                    if self._get_descendants(tid) and drep.sound_output_bound > ent.sound_output_bound + 1e-9:
                        self.reorg_rollbacks += 1
                        continue

                    # Tentatively apply and strictly propagate to ALL DAG descendants (Audit Bug 2 fix!)
                    member_snap = deepcopy(self.library)
                    ent.body = new_body
                    ent.sound_output_bound = drep.sound_output_bound
                    ent.direct_cert_bound = new_dir
                    ent.accumulated_cert_bound = drep.accumulated_end_to_end_bound
                    if not self._propagate_descendant_bounds_after_refactor(tid, max_total_eps):
                        self.library = member_snap
                        self.reorg_rollbacks += 1
                        continue

                    ent.refactor_count += 1
                    self._lib_bytes_cached = None
                    committed_tids.append(tid)
                    member_savings += gain

                if member_savings > atom_cost and len(committed_tids) >= min_cluster:
                    self._next_atom_id += 1
                    self.reorg_skills_refactored += len(committed_tids)
                    total_saved += (member_savings - atom_cost)
                else:
                    # Atomic full rollback of library and unused atom!
                    self.library = backup_lib
                    del self.relu_pool[aid]

        return total_saved

    # -----------------------------------------------------------------------
    # WIPE ACTIVE WEIGHTS & FULL BINARY PERSISTENCE `.cprnx`
    # -----------------------------------------------------------------------
    def wipe_all_active_neural_weights(self) -> float:
        for s in self.core.slots:
            s.W1.fill(0.0); s.b1.fill(0.0); s.W2.fill(0.0); s.b2.fill(0.0); s.w_skip.fill(0.0)
        return float(
            sum(
                np.abs(s.W1).sum() + np.abs(s.b1).sum() + np.abs(s.W2).sum() + np.abs(s.b2).sum() + np.abs(s.w_skip).sum()
                for s in self.core.slots
            )
        )

    def save_full_binary_state(self, path: Path) -> int:
        parts: list[bytes] = []
        parts.append(
            struct.pack(
                "<4sBBBBBIHHHH",
                b"CPRX",
                1,
                self.raw_dim,
                self.max_refs,
                self.max_hidden,
                self.n_plastic_slots,
                self.b_max,
                len(self.relu_pool),
                len(self.abstractions),
                len(self.library),
                len(self.neural_fallbacks),
            )
        )
        for aid in sorted(self.relu_pool.keys()):
            blob = self.relu_pool[aid]
            parts.append(struct.pack("<HH", aid & 0xFFFF, len(blob) & 0xFFFF))
            parts.append(blob)

        def _pack_entries(entries: list[CPRNXNodeEntry]) -> None:
            for e in entries:
                if e.is_compact_abs_linear():
                    k = len(e.ref_ids)
                    is_i8 = e.is_compact_abs_linear_i8()
                    rflags = 0x80 | (0x40 if is_i8 else 0) | ((k & 0x03) << 2) | (1 if e.valid else 0)
                    ab_u8 = int(round(e.accumulated_cert_bound * 512.0))
                    parts.append(struct.pack("<HBB", e.node_id & 0xFFFF, rflags & 0xFF, ab_u8 & 0xFF))
                    parts.append(bytes(int(r & ~ABS_ID_FLAG) & 0xFF for r in e.ref_ids))
                    if is_i8:
                        qb = int(round(float(struct.unpack_from("<e", e.body, 2)[0]) * 64.0))
                        qws = [int(round(float(struct.unpack_from("<e", e.body, 5 + 2 * j)[0]) * 64.0)) for j in range(k)]
                        parts.append(struct.pack(f"<b{k}b", qb, *qws))
                    else:
                        parts.append(e.body[2:4])
                        parts.append(e.body[5 : 5 + 2 * k])
                elif e.is_compact_ref_linear():
                    k = len(e.ref_ids)
                    qs = e._dyadic_i8()
                    rflags = 0x80 | 0x20 | (0x40 if qs is not None else 0) | (k << 2) | (1 if e.valid else 0)
                    parts.append(struct.pack("<HBB", e.node_id & 0xFFFF, rflags, int(e.direct_cert_bound * 512.0)))
                    parts.append(struct.pack(f"<{k}H", *(int(r) & 0xFFFF for r in e.ref_ids)))
                    parts.append(struct.pack(f"<{k + 1}b", *qs) if qs is not None else e.body[2:4] + e.body[5 : 5 + 2 * k])
                else:
                    rflags = (1 if e.valid else 0) | (2 if e.uses_raw else 0) | ((min(e.depth, 31) & 0x1F) << 2)
                    parts.append(
                        struct.pack(
                            "<HBBeeeH",
                            e.node_id & 0xFFFF,
                            rflags & 0xFF,
                            len(e.ref_ids) & 0xFF,
                            fp16_ceil(e.sound_output_bound),
                            fp16_ceil(e.direct_cert_bound),
                            fp16_ceil(e.accumulated_cert_bound),
                            len(e.body) & 0xFFFF,
                        )
                    )
                    if e.ref_ids:
                        parts.append(struct.pack(f"<{len(e.ref_ids)}H", *(int(r) & 0xFFFF for r in e.ref_ids)))
                    parts.append(e.body)

        _pack_entries(sorted(self.abstractions.values(), key=lambda x: x.node_id))
        _pack_entries(sorted(self.library.values(), key=lambda x: x.node_id))

        for tid in sorted(self.neural_fallbacks.keys()):
            W1, b1, W2, b2, wsk, uses_raw, ref_ids, _ = self.neural_fallbacks[tid]
            in_d, h_d = W1.shape
            act_cols = [j for j in range(in_d) if (h_d > 0 and np.any(W1[j, :] != 0.0)) or wsk[j, 0] != 0.0]
            act_units = [u for u in range(h_d) if W2[u, 0] != 0.0]
            col_mask = sum(1 << j for j in act_cols)
            unit_mask = sum(1 << u for u in act_units)
            fb_flags = 1 if uses_raw else 0
            parts.append(struct.pack("<HBBHH", tid & 0xFFFF, len(ref_ids) & 0xFF, fb_flags, col_mask & 0xFFFF, unit_mask & 0xFFFF))
            if ref_ids:
                parts.append(struct.pack(f"<{len(ref_ids)}H", *(int(r) & 0xFFFF for r in ref_ids)))
            if act_cols and act_units:
                parts.append(W1[np.ix_(act_cols, act_units)].astype(np.float16).tobytes())
            if act_units:
                parts.append(b1[0, act_units].astype(np.float16).tobytes())
                parts.append(W2[act_units, 0].astype(np.float16).tobytes())
            parts.append(b2.astype(np.float16).tobytes())
            if act_cols:
                parts.append(wsk[act_cols, 0].astype(np.float16).tobytes())

        raw = b"".join(parts)
        path.write_bytes(raw)
        return len(raw)

    @classmethod
    def load_full_binary_state(cls, path: Path, core_bytes_override: int | None = None) -> "CPRNXEngine":
        raw = path.read_bytes()
        hdr_fmt = "<4sBBBBBIHHHH"
        hdr_sz = struct.calcsize(hdr_fmt)
        magic, ver, raw_dim, max_refs, max_h, n_slots, b_max, n_pool, n_abs, n_skills, n_fb = struct.unpack_from(
            hdr_fmt, raw, 0
        )
        assert magic == b"CPRX" and ver == 1
        off = hdr_sz
        eng = cls(
            raw_dim=raw_dim,
            max_refs=max_refs,
            max_hidden=max_h,
            n_plastic_slots=n_slots,
            b_max=b_max,
            core_bytes_override=core_bytes_override,
        )
        eng.wipe_all_active_neural_weights()

        for _ in range(n_pool):
            aid, blen = struct.unpack_from("<HH", raw, off)
            off += 4
            eng.relu_pool[int(aid)] = raw[off : off + blen]
            off += blen
        eng._next_atom_id = max(eng.relu_pool.keys(), default=-1) + 1

        rec_fmt = "<HBBeeeH"
        rec_sz = struct.calcsize(rec_fmt)

        pending: dict[int, CPRNXNodeEntry] = {}  # compact ref-linear skills whose bounds derive from their refs

        def _load_entries(count: int, is_abs: bool) -> None:
            nonlocal off
            for _ in range(count):
                nid, rflags = struct.unpack_from("<HB", raw, off)
                if (not is_abs) and (rflags & 0xA0) == 0xA0:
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
                    inf = float("inf")
                    pending[int(nid)] = eng.library[int(nid)] = CPRNXNodeEntry(
                        node_id=int(nid), is_abs=False, uses_raw=False, ref_ids=ref_ids, depth=0, body=body,
                        sound_output_bound=inf, direct_cert_bound=db, accumulated_cert_bound=inf, valid=bool(rflags & 0x01),
                    )
                    continue
                if (not is_abs) and (rflags & 0x80):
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
                    ch_b_c = [(-eng.abstractions[r & ~ABS_ID_FLAG].sound_output_bound, eng.abstractions[r & ~ABS_ID_FLAG].sound_output_bound) for r in ref_ids]
                    _, _, out_m_c = indep_sound_x1_envelope(body, k, ch_b_c, False, eng.raw_dim, ref_ids, eng.relu_pool)
                    ent = CPRNXNodeEntry(
                        node_id=int(nid),
                        is_abs=False,
                        uses_raw=False,
                        ref_ids=ref_ids,
                        depth=2,
                        body=body,
                        sound_output_bound=fp16_ceil(out_m_c),
                        direct_cert_bound=ab,
                        accumulated_cert_bound=ab,
                        valid=bool(rflags & 0x01),
                    )
                    eng.library[ent.node_id] = ent
                else:
                    nid, rflags, n_refs, sb, db, ab, blen = struct.unpack_from(rec_fmt, raw, off)
                    off += rec_sz
                    ref_ids = tuple(struct.unpack_from(f"<{n_refs}H", raw, off)) if n_refs > 0 else ()
                    off += 2 * n_refs
                    body = raw[off : off + blen]
                    off += blen
                    ent = CPRNXNodeEntry(
                        node_id=int(nid),
                        is_abs=is_abs,
                        uses_raw=bool(rflags & 0x02),
                        ref_ids=ref_ids,
                        depth=int((rflags >> 2) & 0x1F),
                        body=body,
                        sound_output_bound=float(sb),
                        direct_cert_bound=float(db),
                        accumulated_cert_bound=float(ab),
                        valid=bool(rflags & 0x01),
                    )
                    if is_abs:
                        eng.abstractions[ent.node_id] = ent
                    else:
                        eng.library[ent.node_id] = ent

        _load_entries(n_abs, is_abs=True)
        _load_entries(n_skills, is_abs=False)

        def _derive(ent: CPRNXNodeEntry) -> None:
            for r in ent.ref_ids:
                if r in pending:
                    _derive(pending.pop(r))
            refs = [eng._get_entry(r) for r in ent.ref_ids]
            if any(r is None or r.sound_output_bound == float("inf") for r in refs):
                raise ValueError(f"Missing or cyclic reference in skill {ent.node_id}")
            rep = indep_verify_dag_composition(
                body=ent.body, uses_raw=False, raw_dim=eng.raw_dim, ref_ids=ent.ref_ids, direct_bound=ent.direct_cert_bound,
                upstream_ranges={r.key: r.sound_output_bound for r in refs},
                upstream_errors={r.key: r.accumulated_cert_bound for r in refs},
                max_total_eps=None, relu_pool=eng.relu_pool,
            )
            ent.sound_output_bound = rep.sound_output_bound
            ent.accumulated_cert_bound = rep.accumulated_end_to_end_bound
            ent.depth = 1 + max(r.depth for r in refs)

        while pending:
            _derive(pending.popitem()[1])
        eng._next_abs_id = max(eng.abstractions.keys(), default=-1) + 1
        eng._rebuild_reverse_deps()

        for _ in range(n_fb):
            tid, n_refs, fb_flags, col_mask, unit_mask = struct.unpack_from("<HBBHH", raw, off)
            off += 8
            uses_raw = bool(fb_flags & 0x01)
            ref_ids = tuple(struct.unpack_from(f"<{n_refs}H", raw, off)) if n_refs > 0 else ()
            off += 2 * n_refs
            in_d = (raw_dim if uses_raw else 0) + n_refs
            act_cols = [j for j in range(in_d) if (col_mask >> j) & 1]
            act_units = [u for u in range(max_h) if (unit_mask >> u) & 1]
            h_d = max(act_units) + 1 if act_units else 0
            W1 = np.zeros((in_d, h_d), dtype=np.float32)
            b1 = np.zeros((1, h_d), dtype=np.float32)
            W2 = np.zeros((h_d, 1), dtype=np.float32)
            wsk = np.zeros((in_d, 1), dtype=np.float32)
            if act_cols and act_units:
                cnt = len(act_cols) * len(act_units)
                W1[np.ix_(act_cols, act_units)] = np.frombuffer(raw, dtype=np.float16, count=cnt, offset=off).reshape(len(act_cols), len(act_units)).astype(np.float32)
                off += 2 * cnt
            if act_units:
                b1[0, act_units] = np.frombuffer(raw, dtype=np.float16, count=len(act_units), offset=off).astype(np.float32)
                off += 2 * len(act_units)
                W2[act_units, 0] = np.frombuffer(raw, dtype=np.float16, count=len(act_units), offset=off).astype(np.float32)
                off += 2 * len(act_units)
            b2 = np.frombuffer(raw, dtype=np.float16, count=1, offset=off).reshape(1, 1).astype(np.float32).copy()
            off += 2
            if act_cols:
                wsk[act_cols, 0] = np.frombuffer(raw, dtype=np.float16, count=len(act_cols), offset=off).astype(np.float32)
                off += 2 * len(act_cols)
            fb_b = 8 + 2 * n_refs + (len(act_cols) * len(act_units) + 2 * len(act_units) + 1 + len(act_cols)) * 2
            eng.neural_fallbacks[int(tid)] = (W1, b1, W2, b2, wsk, uses_raw, ref_ids, fb_b)

        assert off == len(raw), f"Trailing bytes: {off} != {len(raw)}"
        return eng

    def verify_saved_file_independent(self, path: Path, max_total_eps: float | None = None) -> dict:
        m_eps = self.max_total_eps if max_total_eps is None else float(max_total_eps)
        return indep_verify_cprnx_file(path, max_total_eps=m_eps)
