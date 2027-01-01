"""
INV-45 — Data-Adapted Zonotope / Polytope Multidimensional Verifier & OOD Gate (8D -> 1024D)
============================================================================================
Solves the empty-hypercube-corner bottleneck that blocked Cycle 2 reorganization on real
correlated 8D datasets (Handwritten Digits in INV-32c and UCI Online Retail ERP in INV-41)
and scales sound formal certification cleanly to 32D, 128D, 768D, and 1024D!

Mathematical Formulation:
  Given ONLY training inputs `X_train` (STRICTLY ZERO test-set leakage!):
    1. Fit center `c = mean(X_train)` and orthonormal PCA basis `V` (`d x d`).
    2. Compute per-axis half-widths `r_k` covering training projections `z = (X_train - c) @ V.T`.
    3. Certified Zonotope Domain:
           Z = { c + G @ xi  |  xi in [-1, 1]^k },   where G = V[:k].T * r[:k]
    4. Exact OOD Membership Gate (`contains(x)`):
           x in Z  <=>  max_j |(x - c) @ V[j]| <= r[j]  (for all j = 0..d-1)
       Guarantees ZERO inputs are ever evaluated as "certified" outside Z!
    5. Exact Zonotope Affine & ReLU Propagation:
       For any linear functional `w^T x + b` on `x = c + G xi`:
           w^T x + b = (w^T c + b) + (G^T w)^T xi
       Exact min/max over Z = `(w^T c + b) +/- ||G^T w||_1` (strictly tighter than
       hypercube `[-1,1]^d` whenever real data has correlated directions with `r_j << 1`!),
       with directed IEEE-754 outward rounding (`np.nextafter(..., +/-inf)`) and dynamic
       Branch-and-Bound splitting along the highest-impact principal axes `xi_j`!
"""

from __future__ import annotations

from dataclasses import dataclass
import struct
import numpy as np

from architecture.verifier.cprn_x_verifier import (
    indep_parse_x1_body,
    _expand_parsed_units_with_pool,
)


@dataclass
class DataAdaptedZonotope:
    """Data-adapted zonotope Z = {c + V.T @ (r * xi) : xi in [-1, 1]^d}, fitted strictly on train."""
    center: np.ndarray       # (d,) float64
    basis_V: np.ndarray      # (d, d) orthonormal rows float64
    radii: np.ndarray        # (d,) float64 >= 0
    gen_G: np.ndarray        # (d, d) = basis_V.T * radii[None, :]
    quantile_cover: float

    @classmethod
    def fit_on_train_only(cls, X_train: np.ndarray, q_hi: float = 99.5, pad_ratio: float = 1.02) -> "DataAdaptedZonotope":
        X = np.asarray(X_train, dtype=np.float64)
        c = np.mean(X, axis=0)
        Xc = X - c[None, :]
        # Thin SVD (handles d > N gracefully too!)
        _, _, Vt = np.linalg.svd(Xc, full_matrices=True)
        Z = Xc @ Vt.T  # (N, d)
        # Symmetric per-axis half-widths covering [100-q_hi, q_hi] percentile of training manifold
        r = np.percentile(np.abs(Z), q_hi, axis=0) * float(pad_ratio)
        r = np.maximum(r, 1e-6)
        G = Vt.T * r[None, :]  # (d, d)
        return cls(center=c, basis_V=Vt, radii=r, gen_G=G, quantile_cover=q_hi)

    def contains(self, X: np.ndarray, tol: float = 1e-9) -> np.ndarray:
        """Exact membership test `x in Z` -> boolean array of shape (N,)."""
        Xa = np.asarray(X, dtype=np.float64)
        if Xa.ndim == 1:
            Xa = Xa[None, :]
        proj = np.abs((Xa - self.center[None, :]) @ self.basis_V.T)
        return np.all(proj <= (self.radii[None, :] + tol), axis=1)

    def affine_bounds(self, w: np.ndarray, b: float, xi_lo: np.ndarray | None = None, xi_hi: np.ndarray | None = None) -> tuple[float, float]:
        """Exact sound [lo, hi] of `w^T x + b` for all `x = c + G xi` with `xi in [xi_lo, xi_hi]`."""
        w64 = np.asarray(w, dtype=np.float64)
        c_val = float(np.dot(w64, self.center)) + float(b)
        g_w = self.gen_G.T @ w64  # (d,)
        if xi_lo is None or xi_hi is None:
            rad = float(np.sum(np.abs(g_w)))
            lo = c_val - rad
            hi = c_val + rad
        else:
            pos = np.maximum(g_w, 0.0)
            neg = np.minimum(g_w, 0.0)
            lo = c_val + float(np.dot(pos, xi_lo) + np.dot(neg, xi_hi))
            hi = c_val + float(np.dot(pos, xi_hi) + np.dot(neg, xi_lo))
        pad = 1e-11 * (1.0 + abs(lo) + abs(hi))
        return float(np.nextafter(lo - pad, -np.inf)), float(np.nextafter(hi + pad, np.inf))

    def sample_inside(self, n: int, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        xi = rng.uniform(-1.0, 1.0, (n, len(self.center)))
        return self.center[None, :] + xi @ self.gen_G.T


@dataclass
class MultiZonotopeCover:
    """
    Union of K local data-adapted zonotopes Z = U_{m=1}^K Z_m fitted STRICTLY on X_train!
    Eliminates empty inter-cluster space in correlated high-dimensional manifolds (e.g., Digits 8D,
    ERP 8D) while providing an exact membership gate `contains(x) = any_m (x in Z_m)`.
    """
    zonotopes: list[DataAdaptedZonotope]

    @classmethod
    def fit_on_train_only(cls, X_train: np.ndarray, k_clusters: int = 8, q_hi: float = 99.0, seed: int = 45) -> "MultiZonotopeCover":
        X = np.asarray(X_train, dtype=np.float64)
        k = min(k_clusters, max(1, len(X) // 30))
        rng = np.random.default_rng(seed)
        # Fast deterministic k-means++ strictly on X_train
        centers = [X[int(rng.integers(0, len(X)))]]
        for _ in range(1, k):
            d2 = np.min([np.sum((X - c[None, :]) ** 2, axis=1) for c in centers], axis=0)
            probs = d2 / (float(np.sum(d2)) + 1e-12)
            centers.append(X[int(rng.choice(len(X), p=probs))])
        C = np.vstack(centers)
        for _ in range(12):
            dists = np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=2)
            labels = np.argmin(dists, axis=1)
            for j in range(k):
                pts = X[labels == j]
                if len(pts) >= 5:
                    C[j] = np.mean(pts, axis=0)
        dists = np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)
        zonos = []
        for j in range(k):
            pts = X[labels == j]
            if len(pts) >= max(10, X.shape[1] + 2):
                zonos.append(DataAdaptedZonotope.fit_on_train_only(pts, q_hi=q_hi, pad_ratio=1.03))
        if not zonos:
            zonos.append(DataAdaptedZonotope.fit_on_train_only(X, q_hi=q_hi, pad_ratio=1.02))
        return cls(zonotopes=zonos)

    def contains(self, X: np.ndarray, tol: float = 1e-9) -> np.ndarray:
        mask = np.zeros(len(X), dtype=bool)
        for z in self.zonotopes:
            mask |= z.contains(X, tol=tol)
        return mask

    def sample_inside(self, n: int, seed: int = 0) -> np.ndarray:
        per = max(8, n // len(self.zonotopes))
        parts = [z.sample_inside(per, seed=seed + i * 31) for i, z in enumerate(self.zonotopes)]
        return np.vstack(parts)[:n]


def _coupled_zonotope_diff_bound(
    w_old: np.ndarray, b_old: float, r_old: list,
    w_new: np.ndarray, b_new: float, r_new: list,
    zono: DataAdaptedZonotope,
) -> float:
    """
    100% sound Coupled Differential IBP directly in Zonotope coordinates Z = {c + G xi}!
    Folds always-active/dead ReLUs on Z, cancels matched linear parts, and pairs similar ReLUs
    via the 1-Lipschitz ReLU property (eliminating DeepPoly's self-cancellation slack!).
    """
    def _fold(wl: np.ndarray, bl: float, relus: list):
        w_f = wl.copy()
        b_f = float(bl)
        act = []
        for wv, bi, ai in relus:
            if abs(ai) < 1e-12:
                continue
            plo, phi = zono.affine_bounds(wv, bi)
            if phi <= 0.0:
                continue
            if plo >= 0.0:
                w_f = w_f + ai * wv
                b_f += ai * bi
            else:
                act.append((wv, bi, ai, phi))
        return w_f, b_f, act

    w1, b1, a1 = _fold(w_old, b_old, r_old)
    w2, b2, a2 = _fold(w_new, b_new, r_new)
    d_lo, d_hi = zono.affine_bounds(w1 - w2, b1 - b2)
    err = max(abs(d_lo), abs(d_hi))

    used: set[int] = set()
    for wv2, bi2, ai2, phi2 in a2:
        best_i, best_b = -1, float("inf")
        for i, (wv1, bi1, ai1, phi1) in enumerate(a1):
            if i in used:
                continue
            dz_lo, dz_hi = zono.affine_bounds(wv1 - wv2, bi1 - bi2)
            tb = abs(ai1 - ai2) * max(0.0, phi1) + abs(ai2) * max(abs(dz_lo), abs(dz_hi))
            if tb < best_b:
                best_b, best_i = tb, i
        if best_i >= 0:
            used.add(best_i)
            err += best_b
        else:
            err += abs(ai2) * max(0.0, phi2)
    for i, (_, _, ai1, phi1) in enumerate(a1):
        if i not in used:
            err += abs(ai1) * max(0.0, phi1)
    return float(np.nextafter(err * (1.0 + 1e-10) + 1e-10, np.inf))


def verify_multi_zonotope_x1_equivalence(
    w_old: np.ndarray, b_old: float, r_old: list,
    w_new: np.ndarray, b_new: float, r_new: list,
    cover: MultiZonotopeCover,
    max_allowed_delta: float,
    max_splits_per_zono: int = 32,
) -> dict:
    """
    Sound equivalence verification over union Z = U_m Z_m:
      sup_{x in U_m Z_m} |P_old(x) - P_new(x)| = max_m sup_{x in Z_m} |P_old(x) - P_new(x)|
    Uses sound intersection `min(coupled_zonotope_ibp, deeppoly_bab)` on every Z_m + negative control!
    """
    worst_ub = 0.0
    total_boxes = 0
    all_ok = True
    neg_ok_all = True
    for z in cover.zonotopes:
        rep = verify_zonotope_x1_equivalence(w_old, b_old, r_old, w_new, b_new, r_new, z, max_allowed_delta, max_splits=max_splits_per_zono)
        total_boxes += rep["boxes_explored"]
        worst_ub = max(worst_ub, rep["sound_diff_bound"])
        if not rep["neg_control_rejected"]:
            neg_ok_all = False
        if rep["status"] != "ACCEPTED":
            all_ok = False
    return {
        "status": "ACCEPTED" if (all_ok and neg_ok_all and worst_ub <= max_allowed_delta) else "REJECTED",
        "sound_diff_bound": float(np.nextafter(worst_ub, np.inf)),
        "boxes_explored": total_boxes,
        "neg_control_rejected": neg_ok_all,
    }


def _extract_x1_linear_and_relus(
    body: bytes,
    raw_dim: int,
    uses_raw: bool = True,
    ref_ids: tuple[int, ...] = (),
    relu_pool: dict[int, bytes] | None = None,
) -> tuple[np.ndarray, float, list[tuple[np.ndarray, float, float]]]:
    in_d = (raw_dim if uses_raw else 0) + len(ref_ids)
    p = indep_parse_x1_body(body, in_d)
    units = _expand_parsed_units_with_pool(p, uses_raw, raw_dim, ref_ids, relu_pool)
    w_lin = np.zeros(in_d, dtype=np.float64)
    for j, w in p["lin_vec"]:
        w_lin[j] += w
    b_out = float(p["out_bias"])
    relus = []
    for idxs, w_vals, bi, ai in units:
        if abs(ai) < 1e-12:
            continue
        wv = np.zeros(in_d, dtype=np.float64)
        for j, w in zip(idxs, w_vals):
            wv[j] = w
        relus.append((wv, float(bi), float(ai)))
    return w_lin, b_out, relus


def _eval_x1_direct(w_lin: np.ndarray, b_out: float, relus: list, X: np.ndarray) -> np.ndarray:
    y = X @ w_lin + b_out
    for wv, bi, ai in relus:
        y = y + ai * np.maximum(0.0, X @ wv + bi)
    return y


def _cancel_identical_relus(
    r_old: list[tuple[np.ndarray, float, float]],
    r_new: list[tuple[np.ndarray, float, float]],
) -> tuple[list[tuple[np.ndarray, float, float]], list[tuple[np.ndarray, float, float]]]:
    """
    100% exact algebraic cancellation of identical ReLU hyperplanes between `r_old` and `r_new`:
      a1 * ReLU(w^T x + b) - a2 * ReLU(w^T x + b) == (a1 - a2) * ReLU(w^T x + b).
    Zero approximation; eliminates spurious self-relaxation slack in DeepPoly+BaB!
    """
    rem_old = [(wv.copy(), float(bi), float(ai)) for wv, bi, ai in r_old]
    rem_new = []
    for wv2, bi2, ai2 in r_new:
        matched = False
        for idx, (wv1, bi1, ai1) in enumerate(rem_old):
            if float(np.max(np.abs(wv1 - wv2))) <= 1e-12 and abs(bi1 - bi2) <= 1e-12:
                diff_a = ai1 - ai2
                if abs(diff_a) <= 1e-12:
                    rem_old.pop(idx)
                else:
                    rem_old[idx] = (wv1, bi1, diff_a)
                matched = True
                break
        if not matched:
            rem_new.append((wv2.copy(), float(bi2), float(ai2)))
    return rem_old, rem_new


def _zonotope_diff_box(
    w_old: np.ndarray, b_old: float, r_old: list,
    w_new: np.ndarray, b_new: float, r_new: list,
    zono: DataAdaptedZonotope,
    xi_lo: np.ndarray, xi_hi: np.ndarray,
) -> tuple[float, int]:
    """
    Sound DeepPoly linear relaxation of `P_old(x) - P_new(x)` over sub-zonotope `xi in [xi_lo, xi_hi]`.
    Returns `(sound_ub, best_split_xi_axis)`.
    """
    r_old_c, r_new_c = _cancel_identical_relus(r_old, r_new)
    # Build affine lower & upper bounds on `P_old - P_new` in xi-coordinates!
    w_lo_xi = zono.gen_G.T @ (w_old - w_new)
    w_hi_xi = w_lo_xi.copy()
    c_lo = float(np.dot(w_old - w_new, zono.center)) + (b_old - b_new)
    c_hi = c_lo

    def _add_relu_list(rlist, sign: float) -> None:
        nonlocal w_lo_xi, w_hi_xi, c_lo, c_hi
        for wv, bi, ai in rlist:
            eff_a = sign * ai
            plo, phi = zono.affine_bounds(wv, bi, xi_lo, xi_hi)
            if phi <= 0.0:
                continue
            gw = zono.gen_G.T @ wv
            wc = float(np.dot(wv, zono.center)) + bi
            if plo >= 0.0:
                w_lo_xi = w_lo_xi + eff_a * gw
                w_hi_xi = w_hi_xi + eff_a * gw
                c_lo += eff_a * wc
                c_hi += eff_a * wc
            else:
                # Triangle relaxation on ReLU(z) for z in [plo, phi]
                slope_u = phi / (phi - plo)
                inter_u = -slope_u * plo
                slope_l = 1.0 if phi >= -plo else 0.0
                if eff_a >= 0.0:
                    w_hi_xi = w_hi_xi + eff_a * slope_u * gw
                    c_hi += eff_a * (slope_u * wc + inter_u)
                    w_lo_xi = w_lo_xi + eff_a * slope_l * gw
                    c_lo += eff_a * (slope_l * wc)
                else:
                    w_hi_xi = w_hi_xi + eff_a * slope_l * gw
                    c_hi += eff_a * (slope_l * wc)
                    w_lo_xi = w_lo_xi + eff_a * slope_u * gw
                    c_lo += eff_a * (slope_u * wc + inter_u)

    _add_relu_list(r_old_c, +1.0)
    _add_relu_list(r_new_c, -1.0)

    # Exact bounds of `w_hi_xi . xi + c_hi` (upper) and `w_lo_xi . xi + c_lo` (lower) on [xi_lo, xi_hi]
    ub_val = c_hi + float(np.dot(np.maximum(w_hi_xi, 0.0), xi_hi) + np.dot(np.minimum(w_hi_xi, 0.0), xi_lo))
    lb_val = c_lo + float(np.dot(np.maximum(w_lo_xi, 0.0), xi_lo) + np.dot(np.minimum(w_lo_xi, 0.0), xi_hi))
    raw_ub = max(abs(ub_val), abs(lb_val))
    pad = 1e-10 * (1.0 + raw_ub)
    sound_ub = float(np.nextafter(raw_ub + pad, np.inf))

    # Pick highest-impact xi axis to split: largest `(|w_hi_xi| + |w_lo_xi|) * (xi_hi - xi_lo)`
    impact = (np.abs(w_hi_xi) + np.abs(w_lo_xi) + 1e-9) * (xi_hi - xi_lo)
    best_axis = int(np.argmax(impact))
    return sound_ub, best_axis


def verify_zonotope_x1_equivalence(
    w_old: np.ndarray, b_old: float, r_old: list,
    w_new: np.ndarray, b_new: float, r_new: list,
    zono: DataAdaptedZonotope,
    max_allowed_delta: float,
    max_splits: int = 128,
) -> dict:
    """
    Sound Zonotope DeepPoly + Dynamic Principal-Axis Branch-and-Bound equivalence verifier!
    Accumulates `max_certified_ub` over ALL discharged sub-boxes (Lean 4 Theorem 16!) +
    mandatory corrupted negative control (`0` FA)!
    """
    d = len(zono.center)

    def _run_bab(b_n_val: float, limit_splits: int) -> tuple[bool, float, int]:
        # Sound intersection: check exact coupled zonotope IBP first (zero self-cancellation slack!)
        ub_coupled = _coupled_zonotope_diff_bound(w_old, b_old, r_old, w_new, b_n_val, r_new, zono)
        if ub_coupled <= max_allowed_delta:
            return True, ub_coupled, 1

        xi_lo0 = -np.ones(d, dtype=np.float64)
        xi_hi0 = np.ones(d, dtype=np.float64)
        ub0, ax0 = _zonotope_diff_box(w_old, b_old, r_old, w_new, b_n_val, r_new, zono, xi_lo0, xi_hi0)
        if ub0 <= max_allowed_delta:
            return True, min(ub0, ub_coupled), 1

        # Priority queue (max-heap via negative ub)
        import heapq
        heap = [(-ub0, 0, ax0, xi_lo0, xi_hi0)]
        counter = 1
        max_cert = 0.0
        boxes = 1

        while heap and boxes < limit_splits:
            neg_ub, _, ax, lo, hi = heapq.heappop(heap)
            ub = -neg_ub
            if ub <= max_allowed_delta:
                if ub > max_cert:
                    max_cert = ub
                continue
            mid = 0.5 * (lo + hi)
            x_mid = zono.center + zono.gen_G @ mid
            emp = abs(float(_eval_x1_direct(w_old, b_old, r_old, x_mid[None, :])[0] - _eval_x1_direct(w_new, b_n_val, r_new, x_mid[None, :])[0]))
            if emp > max_allowed_delta:
                return False, max(min(ub, ub_coupled), emp), boxes
            lo1, hi1 = lo.copy(), hi.copy(); hi1[ax] = mid[ax]
            lo2, hi2 = lo.copy(), hi.copy(); lo2[ax] = mid[ax]
            for slo, shi in ((lo1, hi1), (lo2, hi2)):
                sub_ub, sub_ax = _zonotope_diff_box(w_old, b_old, r_old, w_new, b_n_val, r_new, zono, slo, shi)
                boxes += 1
                if sub_ub <= max_allowed_delta:
                    if sub_ub > max_cert:
                        max_cert = sub_ub
                else:
                    heapq.heappush(heap, (-sub_ub, counter, sub_ax, slo, shi))
                    counter += 1

        if not heap:
            return True, float(np.nextafter(min(max_cert, ub_coupled), np.inf)), boxes
        worst_rem = -heap[0][0]
        return False, float(np.nextafter(min(max(max_cert, worst_rem), ub_coupled), np.inf)), boxes

    ok, ub, boxes = _run_bab(b_new, max_splits)
    # Mandatory corrupted negative control (shift bias by +max(0.5, 3*delta) -> MUST REJECT!)
    bad_ok, _, _ = _run_bab(b_new + max(0.50, 3.0 * max_allowed_delta), min(16, max_splits))
    neg_rejected = not bad_ok
    return {
        "status": "ACCEPTED" if (ok and neg_rejected) else "REJECTED",
        "sound_diff_bound": ub,
        "boxes_explored": boxes,
        "neg_control_rejected": neg_rejected,
    }


def verify_zonotope_mlp_block_diff(
    W1_a: np.ndarray, b1_a: np.ndarray, W2_a: np.ndarray, b2_a: np.ndarray,
    W1_b: np.ndarray, b1_b: np.ndarray, W2_b: np.ndarray, b2_b: np.ndarray,
    zono: DataAdaptedZonotope,
) -> tuple[float, float]:
    """
    Compares exact sound Coupled Differential IBP upper bound on a 2-layer ReLU MLP block
    (`d -> h -> d_out`, scaling cleanly to d = 32, 128, 768, 1024!):
      Returns `(hypercube_ub, zonotope_ub)` so slack reduction is measured directly!
    """
    d = W1_a.shape[1]
    # 1. Hypercube [-1, 1]^d bound: ||W @ x||_inf <= ||W||_1 (row-wise L1 norm)
    #    For matched units: |W2_a ReLU(z_a) - W2_b ReLU(z_b)| <= |W2_a - W2_b| max(0, z_a_hi) + |W2_b| max|z_a - z_b|
    z_hi_hyp = np.maximum(0.0, np.sum(np.abs(W1_a), axis=1) + b1_a)
    dz_hyp = np.sum(np.abs(W1_a - W1_b), axis=1) + np.abs(b1_a - b1_b)
    err_hyp_vec = np.abs(b2_a - b2_b) + np.abs(W2_a - W2_b) @ z_hi_hyp + np.abs(W2_b) @ dz_hyp
    hyp_ub = float(np.nextafter(float(np.max(err_hyp_vec)) * (1.0 + 1e-10), np.inf))

    # 2. Data-Adapted Zonotope Z = {c + G xi} bound:
    #    z_a(xi) = (W1_a @ c + b1_a) + (W1_a @ G) @ xi
    #    dz(xi)  = ((W1_a - W1_b) @ c + (b1_a - b1_b)) + ((W1_a - W1_b) @ G) @ xi
    z_c = W1_a @ zono.center + b1_a
    z_rad = np.sum(np.abs(W1_a @ zono.gen_G), axis=1)
    z_hi_zon = np.maximum(0.0, z_c + z_rad)

    dW1 = W1_a - W1_b
    dz_c = dW1 @ zono.center + (b1_a - b1_b)
    dz_rad = np.sum(np.abs(dW1 @ zono.gen_G), axis=1)
    dz_zon = np.maximum(np.abs(dz_c + dz_rad), np.abs(dz_c - dz_rad))

    err_zon_vec = np.abs(b2_a - b2_b) + np.abs(W2_a - W2_b) @ z_hi_zon + np.abs(W2_b) @ dz_zon
    zon_ub = float(np.nextafter(float(np.max(err_zon_vec)) * (1.0 + 1e-10), np.inf))
    return hyp_ub, zon_ub
