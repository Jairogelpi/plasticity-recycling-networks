"""Certified merge of independently learned CPRN-X libraries (INV-46b).

relink   = greedy rival: keep some raw skills, rewrite the rest as certified linear combinations of them.
discover = Cycle 2: look for abstractions per cluster first, then run the same relink on what is left.
Both use the same clustering search, certifier, record formats and budget selection.
"""
from __future__ import annotations

import math

import numpy as np

from architecture.cprn_x_engine import CPRNXEngine, CPRNXNodeEntry, _encode_x1_body_from_params
from architecture.verifier.cprn_x_verifier import (
    fp16_ceil,
    indep_verify_dag_composition,
    indep_verify_refactoring_equivalence,
)

MIN_FIT_R2 = 0.96  # same bar as Cycle 2's own refactoring
CLUSTER_R2 = (0.96,)  # tightness of each discovery pass


def merge_libraries(engines: list[CPRNXEngine]) -> CPRNXEngine:
    """Union of certified skills (task ids are globally unique; agents run without Cycle 2, so no pools or abstractions)."""
    e0 = engines[0]
    out = CPRNXEngine(raw_dim=e0.raw_dim, max_refs=e0.max_refs, max_hidden=e0.max_hidden, n_plastic_slots=e0.n_plastic_slots,
                      b_max=2**31, enable_cycle2_reorg=True, max_total_eps=e0.max_total_eps, seed=e0.seed)
    for e in engines:
        if e.abstractions or e.relu_pool or out.library.keys() & e.library.keys():
            raise ValueError("merge needs disjoint task ids and libraries without abstractions or pooled atoms")
        for t, n in e.library.items():
            out.library[t] = CPRNXNodeEntry(**vars(n))
    out._rebuild_reverse_deps()
    return out


def _raw_keys(e: CPRNXEngine) -> list[int]:
    return [t for t, n in e.library.items() if n.valid and n.uses_raw and not n.ref_ids]


def _best_pair(G: np.ndarray, g: np.ndarray, var: float) -> tuple[float, tuple[int, ...]]:
    """Best 1- or 2-column least-squares fit from the centred Gram matrix. Returns (R2, columns)."""
    d = np.diag(G)
    one = g * g / d
    i = int(np.argmax(one))
    best = (float(one[i] / var), (i,))
    det = d[:, None] * d[None, :] - G * G
    ok = det > 1e-3 * d[:, None] * d[None, :]
    num = g[:, None] ** 2 * d[None, :] - 2.0 * g[:, None] * g[None, :] * G + g[None, :] ** 2 * d[:, None]
    two = np.where(ok, num / np.where(ok, det, 1.0), -1.0)
    a, b = np.unravel_index(int(np.argmax(two)), two.shape)
    r2 = float(two[a, b] / var)
    return (r2, (int(a), int(b))) if r2 > best[0] + 1e-3 else best


def _rewrite(e: CPRNXEngine, tid: int, refs: tuple[int, ...], evals: dict[int, np.ndarray], stats: dict) -> bool:
    """Rewrite tid as a certified linear combination of refs (int8 first, then FP16). Atomic."""
    old, eps = e.library[tid], e.max_total_eps
    A = np.column_stack([evals[r].ravel() for r in refs] + [np.ones(len(evals[tid]))]).astype(np.float64)
    th = np.linalg.lstsq(A, evals[tid].ravel().astype(np.float64), rcond=None)[0]
    allow = e._compute_downstream_margin(tid, eps)
    if allow <= 1e-4:
        stats["no_margin"] += 1
        return False
    q = np.round(th * 64.0)
    tries = ([q / 64.0] if np.all(np.abs(q) <= 127) and np.all(q[:-1] != 0) else []) + [th]
    ranges = {r: e._get_entry(r).sound_output_bound for r in refs}
    errs = {r: e._get_entry(r).accumulated_cert_bound for r in refs}
    for v in tries:
        body = _encode_x1_body_from_params(in_dim=len(refs), out_bias=float(v[-1]), lin_vec=[(j, float(v[j])) for j in range(len(refs))],
                                           units=[], lin_int8=False, relu_fp16=False)
        tmp = 0x7FFC
        rep = indep_verify_refactoring_equivalence(tid, tmp, e._build_nodes_map_for_verifier({tmp: {"uses_raw": False, "ref_ids": refs, "body": body}}),
                                                   e.raw_dim, allow, e.relu_pool, max_bab_splits=512)
        e.neg_checks += 1
        e.neg_false_accepts += int(not rep.neg_control_rejected)
        if rep.status != "ACCEPTED" or not rep.neg_control_rejected:
            stats["not_equivalent"] += 1
            continue
        direct = math.ceil(fp16_ceil(old.accumulated_cert_bound + rep.sound_diff_bound) * 512.0) / 512.0
        dag = indep_verify_dag_composition(body=body, uses_raw=False, raw_dim=e.raw_dim, ref_ids=refs, direct_bound=direct, upstream_ranges=ranges,
                                           upstream_errors=errs, raw_input_bound=1.0, max_total_eps=eps, relu_pool=e.relu_pool)
        if dag.status != "ACCEPTED" or dag.accumulated_end_to_end_bound > eps:
            stats["eps_overflow"] += 1
            continue
        new = CPRNXNodeEntry(node_id=tid, is_abs=False, uses_raw=False, ref_ids=refs, depth=1 + max(e._get_entry(r).depth for r in refs), body=body,
                             sound_output_bound=dag.sound_output_bound, direct_cert_bound=direct, accumulated_cert_bound=dag.accumulated_end_to_end_bound,
                             refactor_count=old.refactor_count + 1)
        if new.record_bytes() >= old.record_bytes():
            continue
        e.library[tid] = new
        e._rebuild_reverse_deps()
        if e._propagate_descendant_bounds_after_refactor(tid, eps):
            e.reorg_skills_refactored += 1
            return True
        e.library[tid] = old
        e._rebuild_reverse_deps()
        stats["descendants"] += 1
    return False


def relink(e: CPRNXEngine) -> dict:
    """Smallest programs first: each raw skill is rewritten over the kept nodes, or kept as raw if that cannot be certified."""
    stats = dict(no_fit=0, no_margin=0, not_equivalent=0, eps_overflow=0, descendants=0, rewritten=0)
    if not e.enable_neural_training:
        return stats
    todo = sorted(_raw_keys(e), key=lambda t: (e.library[t].record_bytes(), t))
    kept = [a.key for a in e.abstractions.values()]
    if not todo:
        return stats
    evals = e._eval_all_valid_nodes(e._probe_x, target_keys=kept + todo)
    cols = kept + todo
    Y = np.column_stack([evals[k].ravel() for k in cols]).astype(np.float64)
    Y -= Y.mean(axis=0)
    G = Y.T @ Y + 1e-9 * np.eye(len(cols))
    pos = {k: i for i, k in enumerate(cols)}
    for t in todo:
        i = pos[t]
        if kept and G[i, i] > 1e-6:
            K = [pos[k] for k in kept]
            r2, sel = _best_pair(G[np.ix_(K, K)], G[K, i], G[i, i])
            if r2 >= MIN_FIT_R2:
                if _rewrite(e, t, tuple(kept[s] for s in sel), evals, stats):
                    stats["rewritten"] += 1
                    continue
            else:
                stats["no_fit"] += 1
        kept.append(t)
    return stats


def _discover_pass(e: CPRNXEngine, cluster_r2: float) -> None:
    raw = _raw_keys(e)
    if len(raw) < 3:
        return
    evals = e._eval_all_valid_nodes(e._probe_x, target_keys=raw)
    Y = np.column_stack([evals[t].ravel() for t in raw]).astype(np.float64)
    Y -= Y.mean(axis=0)
    G = Y.T @ Y + 1e-9 * np.eye(len(raw))
    fits = []
    for i in range(len(raw)):
        o = [j for j in range(len(raw)) if j != i]
        r2, sel = _best_pair(G[np.ix_(o, o)], G[o, i], G[i, i])
        if r2 >= cluster_r2 and len(sel) == 2:
            fits.append((r2, tuple(o[s] for s in sel)))
    used: set[int] = set()
    for _, (a, b) in sorted(fits, reverse=True):
        if a in used or b in used:
            continue
        c = G[[a, b], :]
        r2 = np.einsum("ij,ik,kj->j", c, np.linalg.pinv(G[np.ix_([a, b], [a, b])]), c) / np.diag(G)
        cl = [j for j in range(len(raw)) if j not in used and r2[j] >= cluster_r2]
        if len(cl) >= 3:
            e.reorg_bytes_reclaimed_total += e._try_discover_subspace_on_subset([raw[j] for j in cl], evals, e.max_total_eps)
            used |= {j for j in cl if not e.library[raw[j]].uses_raw}


def discover(e: CPRNXEngine) -> dict:
    """Cycle 2 on a merged library: certified subspace discovery per cluster (one pass per tightness), then relink the rest."""
    n0 = e.reorg_skills_refactored
    if e.enable_neural_training:
        for r2 in CLUSTER_R2:
            _discover_pass(e, r2)
    disc = e.reorg_skills_refactored - n0
    return dict(relink(e), discovered=disc)


def select_within(e: CPRNXEngine, budget: int) -> CPRNXEngine:
    """Keep the skills that fit in budget: groups sharing the same roots, cheapest bytes per skill first, then single skills."""
    size = {n.key: n.record_bytes() for n in [*e.abstractions.values(), *e.library.values()]}

    def closure(k: int) -> frozenset:
        s = {k}
        for r in e._get_entry(k).ref_ids:
            s |= closure(r)
        return frozenset(s)

    clo = {t: closure(t) for t in e.library}
    groups: dict[frozenset, set[int]] = {}
    for t, c in clo.items():
        groups.setdefault(frozenset(k for k in c if not e._get_entry(k).ref_ids), set()).add(t)
    units = [frozenset().union(*(clo[t] for t in g)) for g in groups.values()]
    used, chosen = e.core_bytes + e.FILE_HDR_BYTES, set()
    for pool in (units, list(clo.values())):
        while pool:
            def rate(u):
                new = u - chosen
                n = sum(1 for k in new if k in e.library)
                return sum(size[k] for k in new) / n if n else math.inf
            pool = [u for u in pool if any(k in e.library for k in u - chosen) and used + sum(size[k] for k in u - chosen) <= budget]
            if pool:
                u = min(pool, key=rate)
                used += sum(size[k] for k in u - chosen)
                chosen |= u
    out = CPRNXEngine(raw_dim=e.raw_dim, max_refs=e.max_refs, max_hidden=e.max_hidden, n_plastic_slots=e.n_plastic_slots, b_max=budget,
                      max_total_eps=e.max_total_eps, seed=e.seed)
    out.library = {t: n for t, n in e.library.items() if t in chosen}
    out.abstractions = {a: n for a, n in e.abstractions.items() if n.key in chosen}
    out._rebuild_reverse_deps()
    return out
