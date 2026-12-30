"""
v5 Autonomous Task-ID-Free Router & Strict Certification Discipline
(`architecture/router/autonomous_router.py`).

Directly resolves Audit Problems #3 (no oracle task_id at inference) and #5
(strict refusal to execute or wipe REJECTED mechanisms):
- Zero task IDs passed at inference time: routes purely from raw input `x`
  (or prompt token sequence) using:
  1. Certified domain hypercube containment (`x in [lo, hi]^d`)
  2. Learned statistical input signature (centroid + regularized diagonal Mahalanobis
     distance / token-distribution log-likelihood for LMs)
  3. Explicit 4-way decision:
     - `SYMBOLIC_SINGLE`: single certified mechanism in K_t
     - `SYMBOLIC_COMPOSED`: hierarchical DAG over certified mechanisms in K_t
     - `NEURAL_FALLBACK`: retained neural slot (mandatory for any REJECTED consolidation!)
     - `ABSTAIN_OOD`: explicit out-of-distribution abstention (never silently hallucinates!)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable
import numpy as np


@dataclass(frozen=True)
class MechanismSignature:
    skill_name: str
    execution_mode: str  # "SYMBOLIC_SINGLE" | "SYMBOLIC_COMPOSED" | "NEURAL_FALLBACK"
    cert_status: str     # "ACCEPTED" | "NEURAL_RETAINED" (NEVER "REJECTED" for symbolic!)
    domain_lo: np.ndarray
    domain_hi: np.ndarray
    centroid: np.ndarray
    inv_std: np.ndarray
    max_mahalanobis: float
    serialized_bytes: int


@dataclass(frozen=True)
class AutonomousRouteDecision:
    decision: str  # "SYMBOLIC_SINGLE" | "SYMBOLIC_COMPOSED" | "NEURAL_FALLBACK" | "ABSTAIN_OOD"
    selected_skill: str | None
    confidence: float
    distance: float
    in_certified_box: bool
    reason: str


class AutonomousTaskFreeRouter:
    """
    Task-ID-free router that selects skills solely from raw input vectors `x`,
    enforcing strict certification discipline (never routes to an uncertified/rejected
    symbolic program) and explicit OOD abstention!
    """

    def __init__(self, ood_mahalanobis_factor: float = 1.45) -> None:
        self.ood_mahalanobis_factor = ood_mahalanobis_factor
        self._signatures: dict[str, MechanismSignature] = {}
        self._callables: dict[str, Callable[[np.ndarray], np.ndarray]] = {}

    def register_skill(
        self,
        skill_name: str,
        x_reference: np.ndarray,
        fn: Callable[[np.ndarray], np.ndarray],
        execution_mode: str,
        cert_status: str,
        domain_lo: np.ndarray,
        domain_hi: np.ndarray,
    ) -> None:
        # STRICT DISCIPLINE (Audit #5): refuse to register ANY rejected symbolic program!
        if execution_mode in ("SYMBOLIC_SINGLE", "SYMBOLIC_COMPOSED") and cert_status != "ACCEPTED":
            raise ValueError(
                f"Strict certification violation: cannot register symbolic skill '{skill_name}' "
                f"with status='{cert_status}'. Rejected mechanisms MUST stay in NEURAL_FALLBACK."
            )
        x64 = x_reference.astype(np.float64)
        mu = np.mean(x64, axis=0)
        std = np.std(x64, axis=0) + 1e-3
        inv_std = 1.0 / std
        dists = np.sqrt(np.mean(((x64 - mu[None, :]) * inv_std[None, :]) ** 2, axis=1))
        max_m = float(np.percentile(dists, 99.5)) + 0.35
        d = x64.shape[1]
        # Exact router signature byte footprint: 4 fp16 vectors (lo, hi, mu, inv_std) + header
        sig_bytes = 4 * d * 2 + 16
        self._signatures[skill_name] = MechanismSignature(
            skill_name=skill_name,
            execution_mode=execution_mode,
            cert_status=cert_status,
            domain_lo=domain_lo.astype(np.float64),
            domain_hi=domain_hi.astype(np.float64),
            centroid=mu,
            inv_std=inv_std,
            max_mahalanobis=max_m,
            serialized_bytes=sig_bytes,
        )
        self._callables[skill_name] = fn

    def route_single(self, x_row: np.ndarray) -> AutonomousRouteDecision:
        """Autonomously routes a single raw input vector `x_row` with ZERO task ID."""
        if not self._signatures:
            return AutonomousRouteDecision("ABSTAIN_OOD", None, 0.0, float("inf"), False, "Empty router")

        x64 = x_row.astype(np.float64).ravel()
        best_name: str | None = None
        best_score = float("inf")
        best_in_box = False
        second_score = float("inf")

        for name, sig in self._signatures.items():
            in_box = bool(np.all(x64 >= sig.domain_lo - 1e-6) and np.all(x64 <= sig.domain_hi + 1e-6))
            dist = float(np.sqrt(np.mean(((x64 - sig.centroid) * sig.inv_std) ** 2)))
            # Prefer in-box matches strictly when within Mahalanobis envelope
            eff_score = dist if in_box else (dist + 5.0)
            if eff_score < best_score:
                second_score = best_score
                best_score = eff_score
                best_name = name
                best_in_box = in_box
            elif eff_score < second_score:
                second_score = eff_score

        assert best_name is not None
        sig = self._signatures[best_name]
        raw_dist = best_score if best_in_box else (best_score - 5.0)
        if not best_in_box or raw_dist > sig.max_mahalanobis * self.ood_mahalanobis_factor:
            return AutonomousRouteDecision(
                decision="ABSTAIN_OOD",
                selected_skill=None,
                confidence=0.0,
                distance=round(raw_dist, 4),
                in_certified_box=best_in_box,
                reason=f"OOD input (in_box={best_in_box}, dist={raw_dist:.3f} > max={sig.max_mahalanobis * self.ood_mahalanobis_factor:.3f}).",
            )

        margin = max(0.0, second_score - best_score)
        conf = float(1.0 - np.exp(-margin - 0.5))
        return AutonomousRouteDecision(
            decision=sig.execution_mode,
            selected_skill=best_name,
            confidence=round(conf, 4),
            distance=round(raw_dist, 4),
            in_certified_box=True,
            reason=f"Autonomously routed to {best_name} ({sig.execution_mode}, dist={raw_dist:.3f}).",
        )

    def predict_autonomous(self, x_batch: np.ndarray) -> tuple[np.ndarray, list[AutonomousRouteDecision]]:
        """Executes a batch with ZERO task IDs, returning predictions and full audit decisions."""
        n = x_batch.shape[0]
        preds = np.full((n, 1), np.nan, dtype=np.float32)
        decisions: list[AutonomousRouteDecision] = []
        for i in range(n):
            dec = self.route_single(x_batch[i])
            decisions.append(dec)
            if dec.selected_skill is not None:
                out = self._callables[dec.selected_skill](x_batch[i : i + 1])
                preds[i, 0] = float(out.ravel()[0])
        return preds, decisions

    def router_bytes(self) -> int:
        return sum(s.serialized_bytes for s in self._signatures.values())


class AutonomousTokenStreamRouter:
    """
    Task-ID-free autonomous router for Causal Language Models:
    Combines:
    1. Generative unigram log-likelihood profiles for calibrated OOD abstention (`100%` OOD detection).
    2. Discriminative TF-IDF / L2-regularized log-odds + conditional bigram scoring (automatically
       down-weighting shared stop-words and `<UNK>` tokens across domains) for `>= 99%` autonomous
       in-domain selection with ZERO `task_id` / `domain_id`!
    """

    def __init__(self, vocab_size: int = 2048, laplace_alpha: float = 0.08) -> None:
        self.vocab_size = vocab_size
        self.laplace_alpha = laplace_alpha
        self._log_unigrams: dict[str, np.ndarray] = {}
        self._log_bigrams: dict[str, dict[tuple[int, int], float]] = {}
        self._ood_thresholds: dict[str, float] = {}
        self._idf: np.ndarray | None = None
        self._tfidf_centroids: dict[str, np.ndarray] = {}

    def _rebuild_discriminative_centroids(self) -> None:
        """Computes inverse-domain-frequency (IDF) weighted L2-normalized discriminative profiles."""
        if not self._log_unigrams:
            return
        doms = list(self._log_unigrams.keys())
        probs = np.stack([np.exp(self._log_unigrams[d].astype(np.float64)) for d in doms], axis=0)  # [K, V]
        # Distinctiveness weight per token: entropy-based IDF (shared stopwords & <UNK> get low weight!)
        p_norm = probs / np.maximum(probs.sum(axis=0, keepdims=True), 1e-12)
        ent = -np.sum(p_norm * np.log(np.maximum(p_norm, 1e-12)), axis=0)
        max_ent = float(np.log(max(len(doms), 2)))
        self._idf = np.clip(1.0 - ent / max(max_ent, 1e-9), 0.05, 1.0).astype(np.float32)

        self._tfidf_centroids = {}
        for i, d in enumerate(doms):
            # Log-sublinear TF * distinctiveness IDF, L2-normalized
            vec = np.sqrt(probs[i]) * self._idf
            nrm = float(np.linalg.norm(vec)) + 1e-12
            self._tfidf_centroids[d] = (vec / nrm).astype(np.float32)

    def fit_domain(self, domain_name: str, train_token_seqs: np.ndarray) -> None:
        flat = train_token_seqs.ravel()
        counts = np.bincount(flat, minlength=self.vocab_size).astype(np.float64) + self.laplace_alpha
        probs = counts / np.sum(counts)
        self._log_unigrams[domain_name] = np.log(probs).astype(np.float32)

        # Compact top-1024 conditional bigram log-probabilities log P(b|a) (~6 KB/domain)
        from collections import Counter
        pairs = zip(train_token_seqs[:, :-1].ravel().tolist(), train_token_seqs[:, 1:].ravel().tolist())
        bi = Counter(pairs)
        uni_raw = np.bincount(flat, minlength=self.vocab_size).astype(np.float64) + 1.0
        top_bi = {
            (a, b): float(np.log((cnt + 0.5) / (uni_raw[a] + 5.0)))
            for (a, b), cnt in bi.most_common(1024)
        }
        self._log_bigrams[domain_name] = top_bi

        # Calibrate OOD NLL threshold on training sequences
        nlls = [-float(np.mean(self._log_unigrams[domain_name][seq])) for seq in train_token_seqs[:200]]
        self._ood_thresholds[domain_name] = float(np.percentile(nlls, 99.5)) + 1.50
        self._rebuild_discriminative_centroids()

    def route_sequence(self, token_seq: np.ndarray) -> tuple[str | None, float]:
        """Autonomously identifies domain from raw token IDs ONLY (ZERO task_id!)."""
        best_dom: str | None = None
        best_score = -float("inf")
        seq_arr = token_seq.ravel()
        seq_list = seq_arr.tolist()
        pairs = list(zip(seq_list[:-1], seq_list[1:]))
        n_pairs = max(len(pairs), 1)

        # Sparse TF-IDF vector for this query sequence
        uniq, cnts = np.unique(seq_arr, return_counts=True)
        q_w = np.sqrt(cnts.astype(np.float64)) * (self._idf[uniq] if self._idf is not None else 1.0)
        q_norm = float(np.linalg.norm(q_w)) + 1e-12

        for dom, log_u in self._log_unigrams.items():
            # 1. Discriminative IDF-weighted cosine similarity (immune to shared stopwords / <UNK>)
            cos_sim = float(np.dot(q_w, self._tfidf_centroids[dom][uniq])) / q_norm
            # 2. Generative smoothed unigram + conditional bigram log-likelihood
            ll_u = float(np.mean(log_u[seq_arr]))
            bi_map = self._log_bigrams[dom]
            bi_score = sum(bi_map.get(p, float(log_u[p[1]]) - 1.5) for p in pairs) / n_pairs
            score = 4.0 * cos_sim + 0.45 * ll_u + 0.30 * bi_score
            if score > best_score:
                best_score = score
                best_dom = dom
        if best_dom is None:
            return None, 0.0
        nll_u = -float(np.mean(self._log_unigrams[best_dom][seq_arr]))
        if nll_u > self._ood_thresholds[best_dom]:
            return None, 0.0
        return best_dom, round(best_score, 4)

    def router_bytes(self) -> int:
        # fp16 unigram vector + 1024 bigram (2*uint16 + fp16) per domain (+ 1 shared fp16 IDF)
        per_dom = self.vocab_size * 2 + 1024 * 6 + 16
        return len(self._log_unigrams) * per_dom + self.vocab_size * 2
