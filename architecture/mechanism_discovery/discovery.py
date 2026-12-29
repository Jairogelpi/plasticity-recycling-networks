"""
Mechanism Discovery (INV-02): Exact interval-bounded active circuit discovery
inside a PlasticSlot. Finds the minimal subset of neurons and sparse input weights
whose worst-case continuous-domain deviation stays within a target error budget.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from architecture.plastic_core.core import PlasticSlot


@dataclass(frozen=True)
class DiscoveredMechanism:
    slot_id: int
    active_neurons: tuple[int, ...]
    pruned_neurons: tuple[int, ...]
    neuron_max_abs_contrib: tuple[float, ...]
    pruned_error_upper_bound: float
    weight_prune_threshold: float


class MechanismDiscovery:
    """
    Ranks neurons by their EXACT worst-case continuous-domain output contribution
    over D = [low, high]^d:
        max_{x in D} |w2_i| * ReLU(sum_j |w1_{j,i}| * M + b1_i)
    where M = max(|low|, |high|).
    """

    def discover(
        self,
        slot: PlasticSlot,
        eps_budget: float = 0.08,
        domain_low: float = -1.0,
        domain_high: float = 1.0,
    ) -> DiscoveredMechanism:
        bound_x = max(abs(domain_low), abs(domain_high))
        h = slot.hidden_dim
        contribs = np.zeros(h, dtype=np.float64)

        for i in range(h):
            max_pre = float(np.sum(np.abs(slot.W1[:, i])) * bound_x + slot.b1[0, i])
            max_act = max(0.0, max_pre)
            contribs[i] = abs(float(slot.W2[i, 0])) * max_act

        # Greedily prune smallest-contribution neurons while keeping sound pruning error <= 0.45 * eps_budget
        order = np.argsort(contribs)
        pruned: list[int] = []
        pruned_err = 0.0
        prune_cap = 0.45 * eps_budget

        for idx in order:
            c = float(contribs[idx])
            if pruned_err + c <= prune_cap:
                pruned.append(int(idx))
                pruned_err += c
            else:
                break

        pruned_set = set(pruned)
        active = tuple(i for i in range(h) if i not in pruned_set)

        # Pick a conservative weight-entry pruning threshold for surviving neurons
        if active:
            remaining_budget = max(0.0, 0.35 * eps_budget)
            total_w2 = sum(abs(float(slot.W2[i, 0])) for i in active) + 1e-9
            # Each pruned entry |w1| < tau contributes <= |w2_i| * tau * bound_x
            # Allow up to half of active entries to be pruned safely
            max_entries = max(1, len(active) * slot.in_dim)
            tau_w = remaining_budget / (total_w2 * bound_x * max_entries * 0.5 + 1e-9)
            tau_w = min(tau_w, 0.08)
        else:
            tau_w = 0.0

        return DiscoveredMechanism(
            slot_id=slot.slot_id,
            active_neurons=active,
            pruned_neurons=tuple(sorted(pruned)),
            neuron_max_abs_contrib=tuple(round(float(c), 6) for c in contribs),
            pruned_error_upper_bound=pruned_err,
            weight_prune_threshold=float(tau_w),
        )
