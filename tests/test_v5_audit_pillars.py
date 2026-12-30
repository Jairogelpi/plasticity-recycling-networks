"""Unit tests for CPRN v5 audit-response pillars:
1. Autonomous Task-ID-Free Router (`AutonomousTaskFreeRouter` & `AutonomousTokenStreamRouter`)
   + strict refusal of REJECTED symbolic programs + OOD abstention.
2. Shared Cross-Domain Subspace Library (`SharedSubspaceLibrary`) sublinear growth.
3. Hierarchical DAG Library (`HierarchicalDAGLibrary`) cold reboot from disk (0 neural weights)
   + Capability #11 cascading certificate invalidation.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from architecture.router.autonomous_router import AutonomousTaskFreeRouter
from architecture.library.shared_library import (
    CertifiedSkillRecord,
    HierarchicalDAGLibrary,
    SharedSubspaceLibrary,
)


def test_autonomous_router_rejects_uncertified_symbolic_and_abstains_ood():
    rng = np.random.default_rng(1)
    router = AutonomousTaskFreeRouter()
    x_ref = rng.uniform(-1.0, 1.0, size=(50, 4))

    # Strict discipline: registering a REJECTED symbolic skill MUST raise ValueError!
    with pytest.raises(ValueError, match="Strict certification violation"):
        router.register_skill(
            "bad_skill", x_ref, lambda x: x[:, :1], "SYMBOLIC_SINGLE", "REJECTED",
            np.full(4, -1.0), np.full(4, 1.0),
        )

    # Register valid certified skill & verify in-domain route + OOD abstention
    router.register_skill(
        "good_skill", x_ref, lambda x: np.sum(x, axis=1, keepdims=True), "SYMBOLIC_SINGLE", "ACCEPTED",
        np.full(4, -1.0), np.full(4, 1.0),
    )
    dec_in = router.route_single(np.zeros(4))
    assert dec_in.decision == "SYMBOLIC_SINGLE" and dec_in.selected_skill == "good_skill"

    dec_ood = router.route_single(np.full(4, 5.0))
    assert dec_ood.decision == "ABSTAIN_OOD" and dec_ood.selected_skill is None


def test_shared_subspace_library_sublinear_reuse():
    rng = np.random.default_rng(42)
    Q, _ = np.linalg.qr(rng.normal(0, 1, size=(24, 6)))
    basis = Q.T
    lib = SharedSubspaceLibrary(in_dim=24, max_atoms=32)
    x_lo, x_hi = np.full(24, -0.5), np.full(24, 0.5)

    reused = 0
    for tid in range(40):
        idx = rng.choice(6, size=3, replace=False)
        W = rng.normal(0, 0.6, size=(4, 3)) @ basis[idx]
        b = rng.normal(0, 0.1, size=(4,))
        enc = lib.consolidate_weight_matrix(tid, W, b, x_lo, x_hi, eps_target=0.20, max_rank_per_task=8)
        assert enc.cert_status == "ACCEPTED"
        if enc.is_reused_only:
            reused += 1
    assert reused >= 25, f"Expected heavy cross-task basis reuse, got only {reused}/40"
    assert lib.num_shared_atoms <= 15


def test_hierarchical_dag_cold_reboot_and_cascade_invalidation(tmp_path: Path):
    lib = HierarchicalDAGLibrary()
    lib.register(CertifiedSkillRecord("base_a", 1, "formula", "x * 2.0", [], 1e-3, 0.0, "ACCEPTED"))
    lib.register(CertifiedSkillRecord("mid_b", 2, "dag_composite", "call('base_a') + 5.0", ["base_a"], 1e-3, 0.0, "ACCEPTED"))
    lib.register(CertifiedSkillRecord("top_c", 3, "dag_composite", "call('mid_b') * 10.0", ["mid_b"], 1e-3, 0.0, "ACCEPTED"))

    # Refuses uncertified skill
    with pytest.raises(ValueError):
        lib.register(CertifiedSkillRecord("bad_d", 4, "formula", "x", [], 0.05, 0.5, "REJECTED"))

    p = tmp_path / "dag.json"
    lib.save_to_disk(p)
    rebooted = HierarchicalDAGLibrary.load_from_disk(p)
    assert abs(rebooted.execute("top_c", {"x": 3.0}) - 110.0) < 1e-9

    # Updating/invalidating base_a cascades to mid_b and top_c!
    inv = rebooted.invalidate_and_cascade("base_a")
    assert set(inv) == {"base_a", "mid_b", "top_c"}
    with pytest.raises(RuntimeError):
        rebooted.execute("top_c", {"x": 3.0})


def test_v5_odoo_8stage_results_and_cold_library_valid():
    res_p = ROOT / "experiments" / "v5_audit_response" / "v5_odoo_8stage_results.json"
    lib_p = ROOT / "experiments" / "v5_audit_response" / "odoo_v5_certified_library.json"
    assert res_p.exists() and lib_p.exists()
    d = json.loads(res_p.read_text(encoding="utf-8"))
    assert d["cprn_v5_cold_reboot_results"]["stages_certified"] == "9/9"
    assert d["cprn_v5_cold_reboot_results"]["unseen_intl_order_decision_acc_pct"] >= 99.0
    assert d["positive_transfer_proof"]["samples_reduction_vs_indep_high_pct"] >= 50.0
    assert d["positive_transfer_proof"]["compute_steps_reduction_vs_indep_high_pct"] >= 50.0
    assert d["capability_11_cascade_invalidation"]["all_dependents_caught"] is True
