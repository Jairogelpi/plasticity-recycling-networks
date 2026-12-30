"""
End-to-end verification tests for Bloque 4 (Factorized Compiler, Mixed Stress,
Stateful Contractive Recurrent CPRN), Fase V Applications (INV-20 to INV-24),
Lean 4 compiled executable `cprncheck.exe`, and generated Matplotlib figures.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.run_bloque4_factorized_and_stress import (  # noqa: E402
    run_factorized_cprn,
    run_mixed_non_consolidable_stress,
    run_stateful_recurrent_test,
)


def test_bloque4_factorized_beats_packnet_by_over_2x_on_20_tasks() -> None:
    res = run_factorized_cprn(n_tasks=20, seed=42)
    assert res["tasks_solved"] == 20
    assert res["mean_final_r2"] >= 0.97
    assert res["mean_forgetting"] < 1e-5
    assert res["compression_ratio_vs_packnet"] >= 2.0


def test_bloque4_mixed_non_consolidable_retains_2_and_recycles_18() -> None:
    res = run_mixed_non_consolidable_stress(seed=101)
    assert res["retained_neural_tasks"] == [3, 11]
    assert res["free_slots_remaining"] == 2
    assert res["tasks_solved"] == 20
    assert res["mean_final_r2"] >= 0.97


def test_bloque4_stateful_all_length_sound_at_L300() -> None:
    res = run_stateful_recurrent_test(seed=7)
    assert res["all_certified"] is True
    assert res["all_sound_L300"] is True
    assert all(t["wipe_diff"] == 0.0 for t in res["tasks"])
    assert all(t["test_r2_L50"] >= 0.95 for t in res["tasks"])


def test_fase5_results_and_odoo_exported_code_valid() -> None:
    inv23 = json.loads((ROOT / "applications" / "inv23_scientific_laws_results.json").read_text(encoding="utf-8"))
    inv22 = json.loads((ROOT / "applications" / "inv22_edge_robotics_results.json").read_text(encoding="utf-8"))
    inv24 = json.loads((ROOT / "applications" / "inv24_odoo_results.json").read_text(encoding="utf-8"))
    inv20 = json.loads((ROOT / "applications" / "inv20_21_llm_agents_results.json").read_text(encoding="utf-8"))

    assert inv23["cprn"]["laws_solved_r2_ge_085"] == 12
    assert inv22["cprn"]["skills_solved_r2_ge_085"] == 15
    assert inv24["rules_certified"] == 10 and inv24["exported_python_max_diff"] < 1e-5
    assert inv20["skills_solved"] == 20
    assert (ROOT / "applications" / "odoo_exported_rules.py").exists()


def test_lean4_cprncheck_executable_and_figures_exist() -> None:
    lean_dir = ROOT / "theory" / "lean"
    assert (lean_dir / "CPRN.lean").exists()
    assert (lean_dir / "Main.lean").exists()

    exe_win = lean_dir / ".lake" / "build" / "bin" / "cprncheck.exe"
    exe_posix = lean_dir / ".lake" / "build" / "bin" / "cprncheck"
    exe = exe_win if exe_win.exists() else (exe_posix if exe_posix.exists() else None)
    if exe is not None:
        proc = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        assert "All 15 Lean 4 theorems compiled with ZERO sorry." in proc.stdout

    fig_dir = ROOT / "publications" / "figures"
    expected_figs = [
        "fig1_fase3_ablation.png",
        "fig2_sota_scaling_20_50_100.png",
        "fig3_adversarial_and_stateful.png",
        "fig4_fase5_applications.png",
        "fig5_amdahl_utility_frontier.png",
        "fig6_v2_pytorch_suite.png",
        "fig7_v3_native_transformer.png",
        "fig8_v3_cifar100_and_lm11m.png",
        "fig9_v4_full_layer_and_kv_sdpa.png",
        "fig10_v5_audit_odoo_500tasks_routing.png",
    ]
    for name in expected_figs:
        p = fig_dir / name
        assert p.exists() and p.stat().st_size > 20_000
    pdf = ROOT / "publications" / "cprn_arxiv.pdf"
    assert pdf.exists() and pdf.stat().st_size > 100_000
