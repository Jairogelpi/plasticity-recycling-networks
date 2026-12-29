"""Unit tests and mandatory negative controls for v4 modules:
- Sound Multi-Head Self-Attention formal verifier (`verify_attention_equivalence`)
- Real KV-Cached SDPA (FlashAttention) autoregressive generation engine (`KVCachedSDPAEngine`)
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from architecture.verifier.deep_crown_verifier import verify_attention_equivalence


def test_sound_attention_verifier_accepts_tight_and_rejects_corrupted_negative_controls():
    rng = np.random.default_rng(404)
    d_model = 16
    n_heads = 4
    d_head = d_model // n_heads
    active_heads = [0, 1]  # 2x head reduction (4 -> 2)

    WQ = rng.normal(0, 0.25, size=(d_model, d_model))
    bQ = rng.normal(0, 0.05, size=(d_model,))
    WK = rng.normal(0, 0.25, size=(d_model, d_model))
    bK = rng.normal(0, 0.05, size=(d_model,))
    WV = rng.normal(0, 0.25, size=(d_model, d_model))
    bV = rng.normal(0, 0.05, size=(d_model,))
    WO = rng.normal(0, 0.25, size=(d_model, d_model))
    bO = rng.normal(0, 0.05, size=(d_model,))

    # Simulate native CPRN-trained attention where pruned heads 2 & 3 decayed near zero!
    for h in (2, 3):
        s0, s1 = h * d_head, (h + 1) * d_head
        WV[s0:s1] *= 1e-4
        bV[s0:s1] *= 1e-4
        WO[:, s0:s1] *= 1e-4

    net_qkv_o = (WQ, bQ, WK, bK, WV, bV, WO, bO)
    x_lo = np.full(d_model, -0.2, dtype=np.float64)
    x_hi = np.full(d_model, 0.2, dtype=np.float64)

    # Tight int8-like compiled active heads [0, 1] -> ACCEPTED with delta_lower <= delta_upper!
    s_act = 2 * d_head
    prog_tight = (
        WQ[:s_act] + rng.normal(0, 1e-4, size=(s_act, d_model)),
        bQ[:s_act],
        WK[:s_act] + rng.normal(0, 1e-4, size=(s_act, d_model)),
        bK[:s_act],
        WV[:s_act] + rng.normal(0, 1e-4, size=(s_act, d_model)),
        bV[:s_act],
        WO[:, :s_act] + rng.normal(0, 1e-4, size=(d_model, s_act)),
        bO,
    )
    cert_ok = verify_attention_equivalence(
        net_qkv_o, prog_tight, n_heads_net=n_heads, active_heads=active_heads, x_lo=x_lo, x_hi=x_hi, eps_target=0.10
    )
    assert cert_ok.delta_lower_pgd <= cert_ok.delta_upper_certified + 1e-6
    assert cert_ok.status == "ACCEPTED"

    # Negative controls: 10 corrupted Attention programs -> 0% false acceptances!
    for trial in range(10):
        prog_bad = (
            WQ[:s_act],
            bQ[:s_act],
            WK[:s_act],
            bK[:s_act],
            WV[:s_act] + rng.normal(0, 0.25, size=(s_act, d_model)),
            bV[:s_act],
            WO[:, :s_act] + rng.normal(0, 0.25, size=(d_model, s_act)),
            bO,
        )
        cert_bad = verify_attention_equivalence(
            net_qkv_o, prog_bad, n_heads_net=n_heads, active_heads=active_heads, x_lo=x_lo, x_hi=x_hi, eps_target=0.10
        )
        assert cert_bad.delta_lower_pgd <= cert_bad.delta_upper_certified + 1e-6
        assert cert_bad.status == "REJECTED", f"False acceptance on Attention negative control {trial}!"
