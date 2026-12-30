"""
v6 Unit & Regression Tests:
1. Bit-for-bit token equivalence between eager `KVCachedSDPAEngine.generate_benchmark`
   and static-KV / fused-QKV `generate_benchmark_cudagraph` (works on CPU & CUDA!).
2. End-to-end smoke test of `SharedTransformerSubspaceBank` + `train_domain_v6_amp` +
   `compile_and_certify_v6_shared` + strict zero-bypass fallback + `AutonomousTokenStreamRouter`
   on a tiny 2-layer Transformer (ensures zero runtime errors before GPU launch!).
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from architecture.inference.cprn_kv_engine import CPRNvLLMBlockHook, KVCachedSDPAEngine
from architecture.router.autonomous_router import AutonomousTokenStreamRouter
from experiments.v4_full_transformer.v4_100m_gpu_trainer import ScalableFullCPRNLM
from experiments.v6_gpu_native_shared.v6_gpu_shared_subspace_trainer import (
    SharedTransformerSubspaceBank,
    compile_and_certify_v6_shared,
    eval_autonomous_routed_ppl,
    train_domain_v6_amp,
)


def test_cudagraph_static_kv_matches_eager_bit_for_bit() -> None:
    torch.manual_seed(42)
    model = ScalableFullCPRNLM(vocab_size=64, d_model=32, n_heads=4, d_ff=64, n_layers=2, max_len=64)
    model.eval()
    eng = model.to_full_kv_engine(torch.float32)

    prompt = torch.randint(0, 64, (2, 8))
    ids_eager, stat_eager = eng.generate_benchmark(prompt, max_new_tokens=10)
    ids_static, stat_static = eng.generate_benchmark_cudagraph(
        prompt, max_new_tokens=10, include_lm_head=True, use_cudagraph=False
    )

    assert torch.equal(ids_eager, ids_static), "Static KV + fused QKV decode MUST match eager decode bit-for-bit!"
    assert stat_static["kv_cache_bytes"] > 0
    assert stat_eager["new_tokens_per_seq"] == 10
    assert stat_static["new_tokens_per_seq"] == 10

    # Also verify body-only mode (`include_lm_head=False`) runs cleanly
    _, stat_body = eng.generate_benchmark_cudagraph(
        prompt, max_new_tokens=6, include_lm_head=False, use_cudagraph=False
    )
    assert stat_body["include_lm_head"] is False
    assert stat_body["decode_tokens_per_sec"] > 0


def test_v6_shared_subspace_zero_bypass_and_autonomous_routing_smoke() -> None:
    torch.manual_seed(7)
    vocab, d_model, n_heads, keep_heads, d_ff, keep_mlp, n_layers = 64, 32, 4, 2, 64, 16, 2
    model = ScalableFullCPRNLM(vocab_size=vocab, d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_layers=n_layers, max_len=32)
    device = torch.device("cpu")

    # Two clearly separable token streams (low tokens 0..31 vs high tokens 32..63)
    d0 = torch.randint(0, 32, (24, 17))
    d1 = torch.randint(32, 64, (24, 17))
    bank = SharedTransformerSubspaceBank(n_layers=n_layers, d_model=d_model, r_shared=16, r_coord=8)

    router = AutonomousTokenStreamRouter(vocab_size=vocab, laplace_alpha=0.5)
    router.fit_domain("dom0", d0[:16, :-1].numpy())
    router.fit_domain("dom1", d1[:16, :-1].numpy())

    # Train Domain 0 (fits U_shared mid-training!) + compile & certify
    train_domain_v6_amp(
        model, d0[:16], device, steps=12, batch_size=8, lr=5e-3,
        keep_heads=keep_heads, keep_mlp=keep_mlp,
        subspace_bank=bank, fit_subspace_mid_train=True, use_shared_subspace=False,
    )
    progs0, certs0, bytes0, nfa0, fb0 = compile_and_certify_v6_shared(
        model, d0[16:], device, torch.float32, keep_heads, keep_mlp,
        subspace_bank=bank, fit_basis=True, eps_attn=1.5, eps_mlp=0.35, seed=11,
    )
    assert nfa0 == 0, "Zero false acceptances on negative controls!"
    assert bank.shared_bank_bytes > 0
    assert bytes0 > 0
    # Verify strict zero-bypass invariant: any accepted block uses compact dims, any rejected keeps full dims
    for p, c in zip(progs0, certs0):
        assert p.n_heads == (keep_heads if c["attn_status"] == "ACCEPTED" else n_heads)
        assert p.d_ff == (keep_mlp if c["mlp_status"] == "ACCEPTED" else d_ff)

    # Train Domain 1 inside shared subspace!
    train_domain_v6_amp(
        model, d1[:16], device, steps=12, batch_size=8, lr=5e-3,
        keep_heads=keep_heads, keep_mlp=keep_mlp,
        subspace_bank=bank, fit_subspace_mid_train=False, use_shared_subspace=True,
    )
    progs1, certs1, bytes1, nfa1, _ = compile_and_certify_v6_shared(
        model, d1[16:], device, torch.float32, keep_heads, keep_mlp,
        subspace_bank=bank, fit_basis=False, eps_attn=1.5, eps_mlp=0.35, seed=22,
    )
    assert nfa1 == 0
    assert bytes1 > 0

    # Wipe active model completely to zero!
    with torch.no_grad():
        for blk in model.blocks:
            for par in blk.parameters():
                par.zero_()

    # Autonomous Task-ID-Free evaluation after wiping!
    tok_e = copy.deepcopy(model.tok_emb)
    pos_e = copy.deepcopy(model.pos_emb)
    ln_f = copy.deepcopy(model.ln_f)
    lm_h = nn.Linear(d_model, vocab, bias=False)
    lm_h.weight = tok_e.weight
    engines = {
        "dom0": KVCachedSDPAEngine(tok_e, pos_e, ln_f, lm_h, [CPRNvLLMBlockHook(p) for p in progs0]),
        "dom1": KVCachedSDPAEngine(tok_e, pos_e, ln_f, lm_h, [CPRNvLLMBlockHook(p) for p in progs1]),
    }
    ppl0, acc0 = eval_autonomous_routed_ppl(engines, router, d0[16:], "dom0", device)
    ppl1, acc1 = eval_autonomous_routed_ppl(engines, router, d1[16:], "dom1", device)
    assert ppl0 > 0 and ppl1 > 0
    assert acc0 == 1.0 and acc1 == 1.0
