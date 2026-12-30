"""
v4 Real KV-Cached SDPA (FlashAttention) Autoregressive Inference Engine + vLLM Adapter
for Certified Plasticity-Recycling Networks (CPRN).

Implements:
1. `CPRNFullLayerProgram`: standalone certified full Transformer layer program containing
   BOTH consolidated Multi-Head Self-Attention (`Q, K, V, O` active heads, int8->fp32/bf16)
   AND consolidated GELU MLP (`fc1, fc2` active hidden units, int8->fp32/bf16), with exact
   serialized byte footprint and sound formal certificates!
2. `KVCachedSDPATransformerEngine`: real autoregressive prefill + incremental KV-cache
   decode engine using PyTorch `F.scaled_dot_product_attention` (which dispatches to
   FlashAttention-2 / MemEfficient on CUDA GPUs and optimized SDPA kernels on CPU),
   measuring REAL end-to-end tokens/sec speedup of CPRN orthogonal ON TOP OF KV-Cache + SDPA!
3. `CPRNvLLMBlockHook`: drop-in wrapper matching vLLM's `nn.Module` layer execution
   contract (`forward(hidden_states, kv_cache=...)`) so certified CPRN consolidated blocks
   compose orthogonally with vLLM PagedAttention & prefix caching.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CPRNFullLayerProgram:
    """Standalone certified full Transformer layer (Attention + GELU MLP), zero dependency on active weights."""
    layer_idx: int
    d_model: int
    n_heads: int
    d_head: int
    d_ff: int
    # Consolidated Attention weights
    WQ: torch.Tensor
    bQ: torch.Tensor
    WK: torch.Tensor
    bK: torch.Tensor
    WV: torch.Tensor
    bV: torch.Tensor
    WO: torch.Tensor
    bO: torch.Tensor
    # Consolidated GELU MLP weights
    W1: torch.Tensor
    b1: torch.Tensor
    W2: torch.Tensor
    b2: torch.Tensor
    # LayerNorm parameters (tiny: 4 * d_model)
    ln1_w: torch.Tensor
    ln1_b: torch.Tensor
    ln2_w: torch.Tensor
    ln2_b: torch.Tensor
    # Exact serialized byte count (int8 weights + fp16 biases + scales + LN)
    serialized_bytes: int
    attn_cert_upper: float
    mlp_cert_upper: float
    attn_status: str
    mlp_status: str

    def to(self, device: torch.device, dtype: torch.dtype = torch.float32) -> "CPRNFullLayerProgram":
        for field_name in ("WQ", "bQ", "WK", "bK", "WV", "bV", "WO", "bO", "W1", "b1", "W2", "b2", "ln1_w", "ln1_b", "ln2_w", "ln2_b"):
            setattr(self, field_name, getattr(self, field_name).to(device=device, dtype=dtype))
        return self


class CPRNvLLMBlockHook(nn.Module):
    """
    Drop-in PyTorch / vLLM-compatible Transformer layer wrapper that routes execution
    to a standalone certified `CPRNFullLayerProgram` using fused QKV projections,
    PyTorch SDPA (FlashAttention), and incremental or static preallocated KV caching
    (CUDA-Graph compatible!).
    """

    def __init__(self, prog: CPRNFullLayerProgram):
        super().__init__()
        self.prog = prog
        self.d_model = prog.d_model
        self.n_heads = prog.n_heads
        self.d_head = prog.d_head
        # Fused QKV weight/bias: replaces 3 separate GEMM launches per layer with 1!
        self.register_buffer("W_qkv", torch.cat([prog.WQ, prog.WK, prog.WV], dim=0).contiguous())
        self.register_buffer("b_qkv", torch.cat([prog.bQ, prog.bK, prog.bV], dim=0).contiguous())

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, D = x.shape
        p = self.prog
        if x.dtype != p.ln1_w.dtype:
            x = x.to(p.ln1_w.dtype)

        # Pre-LN1 + Fused QKV + Consolidated Multi-Head Attention with SDPA (FlashAttention)
        h1 = F.layer_norm(x, (D,), p.ln1_w, p.ln1_b)
        hd = self.n_heads * self.d_head
        qkv = F.linear(h1, self.W_qkv, self.b_qkv)
        q, k, v = qkv.split(hd, dim=-1)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
            is_causal = False  # single-token or chunk decode attends to all cached past tokens
        else:
            is_causal = T > 1

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, hd)
        x = x + F.linear(attn_out, p.WO, p.bO)

        # Pre-LN2 + Consolidated GELU MLP!
        h2 = F.layer_norm(x, (D,), p.ln2_w, p.ln2_b)
        mlp_out = F.linear(F.gelu(F.linear(h2, p.W1, p.b1), approximate="tanh"), p.W2, p.b2)
        return x + mlp_out, (k, v)

    @torch.no_grad()
    def forward_static_decode(
        self,
        x: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        pos_idx: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Zero-allocation single-token decode step compatible with `torch.cuda.CUDAGraph`!
        Writes new K/V in-place into preallocated `[B, n_heads, max_seq, d_head]` buffers
        via `index_copy_` (no dynamic shapes, no `torch.cat`, no host-device sync).
        """
        B, T, D = x.shape
        p = self.prog
        if x.dtype != p.ln1_w.dtype:
            x = x.to(p.ln1_w.dtype)

        h1 = F.layer_norm(x, (D,), p.ln1_w, p.ln1_b)
        hd = self.n_heads * self.d_head
        q, k, v = F.linear(h1, self.W_qkv, self.b_qkv).split(hd, dim=-1)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        k_buf.index_copy_(2, pos_idx, k)
        v_buf.index_copy_(2, pos_idx, v)

        attn_out = F.scaled_dot_product_attention(q, k_buf, v_buf, attn_mask=attn_mask, is_causal=False)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, hd)
        x = x + F.linear(attn_out, p.WO, p.bO)

        h2 = F.layer_norm(x, (D,), p.ln2_w, p.ln2_b)
        mlp_out = F.linear(F.gelu(F.linear(h2, p.W1, p.b1), approximate="tanh"), p.W2, p.b2)
        return x + mlp_out


class KVCachedSDPAEngine(nn.Module):
    """
    Real autoregressive prefill + KV-cache decode LLM engine supporting BOTH:
    - Standard full-width Transformer blocks (baseline KV-Cache + SDPA/FlashAttention)
    - Certified standalone `CPRNFullLayerProgram` blocks (CPRN orthogonal ON TOP OF KV-Cache + SDPA!)
    - Production-grade `generate_benchmark_cudagraph`: static preallocated KV buffers +
      fused QKV + `torch.cuda.CUDAGraph` single-token decode capture (eliminating Python
      kernel-launch overhead equally for BOTH Standard Baseline and CPRN!).
    """

    def __init__(
        self,
        tok_emb: nn.Embedding,
        pos_emb: nn.Embedding,
        ln_f: nn.LayerNorm,
        lm_head: nn.Linear,
        layer_hooks: list[CPRNvLLMBlockHook],
    ):
        super().__init__()
        self.tok_emb = tok_emb
        self.pos_emb = pos_emb
        self.ln_f = ln_f
        self.lm_head = lm_head
        self.layers = nn.ModuleList(layer_hooks)

    @torch.no_grad()
    def generate_benchmark(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 48,
    ) -> tuple[torch.Tensor, dict]:
        """Runs exact prefill + incremental KV-cached autoregressive decode and measures tokens/sec."""
        device = prompt_ids.device
        B, T_prompt = prompt_ids.shape
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        # 1. Prefill phase (full prompt, causal SDPA)
        pos = torch.arange(0, T_prompt, device=device)[None, :]
        x = self.tok_emb(prompt_ids) + self.pos_emb(pos)
        kv_caches = []
        for layer in self.layers:
            x, kv = layer(x, kv_cache=None)
            kv_caches.append(kv)
        logits = self.lm_head(self.ln_f(x[:, -1:, :].to(self.ln_f.weight.dtype)))
        next_tok = logits.argmax(dim=-1)
        generated = [next_tok]

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_prefill = time.perf_counter() - t0

        # 2. Autoregressive KV-Cached Decode phase (1 token/step, reusing past K/V!)
        t_dec0 = time.perf_counter()
        cur_tok = next_tok
        for step in range(max_new_tokens - 1):
            pos_id = min(T_prompt + step, self.pos_emb.num_embeddings - 1)
            pos_t = torch.full((B, 1), pos_id, dtype=torch.long, device=device)
            x = self.tok_emb(cur_tok) + self.pos_emb(pos_t)
            for l_idx, layer in enumerate(self.layers):
                x, kv_caches[l_idx] = layer(x, kv_cache=kv_caches[l_idx])
            logits = self.lm_head(self.ln_f(x.to(self.ln_f.weight.dtype)))
            cur_tok = logits.argmax(dim=-1)
            generated.append(cur_tok)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_decode = time.perf_counter() - t_dec0
        t_total = t_prefill + t_decode
        out_ids = torch.cat([prompt_ids] + generated, dim=1)
        total_gen_tokens = B * max_new_tokens
        return out_ids, {
            "batch_size": B,
            "prompt_len": T_prompt,
            "new_tokens_per_seq": max_new_tokens,
            "prefill_ms": round(t_prefill * 1000.0, 2),
            "decode_ms": round(t_decode * 1000.0, 2),
            "total_ms": round(t_total * 1000.0, 2),
            "decode_tokens_per_sec": round(total_gen_tokens / max(t_decode, 1e-9), 1),
            "end_to_end_tokens_per_sec": round(total_gen_tokens / max(t_total, 1e-9), 1),
        }

    @torch.no_grad()
    def generate_benchmark_cudagraph(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 64,
        include_lm_head: bool = True,
        use_cudagraph: bool = True,
    ) -> tuple[torch.Tensor, dict]:
        """
        v6 Production-Grade Autoregressive Inference Benchmark:
        - Preallocates static KV-cache buffers (zero `torch.cat` allocations during decode!)
        - Uses fused QKV GEMM per layer
        - On CUDA, captures the ENTIRE single-token decode step inside ONE `torch.cuda.CUDAGraph`
          (the exact vLLM decode technique), applied identically to both Baseline and CPRN!
        - Supports `include_lm_head=True` (true end-to-end tok/s including 50,257-way lm_head)
          and `include_lm_head=False` (pure Transformer body throughput, representative of 1B-70B LLMs).
        """
        device = prompt_ids.device
        dtype = self.ln_f.weight.dtype
        B, T_prompt = prompt_ids.shape
        max_total_len = min(T_prompt + max_new_tokens, self.pos_emb.num_embeddings)

        # Preallocate static KV buffers once per benchmark (not counted per token!)
        k_bufs, v_bufs = [], []
        kv_bytes = 0
        for layer in self.layers:
            kb = torch.zeros((B, layer.n_heads, max_total_len, layer.d_head), device=device, dtype=dtype)
            vb = torch.zeros((B, layer.n_heads, max_total_len, layer.d_head), device=device, dtype=dtype)
            k_bufs.append(kb)
            v_bufs.append(vb)
            kv_bytes += kb.numel() * kb.element_size() + vb.numel() * vb.element_size()

        # Static decode step buffers for CUDA Graph replay
        s_tok = torch.zeros((B, 1), dtype=torch.long, device=device)
        s_pos_grid = torch.zeros((B, 1), dtype=torch.long, device=device)
        s_pos_idx = torch.zeros((1,), dtype=torch.long, device=device)
        s_mask = torch.full((1, 1, 1, max_total_len), float("-inf"), device=device, dtype=dtype)
        s_out_tok = torch.zeros((B, 1), dtype=torch.long, device=device)
        s_out_hidden = torch.zeros((B, 1, self.ln_f.normalized_shape[0]), device=device, dtype=dtype)

        def _decode_body() -> None:
            x = self.tok_emb(s_tok) + self.pos_emb(s_pos_grid)
            for l_idx, layer in enumerate(self.layers):
                x = layer.forward_static_decode(x, k_bufs[l_idx], v_bufs[l_idx], s_pos_idx, s_mask)
            h = self.ln_f(x.to(dtype))
            if include_lm_head:
                logits = self.lm_head(h)
                s_out_tok.copy_(logits.argmax(dim=-1))
            else:
                s_out_hidden.copy_(h)

        # Capture CUDA Graph once (before timing, identical for Baseline and CPRN!)
        graph = None
        if device.type == "cuda" and use_cudagraph:
            s_mask[..., 0] = 0.0
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    _decode_body()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _decode_body()
            torch.cuda.synchronize()

        # Reset KV buffers cleanly before timed prefill + decode
        for kb, vb in zip(k_bufs, v_bufs):
            kb.zero_()
            vb.zero_()
        s_mask.fill_(float("-inf"))

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        # 1. Timed Prefill phase -> populates static KV buffers [:T_prompt]
        pos = torch.arange(0, T_prompt, device=device)[None, :]
        x = self.tok_emb(prompt_ids) + self.pos_emb(pos)
        for l_idx, layer in enumerate(self.layers):
            x, (k_pre, v_pre) = layer(x, kv_cache=None)
            k_bufs[l_idx][:, :, :T_prompt, :].copy_(k_pre)
            v_bufs[l_idx][:, :, :T_prompt, :].copy_(v_pre)
        h_last = self.ln_f(x[:, -1:, :].to(dtype))
        if include_lm_head:
            next_tok = self.lm_head(h_last).argmax(dim=-1)
        else:
            next_tok = prompt_ids[:, -1:].clone()
        generated = [next_tok.clone()]

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_prefill = time.perf_counter() - t0

        # 2. Timed CUDA-Graph Static KV-Cached Decode phase (zero per-step allocations!)
        out_tokens = torch.zeros((B, max_new_tokens), dtype=torch.long, device=device)
        out_tokens[:, 0:1].copy_(next_tok)
        s_mask[..., :T_prompt] = 0.0
        s_tok.copy_(next_tok)
        t_dec0 = time.perf_counter()
        for step in range(max_new_tokens - 1):
            pos_id = min(T_prompt + step, max_total_len - 1)
            s_pos_grid.fill_(pos_id)
            s_pos_idx.fill_(pos_id)
            s_mask[..., pos_id] = 0.0
            if graph is not None:
                graph.replay()
            else:
                _decode_body()
            if include_lm_head:
                s_tok.copy_(s_out_tok)
                out_tokens[:, step + 1 : step + 2].copy_(s_out_tok)
            else:
                out_tokens[:, step + 1 : step + 2].copy_(s_tok)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_decode = time.perf_counter() - t_dec0
        t_total = t_prefill + t_decode
        out_ids = torch.cat([prompt_ids, out_tokens], dim=1)
        total_gen_tokens = B * max_new_tokens
        return out_ids, {
            "engine": "cudagraph_static_kv" if graph is not None else "static_kv_eager",
            "include_lm_head": include_lm_head,
            "batch_size": B,
            "prompt_len": T_prompt,
            "new_tokens_per_seq": max_new_tokens,
            "kv_cache_bytes": kv_bytes,
            "prefill_ms": round(t_prefill * 1000.0, 2),
            "decode_ms": round(t_decode * 1000.0, 2),
            "total_ms": round(t_total * 1000.0, 2),
            "decode_tokens_per_sec": round(total_gen_tokens / max(t_decode, 1e-9), 1),
            "end_to_end_tokens_per_sec": round(total_gen_tokens / max(t_total, 1e-9), 1),
        }
