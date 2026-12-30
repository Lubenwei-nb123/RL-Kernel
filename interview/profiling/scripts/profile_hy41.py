"""Reproducible Triton kernel profiling targets for Hy4.1-flash PRs (#1483, #1501-#1505, #1619).

Run each target from its corresponding PR branch (or origin/test-hy4.1-flash once merged)
with Nsight Compute, e.g.:
  ncu --target-processes all --profile-from-start off --set full \
      -o pr1501 .venv/bin/python interview/profiling/scripts/profile_hy41.py --target pr1501
"""

import argparse
import torch


def run_pr1483():
    from rl_engine.models.hy41_flash.router import hy41_sigmoid_topk_router

    T, H, E = 4096, 3072, 512
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(E, H, device="cuda", dtype=torch.float32, requires_grad=True)
    b = torch.zeros(E, device="cuda", dtype=torch.float32)

    weights, _ = hy41_sigmoid_topk_router(x, w, b)
    weights.sum().backward()
    x.grad = w.grad = None
    torch.cuda.synchronize()

    torch.cuda.profiler.start()
    weights, _ = hy41_sigmoid_topk_router(x, w, b)
    weights.sum().backward()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def run_pr1501():
    from rl_engine.models.hy41_flash.gated_mla import (
        apply_hy41_interleaved_mrope,
        compute_interleaved_mrope_cos_sin,
        hy41_sigmoid_gate_mul,
        hy41_sink_attention,
    )

    B, H, S, D_QK, D_V = 1, 32, 1024, 256, 256
    q = torch.randn(B, H, S, D_QK, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, H, S, D_QK, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, H, S, D_V, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    sinks = torch.zeros(H, device="cuda", dtype=torch.float32, requires_grad=True)
    gate = torch.randn(B, H, S, D_V, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    pos3 = torch.arange(S, device="cuda").view(1, 1, S).expand(3, B, S)
    cos_h, sin_h = compute_interleaved_mrope_cos_sin(pos3, rope_dim=64, rope_theta=1e7)

    qr = apply_hy41_interleaved_mrope(q[..., 192:], cos_h, sin_h)
    y = hy41_sigmoid_gate_mul(hy41_sink_attention(q, k, v, sinks, scale=D_QK**-0.5), gate)
    (y.sum() + qr.sum()).backward()
    q.grad = k.grad = v.grad = sinks.grad = gate.grad = None
    torch.cuda.synchronize()

    torch.cuda.profiler.start()
    qr = apply_hy41_interleaved_mrope(q[..., 192:], cos_h, sin_h)
    y = hy41_sigmoid_gate_mul(hy41_sink_attention(q, k, v, sinks, scale=D_QK**-0.5), gate)
    (y.sum() + qr.sum()).backward()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def run_pr1502():
    from rl_engine.models.hy41_flash.swa_mla import hy41_swa_512_attention

    T, H, D = 2048, 64, 256
    q = torch.randn(T, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(T, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(T, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gate = torch.randn(T, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    sinks = torch.zeros(H, device="cuda", dtype=torch.float32, requires_grad=True)
    cu = [0, 1024, 2048]

    out = hy41_swa_512_attention(
        q, k, v, sinks, cu_seqlens_q=cu, cu_seqlens_k=cu, gate=gate, window_size=512
    )
    out.sum().backward()
    q.grad = k.grad = v.grad = gate.grad = sinks.grad = None
    torch.cuda.synchronize()

    torch.cuda.profiler.start()
    out = hy41_swa_512_attention(
        q, k, v, sinks, cu_seqlens_q=cu, cu_seqlens_k=cu, gate=gate, window_size=512
    )
    out.sum().backward()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def run_pr1503():
    from rl_engine.backends.shared.triton.hy41_flash.engram import (
        engram_per_head_rmsnorm_triton,
    )
    from rl_engine.models.hy41_flash.engram import hy41_engram_4stream_inject

    T, HC, H = 2048, 4, 3072
    raw_emb = torch.randn(T, 16, 96, device="cuda", dtype=torch.bfloat16)
    norm_w = torch.ones(16, 96, device="cuda", dtype=torch.bfloat16)
    hidden = torch.randn(T, HC, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    keys = torch.randn(T, HC, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    value = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    nkw = torch.ones(HC, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    nqw = torch.ones(HC, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    pg = torch.ones(H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    hcs = (
        torch.randn(HC, H, device="cuda", dtype=torch.bfloat16) * 0.05
    ).detach().requires_grad_(True)
    ple = torch.ones(T, device="cuda", dtype=torch.bool)

    _ = engram_per_head_rmsnorm_triton(raw_emb, norm_w)
    out = hy41_engram_4stream_inject(hidden, keys, value, nkw, nqw, pg, hcs, ple)
    out.sum().backward()
    for t in (hidden, keys, value, nkw, nqw, pg, hcs):
        t.grad = None
    torch.cuda.synchronize()

    torch.cuda.profiler.start()
    _ = engram_per_head_rmsnorm_triton(raw_emb, norm_w)
    out = hy41_engram_4stream_inject(hidden, keys, value, nkw, nqw, pg, hcs, ple)
    out.sum().backward()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def run_pr1504():
    from rl_engine.models.hy41_flash.lora import hy41_unmerged_lora_linear

    T, IN, OUT, R = 2048, 1536, 3072, 16
    x = torch.randn(T, IN, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w_base = torch.randn(OUT, IN, device="cuda", dtype=torch.bfloat16)
    lora_a = torch.randn(R, IN, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    lora_b = torch.randn(OUT, R, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    res = torch.randn(T, OUT, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    y = hy41_unmerged_lora_linear(
        x, lora_a, lora_b, alpha=32.0, base_weight=w_base, residual=res
    )
    y.sum().backward()
    x.grad = lora_a.grad = lora_b.grad = res.grad = None
    torch.cuda.synchronize()

    torch.cuda.profiler.start()
    y = hy41_unmerged_lora_linear(
        x, lora_a, lora_b, alpha=32.0, base_weight=w_base, residual=res
    )
    y.sum().backward()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def run_pr1505():
    from rl_engine.models.hy41_flash.cp_window_group import (
        Hy41CPShardPlan,
        cp_indexpool_compress_fp32,
        cp_indexpool_select_global,
        hy41_cp_sparse_attention,
        hy41_cp_swa_attention,
    )

    S = 2048
    plan = Hy41CPShardPlan.even(total_len=S, cp_rank=0, cp_world_size=1)
    q_swa = torch.randn(S, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k_swa = torch.randn(S, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v_swa = torch.randn(S, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    sinks = torch.zeros(16, device="cuda", dtype=torch.float32, requires_grad=True)
    k_idx = torch.randn(S, 128, device="cuda", dtype=torch.bfloat16)
    wv = (torch.randn(128, 128, device="cuda", dtype=torch.float32) * 0.05).detach()
    wg = (torch.randn(128, 128, device="cuda", dtype=torch.float32) * 0.05).detach()
    pb = torch.zeros(4, 128, device="cuda", dtype=torch.float32)
    nw = torch.ones(128, device="cuda", dtype=torch.float32)
    q_idx = torch.randn(S, 16, 128, device="cuda", dtype=torch.float32)
    qw = torch.randn(S, 16, device="cuda", dtype=torch.float32)

    # Warmup
    hy41_cp_swa_attention(q_swa, k_swa, v_swa, sinks, plan=plan, window_size=512).sum().backward()
    gk = cp_indexpool_compress_fp32(k_idx, wv, wg, pb, nw, plan=plan)
    idx = cp_indexpool_select_global(q_idx, qw, gk, plan=plan)
    q_swa.grad = k_swa.grad = v_swa.grad = sinks.grad = None
    hy41_cp_sparse_attention(q_swa, k_swa, v_swa, sinks, idx, plan=plan).sum().backward()
    q_swa.grad = k_swa.grad = v_swa.grad = sinks.grad = None
    torch.cuda.synchronize()

    # Profiled
    torch.cuda.profiler.start()
    hy41_cp_swa_attention(q_swa, k_swa, v_swa, sinks, plan=plan, window_size=512).sum().backward()
    gk = cp_indexpool_compress_fp32(k_idx, wv, wg, pb, nw, plan=plan)
    idx = cp_indexpool_select_global(q_idx, qw, gk, plan=plan)
    hy41_cp_sparse_attention(q_swa, k_swa, v_swa, sinks, idx, plan=plan).sum().backward()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def run_pr1619():
    from rl_engine.integrations.hy41_flash.mlite_model import _ieee_fp32_bmm

    a = torch.randn((32, 2048, 256), device="cuda", dtype=torch.float32)
    b = torch.randn((32, 256, 2048), device="cuda", dtype=torch.float32)
    _ = _ieee_fp32_bmm(a, b)
    torch.cuda.synchronize()

    torch.cuda.profiler.start()
    _ = _ieee_fp32_bmm(a, b)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--target",
        required=True,
        choices=["pr1483", "pr1501", "pr1502", "pr1503", "pr1504", "pr1505", "pr1619"],
    )
    args = p.parse_args()
    globals()[f"run_{args.target}"]()
