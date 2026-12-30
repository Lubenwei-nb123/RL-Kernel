"""Reproducible CUDA/Triton kernel profiling targets for GLM-5.4 PRs (#1403-#1406).

Run each target from its corresponding PR branch (or origin/test-glm-54 once merged)
with Nsight Compute, e.g.:
  ncu --target-processes all --profile-from-start off --set full \
      -o pr1403 .venv/bin/python interview/profiling/scripts/profile_glm54.py --target pr1403
"""

import argparse
import torch


def run_pr1403():
    from rl_engine.kernels.ops.cuda.moe.route_plan import (
        build_plan_cuda,
        combine_cuda,
        dispatch_backward_cuda,
    )

    T, H, E, K = 4096, 6144, 256, 8
    g = torch.Generator(device="cuda").manual_seed(0)
    ids = torch.rand(T, E, generator=g, device="cuda").topk(K, dim=-1).indices.to(torch.int32)
    y_rows = torch.randn(T * K, H, generator=g, device="cuda", dtype=torch.bfloat16)
    shared = torch.randn(T, H, generator=g, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn(T, H, generator=g, device="cuda", dtype=torch.bfloat16)
    dx_rows = torch.randn(T * K, H, generator=g, device="cuda", dtype=torch.float32)
    dx_shared = torch.randn(T, H, generator=g, device="cuda", dtype=torch.float32)

    # Warmup
    plan = build_plan_cuda(ids, E, top_k=K)
    _ = combine_cuda(y_rows, plan, shared, residual)
    _ = dispatch_backward_cuda(dx_rows, plan, dx_shared)
    torch.cuda.synchronize()

    # Profiled region: count_kernel, scan_kernel, scatter_kernel<int, 8>,
    # slot_sum_kernel<bf16, bf16, bf16, 8>, slot_sum_kernel<fp32, fp32, fp32, 8>
    torch.cuda.profiler.start()
    plan = build_plan_cuda(ids, E, top_k=K)
    out = combine_cuda(y_rows, plan, shared, residual)
    dx = dispatch_backward_cuda(dx_rows, plan, dx_shared)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    return out, dx


def run_pr1404():
    from rl_engine.models.glm_loop.damp_gate import GlmLoopDampGate

    T, H = 4096, 6144
    gate = GlmLoopDampGate(hidden_size=H, cycles=2, dtype=torch.bfloat16, device="cuda")
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dout = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)

    # Warmup
    out = gate(x, y)
    out.backward(dout)
    x.grad = y.grad = None
    gate.zero_grad()
    torch.cuda.synchronize()

    # Profiled region: _damp_gate_fwd_kernel, _damp_gate_bwd_dx_dy_kernel,
    # _dw_stage1/2_kernel, _db_stage1/2_kernel
    torch.cuda.profiler.start()
    out = gate(x, y)
    out.backward(dout)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def run_pr1405():
    from rl_engine.backends.extension import _C
    from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_tree_gemm
    from rl_engine.models.glm_loop.mlp import (
        GLM54_DENSE_INTERMEDIATE_SIZE,
        GLM54_HIDDEN_SIZE,
    )

    T, H, I = 128, GLM54_HIDDEN_SIZE, GLM54_DENSE_INTERMEDIATE_SIZE
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
    w_gu_t = torch.randn(H, 2 * I, device="cuda", dtype=torch.bfloat16)
    gu = torch.randn(T, 2 * I, device="cuda", dtype=torch.bfloat16)
    dact = torch.randn(T, I, device="cuda", dtype=torch.bfloat16)

    # Warmup (fused=False exercises the fixed _det_gemm_tree_reduce_kernel grid)
    _ = _C.swiglu_packed_forward(gu)
    _ = _C.swiglu_packed_backward(dact, gu)
    _ = _triton_tree_gemm(x, w_gu_t, fused=False)
    torch.cuda.synchronize()

    # Profiled region: swiglu_packed_{fwd,bwd}_kernel, _det_gemm_tree_leaf_kernel,
    # _det_gemm_tree_reduce_kernel (levels 0..k)
    torch.cuda.profiler.start()
    _ = _C.swiglu_packed_forward(gu)
    _ = _C.swiglu_packed_backward(dact, gu)
    _ = _triton_tree_gemm(x, w_gu_t, fused=False)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def run_pr1406():
    from rl_engine.backends.cuda.logprob.vocab_parallel_logp import (
        CudaVocabParallelLogprobOp,
    )
    from rl_engine.backends.cuda.norm.rmsnorm import RMSNormCuda
    from rl_engine.models.glm_loop.vocab_logp import (
        GLM54_DEFAULT_NUM_VOCAB_TILES,
        GLM54_DEFAULT_PADDED_VOCAB,
        GLM54_EOS_TOKEN_IDS,
        GLM54_FINAL_RMSNORM_EPS,
        GLM54_HIDDEN_SIZE,
        GLM54_VOCAB_SIZE,
        glm54_logprob_contract,
    )

    T, H, V_real, V_pad = (
        64,
        GLM54_HIDDEN_SIZE,
        GLM54_VOCAB_SIZE,
        GLM54_DEFAULT_PADDED_VOCAB,
    )
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w_norm = torch.ones(H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    logits = torch.randn(T, V_pad, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    targets = torch.randint(0, V_real, (T,), device="cuda", dtype=torch.long)
    targets[0], targets[-1] = -100, GLM54_EOS_TOKEN_IDS[0]
    active = torch.ones(T, device="cuda", dtype=torch.bool)
    active[0] = False
    contract = glm54_logprob_contract(
        num_tokens=T,
        active_mask=active,
        tp_rank=0,
        tp_world_size=1,
        real_vocab_size=V_real,
        padded_vocab_size=V_pad,
    )
    logp_op = CudaVocabParallelLogprobOp()

    # Warmup
    xn = RMSNormCuda.apply(x.contiguous(), w_norm.contiguous(), None, float(GLM54_FINAL_RMSNORM_EPS))
    lp, lse = logp_op(
        logits,
        targets,
        contract=contract,
        num_vocab_tiles=GLM54_DEFAULT_NUM_VOCAB_TILES,
    )
    (xn.sum() + lp.sum() + 0.5 * lse.sum()).backward()
    x.grad = w_norm.grad = logits.grad = None
    torch.cuda.synchronize()

    # Profiled region: rmsnorm_fwd_kernel, deterministic_logp_tile_stats_kernel,
    # deterministic_logp_backward_kernel, rmsnorm_bwd_dx_kernel,
    # reduce_rows_fp32_left_fold_kernel
    torch.cuda.profiler.start()
    xn = RMSNormCuda.apply(x.contiguous(), w_norm.contiguous(), None, float(GLM54_FINAL_RMSNORM_EPS))
    lp, lse = logp_op(
        logits,
        targets,
        contract=contract,
        num_vocab_tiles=GLM54_DEFAULT_NUM_VOCAB_TILES,
    )
    (xn.sum() + lp.sum() + 0.5 * lse.sum()).backward()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--target", required=True, choices=["pr1403", "pr1404", "pr1405", "pr1406"])
    args = p.parse_args()
    globals()[f"run_{args.target}"]()
