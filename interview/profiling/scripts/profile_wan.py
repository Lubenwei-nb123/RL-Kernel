"""Reproducible CUDA/Triton/ATen profiling targets for Wan PRs (#1378, #1379, #1380)."""
import argparse, os, torch

def run_pr1378():
    from rl_engine.backends.cuda.wan.timestep_condition import WanTimestepConditionCudaOp
    torch.backends.cuda.matmul.allow_tf32 = False
    H, T = 5120, 4
    op = WanTimestepConditionCudaOp()
    ts = torch.tensor([0.0, 250.0, 833.3333129882812, 1000.0], device="cuda", dtype=torch.float32)
    w1 = torch.randn((H, 256), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b1 = torch.randn((H,), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn((H, H), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b2 = torch.randn((H,), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wp = torch.randn((6 * H, H), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    bp = torch.randn((6 * H,), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy_t = torch.randn((T, H), device="cuda", dtype=torch.bfloat16)
    dy_p = torch.randn((T, 6 * H), device="cuda", dtype=torch.bfloat16)
    # Warmup
    temb, proj = op(ts, w1, b1, w2, b2, wp, bp)
    torch.autograd.grad((temb, proj), (w1, b1, w2, b2, wp, bp), (dy_t, dy_p))
    torch.cuda.synchronize()
    # Profile
    torch.cuda.profiler.start()
    temb, proj = op(ts, w1, b1, w2, b2, wp, bp)
    torch.autograd.grad((temb, proj), (w1, b1, w2, b2, wp, bp), (dy_t, dy_p))
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()

def run_pr1379():
    os.environ["RL_KERNEL_WAN_TOKEN_LINEAR_BACKEND"] = "triton"
    from rl_engine.backends.cuda.gemm.wan_ffn_up_gelu import wan_ffn_up_gelu
    M, K, N = 9360, 1536, 8960
    x = (torch.randn((M, K), device="cuda") / (K ** 0.5)).bfloat16().detach().requires_grad_(True)
    w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b = (torch.randn((N,), device="cuda") * 0.05).bfloat16().detach().requires_grad_(True)
    dy = (torch.randn((M, N), device="cuda") / (N ** 0.5)).bfloat16()
    # Warmup
    y = wan_ffn_up_gelu(x, w, b); y.backward(dy)
    x.grad = w.grad = b.grad = None; torch.cuda.synchronize()
    # Profile
    torch.cuda.profiler.start()
    y = wan_ffn_up_gelu(x, w, b)
    y.backward(dy)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()

def run_pr1380():
    from rl_engine.ops.wan.renoise_step import wan_renoise_step, wan_renoise_logprob
    from rl_engine.reference.wan.renoise_step import (
        SELF_FORCING_NOMINAL_STEPS, RecordedSigmaPair, self_forcing_shifted_schedule,
    )
    sigmas, _ = self_forcing_shifted_schedule()
    vals = [float(sigmas[1000 - nom].item()) for nom in SELF_FORCING_NOMINAL_STEPS] + [0.0]
    pair = RecordedSigmaPair.from_values(vals[1], vals[2])
    shape = (4, 16, 3, 60, 104)
    x = torch.randn(shape, device="cuda", dtype=torch.float32)
    v = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    eps = torch.randn(shape, device="cuda", dtype=torch.float32)
    grad_lp = torch.full((shape[0],), float(16 * 3 * 60 * 104), device="cuda", dtype=torch.float32)
    # Warmup
    _, x_next = wan_renoise_step(x, v, pair, noise=eps)
    v_req = v.clone().requires_grad_(True)
    lp = wan_renoise_logprob(x, v_req, x_next, pair)
    torch.autograd.grad(lp, (v_req,), grad_lp)
    torch.cuda.synchronize()
    # Profile (limit to first 10 representative launches of step + logprob + pairwise-tree)
    torch.cuda.profiler.start()
    _, x_next = wan_renoise_step(x, v, pair, noise=eps)
    v_req = v.clone().requires_grad_(True)
    lp = wan_renoise_logprob(x, v_req, x_next, pair)
    torch.autograd.grad(lp, (v_req,), grad_lp)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--target", required=True, choices=["pr1378", "pr1379", "pr1380"])
    args = p.parse_args()
    globals()[f"run_{args.target}"]()
