# RL-Kernel 16 个 PR 的 SM120 Nsight Compute (`ncu`) 硬件微架构深度分析报告

> **采集环境**：NVIDIA RTX PRO 5000 72GB Blackwell (`sm_120`, 110 SMs, `76.37 GB` GDDR7, `100.66 MB` L2 Cache, `102.40 KB` Shared Memory / SM, `65,536` Regs / SM, `48` Warps / SM) · CUDA `13.1` · Nsight Compute `2025.4.0`  
> **数据溯源**：全部原始指标均来自 [`csv/parsed_ncu_summary.json`](./csv/parsed_ncu_summary.json) 与 `ncu_rep/pr*.ncu-rep`（共 14 套采集套件、98 次 Kernel Launch）。

---

## 0. 执行摘要：从 NCU 计数器提炼的 7 个面试级核心洞察

1. **全系列 14 套自定义算子 100% 零寄存器溢出（`Local Memory Spilling Requests = 0`）**  
   覆盖所有 CUDA 与 Triton Kernel——直接验证了我们在 `#1501`（`32×32 → 16×16` Tile + 延迟 `V` 加载 + 增量指针 + `bwd_dkv num_stages=1`）、`#1502`（`int32` 块内偏移 + 延迟 `v_blk`）与 `#1505` 上的寄存器压力优化彻底生效。
2. **A/B 微架构铁证：IEEE FP32 `tl.dot` 的 `64×64×32` vs `32×64×32` MIO 拥堵悬崖（`4.7×` IPC 差距）**  
   - `#1619` `_ieee_fp32_bmm_kernel`（`BLOCK_M=64, BLOCK_N=64, BLOCK_K=32`, `num_warps=4`）：**`SM=67.06%`, `IPC=2.69`, `CPI=4.42`**，首要 Stall 是良性的 `not_selected=1.27`（计算密集健康态）。
   - `#1483` `_hy41_fp32_linear_kernel` 与 `#1504` `_hy41_lora_ieee_matmul_kernel`（`BLOCK_M=32, BLOCK_N=64, BLOCK_K=32`, `num_warps=4`）：**`SM=13.24%–14.27%`, `IPC=0.57`, `CPI=30.2–33.3`**，L1/TEX 吞吐高达 `97.7%–98.3%`，核心瓶颈是 **`stall_mio_throttle = 16.09–17.77`** 与 **`short_scoreboard = 7.82–8.78`**！将 `BLOCK_M` 从 `32` 翻倍到 `64` 可将每次共享内存读取对应的算术强度翻倍，直接打穿 MIO 队列瓶颈，实现近 **4.7×** 的 SM 利用率与 IPC 提升。
3. **差 60 字节跌落一半 Occupancy 的经典案例（`#1501` `_hy41_sink_attn_fwd_kernel`）**  
   SM120 每个 SM 的共享内存配置为 `102.40 KB`（`100 KiB`），2 Blocks/SM 的红线是 `51.20 KB/Block`。`_hy41_sink_attn_fwd_kernel` 实际占用 `50.24 KB` 动态 SMEM + `1.02 KB` 驱动 SMEM = **`51.26 KB`**——仅仅超出红线 **60 字节**，导致 `Block Limit Shared Mem = 1`（尽管寄存器支持 4 Blocks/SM！），Occupancy 被锁死在 **`8.33%`**（每 SM 仅 4 Warp，即每个 Warp Scheduler 仅 1 个 Warp，完全丧失延迟隐藏能力，`short_scoreboard=5.22`, `SM=16.27%`）。
4. **连续 SWA vs 间接 Gather 稀疏注意力的缓存层级真相（`#1505`）**  
   相同 Shape（`S=2048, 16H×128D`）下，连续滑窗 `_hy41_cp_swa_{fwd,bwd_dq}` 的 L1 Hit Rate 为 **`48.1%–52.3%`**；而间接索引 `_hy41_cp_sparse_{fwd,bwd_dq,bwd_dkv_canonical}` 的 L1 Hit Rate 骤降至 **`7.5%–9.5%`**（离散 `indices_local` / CSR `q_list` 破坏空间局部性），但 Blackwell 高达 **`100.66 MB` 的片上 L2 Cache** 兜住了 **`99.56%–99.66%`** 的 L2 Hit Rate（DRAM 占比 `< 0.35%`），瓶颈落在片上 L1/MIO 管道而非 HBM/GDDR7。
5. **确定性算子照样可以逼近硬件 Roofline 极限（`#1379` 距 cuBLAS 仅 1.4%，流式算子跑满 94.7% GDDR7）**  
   - `#1379` `_wan_ffn_up_gelu_fwd_kernel`（`9360×1536×8960` BF16 确定性融合 GEMM+Bias+GELU）：端到端前向 wall-clock **`1.364 ms`** vs 原生 cuBLAS+`F.gelu` **`1.345 ms`**（仅差 **1.4%**），NCU 显示 Tensor 管道达 **`64.8%`**、L2 Hit **`87.72%`**，反向 `_wan_gemm_kernel` Tensor 达 **`76.0%–76.4%`**。
   - 多款向量化流式确定性算子直逼本机 GDDR7 带宽天花板（`~1,120 GB/s`, `94.7%` SOL）：`#1405` `_det_gemm_tree_reduce_kernel` **`1,120 GB/s (94.66%)`**、`#1378` `det_linear_dinput_partial_kernel` **`1,120 GB/s (94.60%)`**、`#1379` `_dbias_stage1` **`1,120 GB/s (93.49%)`**、`#1502` `_hy41_swa_sigmoid_gate_fwd` **`1,100 GB/s (93.02%)`**、`#1403` `slot_sum_kernel<bf16,K=8>` **`1,080 GB/s (91.08%)`**、`#1404` `_damp_gate_fwd_kernel` **`1,050 GB/s (89.37%)`**。
6. **纯 PyTorch 确定性实现的隐藏杀手：Launch 风暴 + `isfinite` 同步开销（`#1380`）**  
   `#1380`（`B=4, D=299,520`）一次 `step + logprob fwd/bwd` 竟触发了 **85 次 ATen CUDA Kernel Launch**，GPU 净执行时间仅 **`160.9 us`**，而 Wall-clock 高达 **`574 us`**（**3.6× Host Launch & Sync 放大**）！NCU 原始记录暴露了两大根源：(a) `validate_step_tensors` 的 `torch.isfinite(t).all().item()` 每个张量就发射 **5 个独立 Kernel**（`Abs → CompareEq → CompareEq → Mul<bool> → reduce_all`）并触发一次 D2H 同步；(b) `_pairwise_tree_sum_rows_fp32` 展开了 `F.pad(299520→524288)` + 19 轮全局显存折半 Add Launch。
7. **确定性串行归约的尾效应（Under-Occupancy）定量暴露（`#1503`, `#1406`, `#1501/#1502/#1505`）**  
   - `#1503` `_hy41_engram_param_reduce_kernel` 单次 `250 us` × 4 次 = **`1.00 ms`**（占整个 Engram 反向总耗时 **>55%**！），原因竟是 Grid 只有 `48`（或 `12`）个 Block 跑在 `110` SM 的 GPU 上，Occupancy 仅 **`8.3%`**、DRAM 仅 `34.5% (412 GB/s)` / `8.5% (101 GB/s)`！改造成 `#1404` 风格的 2-stage 分块归约可立刻加速 **3×+** 且保持 0-bit 确定性。
   - 同样，单 Warp/Head 串行归约 `_hy41_*_dsink_reduce_kernel`（`occ=2.08%`, `62–221 us`）与 `reduce_rows_fp32_left_fold_kernel`（`grid=24`, `occ=16.6%`, `30.5 us`）也清晰量化了“严格从左到右串行折叠”的硬件代价。

---

## 1. 全量 14 套 PR 核心 Kernel 实测指标总表（SM120）

> 字段说明：`Dur` 耗时（μs）；`SM%` / `MEM%` / `DRAM%` 为 NCU Speed-Of-Light 百分比；`BW` 实测 DRAM 带宽（GB/s）；`L1/L2 Hit` 缓存命中率；`IPC` 执行期 IPC；`Regs` 单线程寄存器；`Smem` 动态+静态共享内存（KB）；`Spill` Local Memory 溢出请求数（全表均为 `0`）；`Occ` 实测/理论 Occupancy（括号内为硬件限制因子）；`Top Stall` 排名第一的 Warp Stall 原因（cycles/issue）。

### 1.1 Wan 系列（`#1378`, `#1379`, `#1380`）

| PR & 测试 Shape | Kernel | Grid / Block | Dur (μs) | SM% | DRAM% (BW) | L1 / L2 Hit | IPC | Regs / Smem | Occ (Limiter) | Top Stall | Roofline 诊断 |
|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| `#1378` Wan-14B `H=5120, T=4` | `wan_timestep_sinusoid_kernel` | `(2,1) / (256)` | 2.82 | 0.1 | 0.2 (2.8) | 9.7 / 87.0% | 0.56 | 30 / 0 KB | 16.6/100% (W) | `long_sb=4.39` | 极小 Grid 延迟主导 |
| `#1378` (`H→6H`, `5120→30720`) | `det_linear_forward_bf16_mma` | `(240,1) / (256)` | 312.7 | 5.4 | **85.4 (1020)** | 18.0 / 2.8% | 0.23 | 88 / 0 KB | 32.2/33.3% (R) | `long_sb=56.23` | **纯带宽受限 GEMV** (`__ldcs` 流读权重) |
| `#1378` (`dX` Stage 1) | `det_linear_dinput_partial` | `(20,480) / (256)` | 307.8 | 85.4 | **94.6 (1120)** | 63.0 / 2.6% | 1.32 | 40 / 0 KB | 94.4/100% (R/W) | `long_sb=25.44` | **教科书级 GDDR7 满载** |
| `#1378` (`dX` Stage 2) | `det_fold_chunks_kernel` | `(80,1) / (256)` | 39.9 | 8.1 | **84.0 (985)** | 0.1 / 0.5% | 0.21 | 40 / 0 KB | 16.6/100% (R/W) | `long_sb=34.95` | 带宽受限（80 Block 略欠波次） |
| `#1378` (`dW`) | `det_linear_dweight_kernel` | `(614400,1) / (256)` | 1110.0 | **77.6** | 20.9 (250) | **89.4** / 44.6% | **3.12** | 40 / 0 KB | 83.7/100% (R/W) | `not_sel=3.75` | **计算/L1 受限**（标量 FMA + 高 L1 复用） |
| `#1379` `9360×1536×8960` BF16 | `_wan_ffn_up_gelu_fwd_kernel` | `(74,70) / (256)` | 2070.0* | **64.8** | 21.2 (253) | 0.1 / **87.7%** | 0.81 | 176 / 65.5 KB | 16.7/16.7% (R/S) | `wait=3.52` | **Tensor Core 计算受限**（Tensor=64.8%） |
| `#1379` | `_wan_gelu_tanh_bwd_kernel` | `(81900,1) / (128)` | 718.3 | 22.0 | **92.8 (1110)** | 28.4 / 0.3% | 0.88 | 38 / 4.1 KB | 96.0/100% (R/W) | `long_sb=18.17` | **GDDR7 带宽打满** |
| `#1379` (Row07 复用 `dX/dW`) | `_wan_gemm_kernel` (×2) | `(74,12)/(70,12) / 256` | 1760 / 1740 | **76.4** | 68.1 (813) | 0.0 / 65.2% | 0.75 | 142–158 / 65.5 KB | 16.7/16.7% (R/S) | `math_pipe=4.03` | **Tensor Core + 带宽双饱和** |
| `#1379` (`db` Stage 1 / 2) | `_dbias_stage1` / `_stage2` | `(37,70)` / `(70,1)` | 304.6 / 6.9 | 9.1 / 1.7 | **93.5 (1120)** / 16.5 | 0.0 / 0.1% | 0.23 | 19 / 0 KB | 94.9 / 8.3% | `long_sb=194.6` | Stage 1 满带宽，Stage 2 尾延迟 |
| `#1380` `B=4, D=299520` | 85× ATen Elem / `isfinite` / 19-stage Tree | `(1170,1) / (128)` 等 | 4.8–8.3 / 次 (总 160.9 GPU / 574 Wall) | 3.5–12.7 | 12.9–61.0 (153–675) | 0–44% / 1–37% | 0.13–1.0 | 26–40 / 0–0.5 KB | 44–61% | `long_sb=33–174` | **Host Launch 风暴 + `isfinite` 同步主导** |

*\*注：NCU 采集带硬件计数器重放时单次内核时间受 clock-locking（Base Clock）影响；无 NCU 干扰下 CUDA Event 实测 `#1379` 前向为 `1.364 ms` vs cuBLAS+`F.gelu` `1.345 ms`（+1.4%）。*

### 1.2 GLM-5.4 系列（`#1403`, `#1404`, `#1405`, `#1406`）

| PR & 测试 Shape | Kernel | Grid / Block | Dur (μs) | SM% | DRAM% (BW) | L1 / L2 Hit | IPC | Regs / Smem | Occ (Limiter) | Top Stall | Roofline 诊断 |
|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| `#1403` `T=4096, H=6144, E=256, K=8` | `count_kernel` | `(64,1) / (512)` | 3.30 | 3.0 | 3.6 (41.6) | 0.0 / 27.0% | 0.48 | 40 / 1.0 KB | 31.7/100% (R/W) | `long_sb=11.36` | 极快 SMEM 直方图（3.3 μs） |
| `#1403` | `scan_kernel` | `(1,1) / (1024)` | 20.26 | 0.1 | 0.3 (3.7) | 53.6 / 73.7% | 0.20 | 30 / 0.1 KB | 60.9/66.7% (W) | **`barrier=108.3`** | 单 Block 同步延迟主导（仍仅 20 μs） |
| `#1403` | `scatter_kernel<int,8>` | `(64,1) / (512)` | 5.76 | 8.2 | 3.1 (36.1) | 21.1 / 77.2% | 0.34 | 40 / 16.4 KB | 29.9/100% (R/W) | `barrier=8.87` | `__match_any_sync` 无原子重排（5.8 μs） |
| `#1403` (Fwd Combine) | `slot_sum_kernel<bf16,K=8>` | `(4096,3) / (256)` | 499.9 | 7.0 | **91.1 (1080)** | 4.2 / 0.1% | 0.28 | 38 / 0 KB | 81.3/100% (R/W) | `long_sb=136.7` | **GDDR7 满载** (`uint4` 向量化 `load8/store8`) |
| `#1403` (Bwd Fan-In) | `slot_sum_kernel<fp32,K=8>` | `(4096,3) / (256)` | 948.0 | 3.1 | **88.0 (1050)** | 47.9 / 6.4% | 0.10 | 44 / 0 KB | 67.1/83.3% (R) | `long_sb=296.9` | **GDDR7 满载**（FP32 字节数 2×，耗时 1.90×） |
| `#1404` `T=4096, H=6144` BF16 | `_damp_gate_fwd_kernel` | `(4096,1) / (256)` | 106.5 | 34.8 | **89.4 (1050)** | 27.4 / 31.5% | 1.47 | 30 / 0.03 KB | 92.0/100% (W) | `long_sb=24.16` | **GDDR7 带宽主导**（3-pass 融合零中间落盘） |
| `#1404` | `_damp_gate_bwd_dx_dy` | `(4096,1) / (256)` | 191.3 | 21.0 | **88.3 (1040)** | 22.7 / 28.7% | 0.87 | 34 / 0.03 KB | 91.1/100% (R/W) | `long_sb=43.69` | **GDDR7 带宽主导** |
| `#1404` (`dw` / `db`) | `_dw_stage1` / `_dw_stage2` | `(16,48)` / `(48,1)` | 51.9 / 4.1 | 48.2 / 0.9 | **82.9 (970)** / 8.4 | 48.2 / 3.3% | 1.10 | 32 / 0 KB | 56.2 / 8.2% | `long_sb=20.6` | 2-stage 消除大规约串行瓶颈 |
| `#1405` `T=128, H=6144, I=12288` | `swiglu_packed_{fwd,bwd}` | `(6144,1) / (256)` | 12.3 / 13.3 | 45.8 / 49.3 | 45.3 / 64.7 (713) | 16.7 / 16.2% | **2.31** | 16 / 0 KB | 79.7/100% (W) | `long_sb=8.24` | 轻量高效融合激活 |
| `#1405` (K-Tree Leaf) | `_det_gemm_tree_leaf_kernel` | `(256,1,384) / (128)` | 1500.0 | **74.7** | 22.4 (268) | **77.0** / 12.7% | **3.00** | 80 / 0 KB | 49.0/50.0% (R) | `long_sb=2.75` | **FMA 计算受限**（FMA=38.4%, 标量 K-tree） |
| `#1405` (已修复 `gridY`!) | `_det_gemm_tree_reduce` (L0/L1/L2) | `(960,128/64/32) / 128` | 129.0 / 62.2 / 32.2 | 28.5–29.7 | **94.7 (1120)** / **92.5** / 84.9 | 19.9 / 0.2% | 1.19 | 22 / 0 KB | 84.9/100% (W) | `long_sb=29.89` | **GDDR7 理论极速**（体现中间树显存写读代价） |
| `#1406` `T=64, H=6144, V=155648` | `rmsnorm_{fwd,bwd_dx}` | `(64,1) / (512)` | 13.8 / 10.3 | 6.2 / 12.0 | 4.9 / 13.2 (154) | 37–50% / 36–43% | 0.64 | 27–29 / 2.0 KB | 32–33% (W) | `long_sb=17–37` | 小 `T=64` 欠波次（`0.19` waves/SM） |
| `#1406` | `deterministic_logp_tile_stats` | `(64,64) / (64)` | 28.6 | 35.4 | 59.6 (693) | 19.7 / 38.4% | 1.57 | 39 / 0.02 KB | 81.2/100% | `long_sb=16.8` | 向量化 64-tile 扫描，带宽/计算均衡 |
| `#1406` | `deterministic_logp_backward` | `(64,76) / (256)` | 24.4 | **70.8** | **71.9 (816)** | 10.8 / 0.9% | **3.12** | 40 / 0 KB | 85.3/100% (R/W) | `not_sel=3.63` | **计算+带宽双优典范**（单 pass 融合 logp+lse） |
| `#1406` (`dw` 严格左折) | `reduce_rows_fp32_left_fold` | `(24,1) / (256)` | 30.5 | 0.4 | 4.3 (51.7) | 0.0 / 5.9% | 0.07 | 16 / 0 KB | 16.6/100% (W) | `long_sb=111.7` | 严格 `0..T-1` 串行折叠 + 仅 24 Blocks |

### 1.3 Hy4.1-flash 算子、CP 并行与集成核（`#1483`, `#1501`–`#1505`, `#1619`）

| PR & 测试 Shape | Kernel | Grid / Block | Dur (μs) | SM% | MEM% / DRAM% (BW) | L1 / L2 Hit | IPC | Regs / Smem | Occ (Limiter) | Top Stall | Roofline 诊断 |
|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| `#1483` `T=4096, H=3072, E=512` | `_hy41_fp32_linear_kernel` | `(128,8) / (128)` | 2490.0 | 13.2 | **90.6** / 1.9 (22.8) | 0.0 / **94.7%** | 0.57 | 94 / 12.3 KB | 36.0/41.7% (R) | **`mio_throttle=16.1`** | **32×64×32 SMEM/MIO 队列堵死!** |
| `#1483` | `_hy41_sigmoid_topk_fwd` | `(4096,1) / (256)` | 191.4 | **89.9** | 89.9 / 3.7 (43.9) | 47.2 / 7.8% | 1.48 | 30 / 0.03 KB | 95.4/100% (W) | `short_sb=14.87` | 16 轮贪心最小 ID 平局裁决，高片上利用率 |
| `#1483` | `_hy41_sigmoid_topk_bwd_dx` | `(4096,12) / (128)` | 109.8 | **94.1** | 94.1 / 1.2 (13.6) | **88.3** / 77.8% | 2.37 | 40 / 0 KB | 89.6/100% (R/W) | `lg_throttle=5.29` | **稀疏 K=16 Gather 碾压稠密 `[T,512]` GEMM** |
| `#1483` | `_hy41_fp32_dweight_kernel` | `(8,48) / (128)` | 522.0 | **60.9** | 52.1 / 9.4 (113) | 0.0 / **92.0%** | **2.80** | 72 / 16.4 KB | 26.2/41.7% (S) | `not_sel=1.46` | `64×64×32` 健康 FMA 密集（FMA=57.1%） |
| `#1501` `B=1, H=32, S=1024, D=256` | `_hy41_interleaved_mrope` | `(1024,32) / (64)` | 25.8 | 36.1 | 19.1 / 14.7 (173) | 62.2 / 54.0% | 1.62 | 24 / 0 KB | 39.1/100% | `long_sb=6.16` | 轻量高效，无 `gridY` 溢出 |
| `#1501` (**60B SMEM 悬崖!**) | `_hy41_sink_attn_fwd_kernel` | `(64,32) / (128)` | 4890.0 | 16.3 | 70.5 / 1.8 (21.9) | 0.8 / **97.3%** | 0.46 | 128 / **50.24 KB** | **8.3/8.3% (Smem!)** | **`short_sb=5.22`** | `50.24+1.02=51.26 > 51.20 KB` 锁死 1 Blk/SM |
| `#1501` | `_hy41_sink_attn_bwd_dq` | `(64,32) / (128)` | 8210.0 | 15.5 | 80.7 / 1.5 (17.6) | 1.5 / **96.6%** | 0.38 | 150 / 66.56 KB | **8.3/8.3% (Smem!)** | `short_sb=6.65` | 零溢出但受 FP32 SMEM 限制单 Blk/SM |
| `#1501` | `_hy41_sink_attn_bwd_dkv` | `(64,32) / (128)` | 8110.0 | 18.0 | 88.4 / 1.6 (18.8) | 49.8 / 92.7% | 0.50 | 128 / 66.56 KB | **8.3/8.3% (Smem!)** | `short_sb=5.64` | `num_stages=1` 保住 0 spill，同受 SMEM 限制 |
| `#1501` | `_hy41_sigmoid_gate_{fwd,bwd}` | `(8192,1) / (128)` | 36.1 / 52.5 | 44.2 / 35.5 | **80–82.5% (931–967)** | 0.0 / 0.3% | 1.89 | 38–46 / 0 KB | 82.8 / 70.1% | `long_sb=17–20` | 高带宽融合门控 |
| `#1501` | `_hy41_sink_attn_bwd_dsink` | `(32,1) / (32)` | 62.5 | 0.6 | 0.6 / 0.2 (2.2) | 87.4 / 44.9% | 0.03 | 16 / 0 KB | **2.1/50% (SM)** | `long_sb=29.5` | 单 Warp/Head 串行归约 |
| `#1502` `T=2048, H=64, D=256, W=512` | `_hy41_swa_packed_fwd` | `(2048,64) / (128)` | 28090.0 | 29.4 | **83.5** / 0.7 (8.9) | 5.1 / **99.5%** | 1.12 | 72 / 4.1 KB | 58.1/58.3% (R) | **`mio_throttle=9.42`** | 1D Query 向量无 TC 复用换取 0-bit 全模式对齐 |
| `#1502` | `_hy41_swa_packed_bwd_dq` | `(2048,64) / (128)` | 30140.0 | 33.7 | 80.2 / 0.9 (10.7) | 5.3 / **99.4%** | 1.19 | 152 / 4.1 KB | 24.9/25.0% (R) | `mio_throttle=3.09` | 零溢出；L1/MIO 受限 |
| `#1502` | `_hy41_swa_packed_bwd_dkv` | `(2048,64) / (128)` | 52650.0 | 26.7 | 80.1 / 0.6 (7.2) | 21.2 / **99.1%** | 0.82 | **222** / 4.1 KB | 16.6/16.7% (R) | `mio_throttle=3.69` | 222 regs 逼近上限但仍 0 spill |
| `#1502` | `_hy41_swa_sigmoid_gate_{fwd,bwd}` | `(32768,1) / (128)` | 139.7 / 261.1 | 45.3 / 28.4 | **93.0 / 92.5 (1100)** | 0.0 / 0.1% | 1.86 | 38–46 / 0 KB | 82.1 / 72.7% | `long_sb=18–26` | GDDR7 满带宽 |
| `#1503` `T=2048, HC=4, H=3072` | `_hy41_engram_per_head_rmsnorm` | `(32768,1) / (128)` | 32.4 | 63.2 | 63.2 / 16.5 (195) | 42.6 / 17.8% | **2.58** | 20 / 0.02 KB | 82.8/100% (W) | `long_sb=4.51` | 高效片上每头归一化 |
| `#1503` | `_hy41_engram_inject_fwd` | `(2048,4) / (128)` | 131.3 | 46.4 | **84.1 (988)** | 29.6 / 61.7% | 1.73 | 40 / 0.02 KB | 94.0/100% (R/W) | `long_sb=17.82` | **高带宽 4-stream 融合注入** |
| `#1503` | `_hy41_engram_inject_bwd_stream` | `(2048,4) / (128)` | 548.2 | 15.1 | **85.9 (1020)** | 11.5 / 39.2% | 0.62 | 64 / 4.1 KB | 64.5/66.7% (R) | `long_sb=27.95` | 带宽打满，写出 per-token 参数偏导 |
| `#1503` (**最大瓶颈!**) | `_hy41_engram_param_reduce` (×4) | `(48,1)`×3 + `(12,1)` | **252×3 + 248 = 1003** | 0.4–1.6 | 8.5–34.6 (102–412) | 0.0 / 0.2% | 0.12 | 28 / 0 KB | **8.3/100% (W)** | `long_sb=32–33` | **欠波次占反向 >55%！2-stage 可提速 3×+** |
| `#1504` `T=2048, IN=1536, OUT=3072, R=16` | `_hy41_lora_ieee_matmul` (Base) | `(64,48) / (128)` | 3460.0 | 14.3 | **97.8** / 0.8 (9.1) | 0.0 / **96.9%** | 0.57 | 96 / 12.3 KB | 39.8/41.7% (R) | **`mio_throttle=17.8`** | 与 `#1483` 同病：`32×64×32` MIO 拥堵 |
| `#1504` (Rank-16 瘦矩阵) | `_hy41_lora_ieee_matmul` (`A,dB,dh,dA`) | `(64,1)` / `(1,24)` 等 | 82–150 | 5.2–23.9 | 10.7–47.4 | 0.0 / 33–55% | 0.48–1.19 | 48–96 / 12.3 KB | **8.3%** | `short_sb/long_sb` | Rank-16 瘦维度导致波次量化（仅 24–96 Blk） |
| `#1504` | `_hy41_lora_epilogue_add` | `(6144,1) / (128)` | 62.9 | 3.8 | **85.0 (1000)** | 39.7 / 0.6% | 0.16 | 32 / 0 KB | 85.4/100% (W) | `long_sb=207.6` | 单次融合回写打满 GDDR7 |
| `#1505` `S=2048, 16H×128D` | `_hy41_cp_swa_{fwd,bwd_dq}` | `(2048,16) / (128)` | 4120 / 4310 | 39.4 / 38.9 | 85.7 / 81.9 (<0.7 DRAM) | **48.1–52.3%** / **99.2%** | 1.52 / 1.48 | 79–80 / 2.1 KB | 49.6/50.0% (R) | `mio_throttle=4.98` | 连续滑窗高 L1+L2 命中 |
| `#1505` | `_hy41_cp_indexpool_score` | `(2048,16) / (128)` | 944.9 | **87.0** | 87.0 / 1.5 (18.2) | **96.8%** / **93.4%** | **2.72** | 36 / 0.1 KB | **98.1/100%** | `long_sb=5.79` | **教科书级片上计算/L1 高效核** |
| `#1505` (**稀疏 L1 崩塌!**) | `_hy41_cp_sparse_{fwd,bwd_dq,bwd_dkv}` | `(2048,16) / (128)` | 17660 / 18030 / 16650 | 35.7–41.1 | 83.2–86.7 (<0.35 DRAM) | **7.5–9.5%** / **99.6%** | 1.02–1.38 | 64–128 / 2.1 KB | 33.3–66.1% (R) | `mio_throttle=6.4–6.9` | 离散 Gather 击穿 L1，100MB L2 完美兜底 |
| `#1619` `B=32, M=2048, K=256, N=2048` | `_ieee_fp32_bmm_kernel` | `(32,32,32) / (128)` | 2630.0 | **67.1** | 60.6 / 20.3 (241) | 0.0 / **86.1%** | **2.69** | 96 / 32.8 KB | 24.8/25.0% (S) | **`not_selected=1.27`** | **64×64×32 隔离 IEEE FP32 计算标杆!** |

---

## 2. 七大深度微架构案例剖析（面试必考级）

### 案例 1：`64×64×32` vs `32×64×32` —— 为什么同样是 Triton IEEE FP32 `tl.dot`，SM 利用率差了 5 倍？

对比我们的两份实测 NCU 数据（同在 SM120、`num_warps=4`、`input_precision="ieee"`、`enable_fp_fusion=False`）：

| 维度 | `#1483` `_hy41_fp32_linear_kernel` | `#1504` `_hy41_lora_ieee_matmul` (Base) | `#1619` `_ieee_fp32_bmm_kernel` | `#1483` `_hy41_fp32_dweight_kernel` |
|---|---:|---:|---:|---:|
| Tile `(BM, BN, BK)` | `32 × 64 × 32` | `32 × 64 × 32` | **`64 × 64 × 32`** | **`64 × 64 × 32`** |
| Dynamic Smem / Block | `12.29 KB` | `12.29 KB` | `32.77 KB` | `16.38 KB` |
| Registers / Thread | `94` | `96` | `96` | `72` |
| Achieved Occupancy | `35.96%` | `39.75%` | `24.78%` | `26.17%` |
| **SM Compute Throughput** | **`13.24%`** | **`14.27%`** | **`67.06%`** | **`60.87%`** |
| **Executed IPC** | **`0.57`** | **`0.57`** | **`2.69`** | **`2.80`** |
| **CPI** | **`30.22`** | **`33.27`** | **`4.42`** | **`4.49`** |
| L1/TEX Throughput | **`97.68%`** | **`98.28%`** | `60.70%` | `59.90%` |
| Top Stall (`cycles/issue`) | **`mio_throttle = 16.09`** | **`mio_throttle = 17.77`** | **`not_selected = 1.27`** | **`not_selected = 1.46`** |

**根因推导（反直觉但铁证如山）**：
1. 注意 Occupancy：`32×64×32` 的 Occupancy（`36%–40%`）反而比 `64×64×32`（`25%–26%`）**更高**！但性能却惨败近 **5 倍**——这是面试中反驳“Occupancy 越高越快”的教科书级反例。
2. 在 FP32 `input_precision="ieee"` 模式下，Blackwell 无法走 BF16/TF32 Tensor Core，而是把 `tl.dot` 拆解为大量 `FFMA` 指令并反复从 Shared Memory 读取 `LDS.128` 操作数。
3. **计算访存比（Shared Memory Operational Intensity）**：
   - 单个 K-step（`BK=32`）需要从 SMEM 读入 $(BM + BN) \times BK \times 4\text{ B}$，完成 $2 \cdot BM \cdot BN \cdot BK$ FLOPs：
     $$\text{OI}_{\text{SMEM}}(32, 64) = \frac{2 \times 32 \times 64}{4 \times (32 + 64)} = 10.67\text{ FLOP/B}, \qquad \text{OI}_{\text{SMEM}}(64, 64) = \frac{2 \times 64 \times 64}{4 \times (64 + 64)} = 16.00\text{ FLOP/B}\quad (+50\%)$$
   - 更致命的是：在 `32×64×32` 下，每个 Block 只有 4 个 Warp 却有更高并发 Block 数（5 Blocks/SM），所有 Warp 密集发射 `LDS` 指令打爆 SM 共享的 **MIO（Memory Input/Output）指令队列**（`L1/TEX = 98.3%`, `stall_mio_throttle = 17.77`），Warp 根本来不及把操作数送进 FFMA 流水线！
   - 而在 `64×64×32` 下，单线程寄存器内 Accumulator Tile 更大，单次 `LDS` 复用的 FFMA 次数更高，MIO 队列压力瞬间解放（`mio_throttle` 彻底消失），`not_selected = 1.27` 说明调度器每个周期都有充足就绪 Warp 填满 FFMA 管线（`IPC = 2.69–2.80`）！
4. **工程优化结论**：将 `#1483` `_hy41_fp32_linear_kernel` 与 `#1504` `_hy41_lora_ieee_matmul_kernel` 的 `BLOCK_M` 从 `32 → 64`（在不改变 `BLOCK_K=32` 规约树、因此 **0-bit 不变** 的前提下！），预计可将这两个最热 FP32 线性层直接提速 **3×–4×**。

---

### 案例 2：60 字节的代价 —— `#1501` `_hy41_sink_attn_fwd_kernel` 的 Shared Memory Occupancy 悬崖

检查 `pr1501.csv` 的原始 Launch & Occupancy 计数器：
- SM120 共享内存配置：`102.40 KB / SM`（即 `100 KiB = 102,400 B`）
- 驱动保留共享内存：`1.02 KB / Block`（`1,024 B`）
- `_hy41_sink_attn_fwd_kernel` 动态共享内存：`50.24 KB / Block`（`50,240 B`）
- 单 Block 实际占用：`50,240 + 1,024 = 51,264 B` vs 2 Blocks/SM 红线 `51,200 B` → **仅超出 64 字节（NCU 十进制显示差 0.06 KB）！**
- 连锁反应：
  - `Block Limit Registers = 4`、`Block Limit Warps = 12`、`Block Limit SM = 24` —— 全部充裕；
  - 唯独 **`Block Limit Shared Mem = 1`**！
  - 结果每个 SM 只能驻留 **1 个 Block（4 个 Warp）**，分摊到 Blackwell SM 的 4 个 Warp Scheduler 上，**每个调度器仅 1 个 Warp**！
  - 只要这个唯一 Warp 在等待 `STS/LDS` 或 `tl.dot`（`short_scoreboard = 5.22`），调度器就无任何其他 Warp 可切换，导致 `no_eligible` 极高、`IPC = 0.46`、`SM = 16.27%`。
- **为何 SMEM 恰好达到 `50.24 KB`？** 因为为了绕过 SM100 + Triton 3.7.1 将核内 BF16→FP32 cast 偷偷降级为 TF32 的编译器 Bug，我们在 Host 端预先把 `Q, K, V` 转成 FP32，导致 `16 × 256 × 4 B = 16 KB` / Tile，`num_stages = 2` 流水线把 `Q + K + V` 的暂存顶到了 `50.24 KB`！
- **确定性 0-bit 等价优化路径**：
  1. 将 `fwd` 的 `num_stages` 从 `2 → 1`（或将 `D_QK = 256` 拆分为 `D_NOPE = 192` + `D_ROPE = 64` 分段累加——天然契合 MLA 结构，且完全保持 K-tile 顺序），SMEM 立刻降到 `< 35 KB`，直接解锁 **2 Blocks/SM（Occupancy 翻倍 `8.33% → 16.67%`）**；
  2. 在 `bwd_dq` / `bwd_dkv`（当前 `66.56 KB`）同样通过拆 `D_QK` 或流式切分 `D_V = 128 × 2` 将 SMEM 压到 `≤ 49 KB`，预计整条 `#1501` 注意力前反向可获得 **1.6×–2.0×** 加速。

---

### 案例 3：1D Query 向量 vs 2D Tensor Core Tile —— `#1501` vs `#1502` vs `#1505` 的设计权衡

对比三套 Hy4.1 注意力核的 NCU 特征：
- **`#1501` 2D Tile（`BLOCK_M=16, BLOCK_N=16`）**：走 `tl.dot(..., input_precision="ieee")`，`S=1024, 32H×256D` 前向 `4.89 ms`，单元素 FLOP 效率更高，但需要保证 Query 切块与 Prefill/Decode 边界一致。
- **`#1502` 1D Query 向量（`1 Query × 32 Keys × 256D`）**：用元素级 `tl.sum(q[None, :] * k, axis=1)` 代替 `tl.dot`，**彻底消除 Query 维度的 Tile 耦合**，天然保证 `Full Prefill == Chunked Prefill == Packed Multi-Sample == Ring-Buffer Decode (T=1)` **0-bit 严格一致**；代价是无法复用 Query 寄存器做矩阵乘，`T=2048, 64H×256D` 前向 `28.09 ms`，`bwd_dkv` 寄存器飙到 `222`（`occ=16.6%`），但仍守住 **`spill=0`**。
- **`#1505` 连续 SWA vs 稀疏 MLA（同 Shape `S=2048, 16H×128D`）**：
  - 连续 SWA（窗口 `512`）：`fwd = 4.12 ms`, `bwd_dq = 4.31 ms`, `bwd_dkv = 7.16 ms`，**`L1 Hit = 48.1%–52.3%`**；
  - 稀疏 MLA（预算 `2048`, 约 `4×` Key 数）：`fwd = 17.66 ms`（`4.29×`），`bwd_dq = 18.03 ms`（`4.18×`），`bwd_dkv_canonical = 16.65 ms`（`2.33×`），**`L1 Hit` 断崖跌至 `7.5%–9.5%`**，而 **`L2 Hit` 反升至 `99.56%–99.66%`**！
  - 这组数据非常漂亮地回答了面试官关于“**Sparse Attention 在硬件上为什么常常跑不出理论 FLOP 比例**”的问题：间接 Gather（`indices_local` 和反向 CSR `q_list`）让 32 个线程的离散访存无法合并在同一个 L1 缓存行内，L1 Hit 暴跌 5 倍，所有缺失都被 Blackwell 的 `100.66 MB` L2 拦住并造成 `stall_mio_throttle = 6.4–6.9`。

---

### 案例 4：确定性 GEMM 的三条技术路线 NCU 横评

我们的 16 个 PR 完整实践了现代 AI Infra 确定性 GEMM 的三条主流路线，NCU 数据把它们的 Roofline 特征对比得一目了然：

| 路线 | 代表 PR & Kernel | 原理 | SM% | DRAM% (BW) | 相对 cuBLAS 速度 | 优势与局限 |
|---|---|---|---:|---:|---|---|
| **路线 A：固定 Tile + 禁 Split-K + 禁融合的 BF16 Tensor Core** | `#1379` `_wan_ffn_up_gelu_fwd_kernel` (`128×128×64`, `num_stages=3`) | 固定 `(128,128,64)` 顺序沿 K 迭代 `tl.dot` + `enable_fp_fusion=False` | **`64.8%–76.4%`** (Tensor) | 21–68% | **差距仅 1.4%** (`1.364 vs 1.345 ms`) | 吞吐逼近 cuBLAS，但要求 TP/CP 切分对齐 `BLOCK_K` 且不同 GPU 架构 TC 舍入细节可能不同 |
| **路线 B：规范中点 K-Tree（Leaf 标量 FP32 FMA + 树归约）** | `#1405` `_det_gemm_tree_leaf` + `_tree_reduce` | K 维递归二分到 `≤32` 叶子，叶子标量 FMA 后转 BF16，逐层树规约 | `74.7%` (FMA `38.4%`) / Reduce `94.7%` DRAM | 22% / **1120 GB/s** | 慢一个量级（无 TC + Workspace 落盘） | **最强数学契约**：天然实现 `Fused [W_gate; W_up] == Unfused` 且 `TP1 == TP2 == TP4 == TP8` **0-bit 严格一致** |
| **路线 C：手工 PTX `mma.sync` 零初值累加器（GEMV 场景）** | `#1378` `det_linear_forward_bf16_mma_kernel` | 每 16-K 组从 `part[4]={0}` 跑 `mma.sync.m16n8k16` 再 FP32 标量累加 + `__ldcs` | `5.4%` | **85.4% (1020 GB/s)** | **打满 85% 显存带宽** | 专治 `T=1..16` 极瘦 GEMV：既享受 TC 指令低能耗，又杜绝 cuBLAS 动态切 Split-K |
| **路线 D：纯 IEEE FP32 `tl.dot`（Host 预转 FP32 规避 SM100 TF32 Bug）** | `#1619` `_ieee_fp32_bmm_kernel` (`64×64×32`) | 强制 `input_precision="ieee"`，隔离全局 `allow_tf32` 状态 | **`67.1%`** (`IPC=2.69`) | 20.3% (241 GB/s) | 满载 FP32 FMA | 专治 Router / iHC / IndexPool / LoRA 等 FP32 边界层，跨线程安全无竞争 |

---

### 案例 5：`#1380` 为什么 160 μs 的 GPU 活干了 574 μs？（纯 PyTorch 的 Launch + `isfinite` 陷阱）

- 在 Streaming Wan 典型 Chunk `(B=4, C=16, F=3, H=60, W=104)`（`D = 299,520`）上，我们同时采集了 NCU 与 CUDA Event / PyTorch Profiler：
  - **总 CUDA Kernel Launch 次数**：**85 次**！
  - **GPU 净执行总和**：`160.9 us`（单次 elementwise 仅 `4.8–7.3 us`，因为 `4 × 299,520 × 4 B = 4.8 MB` 远小于 `100.66 MB` L2 Cache，大部分中间张量还没把 GDDR7 填满就结束了，`DRAM = 41%–61%`）。
  - **端到端 Wall-clock**：`574 us`（**3.57× 放大**）。
- **NCU 原始记录 `pr1380[0..9]` 抓到的“真凶”**：
  - `validate_step_tensors()` 中对 `latents`, `velocity`, `noise`, `next_latents` 逐一执行 `torch.isfinite(t).all()` —— 每个张量在 ATen 中会发射 **5 个 Kernel**（`AbsFunctor → CompareEq(inf) → CompareEq(self) → Mul<bool> → reduce_kernel<and>`）+ 1 次 `.item()` D2H 同步！仅校验就吃掉 **~20 次 Launch + 4 次 CPU-GPU 流水线排空**！
  - `_pairwise_tree_sum_rows_fp32` 为了确保与 `torch.sum` 不同的批大小不变性，用 Python `while` 循环把 `299,520` 补零到 `524,288`（`2^19`）并连续启动 **19 个全局显存折半 Add Kernel**（后期 `1024→512→...→1` 每个仅数微秒，纯纯交 Launch 税）。
- **工程优化方案**：写 1 个 60 行的融合 Triton Kernel（1 次读取 `x, v, x_next`，寄存器内完成 `isfinite` 标记 + 残差 + 平方 + 固定步长分段 Tree Sum，再 1 个小 Stage-2 树归约），可把 **85 次 Launch 压成 2 次**，同时消除 4 次 D2H 同步，端到端耗时从 `574 us` 压到 **`~30 us`（近 20× 加速）**且保持 0-bit 数学等价！

---

### 案例 6：`#1503` Engram 反向的大头竟然不是 4-Stream 计算，而是 12-Block 归约

拆解 `#1503`（`T=2048, HC=4, H=3072`）的反向各 Kernel 耗时：
- `_hy41_engram_inject_bwd_stream_kernel`：`548.2 us`（`DRAM=85.9%, 1,020 GB/s`，高效率）
- `_hy41_engram_inject_bwd_value_kernel`：`85.6 us`（`DRAM=66.1%, 778 GB/s`，高效率）
- **`_hy41_engram_param_reduce_kernel` × 4 次**：
  - `d_nkw`：`grid=(48,1)`, `252.9 us`（`occ=8.3%, DRAM=34.3%, 409 GB/s`）
  - `d_nqw`：`grid=(48,1)`, `250.4 us`（`occ=8.3%, DRAM=34.6%, 412 GB/s`）
  - `d_hcs`：`grid=(48,1)`, `251.5 us`（`occ=8.3%, DRAM=34.5%, 412 GB/s`）
  - `d_pg`：`grid=(12,1)`, `247.9 us`（`occ=8.3%, DRAM=8.5%, 102 GB/s`）
  - **四次归约合计 `1,002.6 us`，占整个反向（`1,636 us`）的 `61.3%`！**
- **为什么这么慢？** `grid = cdiv(COLS, 256)` 对于 `4 × 3072 = 12,288` 只有 **48 个 Block**，对于 `3072` 只有 **12 个 Block**！在 `110` SM 的 SM120 上，分别闲置了 **56% 和 89% 的 SM**，每个活跃 Block 独自串行扫完 `t = 0..2047`，`stall_long_scoreboard = 32.2–33.4` 暴露了严重的显存延迟无法隐藏。
- **优化方案**：直接套用我们在 `#1404` 已经验证跑出 `970 GB/s` 的 **2-Stage 固定分块树规约（`CHUNK_T=256`）**：Stage 1 网格立刻扩大 `8×`（`384` / `96` Blocks 填满 110 SMs），总归约时间可从 `1.00 ms` 压至 **`~0.28 ms`（3.5× 加速）**，同时保持确定性且无 `atomicAdd`。

---

### 案例 7：带宽饱和型确定性算子的共性设计模式（`#1403`, `#1404`, `#1406`, `#1378`）

纵观所有实测超过 **`950–1,120 GB/s`（80%–95% GDDR7 Peak）** 的确定性 Kernel，它们高度符合同一套 CUDA/Triton 设计范式：
1. **16-Byte 向量化对齐访问**：`#1403` `slot_sum_kernel` 用 `uint4` 一次加载 8 个 BF16（或两个 `float4` 加载 8 个 FP32），`#1406` `deterministic_logp_backward_kernel` 用 16B `Vec=8` 读写，单指令发射最小化 MIO/LSU 事务。
2. **零 `atomicAdd` + 线程私有累加**：每个线程固定拥有若干输出元素，按确定顺序（如 `slot 0..7`、`tile 0..63`）在寄存器里 `__fadd_rn` 累加，完全免除全局写冲突与同步停顿。
3. **恰到好处的寄存器预算（`20–44 regs`）**：将理论 Occupancy 稳定在 `83%–100%`，允许 SM 驻留 `8–12` Warps/Scheduler，完美掩盖 `long_scoreboard = 20–297` 的 GDDR7 长延迟，把总线吞吐推向 `94.7%` 物理天花板！

---

## 3. 完整优化优先级清单（Actionable Optimization Playbook）

如果面试官追问“**给你两周时间优化这 16 个 PR 的线上端到端吞吐，且一条不破 0-bit 确定性，你的优先级排序是什么？**”，基于本报告实测数据可以直接给出定量路线图：

| 优先级 | 目标 PR & Kernel | 当前实测瓶颈（NCU 实证） | 0-bit 等价优化方案 | 预期单核加速 |
|---:|---|---|---|---|
| **P0** | `#1483` `_hy41_fp32_linear` & `#1504` `_hy41_lora_ieee_matmul` | `32×64×32` 触发 `mio_throttle=16–18`, `SM=13–14%` | `BLOCK_M: 32 → 64`（保持 `BLOCK_K=32` 规约顺序不变，参考 `#1619` 实测 `SM=67.1%`） | **3.5×–4.5×** |
| **P0** | `#1501` `_hy41_sink_attn_{fwd,bwd_dq,bwd_dkv}` | SMEM `51.26 KB > 51.20 KB`（差 60B），`Occ=8.33%` | `fwd` 降 `num_stages=1` 或按 MLA 结构拆 `D_QK=192+64`，释放 2 Blk/SM (`Occ→16.7%`) | **1.6×–2.0×** |
| **P1** | `#1503` `_hy41_engram_param_reduce` (×4) | `grid=12..48 < 110 SMs`, `Occ=8.3%`, 占反向 `61%` | 改为 2-Stage `CHUNK_T=256` 固定树规约（复用 `#1404` 模式） | **3.5×**（反向整体 **1.6×**） |
| **P1** | `#1380` `wan_renoise_step + logprob` | 85 次 ATen Launch + `isfinite` 同步，`574 us` Wall vs `161 us` GPU | 融合为 2 个 Triton Kernel（单 pass 计算+校验+树规约） | **10×–18×** |
| **P2** | `#1501/#1502/#1505` `dsink_reduce` & `#1406` `left_fold` | 单 Warp/Head (`Occ=2.1%`) / `grid=24` (`Occ=16.6%`) | 改为 2-Stage 固定分块确定性树规约（若契约允许树折替左折） | **4×–8×** |
| **P2** | `#1504` Rank-16 瘦矩阵 `A/B` 投影 | `N=16` 或 `M=16` 导致 `grid=(64,1)`/`(1,24)` 波次量化 | 合并 `dB`/`dA` 的 K-split 2-stage 确定性规约，或与相邻投影 batch 打包 | **2×–3×** |
