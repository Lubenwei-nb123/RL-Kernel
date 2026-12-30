# RL-Kernel 16 PR 资深 AI Infra 面试官深度拷打 & SM120 NCU 性能剖析总览

> **仓库贡献者**：`Lubenwei-nb123` · **分支**：`fork/wzc/dev`  
> **覆盖范围**：在 [`RL-Align/RL-Kernel`](https://github.com/RL-Align/RL-Kernel) 上贡献的全部 **16 个 PR**（横跨 **Diffusion RL [Wan2.1/2.2/Streaming Wan]**、**循环架构 MoE LLM [GLM-5.4]**、**超稀疏混合注意力+Engram+iHC+Unmerged LoRA 架构 [Hy4.1-flash]** 及 **Megatron-Lite + verl + vLLM 端到端闭环系统**）  
> **实测硬件**：8× NVIDIA RTX PRO 5000 72GB Blackwell (`SM120`, CUDA `13.1`, Nsight Compute `2025.4.0`)

---

## 1. 文档导航

| 文档 | 覆盖内容 | 重点亮点 |
|---|---|---|
| **[`01_wan_prs_1378_1379_1380.md`](./01_wan_prs_1378_1379_1380.md)** | **Wan 视频生成 RL 系列**（`#1378`, `#1379`, `#1380`） | `mma.sync` 零初值累加器、nvcc 13 `__USE_FAST_MATH__` 陷阱、Triton `int32` 内存踩踏 & SM100 TF32 降级、距 cuBLAS 仅 1.4% 的融合 FFN、Probe A07 step-937 1-ULP 漂移与 85-launch 同步风暴 |
| **[`02_glm54_prs_1403_1404_1405_1406.md`](./02_glm54_prs_1403_1404_1405_1406.md)** | **GLM-5.4 MoE & Loop 系列**（`#1403`, `#1404`, `#1405`, `#1406`） | `__match_any_sync` 零同步计数排序、1,080 GB/s `slot_sum` & `-0.0` 保留、单次 FP32 blend vs Miles 3-cast BF16、中点 K-Tree `fused==unfused` 0-bit 证明 & `gridDim.y > 65535` 崩溃、TP1==TP2/4/8 64-tile 规范树 |
| **[`03_hy41_kernels_prs_1483_1501_1502_1503_1504_1505.md`](./03_hy41_kernels_prs_1483_1501_1502_1503_1504_1505.md)** | **Hy4.1-flash 算子与 CP 并行系列**（`#1483`, `#1501`–`#1505`） | 512 专家最小 ID 平局、`32×64×32` MIO 拥堵、2D 注意力零溢出与 60B SMEM 悬崖、样本局部对齐 0-bit SWA Ring-Cache、Engram 主机卸载 & `dot==0` Hölder-1/2 奇点、Unmerged LoRA FP32 相消 Bug、CP2/CP4 规范 CSR 反向 & 稀疏 L1 崩塌 |
| **[`04_hy41_integration_prs_1619_1620_1621.md`](./04_hy41_integration_prs_1619_1620_1621.md)** | **Hy4.1-flash 端到端系统集成**（`#1619`, `#1620`, `#1621`） | 隔离 `_ieee_fp32_bmm_kernel`（`SM=67.1%/IPC=2.69`）消除全局 TF32 竞态、方形 `down_proj` 转置陷阱、GRPO 8× 不均衡微批缩放公式 & AdamW step-1 放大、vLLM `add_lora`/`reset_prefix_cache` bool 守卫、4 项独立绑定防 Echo、2-GPU TP=2 单卡 VRAM 篡改注入 |
| **[`profiling/ncu_hardware_analysis.md`](./profiling/ncu_hardware_analysis.md)** | **SM120 Nsight Compute 硬件微架构主报告** | 14 套 PR、98 次 Launch 完整计数器总表、Roofline 分类、7 大微架构深度案例与 0-bit 优化优先级清单 |
| **[`profiling/README.md`](./profiling/README.md)** | **NCU 原始资产说明与复现指南** | 14 个 `.ncu-rep`（42 MB）、14 个 `.csv`、`parsed_ncu_summary.json` 与 4 个采集/解析脚本 |

---

## 2. 全部 16 个 PR 总览与现代 RL 训推不一致来源全景图

现代 RL（PPO / GRPO / Diffusion RL）中，**策略重要性采样比 $\rho_t = \exp(\log \pi_\theta(a_t|s_t) - \log \pi_{\text{old}}(a_t|s_t))$** 极其敏感：推理引擎（vLLM / Rollout）与训练引擎（Megatron-Lite / `verl`）即使只存在极微小的浮点顺序或状态差异，也会在长上下文、深层残差、稀疏路由处被放大成剧烈的 KL 爆炸或训练崩溃。以下 16 个 PR 系统覆盖了**从底层算子到分布式并行再到跨框架发布同步的 8 大类训推不一致根源**：

| PR | 状态 | 系列 / RFC | 核心内容 | 覆盖的 RL 训推不一致根源 | NCU 采集 |
|---:|:---:|---|---|---|:---:|
| `#1378` | `merged` | Wan / #1352 R04 | `[0,1000]` 正弦编码 & `det_linear` (BF16 MMA + FP32) | 极瘦 GEMV 下 cuBLAS 动态切换算法、fast-math、分数步长预量化 | `pr1378.ncu-rep` |
| `#1379` | `merged` | Wan / #1352 R08 | 融合确定性 Triton GEMM + FP32 Bias + tanh-GELU | 未融合中间 BF16 提前舍入、Split-K 批敏感、SM100 TF32 静默降级 | `pr1379.ncu-rep` |
| `#1380` | `open` | Wan / #1354 R08 | Streaming Wan FP32 Re-noise Step & Logprob | ATen `torch.mean` 批相关归约树、Probe A07 step-937 1-ULP $\sigma$ 漂移 | `pr1380.ncu-rep` |
| `#1403` | `open` | GLM-5.4 / #1388 R26 | CUDA `moe_route_plan` + `moe_slot_sum` (Top-8 & 任意 K) | MoE `scatter_add_`/`atomicAdd` 调度乱序、`-0.0` 丢失、EP 顺序不一致 | `pr1403.ncu-rep` |
| `#1404` | `merged` | GLM-5.4 / #1388 R22 | 确定性 Triton Loop Damp Gate（循环层阻尼门） | 循环残差混合多步 BF16 舍入 vs 单次 FP32 舍入、`tl.exp` 近似误差 | `pr1404.ncu-rep` |
| `#1405` | `merged` | GLM-5.4 / #1388 R23 | Dense 12288 / Shared 2048 SwiGLU MLP + `gridY` 修复 | 推理合并 `[W_gate; W_up]` vs 训练分离投影的舍入与 K 规约树差异 | `pr1405.ncu-rep` |
| `#1406` | `merged` | GLM-5.4 / #1388 R28 | Final RMSNorm + 确定性 LM Head + Vocab-Parallel Logp | TP1 Rollout vs TP2/4/8 Trainer 下 NCCL `all_reduce` 与词表切分漂移 | `pr1406.ncu-rep` |
| `#1483` | `merged` | Hy4.1 / #1408 R16 | 512 专家 FP32 Sigmoid Top-16 路由器 | 路由边界近相等 Logits 翻转离散专家 ID、`torch.topk` 平局非确定 | `pr1483.ncu-rep` |
| `#1501` | `merged` | Hy4.1 / #1408 R10 | Gated MLA 核心 + Interleaved MRoPE `[12,10,10]` + FP32 Sink | FA2/3 缺少分母专属 Sink 语义、反向原子 `dQ`、核内 BF16→FP32 降级 | `pr1501.ncu-rep` |
| `#1502` | `open` | Hy4.1 / #1408 R14 | SWA-512 Packed Gated MLA + 环形 KV Cache | Prefill / Chunked Prefill / Packed / Ring-Decode 间 Query/Key Tile 漂移 | `pr1502.ncu-rep` |
| `#1503` | `open` | Hy4.1 / #1408 R18 | Engram 素数哈希主机卸载 (18a) + 4-Stream iHC 注入 (18b) | 跨块 n-gram 状态丢失、OOB 越界读邻头、多流残差放大、混合精度漏梯度 | `pr1503.ncu-rep` |
| `#1504` | `open` | Hy4.1 / #1408 R19 | Unmerged LoRA 算术 + `AdapterManifest` SHA-256 校验 | 推理 `W + sBA` 合并量化误差、拆/合投影差异、FP32 梯度相消 | `pr1504.ncu-rep` |
| `#1505` | `open` | Hy4.1 / #1408 R31 | CP2/CP4 SWA Halo (31a) + 跨卡 IndexPool 稀疏 MLA (31b) | Ring-Attention 跨卡归约顺序漂移、跨样本 4-token 混池、稀疏反向原子乱序 | `pr1505.ncu-rep` |
| `#1619` | `open` | Hy4.1 / #1408 R23 | I1 Native Megatron-Lite 协议 + 隔离 `_ieee_fp32_bmm` | 权重映射/转置静默错位、全局 `allow_tf32` 线程竞态、Strict 回退 Eager | `pr1619.ncu-rep` |
| `#1620` | `open` | Hy4.1 / #1408 R24 | I2 Native `verl` + `mlite_actor` GRPO 训练与导出 | 单/双 Pass `old_log_probs` 混淆、不等长微批缩放错配、基座/Engram 误更新 | 复用算子核 |
| `#1621` | `open` | Hy4.1 / #1408 R26 | I4 版本发布 + 多卡 vLLM+verl+mLite 闭环 Smoke & 审计 | 异步发布/缓存污染、vLLM 静默返回 `False`、单卡 VRAM 静默损坏、Echo 假对齐 | 复用算子核 |

---

## 3. 跨 PR 架构级压轴题（Principal / Staff AI Infra 面试必问）

### Q-SYS-1：你们做了 TP (`#1406`)、CP (`#1505`)、EP (`#1403`) 三类分布式并行，这三类并行引入 RL 训推不一致的本质差异是什么？解决范式有什么共性与区别？

**面试官考察点**：能否抽象出“分布式并行切分维度 ↔ 浮点归约轴 ↔ 通信原语替换”的统一第一性原理。

**满分回答**：
三者的本质差异取决于**并行切分的是“归约维（Reduction Dim）”还是“独立维（Embarrassing Parallel Dim）”**，以及是否存在**数据依赖的离散决策（Discrete Routing/Selection）**：

1. **TP（Tensor Parallelism，如 `#1406` Vocab-Parallel LM Head & Logp）**：
   - **切分维度**：切分隐藏维 $H$（RowParallel）或输出词表维 $V$（ColumnParallel）。
   - **漂移根源**：前向 `LSE` 跨词表归约、反向 `dX = dZ @ W` 跨词表维 $V$ 归约时，NCCL `all_reduce(SUM)` 随 TP 度（TP1 vs TP2/4/8）和 Ring/Tree 拓扑改变浮点加法结合顺序；同时 cuBLAS 随本地 shard 宽度 $V_{\text{local}}$ 切换 Tile/Split-K。
   - **解法范式**：**锚定全局固定 Tile 粒度 + 显式 `all_gather` 替代 `all_reduce` + 规范二叉树规约**。`#1406` 将词表切分为全局固定的 `64` 块（对齐 TP1/2/4/8 边界），前向 `all_gather` 64 块 `(m, s)` 按 `0..63` 顺序合并，反向 `dX` `all_gather` 各卡局部结果按平衡二叉树 `(0+1), (2+3), ...` 折叠，并在 SM90 `cublaslt_nosplitk` 下按全局 tile 逐块执行 GEMM，彻底保证 **TP1 == TP2 == TP4 == TP8 0-bit 一致**。

2. **CP（Context Parallelism，如 `#1505` SWA-512 Halo & IndexPool 稀疏 MLA）**：
   - **切分维度**：切分序列维 $S$。注意 **Attention 的 Softmax 和 $P V$ 归约正好沿着 Key 序列维 $S_K$**！
   - **漂移根源**：
     - (a) 传统 Ring-Attention 按环状卡序累加局部在线 Softmax（如 Rank 2 先算 Rank 2→3→0→1），与单卡 CP1 的升序 `0..S-1` 截然不同；
     - (b) 反向 `dK/dV` 沿 Query 序列维 $S_Q$ 累加，跨卡切分后各卡处理 Query 子集再 `all_reduce` 会破坏顺序；
     - (c) 更棘手的是 **IndexPool 4-token 分组与 Top-511 稀疏选择**：跨卡边界可能劈开一个 4-token 组，且 cuBLAS 评分微差会直接翻转离散 Top-511 集合！
   - **解法范式**：**物理换通信拓扑（Halo/AllGather 还原全局坐标）+ 样本局部坐标锚定 + 规范 CSR 升序反向**。SWA 仅拉取 `511`-token 因果 Halo 并把 `BLOCK_N=32` 锚定到样本内逻辑位置 0；稀疏 MLA 的 `dK/dV` 构建按 `(local_k, global_q)` 稳定排序的 `int64` CSR 索引，无论 CP=1/2/4，每个 Key 永远按**严格升序的全局 Query 坐标**累加，零原子、0-bit 对齐。

3. **EP（Expert Parallelism，如 `#1403` MoE Route Plan & Combine）**：
   - **切分维度**：按路由结果把 Token 动态分发到不同专家卡，属于**数据依赖的重排与扇入（Scatter/Gather + Fan-In）**。
   - **漂移根源**：朴素实现用 `atomicAdd` / `scatter_add_` 按专家到达顺序或 GPU Block 调度顺序把 `K=8` 个专家输出加回原 Token，导致组合结果依赖并发调度与 EP 卡数。
   - **解法范式**：**稳定整数计数排序生成确定性置换 `inv[t, s]` + 按固定槽位 `s = 0..K-1` 线程私有累加**。因为路由后的槽位顺序 `0..7` 是每个 Token 的固有属性，只要 `slot_sum_kernel` 让单个线程按 `inv[t, 0] → ... → inv[t, 7]` 串行 `__fadd_rn`（且槽 0 直接拷贝保留 `-0.0`），结合结果就彻底与 EP 卡数、Batch 大小和 Token 排列解耦。

---

### Q-SYS-2：单流残差（Wan / GLM-5.4）vs 四流超连接残差 iHC（Hy4.1-flash `#1503` / `#1619`）在训推不一致性上的放大机制有何本质区别？

**满分回答**：
- **单流残差** $x_{l+1} = x_l + f_l(x_l)$（及 GLM-5.4 的阻尼门 $x + \beta(y - x)$）：漂移沿单一主干线性叠加，误差传播矩阵接近 $I + J_f$，只要算子内保持 FP32 单次舍入即可控。
- **4-Stream iHC（Hyper-Connections，无 Sinkhorn 投影）**：
  - 隐状态扩展为 4 条并行流 $H \in \mathbb{R}^{T \times 4 \times D}$，每层通过动态生成的 $4 \times 4$ 混合矩阵 $H^{\text{res}}$ 做流间线性耦合、$H^{\text{pre}} \in \mathbb{R}^4$ 聚合输入、$H^{\text{post}} \in \mathbb{R}^4$ 写回各流，再加上 Engram 4-Stream 门控注入（含 $\text{sign}(u)\sqrt{|u|}$ 门控）。
  - **两重独特放大机制**：
    1. **谱半径耦合放大**：因为 Hy4.1-flash **没有** Sinkhorn 双随机矩阵约束，$H^{\text{res}}$ 的最大奇异值可能 $> 1$；4 条流之间的微小 BF16 舍入误差在 42 层中呈矩阵连乘 $\prod_{l=1}^{42} H^{\text{res}}_l$ 耦合扩散，因此我们在 `#1619` 中强制将 `hc_head`, `hc_attn_layer`, `hc_mlp_layer` 全部锁定在 **FP32 + 隔离 IEEE FP32 GEMM**，禁止 BF16 降精度。
    2. **非线性奇点放大（`#1503` 实锤）**：Engram 注入门控 $g = \sigma(\text{sign}(u)\sqrt{\max(|u|, 10^{-6})})$ 在 $u \to 0$ 处导数为 $\frac{0.5}{\sqrt{|u|}} \to \infty$（Hölder-1/2 非 Lipschitz 奇点）！即使 `u` 只漂移 `1e-4`（如 BF16 投影 1 ULP 差异），穿越零点就会瞬间翻转符号并把门控输出拉开 `~100×`，直接放大进 4 条残差流。

---

### Q-SYS-3：如果让你给一个新上线的大模型 RL 系统设计“端到端零漂移准入门禁（CI + 线上防线）”，结合你在这 16 个 PR 里的实战经验，你会怎么分层架构？

**满分回答**：
必须构建 **4 层 Fail-Closed 防线**，任何一层单独存在都有盲区：
1. **Layer 1 — 算子与编译契约层（Operator & Compiler Guard）**：
   - 禁 `--use_fast_math`（构建期强检，不依赖失效的 `__USE_FAST_MATH__` 宏，见 `#1378`）；
   - Triton 核一律固定 Tile、禁 `@triton.autotune`、设 `enable_fp_fusion=False`、用 `libdevice` 精确数学库、Host 预转 FP32 规避 SM100 TF32 降级（见 `#1379/#1501`）、所有 `program_id` 乘步长前扩 `tl.int64` + 校验 `gridDim.y <= 65535`（见 `#1405/#1483/#1501`）；
   - 禁止修改进程全局 `allow_tf32`，改用隔离 IEEE FP32 Kernel（见 `#1619`）；
   - 单元测试必须含**梯度敏感性负对照（Zero / Negated Grad 必失败）**与 **FP64 黄金基准**，防止 `1/D` 梯度稀释导致假绿（见 `#1379/#1380/#1404`）。
2. **Layer 2 — 模式治理与路由隔离层（Mode & Slot Guard）**：
   - `Hy41ProviderSlots(mode="strict")` 强制所有 5 个 Hook 全绑定、零静默回退（见 `#1619`）；
   - `RL_KERNEL_MODE` 通过 `scoped_rl_kernel_mode` 透传到所有 `spawn` 子进程，并通过 `verify_cross_component_mode_propagation` + `observe_backward_runtime()` 事后审计实际执行轨迹（见 `#1621`）。
3. **Layer 3 — 训练动力学与微批数学层（Training Invariance Guard）**：
   - 强制两遍 GRPO 协议（Pass 1 `eval_mode` 采 `old_log_probs`；Pass 2 `train_mode` 反传，拒收预注入 `old_log_probs`）；
   - 严格校验 `batch_num_tokens`、`dp_size` 和 `_hy41_sample_indices` 顺序，在 8× 不均衡微批下验证逐参数梯度等价；
   - 每次更新前后对所有冻结 Base/Engram 权重做字节级 SHA-256 校验，并验证有效 LoRA 增量 `max(|scale · (B'A' - BA)|) > 0`（见 `#1620`）。
4. **Layer 4 — 跨进程发布屏障与三视角实测漂移层（Publish Barrier & Three-View Audit）**：
   - 禁止合并权重（`merge=True` 报错），单调版本号 + 多卡 ACK 屏障 + 前缀缓存 Salt 失效；
   - 严格判断 vLLM `add_lora() is True` / `reset_prefix_cache() is True`，失败即全卡 `remove_lora` 回滚；
   - 每个 Worker 独立从**实时 GPU VRAM** 回读 LoRA 槽位（含未适配槽 `count_nonzero == 0` 校验）与活体 Base 权重 SHA-256，防 Echo 伪造与静默单卡显存位翻转；
   - 端到端通过 **RFC #1408 §6.1 逻辑键 1:1 双射**产出 `rollout` vs `old_policy` vs `grad_actor` 三视角 FP32 漂移报告，校验零 NaN、零丢 Token、真实采样台账防回声（见 `#1621`）。
