# Remote Status & Reply Log (`fork/wzc/dev`)

> **主控制通道**：✅ **GitHub Issue [`Lubenwei-nb123/RL-Kernel#1` (`remote control`)](https://github.com/Lubenwei-nb123/RL-Kernel/issues/1)**（支持网页 / 手机 App / Gmail 直接回复通知邮件）  
> **备用通道**：本分支顶层 [`input.md`](./input.md) → `output.md`（每 30 分钟同步巡检，绝不覆盖用户编辑的 `input.md`）  
> **最后更新时间**：2027-01-01 01:55 (UTC+8)

---

## 1. 最新进展与回复

- **2027-01-01 01:55 (UTC+8)** — 收到远程控制指令（Issue `#1` comment `8260884009`：“行把这两个做了，记得按照社区规范来”）：已严格按 AReaL 社区规范（`CONTRIBUTING.md` / `AGENTS.md` / `#2221` / `pre-commit` + DCO `-s`）启动两项工作并在 Issue `#1` 回复确认（comment `8261505651`）：
  - **Fork & 环境**：已创建 [`Lubenwei-nb123/AReaL`](https://github.com/Lubenwei-nb123/AReaL)，更新本机 `/data/wengzicheng/AReaL` 至最新 `main`（`67f091a6`），正在后台 `uv sync --extra cuda` 安装 CUDA 13 + PyTorch 2.13 + SGLang 0.5.20 + pre-commit 开发环境。
  - **任务一（Archon Async TP）**：已在官方 `help wanted` Issue [`areal-project/AReaL#1110`](https://github.com/areal-project/AReaL/issues/1110#issuecomment-8261497508) 留言认领并附上 4 卡实测基线与验证计划，准备在 `feat/archon-async-tp` 分支落地实现与 8 卡实测验证。
  - **任务二（Archon MoE 原生 R3）**：按社区流程已按模板新建 Feature Issue [`areal-project/AReaL#2327`](https://github.com/areal-project/AReaL/issues/2327) 并 ping `@sitabulaixizawaluduo` 对齐范围，随后在 `feat/archon-router-replay` 分支开发与验证。
  - 已将 `areal-project/AReaL#1110` 与 `#2327`（及后续 PR）纳入 30 分钟后台巡检。
- **2027-01-01 00:56 (UTC+8)** — 收到远程控制指令（Issue `#1` comment `8259605909`：“看一下areal这个强化学习框架，看看有没有8卡5kpro能提的pr，不能是修bug这种”）：已克隆排查 `areal-project/AReaL` 最新 `main` 代码、2026 H2 Roadmap（`#1381`）、Open Issues/PRs 及 `#2221` 实测新规，并在本机 8× RTX PRO 5000 72GB (SM120, 576GB VRAM, 8卡 P2P 全通) 上完成 `symm_mem` + `_micro_pipeline_tp` 实测，已在 Issue `#1` 回复完整调研报告（comment `8260220164`）：
  1. **首选推荐 `#1110`（Archon Engine Async Tensor Parallelism，官方 `help wanted`，0 PR）**：本机已实测 `symm_mem` 2/4/8 卡全通，4 卡 MLP (`d=4096, h=11008`) 开启 `_micro_pipeline_tp=True` 前向+反向直接提速 **1.14×**（3.492ms → 3.061ms）；PCIe 互联下 TP 通信重叠收益极佳，可做完整 Phase 1 + Phase 2 + 8 卡 GRPO / `nsys` 报告。
  2. **次选 `AwexArchonAdapter`（Archon 接入 AWEX 权重同步 & v2 训练服务，0 PR）**：实查 `areal/v2/training_service/worker/awex.py:206` 仅支持 `FSDPEngine`/`MegatronEngine`，Archon 目前无 AWEX 支持，只能全量 gather broadcast。
  3. **第三顺位 Archon MoE 原生 R3（Router Replay，0 PR）**：实查 `archon_engine.py`/`fsdp_engine.py` R3 命中均为 0，8×72GB 可实跑 Qwen3-30B-A3B-MoE 给出带/不带 R3 的训推 KL 与 reward 曲线。
  4. **第四顺位 FSDP2/Archon CPU-Staged 异步流水线 Optimizer（对齐 Megatron `#1613`，0 PR）**：结合 1.5TB RAM + 2-NUMA + PCIe 实测分块流式重叠与显存收益。
  5. **第五顺位 Archon 新模型扩展（DeepSeek-V3 MLA+MoE / Qwen3-VL）或 Archon/FSDP 确定性训练模式**。
  6. **避坑清单**：已核实 `#2118` FP8 Grouped GEMM (`#2127`)、`#2120` Fused Varlen Attn (`#2128`)、Chunked Logprobs+Entropy (`#2200`)、Archon LoRA (`#1015`/`#1000`)、Megatron→vLLM AWEX (`#2147`)、Megatron/vLLM R3 (`#1207`/`#1389`)、Diffusion/Omni/OS-bench (`#1410`/`#957`/`#1326`) 均已有 Open PR。
- **2026-12-31 17:21 (UTC+8)** — 收到远程控制指令（Issue `#1` comment `8249311479`：“hello能看到我的指令吗，看到了在这个issue下面说一声”）：已在 Issue `#1` 回复确认通道畅通，并汇报当前 9 个 open PR 均保持 `mergeable=True`（上游 PR `#1470` 已合入 `test-hy4.1-flash`，零冲突），无新人工评审；静默推送规则（自查修复不在主仓 PR 留言，仅人工 Reviewer 要求修改时回复）已持续生效。
- **2026-12-31 12:59 (UTC+8)** — 复查新推提交触发的 OCR 二次扫描，精准修补 3 处真问题并公开澄清 2 条误报（全部 `mergeable=True`、`DCO=completed/success`）：
  - **PR `#1505`**（`2526810e7`）：移除反向标志同步中的 `ctx.cp_group is not None` 限制，确保默认进程组（`cp_group=None`）在 CP>1 下同样防死锁；同时将 `_hy41_cp_dsink_part_kernel` 启动网格由 `(h_size, num_blocks)` 换为 `(num_blocks, h_size)` 避免 `gridDim.y <= 65535` 上限（4× SM120 **14 passed**）。
  - **PR `#1502`**（`cbcfe1386`，举一反三）：同步将 `_hy41_swa_packed_bwd_dsink_part_kernel` 启动网格换为 `(num_blocks, h_size)`（SM120 **12 passed**）。
  - **PR `#1503`**（`59e91c0ce`）：补齐 `engram_inject_forward_triton` 的 `hc_mult == 0` 提前返回守卫并厘清 lookup RMSNorm 文档说明（SM120 **10 passed**）。
  - **PR `#1620` / `#1621`**（误报澄清，不推多余提交）：在 PR 评论明确回复 `#1620` 的 `engram_ids=[2,12]` 为 Hy4.1-flash 1-based 规范（非 DeepSeek-V4.1 0-based），`#1621` 的 `lm_head.weight` BF16 对齐 PR `#1470` / `#1619` 契约。
- **2026-12-31 12:48 (UTC+8)** — 全量核验 7 个 Hy4.1 Open PR 的 OCR Summary 意见，逐条对照真实代码与上游契约（PR `#1470` / Transformers `#50903` / vLLM / Megatron-Lite），修复所有确认问题并排除误报，全部通过 SM120 GPU + CPU + 4 项 Linter，`-s` 提交推送并完成 PR 回复（全部 `mergeable=True`、`DCO=completed/success`）：
  - **PR `#1502`**（`1b77fe4b5`）：补齐 `0 < ring_capacity < window_size` 守卫、FP64 oracle `len(cu_q)==len(cu_k)` 校验、`_hy41_swa_packed_bwd_dsink` 改为 2-stage 确定性分块归约（`BLOCK_T=256`，零 atomic）、统一 `_resolve_scale` 对非实数抛 `TypeError`、收紧 `dsink` 负控 RMS 阈值 + 补常驻 `int64` 偏移静态守卫；SM120 **12 passed** / CPU **2 passed**。
  - **PR `#1503`**（`be47894e2`）：移除 `if not bool(valid.all()):` 同步分支并将 `offsets`/`head_vocab_sizes_tensor` 初始化至 `weight_data.device`（消除每步 H2D 拷贝，实测 `torch.cuda.CUDAGraph()` 捕获回放通过！）、冻结表改为 `torch.zeros` 防未初始化 BF16 NaN/Inf、补齐 `reset_parameters()` 覆盖全部 norm/gamma 参数；SM120 **10 passed** / CPU **3 passed**。
  - **PR `#1504`**（`a9bb0e095`）：修正 docstring 中 `det_gemm_backend()=="cublaslt_nosplitk"` 语义，并将 zero-`B` 单测改为直接对比独立 `_det_base_fwd`；SM120 **11 passed** / CPU **2 passed**。
  - **PR `#1505`**（`2c7f201b0`）：`_Hy41CPSwaHaloFn`/`_Hy41CPSparseMlaFn` 反向入口新增 2 元素 `all_reduce(MAX)` 同步 `[need_dkv, need_dsink]` 防跨卡非对称 `requires_grad` 死锁（补 2-GPU NCCL 回归）、消除已校验内部路径的重复 `.min/.max().item()` 同步、举一反三同步将 `cp_dsink_reduce_triton` 改为 2-stage 确定性分块归约、明确文档化复制参数 `sinks` 的 CP 梯度契约、将测试负控初值改为 `None` 防未执行 rank 假绿；4× SM120 **14 passed** / CPU **3 passed**。
  - **PR `#1619`**（`7d43928f9`）：`mlite_checkpoint` 对称延迟解析 `gate_up_proj` 与 `down_proj`，由同层非方阵投影推断转置布局（同时覆盖方阵 `down_proj` 与方阵 `gate_up_proj`，布局冲突 fail-closed）、单测显式验证 `deterministic=True/False` 透传；实查上游 vLLM `engram_ops.py` 确认 `input_ids != self.pad_id` 属上游契约（排除 OCR 误报）；SM120 **10 passed** / CPU **6 passed**。
  - **PR `#1620`**（`afb6e373b`）：新增 **真实 2-GPU NCCL `dp_size=2` vs `dp_size=1` 梯度与权重对齐测试**（实证 `* dp_size` 精确抵消 `#1619` `ReduceOp.AVG`，rel err `< 1e-4`）、将 `GrpoLossConfig.advantage_eps` 接通至 `build_verl_grpo_batch`、私域引擎句柄改为 fail-closed `Hy41TrainingIntegrationError`、`captured_actor_lp` 保留原 dtype 仅在 fallback 时转 FP32、补 `#1504 adapter_pair_checksum` 与 `#1470 prefix_cache.adapter_digest` 交叉对齐测试；2× SM120 **11 passed** / CPU **6 passed**。
  - **PR `#1621`**（`ad9380db8`）：对齐 `NativeHy41RolloutWorker` 可选 `base_model.model.` 前缀解析与 `adapter_publish` / PR `#1470` 一致、修复 `NativeHy41RolloutWorker.query_runtime_info()` / ACK 误读环境 `os.environ` 导致模式透传校验空转的 Bug、`VllmHy41RolloutWorker` 在新版本 ACK 与清缓存成功后自动 `remove_lora` 淘汰旧槽位（支持 `max_loras=2` 下任意单调多版本 `v0->v1->v2->...`）、实查 vLLM 源码与 PR `#1470` `vllm_lora.py` 确认只读 ACK 与 FusedMoE slice 顺序完全一致；2× SM120 真实 vLLM TP=1 & TP=2 **11 passed** / CPU **6 passed**。
- **2026-12-31 11:35 (UTC+8)** — 落地 PR `#1403`（`87ad22fe1`，OCR 0 findings）、`#1503`（`bd61029d5`）及 `#1505`（`5ab53f67c`）修复。

---

## 2. 全部 16 个 PR 实时状态（7 已合入 / 9 监控中）

| PR | 系列 | 状态 | 当前 HEAD | Mergeable | DCO | 最新评审与处理状态 |
|---:|---|:---:|---|:---:|:---:|---|
| `#1378` | Wan R04 | `merged` | — | — | — | 已合入 `test-wan` |
| `#1379` | Wan R08 | `merged` | — | — | — | 已合入 `test-wan` |
| `#1380` | Wan R08 | **`open`** | `9dad13d2c` | `True` | `success` | `ZiyiTsang` APPROVED；`fusheng-ji` 已 ping `@Jungle430` |
| `#1403` | GLM-5.4 R26 | **`open`** | `87ad22fe1` | `True` | `success` | `Flink-ddd` & `ZiyiTsang` APPROVED；OCR 0 findings（243 passed） |
| `#1404` | GLM-5.4 R22 | `merged` | — | — | — | 已合入 `test-glm-54` |
| `#1405` | GLM-5.4 R23 | `merged` | — | — | — | 已合入 `test-glm-54` |
| `#1406` | GLM-5.4 R28 | `merged` | — | — | — | 已合入 `test-glm-54` |
| `#1483` | Hy4.1 R16 | `merged` | — | — | — | 已合入 `test-hy4.1-flash` |
| `#1501` | Hy4.1 R10 | `merged` | — | — | — | 已合入 `test-hy4.1-flash` |
| `#1502` | Hy4.1 R14 | **`open`** | `cbcfe1386` | `True` | `success` | OCR 意见 + `dsink` `(num_blocks, h_size)` 网格轴修正全过（SM120 12 passed） |
| `#1503` | Hy4.1 R18 | **`open`** | `59e91c0ce` | `True` | `success` | `@fusheng-ji` + CUDA Graph + `hc_mult==0` 守卫全过（SM120 10 passed） |
| `#1504` | Hy4.1 R19 | **`open`** | `a9bb0e095` | `True` | `success` | 全部 2 条 OCR 意见已修复验证并回复（SM120 11 passed） |
| `#1505` | Hy4.1 R31 | **`open`** | `2526810e7` | `True` | `success` | 默认 `cp_group=None` 同步 + `dsink` 网格轴 + 非对称 `requires_grad` 回归全过（4× SM120 14 passed） |
| `#1619` | Hy4.1 I1 | **`open`** | `7d43928f9` | `True` | `success` | 方阵 `gate_up_proj` 对称推断 + `deterministic` 透传验证；已证伪 2 条上游契约误报（SM120 10 passed） |
| `#1620` | Hy4.1 I2 | **`open`** | `afb6e373b` | `True` | `success` | 全部 6 条 OCR 意见全修 + 实测 2-GPU `dp_size=2` 对齐（2× SM120 11 passed） |
| `#1621` | Hy4.1 I4 | **`open`** | `ad9380db8` | `True` | `success` | 前缀对齐 + 非空转 mode 校验 + 旧 LoRA 槽位自动淘汰（2× SM120 真实 vLLM TP=1/2 11 passed） |

---

## 3. Reviewer 意见持续汇总 & 举一反三自查台账

1. **CUDA Graph 捕获双杀陷阱：无条件掩码 + Buffer 随权重同设备**（`#1503` OCR + 实测捕获）→ 不仅 `bool(valid.all())` 会触发 `cudaStreamSynchronize`，未指定 `device=weight.device` 的辅助 buffer 在 `.to(table_device)` 时也会在每步触发非 pinned H2D 拷贝直接炸掉 `torch.cuda.CUDAGraph()`！以后凡 GPU 推理路径均须零 `.item()`/零隐式 CPU→GPU 拷贝并直接用 `CUDAGraph()` 压测。
2. **分布式反向集合通信需同时防两类不对称：`grad_out=None` 与 `ctx.needs_input_grad` 跨卡不一致**（`#1505` OCR）→ 反向入口用 2 元素 `all_reduce(MAX)` 统一决定是否进入集合通信，避免单卡跳过引发 NCCL 死锁；测试里的跨卡负控标记一律初始化为 `None` 并断言目标 rank 真实执行。
3. **确定性归约可扩展性与 CUDA 网格轴分配：2-Stage 分块归约 + 无界维度放 `gridDim.x`**（`#1502` / `#1505` 双向举一反三）→ 固定 `BLOCK_T=256` 分块部分和 + 规范升序汇总，零 `atomicAdd`、保持 0-bit 确定性且将串行深度降低 256×；同时无界分块数 `num_blocks` 放 `gridDim.x`（上限 `2^31-1`）、头数 `h_size` 放 `gridDim.y` 并配 `_check_grid_y`；CP 反向标志同步不得跳过 `cp_group=None` 默认进程组。
4. **跨层契约一致性与资源生命周期闭环**（`#1619`/`#1620`/`#1621` OCR）→
   - 转置判定需对称利用同层非方阵投影，方阵 `gate_up` 与方阵 `down` 必须同样覆盖；
   - 声明的配置字段（如 `GrpoLossConfig.advantage_eps`）必须端到端接通并有单测验证非空转；
   - 跨组件校验器（如 `NativeHy41RolloutWorker`）必须读取自身配置态而非环境 `os.environ`，key 正则须与上游协调器/vLLM 保持一致；
   - 有界槽位管理器（vLLM `max_loras=2`）在热切换 ACK 成功后必须立即淘汰旧版本槽位以支持无限单调版本发布。
5. **坚持对照真实上游源码验证 Bot 发现，拒绝盲修引入回退**（`#1619`/`#1621`）→ 实查 PR `#1470` `vllm_model.py`/`vllm_lora.py` 与 vLLM `engram_ops.py`/`LRUCacheWorkerLoRAManager` 源码，准确排除了 `lm_head.weight` BF16、`input_ids != pad_id`、CPU-only `_load_adapter` 与 FusedMoE slice 顺序等误报。
6. **历史高频教训（已全部固化）**：Lookback 历史保留原始 ID（`#1503`）；索引下界 `rows.size(0) >= inv.numel()`（`#1403`）；`int64` 偏移防溢出与 `gridDim.y <= 65535`；隔离 Triton IEEE 核不改全局 `allow_tf32`；Fail-Closed 检查 vLLM `bool` 返回值与有效 `B @ A` 增量。
