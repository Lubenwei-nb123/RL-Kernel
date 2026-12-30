# SM120 Nsight Compute (`ncu`) Profiling Artifacts & Reproduction Guide

本目录完整归档了我们在 **NVIDIA RTX PRO 5000 72GB Blackwell (SM120 / cc 12.0)** 上，对全部 14 个含自定义 CUDA / Triton / ATen GPU 算子的 PR 采集的 **Nsight Compute 2025.4.0** 原始二进制报告、CSV 指标明细、解析 JSON 以及可复现采集脚本。

> **硬件诚实披露（Hardware Disclosure）**：所有实测数据均采自本机 `NVIDIA RTX PRO 5000 72GB Blackwell (SM120)`，CUDA `13.1`，Nsight Compute `2025.4.0`。绝无任何 SM90/H100 或 SM100/B200 实测数据的伪造；文中所涉 SM90/SM100 行为均严格标注为架构对比推导或代码路径差异说明。

---

## 1. 测试平台与工具链规格

| 硬件/软件项 | 实测规格 |
|---|---|
| GPU | NVIDIA RTX PRO 5000 72GB Blackwell (`sm_120`, Compute Capability `12.0`) |
| SM 数量 | `110` Multiprocessors |
| 显存容量 / 实测峰值带宽 | `76.37 GB` GDDR7 / 实测达 `1,120 GB/s`（`94.66%` SOL → 理论峰值约 `~1,183 GB/s`） |
| L2 Cache 容量 | **`100.66 MB`**（稀疏算子高 L2 命中率的关键硬件背景） |
| Shared Memory / SM | `100.0 KiB`（NCU 十进制显示为 `102.40 Kbyte`；单 Block 最大 opt-in `99.0 KiB`） |
| Register File / SM | `65,536` × 32-bit registers（最大 `1,536` threads / SM = `48` warps / SM = `12` warps / scheduler） |
| CUDA / NCU | CUDA `13.1` / `/usr/local/cuda-13.1/bin/ncu` (`2025.4.0`) |
| NCU 采集 Sections（8 个） | `SpeedOfLight`, `SpeedOfLight_RooflineChart`, `ComputeWorkloadAnalysis`, `MemoryWorkloadAnalysis`, `LaunchStats`, `Occupancy`, `SchedulerStats`, `WarpStateStats` |

---

## 2. 目录清单

| 路径 | 内容 | 体积 |
|---|---|---|
| [`ncu_hardware_analysis.md`](./ncu_hardware_analysis.md) | 全量 14 套 PR（98 次 Kernel Launch）的硬件瓶颈分析、Roofline 分类、7 大微架构深度案例与优化手册 | 分析主报告 |
| `ncu_rep/pr*.ncu-rep` | 14 个原始 Nsight Compute 二进制报告，可直接用 `ncu-ui` GUI 或 `ncu --import` 交互查看源码/SASS 级 Stall | `42 MB`（最大单文件 `27 MB`） |
| `csv/pr*.csv` | 14 个完整 NCU 导出 CSV 指标表 | `1.9 MB` |
| `csv/parsed_ncu_summary.json` | 合并解析后的结构化 JSON（含 SOL、DRAM GB/s、L1/L2 命中率、IPC/CPI、Regs、Smem、Spill、Occupancy、Top-4 Warp Stalls 与 NCU 规则建议） | `288 KB` |
| `scripts/profile_wan.py` | Wan 系列（`#1378`, `#1379`, `#1380`）采集入口 | `3.9 KB` |
| `scripts/profile_glm54.py` | GLM-5.4 系列（`#1403`, `#1404`, `#1405`, `#1406`）采集入口 | `5.3 KB` |
| `scripts/profile_hy41.py` | Hy4.1-flash 系列（`#1483`, `#1501`–`#1505`, `#1619`）采集入口 | `6.8 KB` |
| `scripts/parse_ncu_csv.py` | 从 `.ncu-rep` / `.csv` 批量提取结构化 JSON 的解析工具 | `5.6 KB` |

*(注：`#1620` 为 `verl` + `mlite_actor` GRPO 训练编排层、`#1621` 为多卡 vLLM + `verl` + `mLite` 权重发布与闭环漂移审计层，二者直接复用 `#1483`–`#1505` 与 `#1619` 的算子核，无新增独立 CUDA/Triton Kernel。)*

---

## 3. 如何查看与复现

### 直接检查已有 `.ncu-rep`（无需重跑 GPU）
```bash
# 查看单个 PR 的摘要表格
ncu --import interview/profiling/ncu_rep/pr1501.ncu-rep --page details

# 查看原始计数器与全部 Warp Stall 细分
ncu --import interview/profiling/ncu_rep/pr1501.ncu-rep --page raw --csv

# 打开 Nsight Compute GUI 交互式分析 Roofline & Warp State
ncu-ui interview/profiling/ncu_rep/pr1501.ncu-rep
```

### 从零复现采集（在对应 PR 分支或已合并基线分支下执行）
```bash
SECTIONS="--section SpeedOfLight --section SpeedOfLight_RooflineChart \
  --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis \
  --section LaunchStats --section Occupancy \
  --section SchedulerStats --section WarpStateStats"

# 示例：采集 PR #1501 (Hy4.1 Gated MLA + MRoPE + FP32 Sink)
ncu --target-processes all --profile-from-start off $SECTIONS \
  -o pr1501 .venv/bin/python interview/profiling/scripts/profile_hy41.py --target pr1501

# 导出 CSV 并重新生成 parsed_ncu_summary.json
python3 interview/profiling/scripts/parse_ncu_csv.py \
  --ncu-dir interview/profiling/ncu_rep \
  --csv-dir interview/profiling/csv \
  --out interview/profiling/csv/parsed_ncu_summary.json
```
