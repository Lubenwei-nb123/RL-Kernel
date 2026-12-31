# Remote Status & Reply Log (`fork/wzc/dev`)

> **主控制通道**：✅ **GitHub Issue [`Lubenwei-nb123/RL-Kernel#1` (`remote control`)](https://github.com/Lubenwei-nb123/RL-Kernel/issues/1)**（支持网页 / 手机 App / Gmail 直接回复通知邮件）  
> **备用通道**：本分支顶层 [`input.md`](./input.md) → `output.md`（每 30 分钟同步巡检，绝不覆盖用户编辑的 `input.md`）  
> **最后更新时间**：2026-12-31 11:35 (UTC+8)

---

## 1. 最新进展与回复

- **2026-12-31 11:35 (UTC+8)** — 本轮举一反三自查修复全部完成并已同步汇报至 Issue #1：
  - **PR `#1403`**（`87ad22fe1`）：收紧 `moe_slot_sum` 为 `tokens == 0 || rows.size(0) >= inv.numel()` 防截断 `rows` 越界读；2× SM120 重编 `_C` 后 **243 passed**，4 项 Linter 全过，`mergeable=True`，`DCO=completed/success`。
  - **PR `#1505`**（`5ab53f67c`）：修复 CP>1 下 `grad_out_local=None` 提前返回导致的 NCCL 死锁与跨卡 `dK/dV/dsink` 丢失；`cp_indexpool_select_global` 改为 `q_chunk_size=1024` 分块 + 原地 mask 降峰值显存；4× SM120 **13 passed** + CPU **3 passed** + 4 项 Linter 全过，`mergeable=True`，`DCO=completed/success`。
  - **PR `#1503`**（`bd61029d5`）：响应 `@fusheng-ji`，`Hy41EngramHashState.build_windows` 保留原始历史 ID 对齐 Transformers #50903；SM120 **9 passed**，`mergeable=True`，`DCO=completed/success`。

---

## 2. 全部 16 个 PR 实时状态（7 已合入 / 9 监控中）

| PR | 系列 | 状态 | 当前 HEAD | Mergeable | 最新评审与处理状态 |
|---:|---|:---:|---|:---:|---|
| `#1378` | Wan R04 | `merged` | — | — | 已合入 `test-wan` |
| `#1379` | Wan R08 | `merged` | — | — | 已合入 `test-wan` |
| `#1380` | Wan R08 | **`open`** | `9dad13d2c` | `True` | `ZiyiTsang` APPROVED；`fusheng-ji` 已 ping `@Jungle430` |
| `#1403` | GLM-5.4 R26 | **`open`** | `87ad22fe1` | `True` | `Flink-ddd` & `ZiyiTsang` APPROVED；已补 `rows.size(0) >= inv.numel()` 守卫（243 passed） |
| `#1404` | GLM-5.4 R22 | `merged` | — | — | 已合入 `test-glm-54` |
| `#1405` | GLM-5.4 R23 | `merged` | — | — | 已合入 `test-glm-54` |
| `#1406` | GLM-5.4 R28 | `merged` | — | — | 已合入 `test-glm-54` |
| `#1483` | Hy4.1 R16 | `merged` | — | — | 已合入 `test-hy4.1-flash` |
| `#1501` | Hy4.1 R10 | `merged` | — | — | 已合入 `test-hy4.1-flash` |
| `#1502` | Hy4.1 R14 | **`open`** | `ce90e273b` | `True` | Round 3 已修完并回复，待复核 |
| `#1503` | Hy4.1 R18 | **`open`** | `bd61029d5` | `True` | 已修复 `@fusheng-ji` 的 `build_windows` 历史窗口问题（SM120 9 passed） |
| `#1504` | Hy4.1 R19 | **`open`** | `b507c4da7` | `True` | Round 3 已修完并回复，待复核 |
| `#1505` | Hy4.1 R31 | **`open`** | `5ab53f67c` | `True` | 已修 CP>1 `None grad_out` 死锁 & IndexPool 分块 OOM（4× SM120 13 passed） |
| `#1619` | Hy4.1 I1 | **`open`** | `ac14fc8ec` | `True` | Round 3 已修完并回复；已核验排除 OCR 对 `lm_head.weight` BF16 的误报 |
| `#1620` | Hy4.1 I2 | **`open`** | `b46098774` | `True` | Round 3 已修完并回复，待复核 |
| `#1621` | Hy4.1 I4 | **`open`** | `847162b16` | `True` | Round 3 已修完并回复，待复核 |

---

## 3. Reviewer 意见持续汇总 & 举一反三自查台账

1. **Lookback 历史不得在内部 `<pad>` / `skip_token_ids` 处清空**（`@fusheng-ji` on `#1503`）→ `#1503` 已在 `bd61029d5` 修复；已交叉复核 `#1619` `build_ple_input_ids`（无此问题）。
2. **索引型 Kernel 必须校验下界 `rows.size(0) >= inv.numel()` 而非仅 `> 0`**（`#1403` OCR）→ `#1403` 已在 `87ad22fe1` 修复（243 passed）；其余 PR 无同类问题。
3. **分布式反向 `set_materialize_grads(False)` 下严禁因本地 `grad_out=None` 跳过集合通信**（`#1505` OCR）→ `#1505` 已在 `5ab53f67c` 修复并补 2-GPU NCCL 回归，同时将 `cp_indexpool_select_global` 改为分块 + 原地 mask 防长序列 OOM；其余未合入 PR 无自定义分布式 `backward` 集合通信。
4. **先核对上游契约再改代码（不盲从 Bot 误报）**（`#1619` OCR）→ 实查 PR `#1470` `hy41_flash_fixture.py` 确认 `lm_head.weight` 规范为 BF16（`enable_lm_head_fp32=True` 指前向 FP32 计算与输出 logits）。
5. **此前 3 轮高频教训（已全部排查落地）**：`int64` 偏移防溢出与 `gridDim.y <= 65535`；禁止改全局 `allow_tf32`（改用隔离 Triton IEEE 核）；Fail-Closed 校验（vLLM `bool` 返回值、防 `NaN > 0.0 == False`、活体 GPU VRAM 摘要与有效 `B @ A` 增量）。
