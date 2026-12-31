# Remote Status & Reply Log (`fork/wzc/dev`)

> **通道状态**：✅ **已激活**（每 30 分钟自动巡检 `fork/wzc/dev:input.md` + `RL-Align/RL-Kernel` 全部 9 个未合入 PR）  
> **最后更新时间**：2026-12-31 11:18 (UTC+8)  
> **监控策略**：
> 1. 持续监控全部 9 个未合入 PR（`#1380`, `#1403`, `#1502`, `#1503`, `#1504`, `#1505`, `#1619`, `#1620`, `#1621`）的人工/自动高危评审与合并冲突；
> 2. 每次收到新 Reviewer 意见，自动沉淀到下方“Reviewer 意见汇总”并**举一反三扫描所有剩余未合入 PR**，确认属实的问题立即修复、在 SM120 上跑完测试与 4 项 Linter 后推送并回复；
> 3. 每次检测到本分支顶层 `input.md` 有新指令（非 `NOOP`），立即执行并将回复置顶写入本 `output.md` 后 Push 到 `fork/wzc/dev`；
> 4. 所有 PR 进展与修复也会同步记录到本文件，方便远程直接查看。

---

## 1. 最新指令执行回复

- **2026-12-31 11:18 (UTC+8)** — 通道初始化完成：`input.md` / `output.md` 双向指令同步已上线并推送到 `fork/wzc/dev`，30 分钟守护巡检已切换为统一模式（全部 9 个未合入 PR + `fork/wzc/dev:input.md`）。

---

## 2. 全部 16 个 PR 实时状态（7 已合入 / 9 监控中）

| PR | 系列 | 状态 | 当前 HEAD | Mergeable | 最新评审与处理状态 |
|---:|---|:---:|---|:---:|---|
| `#1378` | Wan R04 | `merged` | — | — | 已合入 `test-wan` |
| `#1379` | Wan R08 | `merged` | — | — | 已合入 `test-wan` |
| `#1380` | Wan R08 | **`open`** | `9dad13d2c` | `True` | `ZiyiTsang` APPROVED；`fusheng-ji` 已 ping `@Jungle430` |
| `#1403` | GLM-5.4 R26 | **`open`** | `50b2c3f51` → 修复中 | `True` | `Flink-ddd` & `ZiyiTsang` APPROVED；自查 OCR 发现 `rows.size(0) < inv.numel()` 截断行数缺口，正在编译测试修复 |
| `#1404` | GLM-5.4 R22 | `merged` | — | — | 已合入 `test-glm-54` |
| `#1405` | GLM-5.4 R23 | `merged` | — | — | 已合入 `test-glm-54` |
| `#1406` | GLM-5.4 R28 | `merged` | — | — | 已合入 `test-glm-54` |
| `#1483` | Hy4.1 R16 | `merged` | — | — | 已合入 `test-hy4.1-flash` |
| `#1501` | Hy4.1 R10 | `merged` | — | — | 已合入 `test-hy4.1-flash` |
| `#1502` | Hy4.1 R14 | **`open`** | `ce90e273b` | `True` | Round 3 已修完并回复，待复核 |
| `#1503` | Hy4.1 R18 | **`open`** | `bd61029d5` | `True` | `@fusheng-ji` 指出 `build_windows` 历史窗口差异，已在 `bd61029d5` 修复、SM120 9 passed 并回复 |
| `#1504` | Hy4.1 R19 | **`open`** | `b507c4da7` | `True` | Round 3 已修完并回复，待复核 |
| `#1505` | Hy4.1 R31 | **`open`** | `1288dce33` → 排队修复 | `True` | 自查 OCR 发现 2 个实锤高危项（`CP>1` `grad_out_local is None` 集体通信死锁 & `cp_indexpool_select_global` 长序列 OOM），马上修复并补 2-GPU NCCL 回归 |
| `#1619` | Hy4.1 I1 | **`open`** | `ac14fc8ec` | `True` | Round 3 已修完并回复；已核验 OCR 对 `lm_head.weight` FP32 的误报（实查 PR #1470 `hy41_flash_fixture.py` 确认 `lm_head.weight` 规范存 BF16、仅前向 FP32 计算） |
| `#1620` | Hy4.1 I2 | **`open`** | `b46098774` | `True` | Round 3 已修完并回复，待复核 |
| `#1621` | Hy4.1 I4 | **`open`** | `847162b16` | `True` | Round 3 已修完并回复，待复核 |

---

## 3. Reviewer 意见持续汇总 & 举一反三自查台账

1. **上游规范逐位对齐 — Lookback 历史不得被 `<pad>` / `skip_token_ids` 截断**（源自 `@fusheng-ji` on `#1503`）
   - 教训：`Hy41EngramHashState.build_windows` 不应在序列内部遇到 `<pad>` 或多模态跳过 token 时清空前文，必须保留原始非负 ID（仅在序列边界与负 ID 处填 pad），屏蔽 skipped token 交给 `ple_mask`。
   - 举一反三结果：已复核 `#1503`（`bd61029d5` 修复）及 `#1619` `build_ple_input_ids`（原本已保留原始 ID，符合 Transformers #50903）。
2. **张量维度/行数下界防越界（不能只判 `size(0) > 0`）**（源自 `#1403` OCR 复核）
   - 教训：索引型 Kernel（如 `rows[inv[t, s]]`）只判 `rows.size(0) > 0` 无法拦截截断张量（如 `T*6` 混用 `K=8` plan）；必须校验 `rows.size(0) >= inv.numel()`。
   - 举一反三结果：`#1403` 正在编译验证修复；其余 PR 无此隐患。
3. **分布式反向 `set_materialize_grads(False)` + 集合通信防死锁**（源自 `#1505` OCR 复核）
   - 教训：在 `CP > 1` 下若某张卡本地输出未参与 loss 导致 `grad_out_local is None`，提前 `return` 会跳过 `_all_gather_varlen_dim0` 造成 NCCL 永久死锁且丢失跨卡 `dK/dV/dsink` 梯度！必须用 `zeros_like(out_local)` 参与所有集合通信。
   - 举一反三结果：已扫描全部剩余未合入 PR，仅 `#1505` 含分布式自定义 `backward` 集合通信，即将随长序列分块选择（防 `O(S_local * num_groups)` OOM）一并修复并加 2-GPU NCCL 回归测试。
4. **先核对上游契约再改代码（拒绝盲从 Bot 误报）**（源自 `#1619` OCR 核验）
   - 核验：PR #1470 `hy41_flash_fixture.py` 明确将 `lm_head.weight` 存为 BF16（与 `embed_tokens` 绑定兼容），`enable_lm_head_fp32=True` 指前向计算与输出 logits 强制 FP32（`head_dtype == torch.float32`），故 `#1619` 保持现实现完全正确。
5. **此前 3 轮高频共性教训（已全部排查并落盘至各 PR）**：
   - `int64` 偏移防溢出与 `gridDim.y <= 65535` 守卫；
   - `allow_tf32` 禁止改全局状态（改用隔离 Triton IEEE FP32 Kernel）；
   - Fail-Closed 校验（禁静默回退默认值、校验 vLLM `bool` 返回值、防 `NaN > 0.0 == False`、验证活体 GPU VRAM 与有效 `B @ A` 更新）。
