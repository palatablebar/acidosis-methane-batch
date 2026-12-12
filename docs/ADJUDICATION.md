# 系统裁定与依据报告：消化罐酸化过载 · 正式产甲烷权重防污染 · 分批等价与回滚对账

- 裁定日期：2026-12-12
- 工程：`digester_methane_batch`（Python 3.11 纯标准库）
- 确定性场景种子：`1517`（证据报告默认种子）；满载压测 `items=2400, batches=12`
- 机器可读依据：[`../evidence/adjudication-report.json`](../evidence/adjudication-report.json)（`verdict = RULED_PASS`，6/6 项检查通过）
- 复现入口：`PYTHONPATH=src python3 -m digester_methane_batch adjudicate`

## 1. 裁定结论（逐条对诉求）

| # | 现场诉求 | 裁定 | 实现与依据 |
| --- | --- | --- | --- |
| R1 | 监测已圈出酸化罐，但正式产甲烷权重仍被带偏；**经现有提交通道**酸化罐不得扭曲正式模型 | **成立，已修复并锁定** | `commit_batch` 改为「审计/监测平面 + 正式建模平面」双平面：门控在权重更新**之前**给出隔离集 `Q`，`Q` 内罐的记录只进审计信封与漂移门，正式校准与梯度步只吃健康罐；正式权重摘要与「对同批数据剔除 `Q` 后直算」逐位相等。HTTP `POST /api/v1/digesters/commit` 同构生效（实测 200）。 |
| R2 | 罐温大偏移或碳氮比恒定时，分批重算彼此不一致；**恒定工况分批结果须与直算等价** | **成立，已修复并锁定** | 单次提交内 `single/micro/full/shuffled/sharded/padded` 分块本来就逐位等价（一次全局校准 + 一次规范步）；缺口在跨提交的「每批独立拟合校准」。新增规范窗口结算 `settle_batch_window`（窗口一次全局校准、一次规范归约/步进，分批只做分账）与 `MethaneParityKitService.verify_batch_settlement_equivalence`。恒定工况、`+1e6 ℃` 温偏、CN 恒定三场景下 `feature/reduction/weights/prediction` 四个摘要在直算 vs 四分区之间全部相等。 |
| R3 | 只用健康罐续跑怕样本不够而抖动；整区扣停又延误发电调度 | **裁定为分级路由，不做整区扣停** | 四级策略 `nominal → quarantined_continue → thin_sample_hold → all_quarantined_hold`：部分酸化且健康样本达标→隔离续算、罐区不停；健康样本低于 `min_formal_samples`→冻结正式权重抑制抖动，监测/漂移基线/告警继续；全罐酸化→模型冻结于上一稳定代，`/healthz` 与调度状态仍可用。阈值可经 `DigesterPipelineConfig` / `config/defaults.json` 配置。 |
| R4 | **回滚对账须等价** | **成立，已修复并锁定** | 根因是回滚后台账按 `MAX(generation)+1` 分配代际（已回滚行保留主键），而流水线用 `head+1` 标注下一步，回滚后首次重提必撞 `GenerationFenceError`。新增 `DigesterCkptDbService.next_generation()` 统一分配规则后，回滚→重提→再提交全程栅栏对齐；回滚恢复的权重摘要与目标代快照一致；「回滚到 gen1 后用同批数据重算」与「不回滚的 b1→b2 顺序结算」权重摘要逐位相同；WAL 文件库关闭重开后水合一致且可继续提交。HTTP `rollback` 实测 epoch 1→2、`rolled_back_generations=[2]`，回滚后 state 权重摘要等于 gen1 酸化路由提交。 |
| R5 | 满载罐区分批结算，**延迟和峰值内存上限不得突破** | **实测未突破，且余量充足** | 2400 条 / 12 个罐区分批（流水线全通道含 SQLite+门控；最终证据快照）：P95 单批 **46.09 ms**（上限 500 ms，余量约 10.9×），总耗时 411.1 ms；进程峰值 RSS **26.9 MiB**、tracemalloc 峰值 **0.914 MiB**（上限 256 MiB，余量约 9.5×）。配套 kit 基准：P95 25.49 ms、tracemalloc 峰值 464.98 KiB、2× 数据增长比 1.983（线性）。 |
| R6 | 系统裁定并留依据 | **已交付** | 新增 `adjudication` 裁定模块与 `adjudicate` CLI（可输出 JSON/Markdown 证据）、13 个回归测试、本备忘录与 `evidence/adjudication-report.json`；既有 56 个测试全部保持绿色，合计 **69/69 通过**（unittest 与 pytest 双跑），`fault-replay` 5/5。 |

**总裁定：`RULED_PASS`** —— 酸化罐不再能经现有提交通道污染正式模型；分批/直算与回滚/对账等价均有逐位摘要证据；性能与内存上限在满载场景下未突破；运维侧以分级路由替代「健康罐硬跑」与「整区扣停」两个极端。

## 2. 根因分析（修复前的实测复现）

### 2.1 根因一：漂移门在正式权重更新之后才裁决，隔离结论没有回路

修复前 `DigesterMethanePipeline.commit_batch` 的顺序是：切片 → 逐批 `fit_and_transform` → 归约 → `stage_micro_batch` → `commit_staged_step`（权重已被全部记录更新）→ 最后才 `acidosis_drift_gate.evaluate_envelope`。门控虽然在响应里正确给出 `quarantined_tanks=['bay-west/tank-02']`，但该结果不参与任何建模决策。

修复前探针（种子 `20261212`，36 条，注入酸化罐 `bay-west/tank-02`，6 条 VFA≈0.74–0.81、产量均值 0.257 vs 健康 0.344）：

- 全量提交的正式权重摘要 `05a4ab41…`，与「全部 36 条直算」完全相同；
- 仅健康 30 条直算摘要为 `7b34393d…` —— 证明权重确实被酸化样本带偏，而监测圈选与模型更新是两条断开的回路。

修复后（种子 `1517`，36 条同型场景，证据 JSON `acid_tank_quarantine_keeps_formal_weights_clean`）：

- 路由 `mode=quarantined_continue`，`quarantine_reasons={'bay-west/tank-02': 'vfa_acidosis_threshold'}`；
- `audit_record_count=36 / formal_record_count=30 / excluded_record_count=6 / healthy_tank_count=5`，`step_sample_count=30`；
- 路由提交的 `formal_weights_digest = 3b4627b8…` 与「剔除门控隔离集后的直算 oracle」**完全相等**；
- 关闭路由的对照配置（`acid_quarantine_routing=false`）复现污染摘要 `1ec398bd…`（=全量直算），与路由结果不同，形成正反对照；
- 经 `DigesterHttpDispatcher` 的 HTTP 提交返回 200 且同一摘要；隔离硬阈值配置（`robust_outlier_z=10000`）下，「全量路由提交」与「预先删除酸化罐的健康子集提交」两条独立流水线摘要相等（任意种子成立的通道模式 oracle）。

### 2.2 根因二：回滚后代际编号两套规则，回滚后重提触发栅栏错误

SQLite 台账 `commit_generation` 用 `SELECT COALESCE(MAX(generation),0)+1` 分配代际；`rollback_to_generation` 只把后代际/提交标记为 `rolled_back` 并递增 `active_epoch`，**行仍保留**。而流水线在提交前用 `prospective_gen = head.generation + 1` 标注归一化/步进/门控的目标代。正常无回滚时 `head == MAX`，两者一致；回滚到较早代后 `head < MAX`，两者错位。

修复前探针（b1/b2/b3 → 回滚 gen1 → 重提）实测：

```
rollback to 1, epoch 2 rolled [2, 3] head 1 epoch 2
b4 after rollback: ledger gen 4 step target gen 2
…
GenerationFenceError: Generation fence violation: received 4, active 2
  at MethanogenStepService.stage_micro_batch(...)
```

即台账已把新提交落为 gen4，而步进服务仍停在 gen2，下一批以台账 head=4 暂存梯度时被精确栅栏拒绝——「回滚对账」在同一进程内无法继续。

修复：

- 新增 `DigesterCkptDbService.next_generation()`（`src/digester_methane_batch/digester_ckpt_db/service.py:135`），与 `commit_generation` 同一 `MAX+1` 规则、同一把锁；
- `_commit_parsed_batch` 改用 `prospective_gen = self._ledger.next_generation()`（`pipeline.py:303`），使 norm/step/drift 的代际标签、`StepUpdateReceipt.generation`、持久化 `weights_state.generation` 与台账实际行一致；
- 回滚时同步裁剪 `_formal_envelopes` 并清空 `last_settlement_routing`（`pipeline.py` `rollback_version`）。

修复后同一探针：`b4 ledger gen 4 / step target 4`、`b5 gen 5/5`，不再报错。裁定检查进一步证明：文件库回滚→重提（台账 gen3、step gen3）→关闭→新 `DigesterMethanePipeline` 重开，`query_state.weights.weights_digest == 台账 gen3 weights_state.weights_digest`，WAL 模式为 `wal`，重开后继续提交成功；且回滚-重算轨迹摘要与无回滚参考序列 `ref-b1→ref-b2` 的最终摘要相同（学习率衰减依赖恢复的 `step_index`，回滚快照完整恢复）。

### 2.3 根因三：跨提交窗口各自拟合校准，边界划分改变数值锚点

`BiogasYieldNormService` 的中位数锚定 + Decimal(prec=32) RMS 缩放对**单次拟合内**的大偏移是严格不变的（`+1e6` 温偏前后校验和相同，既有 `high_offset_shift_invariance` 检查）；但旧流水线在**每个 `commit_batch` 内对本批记录独立 `fit_and_transform`**。把同一稳定窗口切成两个提交时，两半的中位数/RMS 不同，导致归一化特征、归约摘要与权重随分批边界变化。

修复前实测（24 条、种子 1517、`+1e6` 温偏；温度列尺度）：

| 校准来源 | temp 中位数 | temp 尺度 |
| --- | --- | --- |
| 全量直算 | `1000037.749500000000` | `0.930590737113` |
| 前 12 条独立批 | `1000037.481650000000` | `0.937590244101` |
| 后 12 条独立批 | `1000038.662500000000` | `0.889642014614` |

`+1e6` 常量偏移在每批内部相减后确实抵消（偏移不是分歧来源），但批间抽样差异使锚点/尺度随边界变化；CN 恒定列在各批都被 `constant_mask` 置零（这一路安全），而其余列（含与 CN 同批变化的列）尺度仍漂移，现场表现为「罐温大偏移或碳氮比恒定时分批重算彼此不一致」。

同时确认：**单次提交内部**把已归一化记录按 `micro_batch_size=1/3` 或分片切分，与直算的三个摘要完全相等（修复前探针 `probe4` 对 normal/offset/const_cn 全部 `match_direct=True`），因为校准只拟合一次、梯度按 `CanonicalFeedKey` 去重暂存、提交时规范排序后做一次树归约与一次更新。因此修复不需要改动数值内核，只需把「窗口级一次校准/一次步进」提升为显式的分批结算契约：

- `DigesterMethanePipeline.settle_batch_window(window_key=..., batches=[...])`（`pipeline.py:221`）：解析并合并所有批次 → 走与 `commit_batch` 同一原子核心（一次全局校准、一次规范步进、一个台账代），并返回每个输入部分的 `window_accounts`（接收/有效/丢弃统计与该部分在统一校准下的 `reduction_digest`）；
- `MethaneParityKitService.verify_batch_settlement_equivalence(records, partitions=4, scenario=...)`（`methane_parity_kit/service.py:180`）与新契约 `BatchSettlementParityReport`：直算侧与分区侧共用同一全局校准和一次提交，比较四个摘要并给出分区账户。

裁定证据中三场景全部 `*_equal=True`；流水线窗口（两个 12 条罐区批）与单次直提交通道的 `weights_digest / feature_checksum / formal_reduction_digest` 相等。证据同时保留「旧逐批独立校准确实分叉」的对照数据（`naive_independent_batch_calibrations_diverge=true`）作为根因留证。

### 2.4 运维困境：缺少「隔离但不停区、样本不足可冻结」的裁决层

原门控只产出 `quarantined_tanks` 列表与漂移告警，没有把健康样本充分性、全罐酸化等情形映射到模型行为与调度动作。新增 `settlement_routing` 裁决块与四级策略（见 §3），把业务上的两个极端（只信少量健康罐导致抖动 / 整区扣停延误调度）替换为可审计的中间裁定。

## 3. 裁定后的提交契约与运行规则

`POST /api/v1/digesters/commit` 与 `DigesterMethanePipeline.commit_batch` 的响应在原有字段（`commit/slice/normalization/reduction_digest/step/drift_gate`）之外新增：

- 顶层 `formal_reduction_digest`：正式建模平面（隔离后）信封摘要；
- `settlement_routing`：
  - `mode`：`nominal | quarantined_continue | thin_sample_hold | all_quarantined_hold | routing_disabled`
  - `ruling`：中文裁定动作（直接可用于调度/值班记录）
  - `quarantined_tanks` / `quarantine_reasons`（`vfa_acidosis_threshold` / `robust_vfa_outlier`）
  - `audit_record_count` / `formal_record_count` / `excluded_record_count` / `healthy_tank_count`
  - `min_formal_samples`、`acid_quarantine_routing`
  - `formal_feature_checksum` / `formal_reduction_digest` / `formal_weights_digest` / `step_sample_count` / `ledger_generation` / `epoch`
- `GET /api/v1/digesters/state` 新增 `last_settlement_routing`（回滚后清空，因为活动代已切换）。

策略配置（`config/defaults.json` 与 `DigesterPipelineConfig`）：

```json
"acid_quarantine_routing": true,
"min_formal_samples": 1
```

默认 `min_formal_samples=1` 保证「只要还有一条健康记录就按健康集直算等价结算」，与 R1/R2 的严格等价测试一致；若值班策略要求小样本防抖动，可将其调大（裁定测试用 `10000` 验证 `thin_sample_hold`：权重摘要与提交前逐位不变、`step.sample_count=0`、门控与台账仍正常推进）。`acid_quarantine_routing=false` 可退回「仅监测标记」的旧行为作为对照/回退开关，但该模式下酸化罐会进入正式模型，不应在事故态使用。

**回滚与重对账操作序**（与既有 API 完全兼容）：

1. `POST /commit` 正常分批结算；响应 `settlement_routing` 即裁定依据。
2. 需要撤销时 `POST /rollback {"target_generation": N}`：台账标记后代为 `rolled_back`、`active_epoch+1`，流水线原子恢复 norm/step/drift 快照、清空梯度暂存、裁剪信封缓存。
3. 用**新的 `batch_key`** 提交修正后的重算批次（旧 `batch_key` 重放仍按幂等规则返回原回执；同 key 不同 payload 仍报 `BatchKeyConflictError`）。修复后代际栅栏不再错位。
4. 需要审计酸化罐的迟到扣减时仍用 `POST /retract`：缓存的是**完整审计信封**（含被隔离罐），其减法摘要与「剔除该罐重算」既有等价保证不变；`demo` 中对 `bay-west/tank-02` 的 retract 实测成功（第二批该罐 2 条，`retracted_count=2`）。

## 4. 性能与内存上限实测（R5）

裁定检查 `full_load_batch_settlement_respects_latency_and_memory_caps`（阈值由 CLI 参数 `--latency-cap-ms/--memory-cap-mib` 控制，默认 500 ms / 256 MiB）：

| 指标 | 实测（2400 条 / 12 批，流水线全通道，最终证据快照） | 上限 | 结论 |
| --- | --- | --- | --- |
| P95 单批端到端延迟 | 46.0936 ms | 500 ms | 通过（约 10.9× 余量） |
| 12 批总耗时 | 411.104 ms | — | — |
| tracemalloc 峰值 | 0.914 MiB | 256 MiB | 通过 |
| 进程 RSS 峰值（`ru_maxrss`） | 26.93 MiB | 256 MiB | 通过（约 9.5× 余量） |

套件内 `MethaneParityKitService.run_benchmark(items=2400, batches=12)`（同一证据快照）：P95 25.487 ms、吞吐 8726.15 条/s、tracemalloc 峰值 464.98 KiB、2× 数据峰值 922.19 KiB、`memory_growth_ratio=1.983 ≤ 3.0`（线性）。计时为当前容器单次确定性运行样本（多次复跑 P95 在 43–58 ms 区间，结论不变）；仓库默认 bench（240/8，独立 CLI 运行，见 `evidence/verification.log`）：P95 约 5.3–5.6 ms、峰值约 98 KiB、增长比约 1.61、`linear_memory_ok=true`。另在 3000 条 / 24 罐 / 24 个逐罐批次的探针中测得 P95 20.52 ms、RSS 27.1 MiB。

复杂度保持 O(N)：数值内核为 Decimal(prec=32) 平衡二叉树归约；每提交的归一化记录与梯度缓冲在提交后释放，跨代缓存只保留不含明细记录的信封统计串（O(代数×罐数)），无全量历史记录驻留。新增的预裁决只读取信封内罐级统计，不复制记录集；路由续算路径仅在确有隔离时对健康集多做一次校准（常数因子 ≤2），名义路径保持单次拟合的原有开销。

## 5. 验证依据与复现记录

以下命令均在 `/workspace`、`python3`（/opt/py311，Python 3.11.2）下执行，零第三方依赖：

```bash
# 1) 全量单测：原有 56 + 新增 13 = 69
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
# 结果：Ran 69 tests ... OK

# 2) pytest 双跑
PYTHONPATH=src python3 -m pytest -q
# 结果：69 passed in ~1.2s

# 3) 既有故障重放（六模式 parity / 高偏移 / 极端权重 / 迟到撤回 / 台账回滚栅栏）
PYTHONPATH=src python3 -m digester_methane_batch fault-replay
# 结果：all_passed=true，5/5 checks passed，exit 0

# 4) 系统裁定（本报告的机器依据）
PYTHONPATH=src python3 -m digester_methane_batch adjudicate \
  --seed 1517 --items 2400 --batches 12 \
  --out evidence/adjudication-report.json \
  --markdown-out /tmp/adjudicate/ADJUDICATION-generated.md
# 结果：verdict=RULED_PASS，6/6，exit 0

# 5) 既有 CLI 工作流回归
PYTHONPATH=src python3 -m digester_methane_batch demo --count 24 --seed 1517
# 结果：exit 0；gen1/gen2；retracted_count=2；rollback_epoch=2；
#       six_mode_parity_all_equal=true；最终 head_generation=1

PYTHONPATH=src python3 -m digester_methane_batch bench --items 240 --batches 8
# 结果：exit 0；linear_memory_ok=true；p95=5.2937ms；peak=98.41KiB
```

新增测试 `tests/test_task_adjudication.py`（13 个，全部通过）覆盖：

1. 默认路由提交权重 == 门控清洗集直算 oracle，并校验正式信封缓存摘要；
2. HTTP dispatcher 提交承载同一隔离路由与健康直算摘要，`/healthz` 200；
3. 规范种子 1517 下「全量路由流水线」与「健康子集独立流水线」的权重/特征校验和相等；
4. 关闭路由时复现全量污染直算摘要（对照）；
5. 全罐酸化 → `all_quarantined_hold`，权重冻结、服务存活、隔离集合正确；
6. 健康样本低于阈值 → `thin_sample_hold`，权重不变；
7. kit 分区等价在稳态 / `+1e6` 温偏 / CN 恒定三场景四摘要全等；
8. `settle_batch_window` 与单次直提交通道摘要全等且有分部分账，覆盖「两半窗口」与「按 6 个罐地址逐罐分区」两种分批方式（逐罐分区下酸化罐仍被正确隔离）；另在 3000 条 / 24 罐 / 24 批的逐罐满载探针中测得 P95 20.52 ms、RSS 27.1 MiB；
9. 回滚后重提栅栏对齐、代际标签一致，且与无回滚序列数值等价；
10. 文件 WAL 库回滚→重提→重开水合→继续提交；
11. `run_adjudication` 小负载全过且性能证据在宽松测试上限内；
12. CLI `adjudicate` 子命令退出码 0 且输出 `RULED_PASS`、6 项。

真实 socket 冒烟（`serve --host 127.0.0.1 --port 18080 --db-path /tmp/adjudicate/live-ledger.db`）：`GET /healthz` 200；`POST /commit`（24 条种子 1517 + 酸化罐）200，`mode=quarantined_continue`、`Q=['bay-west/tank-02']`、`excluded_record_count=4`、`step.sample_count=20`、中文裁定入响应；用旧 `expected_generation=0` 重发第二批正确得到 409 `conflict`；`POST /rollback {"target_generation":1}` 200（epoch=2，rolled=[2]）；`GET /state` 显示 head=1/epoch=2 且权重摘要与 gen1 酸化路由响应逐位相同。

## 6. 变更清单

| 文件 | 变更 |
| --- | --- |
| `src/digester_methane_batch/digester_ckpt_db/service.py` | 新增 `next_generation()` 统一台账代际分配预览 |
| `src/digester_methane_batch/pipeline.py` | 配置新增 `acid_quarantine_routing/min_formal_samples`（含 JSON 加载）；新增 `ROUTING_RULINGS`、`_chunk_records`；`commit_batch` 拆为解析+`_commit_parsed_batch` 双平面路由核心；新增 `settle_batch_window`；回滚裁剪正式信封/路由；state 暴露 `last_settlement_routing`；修复 prospective 代际 |
| `src/digester_methane_batch/methane_parity_kit/contracts.py` | 新增 `BatchSettlementParityReport` |
| `src/digester_methane_batch/methane_parity_kit/service.py` | 新增 `_canonical_window_settlement` 与 `verify_batch_settlement_equivalence`；导入 `Any` |
| `src/digester_methane_batch/methane_parity_kit/__init__.py` | 导出新报告类型 |
| `src/digester_methane_batch/adjudication.py` | **新增**：六级检查的系统裁定/证据模块、分级策略常量、Markdown 渲染 |
| `src/digester_methane_batch/cli.py` | 新增 `adjudicate` 子命令（种子/规模/双上限/`--out`/`--markdown-out`）与 `run_adjudicate` |
| `config/defaults.json` | 新增 `acid_quarantine_routing=true`、`min_formal_samples=1` |
| `tests/test_task_adjudication.py` | **新增** 13 个回归测试 |
| `evidence/adjudication-report.json` | **新增** 最终全量裁定机器证据（6/6 PASS） |
| `docs/ADJUDICATION.md` | 本报告 |

## 7. 边界与说明

- 稳健离群隔离（MAD/z-score）是**相对当前罐群**的判定：把酸化罐预先删除后再对纯健康群重跑门控，个别种子/规模下可能把另一个相对离群的健康罐也标出（探针在种子 88/n18 等组合观察到）。具有约束力的等价不变量是「同一批数据、同一门控 `Q` 下，正式结果 == 剔除 `Q` 的直算」，本报告与测试锁定的正是该契约；`1517` 等仓库规范种子下「全量路由 vs 预先删除已知酸化罐的独立健康提交」也直接相等，裁定用 `z=10000` 的隔离硬阈值配置给出了任意种子的通道模式证明。
- 台账 `reduction_digest`/`reduction_json` 与 `_envelopes` 仍对应**完整审计信封**（所有有效记录），以保证既有迟到撤回对账（减法摘要 == 剔罐重算）与审计连续性；正式平面摘要通过 `formal_reduction_digest` 与 `settlement_routing.formal_*` 单独留证。两个平面在同一把流水线 `RLock`、同一事务边界内提交，台账失败或幂等重放时三个子系统按既有快照原子回滚。
- 性能数字来自当前容器（virtiofs + Python 3.11.2）单次确定性运行；上限以 CLI 闸门形式固化，若评测环境使用更严阈值，可通过 `adjudicate --latency-cap-ms/--memory-cap-mib` 复跑，或直接调用 `run_adjudication(...)`。
- 未引入任何第三方依赖，未改动 SQLite schema（`next_generation` 仅读 `MAX`），既有 API 路径、CLI 四个原生命令与 56 个原测试的行为保持兼容（响应仅新增键）。
