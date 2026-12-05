# DCLF-MVP-1.5R Checkpoint Audit Report

> 生成时间（UTC）：`2026-12-04T10:05:45.803733+00:00`  
> 历史保护声明：原始 MVP-1.5 的 240 个模型权重、CSV 和报告均保持只读，未做任何覆盖或删除。

## 1. 历史训练初始化 Bug 诊断

在 MVP-1.5 `src/trainer.py` 中，`best_val_loss` 被错误初始化为 `float('inf')`：
- 若 Epoch 1 产生有限验证损失，即便 `val_loss > init_val_loss`，Epoch 1 权重也会覆盖初始化权重；
- 动态扫描 `all_train_summary.csv` 共 240 次训练，按 `best_val_loss > init_val_loss + 1e-4` 准则共检出 **13 次**受影响训练，与任务规范 Section 1.4 的 13 项清单 **100% 精确一致**（`exact_match_with_spec=True`），且 13/13 项均误选了 Epoch 1。
- **透明披露（亚阈值记录）**：另有 **2 次** Scenario D `M3_es_only` 记录存在 `< 1e-4` 的极微小正差（`seed=2047`: `+1.8e-5`；`seed=2054`: `+7.8e-5`），严格遵循规范 3.2“仅重训 13 个受影响模型，保持其余 227 个模型不变”的范围约束未予改动，特此透明记录。

## 2. 数据一致性与 SHA256 指纹审计

- 已对全部 4 场景 × 10 随机种子共 **40 组**完整数据集（`train_query/ref`, `val_query/ref`, `cal_query/ref`, `test_query`, `test_ref_bank0/1/2`）计算 SHA256 指纹，详见 `outputs/summaries/phase0_dataset_fingerprints.csv`；
- 全部 40 组数据集 `zero_episode_overlap = True`；
- 13 个重训模型初始验证损失与 MVP-1.5 历史记录的最大绝对偏差为 **`2.22e-16`**（达到双精度机器精度，证明数据与初始化完全一致）。

## 3. 13 个受影响 Checkpoint 修正明细

| scenario | seed | method | orig_best_epoch | best_epoch | init_val_loss | orig_best_val_loss | best_val_loss | checkpoint_source | training_outcome | numerical_failure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scenario_c_correlation | 2053 | M3_es_only | 1 | 0 | 1.013197 | 1.013461 | 1.013197 | initial | no_improvement | False |
| scenario_d_tails | 2046 | M3_es_only | 1 | 0 | 1.120777 | 1.121071 | 1.120777 | initial | no_improvement | False |
| scenario_d_tails | 2047 | A1_es_vs_alpha025 | 1 | 0 | 1.517824 | 1.519316 | 1.517824 | initial | no_improvement | False |
| scenario_d_tails | 2047 | A2_es_vs_alpha075 | 1 | 0 | 1.226150 | 1.226826 | 1.226150 | initial | no_improvement | False |
| scenario_d_tails | 2047 | A3_es_vs_crossvar | 1 | 0 | 1.367803 | 1.368997 | 1.367803 | initial | no_improvement | False |
| scenario_d_tails | 2047 | M4_vs_only | 1 | 0 | 1.663662 | 1.665540 | 1.663662 | initial | no_improvement | False |
| scenario_d_tails | 2047 | M5_es_vs | 1 | 0 | 1.371987 | 1.373134 | 1.371987 | initial | no_improvement | False |
| scenario_d_tails | 2049 | A1_es_vs_alpha025 | 1 | 0 | 1.529510 | 1.530193 | 1.529510 | initial | no_improvement | False |
| scenario_d_tails | 2049 | A3_es_vs_crossvar | 1 | 0 | 1.368861 | 1.368985 | 1.368861 | initial | no_improvement | False |
| scenario_d_tails | 2049 | M5_es_vs | 1 | 0 | 1.376130 | 1.376397 | 1.376130 | initial | no_improvement | False |
| scenario_d_tails | 2051 | A2_es_vs_alpha075 | 1 | 0 | 1.271416 | 1.271557 | 1.271416 | initial | no_improvement | False |
| scenario_d_tails | 2052 | A2_es_vs_alpha075 | 1 | 0 | 1.108813 | 1.109210 | 1.108813 | initial | no_improvement | False |
| scenario_d_tails | 2052 | M3_es_only | 1 | 0 | 1.027835 | 1.027989 | 1.027835 | initial | no_improvement | False |

### 关键结论
- **13/13 个受影响模型** 修正后全部满足 `best_val_loss <= init_val_loss`（`all_best_le_init = True`）；
- **数值计算失败 (`numerical_failure`) 次数 = `0`**；
- **未超过初始化 (`no_improvement`, `best_epoch=0`, `checkpoint_source='initial'`) 次数 = `13`**；
- **后续 Epoch 改善 (`improved`) 次数 = `0`**；
- 修正明确区分了“优化未超越初始化（应保留初始化模型）”与“数值发散失败（NaN/Inf）”，彻底消除了劣质 Epoch 1 覆盖初始化模型的实现缺陷。

## 4. 修正前后受影响场景的测试集影响对比（Matched-N_eff=100）

| scenario | method | mvp1_5_sw2_orig_oracle | mvp1_5r_sw2_repaired_higher_oracle | mvp1_5_spearman | mvp1_5r_spearman | mvp1_5_recall30 | mvp1_5r_recall30 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| scenario_c_correlation | M3_es_only | 0.16977 | 0.17009 | 0.00882 | 0.00856 | 0.05255 | 0.05231 |
| scenario_c_correlation | M4_vs_only | 0.16961 | 0.17005 | 0.25632 | 0.25783 | 0.08360 | 0.08366 |
| scenario_c_correlation | M5_es_vs | 0.16912 | 0.16965 | 0.22219 | 0.22365 | 0.07699 | 0.07716 |
| scenario_d_tails | M3_es_only | 0.26845 | 0.28136 | 0.01976 | 0.01884 | 0.05299 | 0.05291 |
| scenario_d_tails | M4_vs_only | 0.26647 | 0.28053 | 0.01761 | 0.01655 | 0.05321 | 0.05349 |
| scenario_d_tails | M5_es_vs | 0.26642 | 0.28078 | 0.02225 | 0.02030 | 0.05349 | 0.05352 |

配图参考：`outputs/figures/fig11_checkpoint_repair_before_after.png`（及 PDF）。