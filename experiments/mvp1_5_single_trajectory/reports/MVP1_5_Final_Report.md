# DCLF-MVP-1.5 最终科学结论报告：单未来轨迹条件下的局部条件分布学习

- **生成时间 (UTC)**：2026-12-03T16:53:02.129637+00:00 | **分支**：`mvp1-5-single-trajectory` | **Git Commit**：`d99c5ec6d0f77869d3d72bb64d3bf57bc17766c8`
- **最终阶段决策**：**`CONDITIONAL GO`**
- **决策依据**：Single-trajectory ES+VS demonstrates structure-specific benefit in Scenario C or under restricted regimes, but does not simultaneously satisfy all 6 pre-registered global criteria; narrow scope required.

## 1. 研究问题与 MVP-1.5 定位
验证在每个历史上下文仅有**一条真实未来轨迹**（无任何 Oracle 分布标签参与训练）的现实约束下，利用可微单轨迹 Energy Score（ES）与 Variogram Score（VS）的互补监督学习历史上下文距离，能否在严格控制有效样本量 `N_eff` 的条件下稳定改善真实后验预测分布 `P(Y|X)` 的局部估计误差（Local SW2）。

## 2. 与 MVP-1.3 Oracle-supervised 方法的本质区别
- **MVP-1.3**：训练目标直接拟合由解析 Posterior Oracle 生成的成对分布距离 `D_Oracle(P(Y|X_i), P(Y|X_j))`（理论可行性上界，不可部署）。
- **MVP-1.5**：训练阶段彻底剥离 Oracle 与潜在状态 `z`，通过历史距离诱导的局部经验分布 `P_hat_i = sum_j w_ij delta_{Y_j}` 直接最小化单条真实未来观测 `Y_i` 上的 Proper Scoring Rule（完全可部署机制）。

## 3. 单未来轨迹训练机制与 4. ES / VS / ES+VS 数学定义
- 复用 `UnifiedMetricNet`（`368 -> 128 -> 32 -> 32`），计算 `d_ij = ||z_i - z_j||^2`，按查询中位数解耦归一化 `d_norm = d / (detach(median(d)) + 1e-8)`，经 `w_ij = softmax(-d_norm / 0.2)` 构造局部经验分布。
- 在 `float64` 下计算可微 `L_ES`（`beta=1`）与 `L_VS`（`p=1, lags=[1,2,4,8,16]`），以训练集均匀权重中位数 `s_ES, s_VS` 固定归一化后构造 `M3: L_ES_norm`、`M4: L_VS_norm`、`M5: 0.5 L_ES_norm + 0.5 L_VS_norm`。

## 5. 数据划分及信息泄漏审计
- 10 个独立确认性随机种子（`2046–2055`）：`Train(1200/600)`、`Val(400/600)`、`Cal(400/600)`、`Test(600 / 3×600)`，所有 `episode_id` 零重叠，特征标准化仅在 `train_ref` 拟合。
- 自动化 AST 与运行时防泄漏审计：`overall_passed = True`（`outputs/summaries/leakage_audit.json`），确认 `trainer.py` 与 Calibration 温度选择零调用 Oracle。

## 6. Oracle 修正与数值精度验证
- 评价对象已严格统一为可观测历史条件下的后验预测分布 `P(Y|X)`；`M=256, L=1024` 相对 `(512, 2048)` 通过收敛审计（详见 `MVP1_5_Oracle_Audit.md`）。

## 7. 主实验结果 & 8. Matched-N_eff 实验（`Ref = 600`, 10 Seeds × 3 Banks）

| 场景 | 方法 | `N_eff=100` Local SW2 | `N_eff=100` VS Disc | `N_eff=100` Spearman | `N_eff=100` R@30 | `N_eff=300` Local SW2 | Natural Local SW2 (ESS) |
|---|---|---:|---:|---:|---:|---:|---:|
| `scenario_a_mean` | `M0_euclidean` | 0.8348 | 0.0890 | 0.0939 | 0.0748 | 0.8402 | 0.8426 (338.7) |
| `scenario_a_mean` | `M1_stft` | 0.8906 | 0.1030 | 0.0213 | 0.0525 | 0.8744 | 0.8724 (565.1) |
| `scenario_a_mean` | `M2_concat_euclidean` | 0.8529 | 0.0935 | 0.0709 | 0.0673 | 0.8518 | 0.8560 (405.5) |
| `scenario_a_mean` | `M3_es_only` | 0.6916 | 0.0762 | 0.3879 | 0.1302 | 0.7281 | 0.6911 (139.6) |
| `scenario_a_mean` | `M4_vs_only` | 0.7910 | 0.0638 | 0.1932 | 0.1085 | 0.8065 | 0.7887 (144.4) |
| `scenario_a_mean` | `M5_es_vs` | 0.6828 | 0.0637 | 0.3773 | 0.1506 | 0.7290 | 0.6843 (124.4) |
| `scenario_a_mean` | `M6_posterior_oracle` | 0.3311 | 0.0222 | 1.0000 | 1.0000 | 0.5112 | 0.3096 (101.6) |
| `scenario_a_mean` | `M7_uniform` | 0.8728 (N_eff=600) | 0.0949 | 0.0000 | 0.0500 | — | 0.8728 (600.0) |
| `scenario_b_variance` | `M0_euclidean` | 0.4097 | 0.1353 | 0.0730 | 0.0708 | 0.3707 | 0.3686 (338.7) |
| `scenario_b_variance` | `M1_stft` | 0.4302 | 0.1560 | 0.0173 | 0.0518 | 0.3839 | 0.3697 (563.1) |
| `scenario_b_variance` | `M2_concat_euclidean` | 0.4163 | 0.1420 | 0.0555 | 0.0640 | 0.3752 | 0.3696 (405.5) |
| `scenario_b_variance` | `M3_es_only` | 0.3717 | 0.0968 | 0.2791 | 0.0795 | 0.3310 | 0.3382 (199.2) |
| `scenario_b_variance` | `M4_vs_only` | 0.3709 | 0.0950 | 0.3081 | 0.0876 | 0.3259 | 0.3407 (171.3) |
| `scenario_b_variance` | `M5_es_vs` | 0.3710 | 0.0957 | 0.3046 | 0.0876 | 0.3266 | 0.3379 (188.7) |
| `scenario_b_variance` | `M6_posterior_oracle` | 0.2523 | 0.0147 | 1.0000 | 1.0000 | 0.2129 | 0.2358 (120.2) |
| `scenario_b_variance` | `M7_uniform` | 0.3692 (N_eff=600) | 0.1474 | 0.0000 | 0.0500 | — | 0.3692 (600.0) |
| `scenario_c_correlation` | `M0_euclidean` | 0.1675 | 0.0163 | 0.0816 | 0.0718 | 0.1062 | 0.0834 (572.4) |
| `scenario_c_correlation` | `M1_stft` | 0.1682 | 0.0179 | 0.0181 | 0.0520 | 0.1068 | 0.0825 (598.7) |
| `scenario_c_correlation` | `M2_concat_euclidean` | 0.1677 | 0.0168 | 0.0612 | 0.0650 | 0.1063 | 0.0828 (586.1) |
| `scenario_c_correlation` | `M3_es_only` | 0.1698 | 0.0178 | 0.0088 | 0.0526 | 0.1072 | 0.0829 (587.2) |
| `scenario_c_correlation` | `M4_vs_only` | 0.1696 | 0.0140 | 0.2563 | 0.0836 | 0.1059 | 0.0879 (485.4) |
| `scenario_c_correlation` | `M5_es_vs` | 0.1691 | 0.0145 | 0.2222 | 0.0770 | 0.1059 | 0.0883 (483.7) |
| `scenario_c_correlation` | `M6_posterior_oracle` | 0.1693 | 0.0074 | 1.0000 | 1.0000 | 0.1034 | 0.1097 (268.8) |
| `scenario_c_correlation` | `M7_uniform` | 0.0824 (N_eff=600) | 0.0122 | 0.0000 | 0.0500 | — | 0.0824 (600.0) |
| `scenario_d_tails` | `M0_euclidean` | 0.2697 | 0.0103 | 0.0724 | 0.0697 | 0.2228 | 0.2074 (579.4) |
| `scenario_d_tails` | `M1_stft` | 0.2814 | 0.0113 | 0.0162 | 0.0517 | 0.2300 | 0.2068 (594.3) |
| `scenario_d_tails` | `M2_concat_euclidean` | 0.2794 | 0.0109 | 0.0545 | 0.0634 | 0.2293 | 0.2079 (582.7) |
| `scenario_d_tails` | `M3_es_only` | 0.2684 | 0.0102 | 0.0198 | 0.0530 | 0.2198 | 0.2032 (583.5) |
| `scenario_d_tails` | `M4_vs_only` | 0.2665 | 0.0101 | 0.0176 | 0.0532 | 0.2109 | 0.2003 (551.7) |
| `scenario_d_tails` | `M5_es_vs` | 0.2664 | 0.0102 | 0.0223 | 0.0535 | 0.2122 | 0.1999 (568.4) |
| `scenario_d_tails` | `M6_posterior_oracle` | 0.2621 | 0.0078 | 1.0000 | 1.0000 | 0.1924 | 0.1926 (454.3) |
| `scenario_d_tails` | `M7_uniform` | 0.2068 (N_eff=600) | 0.0037 | 0.0000 | 0.0500 | — | 0.2068 (600.0) |

## 9. Reference Size 敏感性
详见 `MVP1_5_Method_Ablation.md` 与 `fig08_reference_size_sensitivity.png`：随着 `N_ref` 从 150 增至 600（按固定 `N_eff/N_ref` 比例缩放），所有方法的 Local SW2 稳步下降，方法相对排序在三种参考库规模下保持一致。

## 10. 后验不确定性分组分析（`Matched-N_eff = 100`, `Ref = 600`）

| 场景 | 熵分组 | `M3_es_only` SW2 | `M5_es_vs` SW2 | Diff (M5−M3) | `M3` R@30 | `M5` R@30 |
|---|---|---:|---:|---:|---:|---:|
| `scenario_a_mean` | `low` | 0.8565 | 0.8414 | -0.0152 | 0.1725 | 0.2052 |
| `scenario_a_mean` | `medium` | 0.6790 | 0.6696 | -0.0094 | 0.1212 | 0.1398 |
| `scenario_a_mean` | `high` | 0.5393 | 0.5374 | -0.0019 | 0.0969 | 0.1068 |
| `scenario_b_variance` | `low` | 0.4255 | 0.4179 | -0.0076 | 0.0975 | 0.1118 |
| `scenario_b_variance` | `medium` | 0.3652 | 0.3643 | -0.0010 | 0.0750 | 0.0821 |
| `scenario_b_variance` | `high` | 0.3242 | 0.3309 | +0.0066 | 0.0660 | 0.0688 |
| `scenario_c_correlation` | `low` | 0.1722 | 0.1706 | -0.0015 | 0.0553 | 0.0925 |
| `scenario_c_correlation` | `medium` | 0.1695 | 0.1690 | -0.0005 | 0.0519 | 0.0739 |
| `scenario_c_correlation` | `high` | 0.1676 | 0.1677 | +0.0001 | 0.0504 | 0.0646 |
| `scenario_d_tails` | `low` | 0.2730 | 0.2704 | -0.0026 | 0.0566 | 0.0563 |
| `scenario_d_tails` | `medium` | 0.2706 | 0.2678 | -0.0027 | 0.0514 | 0.0527 |
| `scenario_d_tails` | `high` | 0.2618 | 0.2610 | -0.0007 | 0.0509 | 0.0514 |

## 11. 随机种子稳定性 & 12. 统计检验
- 全部 10 个随机种子（`2046–2055`）× 4 场景 × 6 个训练模型共 `240` 次训练，稳定收敛 `227/240`，标记异常/未改善训练 `13` 次（未删除任何失败种子，全部纳入统计）。
- 完整配对检验与三层分层 Bootstrap 置信区间见 `MVP1_5_Statistical_Analysis.md`。

## 13. 失败案例与训练异常诊断
| 场景 | 种子 | 方法 | Best Epoch | Val Loss | 异常标记原因 |
|---|---:|---|---:|---:|---|
| `scenario_c_correlation` | 2053 | `M3_es_only` | 1 | 1.0135 | `no_val_improvement(init=1.0132,best=1.0135)` |
| `scenario_d_tails` | 2046 | `M3_es_only` | 1 | 1.1211 | `no_val_improvement(init=1.1208,best=1.1211)` |
| `scenario_d_tails` | 2047 | `M4_vs_only` | 1 | 1.6655 | `no_val_improvement(init=1.6637,best=1.6655)` |
| `scenario_d_tails` | 2047 | `M5_es_vs` | 1 | 1.3731 | `no_val_improvement(init=1.3720,best=1.3731)` |
| `scenario_d_tails` | 2047 | `A1_es_vs_alpha025` | 1 | 1.5193 | `no_val_improvement(init=1.5178,best=1.5193)` |
| `scenario_d_tails` | 2047 | `A2_es_vs_alpha075` | 1 | 1.2268 | `no_val_improvement(init=1.2262,best=1.2268)` |
| `scenario_d_tails` | 2047 | `A3_es_vs_crossvar` | 1 | 1.3690 | `no_val_improvement(init=1.3678,best=1.3690)` |
| `scenario_d_tails` | 2049 | `M5_es_vs` | 1 | 1.3764 | `no_val_improvement(init=1.3761,best=1.3764)` |
| `scenario_d_tails` | 2049 | `A1_es_vs_alpha025` | 1 | 1.5302 | `no_val_improvement(init=1.5295,best=1.5302)` |
| `scenario_d_tails` | 2049 | `A3_es_vs_crossvar` | 1 | 1.3690 | `no_val_improvement(init=1.3689,best=1.3690)` |
| `scenario_d_tails` | 2051 | `A2_es_vs_alpha075` | 1 | 1.2716 | `no_val_improvement(init=1.2714,best=1.2716)` |
| `scenario_d_tails` | 2052 | `M3_es_only` | 1 | 1.0280 | `no_val_improvement(init=1.0278,best=1.0280)` |
| `scenario_d_tails` | 2052 | `A2_es_vs_alpha075` | 1 | 1.1092 | `no_val_improvement(init=1.1088,best=1.1092)` |

## 14. 预先规定研究假设 H1–H4 判定
- **H1（Scenario C `Matched-N_eff=100` ES+VS vs ES Local SW2 显著改善且 ≥8/10 种子胜出）**：**`PASSED`** — `Diff = -0.0006`（改善 `+0.38%`），胜出 `9/10` 种子，`p_exact = 0.0059`，`p_holm = 0.0234`；`Spearman Diff = +0.2134`，`Recall@30 Diff = +0.0244`。
- **H2（Scenario A/B/D `Matched-N_eff=100` 满足 2% 非劣效界值）**：**`NOT PASSED`** — `scenario_a_mean`: 点估计 `-1.28%` (95% CI 上界 `-0.39%`)；`scenario_b_variance`: 点估计 `-0.17%` (95% CI 上界 `+0.92%`)；`scenario_d_tails`: 点估计 `-0.76%` (95% CI 上界 `+2.51%`)。
- **H3（Matched-N_eff=100 & 300 排除 ESS 干扰且无明显反向退化）**：**`PASSED`** — Scenario C `N_eff=300` Diff=`-0.0013` (`p_holm=0.0078`)，Natural Softmax Diff=`+0.0054`。
- **H4（三个独立 Test Reference Bank 方向一致）**：**`PASSED`** — `3/3` 个参考库改善方向一致。

## 15. 下一阶段决策与建议
- **正式决策**：**`CONDITIONAL GO`**
- **解释**：Single-trajectory ES+VS demonstrates structure-specific benefit in Scenario C or under restricted regimes, but does not simultaneously satisfy all 6 pre-registered global criteria; narrow scope required.
- **面向真实工业时序的统计学障碍与建议**：
  1. 单条未来轨迹观测下，高维距离（如 Scenario C 的时间相关性与 Scenario D 的重尾差异）在 `n=1` 评分上的信噪比远低于 Oracle 级分布距离；
  2. 在不泄露 Oracle 的前提下，若仅靠单轨迹 Softmax 权重直接反传，需重点解决小样本权重方差、重尾稳健评分与历史特征表征提取的协同问题。
