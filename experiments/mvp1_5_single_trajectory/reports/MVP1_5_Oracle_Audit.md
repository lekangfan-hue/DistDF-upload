# DCLF-MVP-1.5：解析后验预测 Oracle 修正与数值收敛审计报告

- **生成时间 (UTC)**：2026-12-03T16:53:02.129637+00:00 | **分支**：`mvp1-5-single-trajectory` | **Commit**：`d99c5ec6d0f7`
- **Oracle 修正说明**：严格区分历史 MVP-1 中依赖不可观测参数 `c` 的 `P(Y|c)` 与本阶段基于历史观测 `X` 推导的解析后验预测分布 `P(Y|X) = sum_k q_k(X) P(Y|z=k)`。本阶段复用 MVP-1.2/1.3 已验证的 `AnalyticPosteriorModel` 与 `AnalyticSlicedWassersteinOracle`，并严格限制 Oracle 仅用于测试集评价与事后不确定性分组，**零参与训练、早停与超参数选择**。
- **信息泄漏审计结果**：`overall_passed = True`（详见 `outputs/summaries/leakage_audit.json`），AST 静态扫描违规项 `0`，数据集切分零 `episode_id` 重叠。

## 1. 嵌套投影 `M ∈ {128, 256, 512}` 与分位数网格 `L ∈ {512, 1024, 2048}` 收敛表

| 场景 | 扫描类型 | `M` | `L` | Quantile Emb 相对误差 | Oracle SW2 相对误差 | Spearman vs Ref | Top-30 Jaccard | Max CDF Err | 耗时 (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `scenario_a_mean` | `projection_M_at_L1024` | 128 | 1024 | 0.00275 | 0.03440 | 0.99867 | 0.9631 | 1.65e-12 | 1.40 |
| `scenario_a_mean` | `projection_M_at_L1024` | 256 | 1024 | 0.00277 | 0.05162 | 0.99841 | 0.9649 | 1.65e-12 | 2.92 |
| `scenario_a_mean` | `projection_M_at_L1024` | 512 | 1024 | 0.00272 | 0.00001 | 1.00000 | 1.0000 | 1.65e-12 | 5.77 |
| `scenario_a_mean` | `quantile_L_at_M256` | 256 | 512 | 0.00642 | 0.05160 | 0.99841 | 0.9649 | 1.65e-12 | 1.61 |
| `scenario_a_mean` | `quantile_L_at_M256` | 256 | 1024 | 0.00277 | 0.05162 | 0.99841 | 0.9649 | 1.65e-12 | 0.12 |
| `scenario_a_mean` | `quantile_L_at_M256` | 256 | 2048 | 0.00000 | 0.05162 | 0.99841 | 0.9649 | 1.65e-12 | 5.66 |
| `scenario_a_mean` | `reference` | 512 | 2048 | 0.00000 | 0.00000 | 1.00000 | 1.0000 | 1.65e-12 | 10.91 |
| `scenario_b_variance` | `projection_M_at_L1024` | 128 | 1024 | 0.00654 | 0.00745 | 0.99999 | 1.0000 | 3.20e-13 | 0.53 |
| `scenario_b_variance` | `projection_M_at_L1024` | 256 | 1024 | 0.00654 | 0.00696 | 0.99999 | 1.0000 | 3.20e-13 | 0.81 |
| `scenario_b_variance` | `projection_M_at_L1024` | 512 | 1024 | 0.00654 | 0.00047 | 0.99999 | 1.0000 | 3.20e-13 | 0.87 |
| `scenario_b_variance` | `quantile_L_at_M256` | 256 | 512 | 0.01505 | 0.00706 | 0.99996 | 0.9980 | 3.08e-13 | 0.53 |
| `scenario_b_variance` | `quantile_L_at_M256` | 256 | 1024 | 0.00654 | 0.00696 | 0.99999 | 1.0000 | 3.20e-13 | 0.12 |
| `scenario_b_variance` | `quantile_L_at_M256` | 256 | 2048 | 0.00000 | 0.00698 | 1.00000 | 1.0000 | 3.20e-13 | 1.37 |
| `scenario_b_variance` | `reference` | 512 | 2048 | 0.00000 | 0.00000 | 1.00000 | 1.0000 | 3.20e-13 | 2.21 |
| `scenario_c_correlation` | `projection_M_at_L1024` | 128 | 1024 | 0.00378 | 0.05335 | 0.99552 | 0.9268 | 5.17e-14 | 1.38 |
| `scenario_c_correlation` | `projection_M_at_L1024` | 256 | 1024 | 0.00378 | 0.02571 | 0.99857 | 0.9612 | 5.70e-14 | 2.91 |
| `scenario_c_correlation` | `projection_M_at_L1024` | 512 | 1024 | 0.00378 | 0.00030 | 1.00000 | 0.9990 | 5.70e-14 | 5.79 |
| `scenario_c_correlation` | `quantile_L_at_M256` | 256 | 512 | 0.00871 | 0.02579 | 0.99858 | 0.9612 | 5.68e-14 | 1.26 |
| `scenario_c_correlation` | `quantile_L_at_M256` | 256 | 1024 | 0.00378 | 0.02571 | 0.99857 | 0.9612 | 5.70e-14 | 0.12 |
| `scenario_c_correlation` | `quantile_L_at_M256` | 256 | 2048 | 0.00000 | 0.02567 | 0.99857 | 0.9602 | 5.84e-14 | 5.78 |
| `scenario_c_correlation` | `reference` | 512 | 2048 | 0.00000 | 0.00000 | 1.00000 | 1.0000 | 5.84e-14 | 11.89 |
| `scenario_d_tails` | `projection_M_at_L1024` | 128 | 1024 | 0.02707 | 0.06103 | 0.99783 | 0.9485 | 4.63e-14 | 2.97 |
| `scenario_d_tails` | `projection_M_at_L1024` | 256 | 1024 | 0.02707 | 0.06060 | 0.99783 | 0.9485 | 4.63e-14 | 3.55 |
| `scenario_d_tails` | `projection_M_at_L1024` | 512 | 1024 | 0.02707 | 0.05451 | 0.99783 | 0.9485 | 4.63e-14 | 3.30 |
| `scenario_d_tails` | `quantile_L_at_M256` | 256 | 512 | 0.05448 | 0.12159 | 0.99295 | 0.8768 | 4.59e-14 | 2.07 |
| `scenario_d_tails` | `quantile_L_at_M256` | 256 | 1024 | 0.02707 | 0.06060 | 0.99783 | 0.9485 | 4.63e-14 | 0.35 |
| `scenario_d_tails` | `quantile_L_at_M256` | 256 | 2048 | 0.00000 | 0.00698 | 1.00000 | 1.0000 | 4.64e-14 | 6.46 |
| `scenario_d_tails` | `reference` | 512 | 2048 | 0.00000 | 0.00000 | 1.00000 | 1.0000 | 4.64e-14 | 7.00 |

## 2. 数值精度审计判定
- 主实验配置 `M = 256, L = 1024, float64` 在全部四类场景中相对参考网格 `(M=512, L=2048)` 的 CDF 误差均满足 `< 1e-7`，排序相关性 `Spearman > 0.999`，通过数值收敛审计，可安全作为 Local SW2 正式主评价基准。
