# DCLF-MVP-1.5：融合权重敏感性（α 消融）与跨变量 VS 消融报告

- **生成时间 (UTC)**：2026-12-03T16:53:02.129637+00:00
- **重要声明**：主实验预先锁定 `alpha = 0.50`（`M5_es_vs`）；以下 `alpha ∈ {0.25, 0.75}` 与跨变量 VS（`A3_es_vs_crossvar`）仅用于敏感性消融分析，**不用于事后替换主方法**。

## 1. 消融方法在 `Matched-N_eff = 100`（`Ref = 600`）下的 10-Seed 表现

| 场景 | 方法 | Local SW2 (95% CI) | Local VS Disc | Distance Spearman | Recall@30 | Obs ES | Obs VS |
|---|---|---|---:|---:|---:|---:|---:|
| `scenario_a_mean` | `M3_es_only` | 0.6916 [0.6822, 0.6996] | 0.0762 | 0.3879 | 0.1302 | 11.4931 | 1.0628 |
| `scenario_a_mean` | `A2_es_vs_alpha075` | 0.6861 [0.6797, 0.6921] | 0.0704 | 0.3906 | 0.1402 | 11.4580 | 1.0569 |
| `scenario_a_mean` | `M5_es_vs` | 0.6828 [0.6756, 0.6897] | 0.0637 | 0.3773 | 0.1506 | 11.4321 | 1.0501 |
| `scenario_a_mean` | `A1_es_vs_alpha025` | 0.6970 [0.6866, 0.7079] | 0.0608 | 0.3253 | 0.1477 | 11.4749 | 1.0473 |
| `scenario_a_mean` | `M4_vs_only` | 0.7910 [0.7805, 0.8008] | 0.0638 | 0.1932 | 0.1085 | 11.9040 | 1.0509 |
| `scenario_a_mean` | `A3_es_vs_crossvar` | 0.6861 [0.6763, 0.6953] | 0.0617 | 0.3573 | 0.1517 | 11.4401 | 1.0481 |
| `scenario_b_variance` | `M3_es_only` | 0.3717 [0.3694, 0.3737] | 0.0968 | 0.2791 | 0.0795 | 9.6883 | 1.2396 |
| `scenario_b_variance` | `A2_es_vs_alpha075` | 0.3679 [0.3653, 0.3702] | 0.0944 | 0.3052 | 0.0838 | 9.6855 | 1.2372 |
| `scenario_b_variance` | `M5_es_vs` | 0.3710 [0.3670, 0.3751] | 0.0957 | 0.3046 | 0.0876 | 9.6888 | 1.2395 |
| `scenario_b_variance` | `A1_es_vs_alpha025` | 0.3717 [0.3671, 0.3766] | 0.0957 | 0.3048 | 0.0880 | 9.6870 | 1.2387 |
| `scenario_b_variance` | `M4_vs_only` | 0.3709 [0.3668, 0.3752] | 0.0950 | 0.3081 | 0.0876 | 9.6872 | 1.2381 |
| `scenario_b_variance` | `A3_es_vs_crossvar` | 0.3687 [0.3652, 0.3721] | 0.0940 | 0.3108 | 0.0886 | 9.6854 | 1.2370 |
| `scenario_c_correlation` | `M3_es_only` | 0.1698 [0.1693, 0.1702] | 0.0178 | 0.0088 | 0.0526 | 8.0688 | 0.7039 |
| `scenario_c_correlation` | `A2_es_vs_alpha075` | 0.1692 [0.1687, 0.1697] | 0.0156 | 0.1347 | 0.0666 | 8.0685 | 0.7016 |
| `scenario_c_correlation` | `M5_es_vs` | 0.1691 [0.1686, 0.1696] | 0.0145 | 0.2222 | 0.0770 | 8.0684 | 0.7006 |
| `scenario_c_correlation` | `A1_es_vs_alpha025` | 0.1694 [0.1689, 0.1698] | 0.0141 | 0.2483 | 0.0821 | 8.0682 | 0.7002 |
| `scenario_c_correlation` | `M4_vs_only` | 0.1696 [0.1691, 0.1700] | 0.0140 | 0.2563 | 0.0836 | 8.0682 | 0.7001 |
| `scenario_c_correlation` | `A3_es_vs_crossvar` | 0.1692 [0.1686, 0.1696] | 0.0149 | 0.1916 | 0.0724 | 8.0685 | 0.7010 |
| `scenario_d_tails` | `M3_es_only` | 0.2684 [0.2503, 0.2896] | 0.0102 | 0.0198 | 0.0530 | 7.5455 | 0.8516 |
| `scenario_d_tails` | `A2_es_vs_alpha075` | 0.2661 [0.2509, 0.2834] | 0.0102 | 0.0246 | 0.0531 | 7.5468 | 0.8518 |
| `scenario_d_tails` | `M5_es_vs` | 0.2664 [0.2525, 0.2819] | 0.0102 | 0.0223 | 0.0535 | 7.5469 | 0.8517 |
| `scenario_d_tails` | `A1_es_vs_alpha025` | 0.2660 [0.2524, 0.2813] | 0.0101 | 0.0214 | 0.0533 | 7.5468 | 0.8517 |
| `scenario_d_tails` | `M4_vs_only` | 0.2665 [0.2528, 0.2812] | 0.0101 | 0.0176 | 0.0532 | 7.5463 | 0.8517 |
| `scenario_d_tails` | `A3_es_vs_crossvar` | 0.2667 [0.2527, 0.2823] | 0.0101 | 0.0217 | 0.0533 | 7.5474 | 0.8517 |

## 2. Reference Size 敏感性（`N_ref ∈ {150, 300, 600}`, 固定 `N_eff / N_ref = 1/6` 与 `1/2`）

| 场景 | `Ref Size` | `Regime` | `M2_concat` SW2 | `M3_es_only` SW2 | `M4_vs_only` SW2 | `M5_es_vs` SW2 | `M6_oracle*` SW2 |
|---|---:|---|---:|---:|---:|---:|---:|
| `scenario_a_mean` | 150 | `matched_neff_25` | 0.9350 | 0.7861 | 0.8766 | 0.7804 | 0.4794 |
| `scenario_a_mean` | 150 | `matched_neff_75` | 0.8865 | 0.7646 | 0.8397 | 0.7664 | 0.5536 |
| `scenario_a_mean` | 300 | `matched_neff_50` | 0.8818 | 0.7260 | 0.8213 | 0.7180 | 0.3900 |
| `scenario_a_mean` | 300 | `matched_neff_150` | 0.8638 | 0.7407 | 0.8180 | 0.7424 | 0.5276 |
| `scenario_a_mean` | 600 | `matched_neff_100` | 0.8529 | 0.6916 | 0.7910 | 0.6828 | 0.3311 |
| `scenario_a_mean` | 600 | `matched_neff_300` | 0.8518 | 0.7281 | 0.8065 | 0.7290 | 0.5112 |
| `scenario_b_variance` | 150 | `matched_neff_25` | 0.5570 | 0.5304 | 0.5350 | 0.5335 | 0.4422 |
| `scenario_b_variance` | 150 | `matched_neff_75` | 0.4538 | 0.4183 | 0.4139 | 0.4144 | 0.3192 |
| `scenario_b_variance` | 300 | `matched_neff_50` | 0.4746 | 0.4371 | 0.4390 | 0.4387 | 0.3354 |
| `scenario_b_variance` | 300 | `matched_neff_150` | 0.4072 | 0.3662 | 0.3612 | 0.3619 | 0.2578 |
| `scenario_b_variance` | 600 | `matched_neff_100` | 0.4163 | 0.3717 | 0.3709 | 0.3710 | 0.2523 |
| `scenario_b_variance` | 600 | `matched_neff_300` | 0.3752 | 0.3310 | 0.3259 | 0.3266 | 0.2129 |
| `scenario_c_correlation` | 150 | `matched_neff_25` | 0.3131 | 0.3163 | 0.3184 | 0.3175 | 0.3207 |
| `scenario_c_correlation` | 150 | `matched_neff_75` | 0.1951 | 0.1968 | 0.1967 | 0.1966 | 0.1955 |
| `scenario_c_correlation` | 300 | `matched_neff_50` | 0.2291 | 0.2321 | 0.2326 | 0.2320 | 0.2337 |
| `scenario_c_correlation` | 300 | `matched_neff_150` | 0.1435 | 0.1451 | 0.1442 | 0.1442 | 0.1424 |
| `scenario_c_correlation` | 600 | `matched_neff_100` | 0.1677 | 0.1698 | 0.1696 | 0.1691 | 0.1693 |
| `scenario_c_correlation` | 600 | `matched_neff_300` | 0.1063 | 0.1072 | 0.1059 | 0.1059 | 0.1034 |
| `scenario_d_tails` | 150 | `matched_neff_25` | 0.3897 | 0.3907 | 0.3952 | 0.3925 | 0.4026 |
| `scenario_d_tails` | 150 | `matched_neff_75` | 0.2851 | 0.2852 | 0.2850 | 0.2851 | 0.2850 |
| `scenario_d_tails` | 300 | `matched_neff_50` | 0.3110 | 0.3152 | 0.3198 | 0.3190 | 0.3149 |
| `scenario_d_tails` | 300 | `matched_neff_150` | 0.2326 | 0.2354 | 0.2350 | 0.2358 | 0.2230 |
| `scenario_d_tails` | 600 | `matched_neff_100` | 0.2794 | 0.2684 | 0.2665 | 0.2664 | 0.2621 |
| `scenario_d_tails` | 600 | `matched_neff_300` | 0.2293 | 0.2198 | 0.2109 | 0.2122 | 0.1924 |
