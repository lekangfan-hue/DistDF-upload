# DCLF-MVP-1.4：有限样本距离排序稳定性报告

- **生成时间 (UTC)**：2026-12-03T15:11:41.606097+00:00
- 评价对象：在 `test_random`（300 对随机上下文）及辅助 `test_stratified`（200 对 Oracle 分层上下文）上，分别评估四种评分相对**真实分布距离（Analytic Oracle SW2）**与**自身 Oracle 评分**的 Spearman、Kendall、Pairwise Ranking Accuracy、Top-30 Recall 与跨重复排序一致性。

## 1. 相对 Analytic Oracle SW2 的排序能力随样本量变化（`test_random`, 10-seed 均值）

| 场景 | 评分 | `n=8` Sp | `n=16` Sp | `n=32` Sp | `n=64` Sp | `n=128` Sp | `n=256` Sp | `n=256` PairAcc | `n=256` Recall@30 | `n=64` 重复一致性 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scenario_a_mean` | `ES` | 0.8237 | 0.9006 | 0.9420 | 0.9632 | 0.9742 | 0.9797 | 0.9411 | 0.8679 | 0.9567 |
| `scenario_a_mean` | `VS` | 0.4829 | 0.5378 | 0.5680 | 0.5828 | 0.5903 | 0.5936 | 0.7104 | 0.6354 | 0.9482 |
| `scenario_a_mean` | `QS` | 0.8146 | 0.8959 | 0.9386 | 0.9611 | 0.9730 | 0.9788 | 0.9400 | 0.8823 | 0.9517 |
| `scenario_a_mean` | `TW` | 0.8166 | 0.8986 | 0.9415 | 0.9639 | 0.9757 | 0.9815 | 0.9440 | 0.8890 | 0.9541 |
| `scenario_b_variance` | `ES` | 0.6762 | 0.8043 | 0.8821 | 0.9238 | 0.9446 | 0.9546 | 0.9091 | 0.6975 | 0.9235 |
| `scenario_b_variance` | `VS` | 0.7544 | 0.8504 | 0.9070 | 0.9380 | 0.9539 | 0.9620 | 0.9217 | 0.5806 | 0.9333 |
| `scenario_b_variance` | `QS` | 0.6808 | 0.8275 | 0.9021 | 0.9404 | 0.9594 | 0.9686 | 0.9252 | 0.6797 | 0.9282 |
| `scenario_b_variance` | `TW` | 0.6734 | 0.8246 | 0.9034 | 0.9449 | 0.9657 | 0.9757 | 0.9336 | 0.7615 | 0.9290 |
| `scenario_c_correlation` | `ES` | 0.0300 | 0.0649 | 0.1347 | 0.2618 | 0.4582 | 0.6748 | 0.7472 | 0.2534 | 0.0878 |
| `scenario_c_correlation` | `VS` | 0.6319 | 0.7886 | 0.8874 | 0.9390 | 0.9628 | 0.9732 | 0.9282 | 0.8082 | 0.9170 |
| `scenario_c_correlation` | `QS` | -0.0012 | -0.0042 | -0.0020 | -0.0013 | -0.0015 | -0.0030 | 0.4990 | 0.1010 | 0.0001 |
| `scenario_c_correlation` | `TW` | -0.0011 | -0.0040 | -0.0016 | -0.0021 | -0.0023 | -0.0056 | 0.4982 | 0.1026 | 0.0001 |
| `scenario_d_tails` | `ES` | 0.1071 | 0.2006 | 0.3432 | 0.5258 | 0.6993 | 0.8267 | 0.8190 | 0.2886 | 0.3283 |
| `scenario_d_tails` | `VS` | 0.0974 | 0.1406 | 0.2137 | 0.3281 | 0.4774 | 0.6368 | 0.7282 | 0.1739 | 0.1351 |
| `scenario_d_tails` | `QS` | 0.0887 | 0.1749 | 0.2869 | 0.4256 | 0.5817 | 0.7237 | 0.7652 | 0.2275 | 0.2227 |
| `scenario_d_tails` | `TW` | 0.0906 | 0.1823 | 0.3053 | 0.4684 | 0.6444 | 0.7868 | 0.7970 | 0.2681 | 0.2665 |

## 2. 评分间配对置换检验（Holm 校正，`n = 16, 64, 256`）

| 场景 | `n` | 对照 | 指标 | 均值 A | 均值 B | 差值 (A−B) | `p_holm` | 显著 |
|---|---:|---|---|---:|---:|---:|---:|---|
| `scenario_a_mean` | 16 | `ES vs VS` | `rrmse_global` | 0.3587 | 0.4013 | -0.0426 | 0.0078 | `True` |
| `scenario_a_mean` | 16 | `ES vs VS` | `sw2_spearman_mean` | 0.9006 | 0.5378 | +0.3628 | 0.0078 | `True` |
| `scenario_a_mean` | 16 | `ES vs TW` | `rrmse_global` | 0.3587 | 0.4868 | -0.1281 | 0.0078 | `True` |
| `scenario_a_mean` | 16 | `ES vs TW` | `sw2_spearman_mean` | 0.9006 | 0.8986 | +0.0020 | 0.0078 | `True` |
| `scenario_a_mean` | 16 | `ES vs QS` | `rrmse_global` | 0.3587 | 0.4868 | -0.1280 | 0.0078 | `True` |
| `scenario_a_mean` | 16 | `ES vs QS` | `sw2_spearman_mean` | 0.9006 | 0.8959 | +0.0047 | 0.0078 | `True` |
| `scenario_a_mean` | 16 | `QS vs TW` | `rrmse_global` | 0.4868 | 0.4868 | -0.0000 | 0.9609 | `False` |
| `scenario_a_mean` | 16 | `QS vs TW` | `sw2_spearman_mean` | 0.8959 | 0.8986 | -0.0027 | 0.0078 | `True` |
| `scenario_a_mean` | 64 | `ES vs VS` | `rrmse_global` | 0.1767 | 0.1946 | -0.0178 | 0.0078 | `True` |
| `scenario_a_mean` | 64 | `ES vs VS` | `sw2_spearman_mean` | 0.9632 | 0.5828 | +0.3804 | 0.0078 | `True` |
| `scenario_a_mean` | 64 | `ES vs TW` | `rrmse_global` | 0.1767 | 0.2147 | -0.0380 | 0.0078 | `True` |
| `scenario_a_mean` | 64 | `ES vs TW` | `sw2_spearman_mean` | 0.9632 | 0.9639 | -0.0007 | 0.0605 | `False` |
| `scenario_a_mean` | 64 | `ES vs QS` | `rrmse_global` | 0.1767 | 0.2207 | -0.0439 | 0.0078 | `True` |
| `scenario_a_mean` | 64 | `ES vs QS` | `sw2_spearman_mean` | 0.9632 | 0.9611 | +0.0021 | 0.0078 | `True` |
| `scenario_a_mean` | 64 | `QS vs TW` | `rrmse_global` | 0.2207 | 0.2147 | +0.0059 | 0.0078 | `True` |
| `scenario_a_mean` | 64 | `QS vs TW` | `sw2_spearman_mean` | 0.9611 | 0.9639 | -0.0028 | 0.0078 | `True` |
| `scenario_a_mean` | 256 | `ES vs VS` | `rrmse_global` | 0.0878 | 0.0963 | -0.0085 | 0.0078 | `True` |
| `scenario_a_mean` | 256 | `ES vs VS` | `sw2_spearman_mean` | 0.9797 | 0.5936 | +0.3861 | 0.0078 | `True` |
| `scenario_a_mean` | 256 | `ES vs TW` | `rrmse_global` | 0.0878 | 0.0999 | -0.0122 | 0.0078 | `True` |
| `scenario_a_mean` | 256 | `ES vs TW` | `sw2_spearman_mean` | 0.9797 | 0.9815 | -0.0018 | 0.0078 | `True` |
| `scenario_a_mean` | 256 | `ES vs QS` | `rrmse_global` | 0.0878 | 0.1050 | -0.0172 | 0.0078 | `True` |
| `scenario_a_mean` | 256 | `ES vs QS` | `sw2_spearman_mean` | 0.9797 | 0.9788 | +0.0010 | 0.0195 | `True` |
| `scenario_a_mean` | 256 | `QS vs TW` | `rrmse_global` | 0.1050 | 0.0999 | +0.0050 | 0.0078 | `True` |
| `scenario_a_mean` | 256 | `QS vs TW` | `sw2_spearman_mean` | 0.9788 | 0.9815 | -0.0028 | 0.0078 | `True` |
| `scenario_b_variance` | 16 | `ES vs VS` | `rrmse_global` | 0.5438 | 0.5203 | +0.0235 | 0.0078 | `True` |
| `scenario_b_variance` | 16 | `ES vs VS` | `sw2_spearman_mean` | 0.8043 | 0.8504 | -0.0461 | 0.0078 | `True` |
| `scenario_b_variance` | 16 | `ES vs TW` | `rrmse_global` | 0.5438 | 0.5242 | +0.0196 | 0.0078 | `True` |
| `scenario_b_variance` | 16 | `ES vs TW` | `sw2_spearman_mean` | 0.8043 | 0.8246 | -0.0203 | 0.0078 | `True` |
| `scenario_b_variance` | 16 | `ES vs QS` | `rrmse_global` | 0.5438 | 0.5015 | +0.0422 | 0.0078 | `True` |
| `scenario_b_variance` | 16 | `ES vs QS` | `sw2_spearman_mean` | 0.8043 | 0.8275 | -0.0232 | 0.0078 | `True` |
| `scenario_b_variance` | 16 | `QS vs TW` | `rrmse_global` | 0.5015 | 0.5242 | -0.0226 | 0.0078 | `True` |
| `scenario_b_variance` | 16 | `QS vs TW` | `sw2_spearman_mean` | 0.8275 | 0.8246 | +0.0029 | 0.0078 | `True` |
| `scenario_b_variance` | 64 | `ES vs VS` | `rrmse_global` | 0.2484 | 0.2563 | -0.0079 | 0.0078 | `True` |
| `scenario_b_variance` | 64 | `ES vs VS` | `sw2_spearman_mean` | 0.9238 | 0.9380 | -0.0142 | 0.0078 | `True` |
| `scenario_b_variance` | 64 | `ES vs TW` | `rrmse_global` | 0.2484 | 0.2557 | -0.0072 | 0.0078 | `True` |
| `scenario_b_variance` | 64 | `ES vs TW` | `sw2_spearman_mean` | 0.9238 | 0.9449 | -0.0211 | 0.0078 | `True` |
| `scenario_b_variance` | 64 | `ES vs QS` | `rrmse_global` | 0.2484 | 0.2437 | +0.0047 | 0.0078 | `True` |
| `scenario_b_variance` | 64 | `ES vs QS` | `sw2_spearman_mean` | 0.9238 | 0.9404 | -0.0167 | 0.0078 | `True` |
| `scenario_b_variance` | 64 | `QS vs TW` | `rrmse_global` | 0.2437 | 0.2557 | -0.0120 | 0.0078 | `True` |
| `scenario_b_variance` | 64 | `QS vs TW` | `sw2_spearman_mean` | 0.9404 | 0.9449 | -0.0045 | 0.0078 | `True` |
| `scenario_b_variance` | 256 | `ES vs VS` | `rrmse_global` | 0.1208 | 0.1274 | -0.0066 | 0.0078 | `True` |
| `scenario_b_variance` | 256 | `ES vs VS` | `sw2_spearman_mean` | 0.9546 | 0.9620 | -0.0074 | 0.0078 | `True` |
| `scenario_b_variance` | 256 | `ES vs TW` | `rrmse_global` | 0.1208 | 0.1252 | -0.0043 | 0.0078 | `True` |
| `scenario_b_variance` | 256 | `ES vs TW` | `sw2_spearman_mean` | 0.9546 | 0.9757 | -0.0211 | 0.0078 | `True` |
| `scenario_b_variance` | 256 | `ES vs QS` | `rrmse_global` | 0.1208 | 0.1203 | +0.0005 | 0.3633 | `False` |
| `scenario_b_variance` | 256 | `ES vs QS` | `sw2_spearman_mean` | 0.9546 | 0.9686 | -0.0140 | 0.0078 | `True` |
| `scenario_b_variance` | 256 | `QS vs TW` | `rrmse_global` | 0.1203 | 0.1252 | -0.0048 | 0.0078 | `True` |
| `scenario_b_variance` | 256 | `QS vs TW` | `sw2_spearman_mean` | 0.9686 | 0.9757 | -0.0070 | 0.0078 | `True` |
| `scenario_c_correlation` | 16 | `ES vs VS` | `rrmse_global` | 13.9973 | 0.5924 | +13.4049 | 0.0020 | `True` |
| `scenario_c_correlation` | 16 | `ES vs VS` | `sw2_spearman_mean` | 0.0649 | 0.7886 | -0.7237 | 0.0078 | `True` |
| `scenario_c_correlation` | 16 | `ES vs TW` | `sw2_spearman_mean` | 0.0649 | -0.0040 | +0.0688 | 0.0078 | `True` |
| `scenario_c_correlation` | 16 | `ES vs QS` | `sw2_spearman_mean` | 0.0649 | -0.0042 | +0.0690 | 0.0078 | `True` |
| `scenario_c_correlation` | 16 | `QS vs TW` | `sw2_spearman_mean` | -0.0042 | -0.0040 | -0.0002 | 0.7207 | `False` |
| `scenario_c_correlation` | 64 | `ES vs VS` | `rrmse_global` | 3.4665 | 0.2545 | +3.2120 | 0.0020 | `True` |
| `scenario_c_correlation` | 64 | `ES vs VS` | `sw2_spearman_mean` | 0.2618 | 0.9390 | -0.6772 | 0.0078 | `True` |
| `scenario_c_correlation` | 64 | `ES vs TW` | `sw2_spearman_mean` | 0.2618 | -0.0021 | +0.2639 | 0.0078 | `True` |
| `scenario_c_correlation` | 64 | `ES vs QS` | `sw2_spearman_mean` | 0.2618 | -0.0013 | +0.2631 | 0.0078 | `True` |
| `scenario_c_correlation` | 64 | `QS vs TW` | `sw2_spearman_mean` | -0.0013 | -0.0021 | +0.0008 | 0.2578 | `False` |
| `scenario_c_correlation` | 256 | `ES vs VS` | `rrmse_global` | 0.8680 | 0.1216 | +0.7464 | 0.0020 | `True` |
| `scenario_c_correlation` | 256 | `ES vs VS` | `sw2_spearman_mean` | 0.6748 | 0.9732 | -0.2984 | 0.0078 | `True` |
| `scenario_c_correlation` | 256 | `ES vs TW` | `sw2_spearman_mean` | 0.6748 | -0.0056 | +0.6804 | 0.0078 | `True` |
| `scenario_c_correlation` | 256 | `ES vs QS` | `sw2_spearman_mean` | 0.6748 | -0.0030 | +0.6777 | 0.0078 | `True` |
| `scenario_c_correlation` | 256 | `QS vs TW` | `sw2_spearman_mean` | -0.0030 | -0.0056 | +0.0027 | 0.0078 | `True` |
| `scenario_d_tails` | 16 | `ES vs VS` | `rrmse_global` | 4.8180 | 8.2677 | -3.4497 | 0.0078 | `True` |
| `scenario_d_tails` | 16 | `ES vs VS` | `sw2_spearman_mean` | 0.2006 | 0.1406 | +0.0601 | 0.0078 | `True` |
| `scenario_d_tails` | 16 | `ES vs TW` | `rrmse_global` | 4.8180 | 6.3893 | -1.5713 | 0.0078 | `True` |
| `scenario_d_tails` | 16 | `ES vs TW` | `sw2_spearman_mean` | 0.2006 | 0.1823 | +0.0184 | 0.0078 | `True` |
| `scenario_d_tails` | 16 | `ES vs QS` | `rrmse_global` | 4.8180 | 6.8331 | -2.0151 | 0.0078 | `True` |
| `scenario_d_tails` | 16 | `ES vs QS` | `sw2_spearman_mean` | 0.2006 | 0.1749 | +0.0257 | 0.0078 | `True` |
| `scenario_d_tails` | 16 | `QS vs TW` | `rrmse_global` | 6.8331 | 6.3893 | +0.4438 | 0.0078 | `True` |
| `scenario_d_tails` | 16 | `QS vs TW` | `sw2_spearman_mean` | 0.1749 | 0.1823 | -0.0074 | 0.0078 | `True` |
| `scenario_d_tails` | 64 | `ES vs VS` | `rrmse_global` | 1.4753 | 2.8223 | -1.3470 | 0.0078 | `True` |
| `scenario_d_tails` | 64 | `ES vs VS` | `sw2_spearman_mean` | 0.5258 | 0.3281 | +0.1977 | 0.0078 | `True` |
| `scenario_d_tails` | 64 | `ES vs TW` | `rrmse_global` | 1.4753 | 1.9564 | -0.4811 | 0.0078 | `True` |
| `scenario_d_tails` | 64 | `ES vs TW` | `sw2_spearman_mean` | 0.5258 | 0.4684 | +0.0573 | 0.0078 | `True` |
| `scenario_d_tails` | 64 | `ES vs QS` | `rrmse_global` | 1.4753 | 2.2896 | -0.8143 | 0.0078 | `True` |
| `scenario_d_tails` | 64 | `ES vs QS` | `sw2_spearman_mean` | 0.5258 | 0.4256 | +0.1002 | 0.0078 | `True` |
| `scenario_d_tails` | 64 | `QS vs TW` | `rrmse_global` | 2.2896 | 1.9564 | +0.3332 | 0.0078 | `True` |
| `scenario_d_tails` | 64 | `QS vs TW` | `sw2_spearman_mean` | 0.4256 | 0.4684 | -0.0428 | 0.0078 | `True` |
| `scenario_d_tails` | 256 | `ES vs VS` | `rrmse_global` | 0.5721 | 1.2129 | -0.6408 | 0.0078 | `True` |
| `scenario_d_tails` | 256 | `ES vs VS` | `sw2_spearman_mean` | 0.8267 | 0.6368 | +0.1899 | 0.0078 | `True` |
| `scenario_d_tails` | 256 | `ES vs TW` | `rrmse_global` | 0.5721 | 0.7249 | -0.1528 | 0.0078 | `True` |
| `scenario_d_tails` | 256 | `ES vs TW` | `sw2_spearman_mean` | 0.8267 | 0.7868 | +0.0400 | 0.0078 | `True` |
| `scenario_d_tails` | 256 | `ES vs QS` | `rrmse_global` | 0.5721 | 0.9281 | -0.3560 | 0.0078 | `True` |
| `scenario_d_tails` | 256 | `ES vs QS` | `sw2_spearman_mean` | 0.8267 | 0.7237 | +0.1030 | 0.0078 | `True` |
| `scenario_d_tails` | 256 | `QS vs TW` | `rrmse_global` | 0.9281 | 0.7249 | +0.2032 | 0.0078 | `True` |
| `scenario_d_tails` | 256 | `QS vs TW` | `sw2_spearman_mean` | 0.7237 | 0.7868 | -0.0630 | 0.0078 | `True` |

## 3. 辅助分层评价集（`test_stratified`, `n = 64`）一致性验证

| 场景 | 评分 | `test_random` SW2 Sp | `test_stratified` SW2 Sp | `test_random` RRMSE | `test_stratified` RRMSE |
|---|---|---:|---:|---:|---:|
| `scenario_a_mean` | `ES` | 0.9632 | 0.9624 | 0.1767 | 0.1774 |
| `scenario_a_mean` | `VS` | 0.5828 | 0.5821 | 0.1946 | 0.1972 |
| `scenario_a_mean` | `QS` | 0.9611 | 0.9585 | 0.2207 | 0.2215 |
| `scenario_a_mean` | `TW` | 0.9639 | 0.9621 | 0.2147 | 0.2156 |
| `scenario_b_variance` | `ES` | 0.9238 | 0.9224 | 0.2484 | 0.2471 |
| `scenario_b_variance` | `VS` | 0.9380 | 0.9395 | 0.2563 | 0.2555 |
| `scenario_b_variance` | `QS` | 0.9404 | 0.9397 | 0.2437 | 0.2416 |
| `scenario_b_variance` | `TW` | 0.9449 | 0.9440 | 0.2557 | 0.2531 |
| `scenario_c_correlation` | `ES` | 0.2618 | 0.2584 | 3.4665 | 3.5244 |
| `scenario_c_correlation` | `VS` | 0.9390 | 0.9380 | 0.2545 | 0.2578 |
| `scenario_c_correlation` | `QS` | -0.0013 | -0.0011 | N/A | N/A |
| `scenario_c_correlation` | `TW` | -0.0021 | -0.0009 | N/A | N/A |
| `scenario_d_tails` | `ES` | 0.5258 | 0.5177 | 1.4753 | 1.4934 |
| `scenario_d_tails` | `VS` | 0.3281 | 0.3216 | 2.8223 | 2.9124 |
| `scenario_d_tails` | `QS` | 0.4256 | 0.4199 | 2.2896 | 2.3156 |
| `scenario_d_tails` | `TW` | 0.4684 | 0.4624 | 1.9564 | 1.9822 |
