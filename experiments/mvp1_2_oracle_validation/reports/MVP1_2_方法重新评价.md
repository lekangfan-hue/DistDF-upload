# DCLF-MVP1.2 方法重新评价报告

本报告基于零 Monte Carlo 噪声的高精度解析 Posterior Oracle (`float64`, `M=128`, `L=512`)，直接读取 MVP-1.1 全部 80 个已保存权重（零重训、零测试泄漏），对 4 种场景 × 6 种方法 × 10 个随机种子 (`2036–2045`) 进行全面重新评价。

## 1. 六种方法总体重新评价（Local SW2、Distance Spearman、Recall、Jaccard、N_eff）

> 注：`Posterior Oracle*` 仅作为非可部署的理论上界参照，不参与可部署算法排名。

### A: Conditional Mean

| Method | Local SW2 ↓ | Matched $N_{\text{eff}}=100$ ↓ | Spearman ↑ | Recall@10 ↑ | Recall@30 ↑ | Recall@50 ↑ | Jaccard@30 ↑ | $N_{\text{eff}}$ (Mode $\tau$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Euclidean | 0.8529 ± 0.0211 | 0.8518 | 0.0888 ± 0.0103 | 0.0282 | 0.0752 | 0.1166 | 0.0397 | 199.7 (0.05) |
| STFT | 0.8920 ± 0.0216 | 0.9124 | 0.0133 ± 0.0136 | 0.0183 | 0.0528 | 0.0865 | 0.0276 | 520.9 (0.2) |
| Concat | 0.8705 ± 0.0202 | 0.8730 | 0.0624 ± 0.0145 | 0.0243 | 0.0676 | 0.1064 | 0.0356 | 279.1 (0.05) |
| MSE-Metric | 0.8150 ± 0.0110 | 0.8124 | 0.1227 ± 0.0206 | 0.0318 | 0.0825 | 0.1256 | 0.0438 | 74.2 (0.05) |
| ES-Metric | 0.8098 ± 0.0133 | 0.8095 | 0.1284 ± 0.0191 | 0.0340 | 0.0851 | 0.1290 | 0.0453 | 99.4 (0.05) |
| Posterior Oracle* | 0.2946 ± 0.0115 | 0.3294 | 1.0000 ± 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 104.5 (0.2) |

### B: Conditional Variance

| Method | Local SW2 ↓ | Matched $N_{\text{eff}}=100$ ↓ | Spearman ↑ | Recall@10 ↑ | Recall@30 ↑ | Recall@50 ↑ | Jaccard@30 ↑ | $N_{\text{eff}}$ (Mode $\tau$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Euclidean | 0.3661 ± 0.0081 | 0.4129 | 0.0689 ± 0.0082 | 0.0272 | 0.0708 | 0.1106 | 0.0373 | 448.5 (0.1) |
| STFT | 0.3703 ± 0.0088 | 0.4341 | 0.0110 ± 0.0094 | 0.0181 | 0.0521 | 0.0863 | 0.0272 | 589.9 (1.6) |
| Concat | 0.3684 ± 0.0082 | 0.4216 | 0.0487 ± 0.0102 | 0.0232 | 0.0643 | 0.1020 | 0.0338 | 515.4 (0.1) |
| MSE-Metric | 0.3671 ± 0.0084 | 0.4206 | 0.0454 ± 0.0090 | 0.0222 | 0.0614 | 0.0979 | 0.0322 | 518.3 (0.2) |
| ES-Metric | 0.3556 ± 0.0067 | 0.3886 | 0.1065 ± 0.0180 | 0.0290 | 0.0751 | 0.1175 | 0.0397 | 311.4 (0.1) |
| Posterior Oracle* | 0.1953 ± 0.0078 | 0.2475 | 1.0000 ± 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 308.3 (0.2) |

### C: Temporal Correlation

| Method | Local SW2 ↓ | Matched $N_{\text{eff}}=100$ ↓ | Spearman ↑ | Recall@10 ↑ | Recall@30 ↑ | Recall@50 ↑ | Jaccard@30 ↑ | $N_{\text{eff}}$ (Mode $\tau$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Euclidean | 0.0802 ± 0.0022 | 0.1660 | 0.0769 ± 0.0099 | 0.0274 | 0.0724 | 0.1129 | 0.0382 | 597.8 (1.6) |
| STFT | 0.0803 ± 0.0022 | 0.1670 | 0.0122 ± 0.0125 | 0.0177 | 0.0523 | 0.0856 | 0.0273 | 597.6 (1.6) |
| Concat | 0.0802 ± 0.0021 | 0.1666 | 0.0544 ± 0.0139 | 0.0230 | 0.0650 | 0.1032 | 0.0341 | 598.5 (1.6) |
| MSE-Metric | 0.0801 ± 0.0023 | 0.1638 | 0.0432 ± 0.0123 | 0.0217 | 0.0594 | 0.0974 | 0.0311 | 575.3 (0.4) |
| ES-Metric | 0.0799 ± 0.0021 | 0.1634 | 0.0554 ± 0.0129 | 0.0241 | 0.0634 | 0.1021 | 0.0333 | 585.3 (0.4) |
| Posterior Oracle* | 0.0795 ± 0.0020 | 0.1669 | 1.0000 ± 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 595.0 (0.2) |

### D: Non-Gaussian Tails

| Method | Local SW2 ↓ | Matched $N_{\text{eff}}=100$ ↓ | Spearman ↑ | Recall@10 ↑ | Recall@30 ↑ | Recall@50 ↑ | Jaccard@30 ↑ | $N_{\text{eff}}$ (Mode $\tau$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Euclidean | 0.1748 ± 0.0635 | 0.2523 | 0.0681 ± 0.0102 | 0.0262 | 0.0698 | 0.1095 | 0.0368 | 595.0 (1.6) |
| STFT | 0.1754 ± 0.0637 | 0.2607 | 0.0109 ± 0.0123 | 0.0177 | 0.0519 | 0.0853 | 0.0270 | 589.7 (1.6) |
| Concat | 0.1752 ± 0.0638 | 0.2584 | 0.0482 ± 0.0138 | 0.0223 | 0.0634 | 0.1013 | 0.0333 | 589.2 (1.6) |
| MSE-Metric | 0.1537 ± 0.0319 | 0.2234 | 0.0277 ± 0.0164 | 0.0218 | 0.0593 | 0.0957 | 0.0311 | 566.2 (0.2) |
| ES-Metric | 0.1662 ± 0.0497 | 0.2277 | 0.0450 ± 0.0140 | 0.0233 | 0.0635 | 0.1003 | 0.0334 | 562.8 (0.2) |
| Posterior Oracle* | 0.1630 ± 0.0517 | 0.2469 | 1.0000 ± 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 529.4 (0.1) |

## 2. Distance Spearman 分析

- **A (Mean)**: Concat=`0.0624`, MSE-Metric=`0.1227`, ES-Metric=`0.1284` (ES - MSE = `+0.0057`)
- **B (Variance)**: Concat=`0.0487`, MSE-Metric=`0.0454`, ES-Metric=`0.1065` (ES - MSE = `+0.0611`)
- **C (Correlation)**: Concat=`0.0544`, MSE-Metric=`0.0432`, ES-Metric=`0.0554` (ES - MSE = `+0.0122`)
- **D (Tails)**: Concat=`0.0482`, MSE-Metric=`0.0277`, ES-Metric=`0.0450` (ES - MSE = `+0.0173`)

详见 [fig07_metric_spearman.png](file:///home/xyl001/zjy_work/DistDF/experiments/mvp1_2_oracle_validation/outputs/plots/fig07_metric_spearman.png)。

## 3. Neighbor Recall 分析（K = 10, 30, 50）

- **A (Mean)** (Recall@30): Concat=`0.0676`, MSE-Metric=`0.0825`, ES-Metric=`0.0851`
- **B (Variance)** (Recall@30): Concat=`0.0643`, MSE-Metric=`0.0614`, ES-Metric=`0.0751`
- **C (Correlation)** (Recall@30): Concat=`0.0650`, MSE-Metric=`0.0594`, ES-Metric=`0.0634`
- **D (Tails)** (Recall@30): Concat=`0.0634`, MSE-Metric=`0.0593`, ES-Metric=`0.0635`

详见 [fig08_neighbor_recall.png](file:///home/xyl001/zjy_work/DistDF/experiments/mvp1_2_oracle_validation/outputs/plots/fig08_neighbor_recall.png)。

## 4. Neighbor Jaccard 分析（K = 10, 30, 50）

- **A (Mean)** (Jaccard@30): Concat=`0.0356`, MSE-Metric=`0.0438`, ES-Metric=`0.0453`
- **B (Variance)** (Jaccard@30): Concat=`0.0338`, MSE-Metric=`0.0322`, ES-Metric=`0.0397`
- **C (Correlation)** (Jaccard@30): Concat=`0.0341`, MSE-Metric=`0.0311`, ES-Metric=`0.0333`
- **D (Tails)** (Jaccard@30): Concat=`0.0333`, MSE-Metric=`0.0311`, ES-Metric=`0.0334`

详见 [fig09_neighbor_jaccard.png](file:///home/xyl001/zjy_work/DistDF/experiments/mvp1_2_oracle_validation/outputs/plots/fig09_neighbor_jaccard.png)。

## 5. Local Distribution Analytic SW2 与 Matched-$N_{\text{eff}}$ 诊断控制

为了严格区分“距离排序质量改善”与“softmax 温度 $\tau$ 导致的有效邻域规模 $N_{\text{eff}}$ 变化”，我们对每个查询执行了固定 $N_{\text{eff}}\in\{100, 300\}$ 的二分温度匹配控制：

| Scenario | Pair | Val-Selected $\Delta$ SW2 | Matched $N_{\text{eff}}=100$ $\Delta$ SW2 | Matched $N_{\text{eff}}=300$ $\Delta$ SW2 |
|---|---|---:|---:|---:|
| A (Mean) | ES-Metric - MSE-Metric | -0.0052 (p=0.0059) | -0.0029 (p=0.0059) | -0.0016 (p=0.0059) |
| A (Mean) | ES-Metric - Concat | -0.0607 (p=0.0020) | -0.0635 (p=0.0020) | -0.0376 (p=0.0020) |
| B (Variance) | ES-Metric - MSE-Metric | -0.0115 (p=0.0020) | -0.0321 (p=0.0020) | -0.0193 (p=0.0020) |
| B (Variance) | ES-Metric - Concat | -0.0129 (p=0.0020) | -0.0330 (p=0.0020) | -0.0213 (p=0.0020) |
| C (Correlation) | ES-Metric - MSE-Metric | -0.0001 (p=0.4922) | -0.0004 (p=0.0879) | +0.0001 (p=0.1855) |
| C (Correlation) | ES-Metric - Concat | -0.0003 (p=0.0078) | -0.0032 (p=0.0039) | -0.0034 (p=0.0020) |
| D (Tails) | ES-Metric - MSE-Metric | +0.0125 (p=0.2324) | +0.0043 (p=0.4199) | +0.0044 (p=0.1309) |
| D (Tails) | ES-Metric - Concat | -0.0090 (p=0.0312) | -0.0307 (p=0.1074) | -0.0325 (p=0.0703) |

详见 [fig10_local_distribution_error.png](file:///home/xyl001/zjy_work/DistDF/experiments/mvp1_2_oracle_validation/outputs/plots/fig10_local_distribution_error.png)。

## 6. 有效邻域规模 $N_{\text{eff}}$ 分析

详见 [fig11_effective_sample_size.png](file:///home/xyl001/zjy_work/DistDF/experiments/mvp1_2_oracle_validation/outputs/plots/fig11_effective_sample_size.png)。在不同场景下，验证集 Energy Score 自动选出的温度 $\tau$ 与 $N_{\text{eff}}$ 存在明显结构差异：信号强、易区分的场景（A、B）往往选择更小的局部邻域以降低偏差，而低信噪比高阶场景（C、D）在无法有效区分状态时倾向选择较大 $N_{\text{eff}}$ 以降低方差。

## 7. 10 个随机种子的配对统计检验（Holm-Bonferroni 校正 + 分层 Bootstrap）

以随机种子（$n=10$）为严格主配对统计单元；同时单独列出查询级两层分层 Bootstrap 95% CI 作为辅助参考（不替代种子级推断）。每个主要终点族内（4 场景 × 3 比较 = 12 项检验）使用 Holm-Bonferroni 校正。

### Local Analytic SW2 (A - B, 负值表示 A 更优)

| Scenario | Comparison (A vs B) | Mean Diff | Seed Boot 95% CI | Exact Sign-Flip p | Holm p | Wins (A/10) | Hier-Query Boot 95% CI |
|---|---|---:|---|---:|---:|---:|---|
| A (Mean) | ES-Metric vs MSE-Metric | -0.0052 | [-0.0076, -0.0028] | 0.0059 | 0.0352 ** | 9/10 | [-0.0078, -0.0025] |
| A (Mean) | ES-Metric vs Concat | -0.0607 | [-0.0660, -0.0550] | 0.0020 | 0.0234 ** | 10/10 | [-0.0672, -0.0542] |
| A (Mean) | MSE-Metric vs Concat | -0.0555 | [-0.0628, -0.0481] | 0.0020 | 0.0234 ** | 10/10 | [-0.0639, -0.0472] |
| B (Variance) | ES-Metric vs MSE-Metric | -0.0115 | [-0.0135, -0.0096] | 0.0020 | 0.0234 ** | 10/10 | [-0.0138, -0.0093] |
| B (Variance) | ES-Metric vs Concat | -0.0129 | [-0.0146, -0.0112] | 0.0020 | 0.0234 ** | 10/10 | [-0.0149, -0.0110] |
| B (Variance) | MSE-Metric vs Concat | -0.0014 | [-0.0021, -0.0007] | 0.0039 | 0.0273 ** | 9/10 | [-0.0021, -0.0007] |
| C (Correlation) | ES-Metric vs MSE-Metric | -0.0001 | [-0.0005, +0.0001] | 0.4922 | 0.8008 | 3/10 | [-0.0004, +0.0001] |
| C (Correlation) | ES-Metric vs Concat | -0.0003 | [-0.0005, -0.0002] | 0.0078 | 0.0391 ** | 9/10 | [-0.0005, -0.0002] |
| C (Correlation) | MSE-Metric vs Concat | -0.0002 | [-0.0005, +0.0002] | 0.4004 | 0.8008 | 7/10 | [-0.0005, +0.0002] |
| D (Tails) | ES-Metric vs MSE-Metric | +0.0125 | [-0.0005, +0.0335] | 0.2324 | 0.6973 | 3/10 | [-0.0005, +0.0344] |
| D (Tails) | ES-Metric vs Concat | -0.0090 | [-0.0195, -0.0018] | 0.0312 | 0.1250 | 8/10 | [-0.0201, -0.0016] |
| D (Tails) | MSE-Metric vs Concat | -0.0215 | [-0.0522, -0.0021] | 0.0020 | 0.0234 ** | 10/10 | [-0.0539, -0.0020] |

### Distance Spearman (A - B, 正值表示 A 更优)

| Scenario | Comparison (A vs B) | Mean Diff | Seed Boot 95% CI | Exact Sign-Flip p | Holm p | Wins (A/10) | Hier-Query Boot 95% CI |
|---|---|---:|---|---:|---:|---:|---|
| A (Mean) | ES-Metric vs MSE-Metric | +0.0057 | [+0.0039, +0.0073] | 0.0039 | 0.0234 ** | 9/10 | [+0.0039, +0.0073] |
| A (Mean) | ES-Metric vs Concat | +0.0661 | [+0.0586, +0.0737] | 0.0020 | 0.0234 ** | 10/10 | [+0.0584, +0.0740] |
| A (Mean) | MSE-Metric vs Concat | +0.0603 | [+0.0521, +0.0692] | 0.0020 | 0.0234 ** | 10/10 | [+0.0518, +0.0693] |
| B (Variance) | ES-Metric vs MSE-Metric | +0.0611 | [+0.0513, +0.0712] | 0.0020 | 0.0234 ** | 10/10 | [+0.0510, +0.0715] |
| B (Variance) | ES-Metric vs Concat | +0.0579 | [+0.0508, +0.0654] | 0.0020 | 0.0234 ** | 10/10 | [+0.0502, +0.0658] |
| B (Variance) | MSE-Metric vs Concat | -0.0032 | [-0.0077, +0.0014] | 0.2227 | 0.6680 | 3/10 | [-0.0078, +0.0014] |
| C (Correlation) | ES-Metric vs MSE-Metric | +0.0122 | [+0.0097, +0.0147] | 0.0020 | 0.0234 ** | 10/10 | [+0.0097, +0.0147] |
| C (Correlation) | ES-Metric vs Concat | +0.0010 | [-0.0021, +0.0046] | 0.6035 | 0.6680 | 4/10 | [-0.0023, +0.0047] |
| C (Correlation) | MSE-Metric vs Concat | -0.0113 | [-0.0163, -0.0055] | 0.0117 | 0.0469 ** | 2/10 | [-0.0163, -0.0051] |
| D (Tails) | ES-Metric vs MSE-Metric | +0.0173 | [+0.0098, +0.0251] | 0.0039 | 0.0234 ** | 9/10 | [+0.0095, +0.0250] |
| D (Tails) | ES-Metric vs Concat | -0.0032 | [-0.0082, +0.0026] | 0.2930 | 0.6680 | 3/10 | [-0.0082, +0.0024] |
| D (Tails) | MSE-Metric vs Concat | -0.0206 | [-0.0297, -0.0121] | 0.0020 | 0.0234 ** | 0/10 | [-0.0296, -0.0116] |

### Neighbor Recall@30 (A - B, 正值表示 A 更优)

| Scenario | Comparison (A vs B) | Mean Diff | Seed Boot 95% CI | Exact Sign-Flip p | Holm p | Wins (A/10) | Hier-Query Boot 95% CI |
|---|---|---:|---|---:|---:|---:|---|
| A (Mean) | ES-Metric vs MSE-Metric | +0.0027 | [+0.0020, +0.0033] | 0.0020 | 0.0234 ** | 10/10 | [+0.0018, +0.0036] |
| A (Mean) | ES-Metric vs Concat | +0.0175 | [+0.0160, +0.0193] | 0.0020 | 0.0234 ** | 10/10 | [+0.0154, +0.0197] |
| A (Mean) | MSE-Metric vs Concat | +0.0149 | [+0.0133, +0.0166] | 0.0020 | 0.0234 ** | 10/10 | [+0.0126, +0.0171] |
| B (Variance) | ES-Metric vs MSE-Metric | +0.0137 | [+0.0120, +0.0154] | 0.0020 | 0.0234 ** | 10/10 | [+0.0114, +0.0159] |
| B (Variance) | ES-Metric vs Concat | +0.0108 | [+0.0095, +0.0122] | 0.0020 | 0.0234 ** | 10/10 | [+0.0087, +0.0128] |
| B (Variance) | MSE-Metric vs Concat | -0.0029 | [-0.0043, -0.0015] | 0.0078 | 0.0391 ** | 1/10 | [-0.0047, -0.0012] |
| C (Correlation) | ES-Metric vs MSE-Metric | +0.0040 | [+0.0030, +0.0050] | 0.0020 | 0.0234 ** | 10/10 | [+0.0028, +0.0054] |
| C (Correlation) | ES-Metric vs Concat | -0.0016 | [-0.0028, -0.0003] | 0.0508 | 0.1016 | 2/10 | [-0.0032, +0.0001] |
| C (Correlation) | MSE-Metric vs Concat | -0.0056 | [-0.0072, -0.0038] | 0.0039 | 0.0234 ** | 1/10 | [-0.0076, -0.0035] |
| D (Tails) | ES-Metric vs MSE-Metric | +0.0042 | [+0.0021, +0.0065] | 0.0117 | 0.0469 ** | 8/10 | [+0.0020, +0.0066] |
| D (Tails) | ES-Metric vs Concat | +0.0002 | [-0.0013, +0.0018] | 0.8398 | 0.8398 | 5/10 | [-0.0017, +0.0021] |
| D (Tails) | MSE-Metric vs Concat | -0.0041 | [-0.0062, -0.0015] | 0.0156 | 0.0469 ** | 1/10 | [-0.0065, -0.0013] |

### Neighbor Jaccard@30 (A - B, 正值表示 A 更优)

| Scenario | Comparison (A vs B) | Mean Diff | Seed Boot 95% CI | Exact Sign-Flip p | Holm p | Wins (A/10) | Hier-Query Boot 95% CI |
|---|---|---:|---|---:|---:|---:|---|
| A (Mean) | ES-Metric vs MSE-Metric | +0.0015 | [+0.0011, +0.0018] | 0.0020 | 0.0234 ** | 10/10 | N/A |
| A (Mean) | ES-Metric vs Concat | +0.0097 | [+0.0089, +0.0107] | 0.0020 | 0.0234 ** | 10/10 | N/A |
| A (Mean) | MSE-Metric vs Concat | +0.0082 | [+0.0074, +0.0093] | 0.0020 | 0.0234 ** | 10/10 | N/A |
| B (Variance) | ES-Metric vs MSE-Metric | +0.0075 | [+0.0066, +0.0084] | 0.0020 | 0.0234 ** | 10/10 | N/A |
| B (Variance) | ES-Metric vs Concat | +0.0060 | [+0.0053, +0.0068] | 0.0020 | 0.0234 ** | 10/10 | N/A |
| B (Variance) | MSE-Metric vs Concat | -0.0016 | [-0.0023, -0.0008] | 0.0078 | 0.0391 ** | 1/10 | N/A |
| C (Correlation) | ES-Metric vs MSE-Metric | +0.0022 | [+0.0016, +0.0027] | 0.0020 | 0.0234 ** | 10/10 | N/A |
| C (Correlation) | ES-Metric vs Concat | -0.0009 | [-0.0015, -0.0001] | 0.0508 | 0.1016 | 2/10 | N/A |
| C (Correlation) | MSE-Metric vs Concat | -0.0030 | [-0.0039, -0.0021] | 0.0039 | 0.0234 ** | 1/10 | N/A |
| D (Tails) | ES-Metric vs MSE-Metric | +0.0023 | [+0.0012, +0.0035] | 0.0098 | 0.0391 ** | 9/10 | N/A |
| D (Tails) | ES-Metric vs Concat | +0.0001 | [-0.0007, +0.0010] | 0.8457 | 0.8457 | 5/10 | N/A |
| D (Tails) | MSE-Metric vs Concat | -0.0022 | [-0.0034, -0.0008] | 0.0156 | 0.0469 ** | 1/10 | N/A |

## 8. MVP-1.1（MC Oracle）与 MVP-1.2（Analytic Oracle）结果对比

| Scenario | Method | MVP-1.1 MC SW2 | MVP-1.2 Analytic SW2 | $\Delta$ SW2 | MVP-1.1 Spearman | MVP-1.2 Spearman | $\Delta$ Spearman | MVP-1.1 Recall@30 | MVP-1.2 Recall@30 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A (Mean) | Euclidean | 0.8933 | 0.8529 | -0.0404 | 0.0857 | 0.0888 | +0.0031 | 0.0744 | 0.0752 |
| A (Mean) | STFT | 0.9332 | 0.8920 | -0.0413 | 0.0125 | 0.0133 | +0.0008 | 0.0528 | 0.0528 |
| A (Mean) | Concat | 0.9112 | 0.8705 | -0.0406 | 0.0600 | 0.0624 | +0.0024 | 0.0675 | 0.0676 |
| A (Mean) | MSE-Metric | 0.8512 | 0.8150 | -0.0362 | 0.1206 | 0.1227 | +0.0021 | 0.0815 | 0.0825 |
| A (Mean) | ES-Metric | 0.8466 | 0.8098 | -0.0368 | 0.1259 | 0.1284 | +0.0025 | 0.0839 | 0.0851 |
| A (Mean) | Posterior Oracle* | 0.3429 | 0.2946 | -0.0483 | 1.0000 | 1.0000 | -0.0000 | 1.0000 | 1.0000 |
| B (Variance) | Euclidean | 0.3896 | 0.3661 | -0.0235 | 0.0623 | 0.0689 | +0.0066 | 0.0666 | 0.0708 |
| B (Variance) | STFT | 0.3911 | 0.3703 | -0.0208 | 0.0079 | 0.0110 | +0.0031 | 0.0511 | 0.0521 |
| B (Variance) | Concat | 0.3917 | 0.3684 | -0.0232 | 0.0427 | 0.0487 | +0.0060 | 0.0611 | 0.0643 |
| B (Variance) | MSE-Metric | 0.3906 | 0.3671 | -0.0235 | 0.0420 | 0.0454 | +0.0034 | 0.0586 | 0.0614 |
| B (Variance) | ES-Metric | 0.3792 | 0.3556 | -0.0236 | 0.0996 | 0.1065 | +0.0069 | 0.0712 | 0.0751 |
| B (Variance) | Posterior Oracle* | 0.2261 | 0.1953 | -0.0307 | 1.0000 | 1.0000 | -0.0000 | 1.0000 | 1.0000 |
| C (Correlation) | Euclidean | 0.1111 | 0.0802 | -0.0309 | 0.0307 | 0.0769 | +0.0462 | 0.0567 | 0.0724 |
| C (Correlation) | STFT | 0.1112 | 0.0803 | -0.0309 | 0.0157 | 0.0122 | -0.0035 | 0.0539 | 0.0523 |
| C (Correlation) | Concat | 0.1111 | 0.0802 | -0.0309 | 0.0291 | 0.0544 | +0.0253 | 0.0570 | 0.0650 |
| C (Correlation) | MSE-Metric | 0.1115 | 0.0801 | -0.0314 | 0.0234 | 0.0432 | +0.0197 | 0.0552 | 0.0594 |
| C (Correlation) | ES-Metric | 0.1112 | 0.0799 | -0.0313 | 0.0284 | 0.0554 | +0.0270 | 0.0563 | 0.0634 |
| C (Correlation) | Posterior Oracle* | 0.1110 | 0.0795 | -0.0315 | 1.0000 | 1.0000 | -0.0000 | 1.0000 | 1.0000 |
| D (Tails) | Euclidean | 0.2209 | 0.1748 | -0.0461 | 0.0184 | 0.0681 | +0.0498 | 0.0552 | 0.0698 |
| D (Tails) | STFT | 0.2173 | 0.1754 | -0.0418 | 0.0090 | 0.0109 | +0.0018 | 0.0515 | 0.0519 |
| D (Tails) | Concat | 0.2238 | 0.1752 | -0.0486 | 0.0178 | 0.0482 | +0.0305 | 0.0548 | 0.0634 |
| D (Tails) | MSE-Metric | 0.2198 | 0.1537 | -0.0660 | 0.0039 | 0.0277 | +0.0238 | 0.0529 | 0.0593 |
| D (Tails) | ES-Metric | 0.2211 | 0.1662 | -0.0549 | 0.0093 | 0.0450 | +0.0357 | 0.0545 | 0.0635 |
| D (Tails) | Posterior Oracle* | 0.2182 | 0.1630 | -0.0552 | 1.0000 | 1.0000 | -0.0000 | 1.0000 | 1.0000 |

多随机种子稳定性曲线见 [fig12_seed_stability.png](file:///home/xyl001/zjy_work/DistDF/experiments/mvp1_2_oracle_validation/outputs/plots/fig12_seed_stability.png)。
