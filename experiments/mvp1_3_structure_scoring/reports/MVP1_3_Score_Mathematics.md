# DCLF-MVP-1.3 概率评分数学推导、数值收敛与几何性质报告

## 1. 解析后验混合条件分布

历史观测模型 $X\mid z=k \sim \mathcal{N}(m_k, \Sigma_X)$（均匀先验 $P(z=k)=1/5$）在 `float64` 下采用 Cholesky 分解与 log-sum-exp 得到精确后验概率 $q_k(X)=P(z=k\mid X)$，未来条件分布为精确 5 分量混合：
$$P(Y\mid X) = \sum_{k=1}^{5} q_k(X)\, P(Y\mid z=k)$$
- **Gaussian 投影（场景 A/B/C）**：$v^\top Y\mid z=k \sim \mathcal{N}(v^\top \mu_k,\; v^\top \Sigma_k v)$。
- **Student-$t$ 投影（场景 D 及辅助 E）**：为保持协方差标准化 $\text{Cov}(Y\mid z=k)=\Sigma_k$，尺度参数 $s_{k,v}=\sqrt{\frac{\nu_k-2}{\nu_k}v^\top\Sigma_k v}$（严格区分于标准差 $\sqrt{v^\top\Sigma_k v}$），投影服从 $t_{\nu_k}(0, s_{k,v})$。
- **术语边界**：解析 Oracle 提供精确条件分布及其投影 CDF；有限方向 $M$ 与网格 $L$ 下的 Sliced-Wasserstein-2 仍是近似量，不称为精确高维 Wasserstein-2。

### Oracle 精度收敛扫描（相对基准 $M=512, L=2048$）

| Scenario | Sweep | M | L | Rel. Frob Err | Spearman vs Ref | Top-30 Jaccard | Max CDF Err |
|---|---|---:|---:|---:|---:|---:|---:|
| A (Mean) | projection_M | 128 | 1024 | 0.0361 | 0.99852 | 0.9713 | 1.65e-12 |
| A (Mean) | projection_M | 256 | 1024 | 0.0502 | 0.99796 | 0.9591 | 1.65e-12 |
| A (Mean) | projection_M | 512 | 1024 | 0.0000 | 1.00000 | 1.0000 | 1.65e-12 |
| A (Mean) | quantile_L | 256 | 512 | 0.0502 | 0.99796 | 0.9591 | 1.64e-12 |
| A (Mean) | quantile_L | 256 | 1024 | 0.0502 | 0.99796 | 0.9591 | 1.65e-12 |
| A (Mean) | quantile_L | 256 | 2048 | 0.0502 | 0.99796 | 0.9591 | 1.66e-12 |
| B (Variance) | projection_M | 128 | 1024 | 0.0075 | 0.99999 | 1.0000 | 3.01e-13 |
| B (Variance) | projection_M | 256 | 1024 | 0.0070 | 0.99999 | 1.0000 | 3.01e-13 |
| B (Variance) | projection_M | 512 | 1024 | 0.0005 | 0.99999 | 1.0000 | 3.01e-13 |
| B (Variance) | quantile_L | 256 | 512 | 0.0072 | 0.99996 | 0.9980 | 2.98e-13 |
| B (Variance) | quantile_L | 256 | 1024 | 0.0070 | 0.99999 | 1.0000 | 3.01e-13 |
| B (Variance) | quantile_L | 256 | 2048 | 0.0070 | 1.00000 | 1.0000 | 3.05e-13 |
| C (Correlation) | projection_M | 128 | 1024 | 0.0564 | 0.99539 | 0.9270 | 5.07e-14 |
| C (Correlation) | projection_M | 256 | 1024 | 0.0282 | 0.99850 | 0.9562 | 5.82e-14 |
| C (Correlation) | projection_M | 512 | 1024 | 0.0003 | 1.00000 | 1.0000 | 5.82e-14 |
| C (Correlation) | quantile_L | 256 | 512 | 0.0283 | 0.99851 | 0.9562 | 5.79e-14 |
| C (Correlation) | quantile_L | 256 | 1024 | 0.0282 | 0.99850 | 0.9562 | 5.82e-14 |
| C (Correlation) | quantile_L | 256 | 2048 | 0.0281 | 0.99850 | 0.9562 | 5.90e-14 |
| D (Tails) | projection_M | 128 | 1024 | 0.0612 | 0.99743 | 0.9232 | 4.62e-14 |
| D (Tails) | projection_M | 256 | 1024 | 0.0607 | 0.99743 | 0.9232 | 4.62e-14 |
| D (Tails) | projection_M | 512 | 1024 | 0.0549 | 0.99743 | 0.9232 | 4.62e-14 |
| D (Tails) | quantile_L | 256 | 512 | 0.1217 | 0.99206 | 0.8817 | 4.52e-14 |
| D (Tails) | quantile_L | 256 | 1024 | 0.0607 | 0.99743 | 0.9232 | 4.62e-14 |
| D (Tails) | quantile_L | 256 | 2048 | 0.0070 | 1.00000 | 1.0000 | 4.60e-14 |

## 2. 四类概率评分规则及其对称评分差异

所有评分均定义为越小越好，统一对称评分差异为 $D_S(P,Q) = \frac{1}{2}[\mathbb{E}_Q(S(P,Y)-S(Q,Y)) + \mathbb{E}_P(S(Q,Y)-S(P,Y))]$。

### 2.1 Energy Score（ES，$\beta=1$）
- $ES_1(F,y)=\mathbb{E}\|Z-y\|_2 - \frac{1}{2}\mathbb{E}\|Z-Z'\|_2$，严格适用于具有有限一阶矩的联合分布。
- 混合分布对称差异：$D_{ES}(P_i, P_j) = q_i^\top G q_j - \frac{1}{2}q_i^\top G q_i - \frac{1}{2}q_j^\top G q_j$，其中 $G_{kl}=\mathbb{E}\|Z_k-Z_l\|_2$。
- **高精度 QMC 说明**：一般高维 Gaussian/Student-$t$ 混合欧氏范数期望无通用闭式解，因此 $G$ 通过对偶配对 Scrambled Sobol QMC（$2^{12}\text{–}2^{18}\times 4$ scrambles，`float64`）高精度估计（不称为解析 ES）。收敛结果见 [fig07_es_qmc_convergence.png](file:///home/xyl001/zjy_work/DistDF/experiments/mvp1_3_structure_scoring/outputs/plots/fig07_es_qmc_convergence.png)：

| Scenario | Power | Total QMC Samples | Max Scramble SE | Rel. Frob vs $2^{18}$ | Pure-State ES Div Range |
|---|---:|---:|---:|---:|---|
| A (Mean) | $2^{12}$ | 16,384 | 2.06e-03 | 2.27e-04 | [3.9891, 21.5365] |
| A (Mean) | $2^{14}$ | 65,536 | 1.64e-03 | 2.76e-05 | [3.9903, 21.5404] |
| A (Mean) | $2^{16}$ | 262,144 | 3.88e-04 | 1.69e-06 | [3.9905, 21.5412] |
| A (Mean) | $2^{18}$ | 1,048,576 | 7.23e-05 | 0.00e+00 | [3.9906, 21.5413] |
| B (Variance) | $2^{12}$ | 16,384 | 4.13e-03 | 4.23e-04 | [0.0881, 3.3066] |
| B (Variance) | $2^{14}$ | 65,536 | 3.28e-03 | 6.07e-05 | [0.0882, 3.3102] |
| B (Variance) | $2^{16}$ | 262,144 | 7.77e-04 | 7.73e-06 | [0.0883, 3.3109] |
| B (Variance) | $2^{18}$ | 1,048,576 | 1.29e-04 | 0.00e+00 | [0.0883, 3.3107] |
| C (Correlation) | $2^{12}$ | 16,384 | 1.02e-02 | 2.98e-04 | [0.0018, 0.0345] |
| C (Correlation) | $2^{14}$ | 65,536 | 2.05e-03 | 6.88e-05 | [0.0020, 0.0366] |
| C (Correlation) | $2^{16}$ | 262,144 | 8.10e-04 | 1.11e-05 | [0.0021, 0.0371] |
| C (Correlation) | $2^{18}$ | 1,048,576 | 2.49e-04 | 0.00e+00 | [0.0021, 0.0369] |
| D (Tails) | $2^{12}$ | 16,384 | 9.23e-03 | 3.67e-04 | [0.0051, 0.1749] |
| D (Tails) | $2^{14}$ | 65,536 | 7.57e-03 | 7.17e-05 | [0.0051, 0.1751] |
| D (Tails) | $2^{16}$ | 262,144 | 3.14e-03 | 1.49e-04 | [0.0051, 0.1747] |
| D (Tails) | $2^{18}$ | 1,048,576 | 6.13e-04 | 0.00e+00 | [0.0051, 0.1749] |
| E (Aux) | $2^{12}$ | 16,384 | 1.80e-02 | 7.16e-04 | [0.0067, 0.2010] |
| E (Aux) | $2^{14}$ | 65,536 | 3.52e-03 | 1.12e-04 | [0.0070, 0.2051] |
| E (Aux) | $2^{16}$ | 262,144 | 8.82e-04 | 2.96e-05 | [0.0071, 0.2064] |
| E (Aux) | $2^{18}$ | 1,048,576 | 1.05e-03 | 0.00e+00 | [0.0071, 0.2064] |

### 2.2 Variogram Score（VS，$p=1$）
- $VS_1(F,y)=\sum_{(a,b)\in\mathcal{P}} w_{ab}(|y_a-y_b|-\mathbb{E}_F|Z_a-Z_b|)^2$，对时间滞后 $h\in\{1,2,4,8,16\}$ 分组归一化权重；对称差异 $D_{VS}(P,Q)=\sum_{a,b}w_{ab}(m_{P,ab}-m_{Q,ab})^2$ 严格解析且为加权矩空间精确平方欧氏距离。
- Gaussian 解析折叠正态一阶矩与中心 Student-$t$（$\nu>2$）对数伽马解析绝对矩均已通过独立数值积分验证（误差 $<10^{-9}$）。
- **适用边界**：VS 是适当评分但非完整联合分布严格适当评分（仅依赖成对绝对差一阶矩）。

### 2.3 Quantile Score（QS）
- 在 $\tau\in\{0.01,0.05,0.10,0.50,0.90,0.95,0.99\}$ 上使用精确闭式 Gaussian $U(q),L(q)$ 与 Student-$t$ $J_\nu(a)=\frac{\nu+a^2}{\nu-1}f_\nu(a)$ 期望 Pinball Loss（均通过数值积分验证 $<10^{-8}$）。
- **适用边界**：有限个分位点不能唯一辨识整个连续分布；仅用于分位数分辨率诊断，不进入 8 种主方法组合。

### 2.4 Tail-weighted CRPS（TWCRPS）
- $TWCRPS(F,y)=2\int_0^1 (1+\kappa\mathbf{1}_{\tau\le 0.1\text{ or }\tau\ge 0.9})\rho_\tau(y-F^{-1}(\tau))d\tau$（主配置 $\kappa=4$），在 $[0,0.1],[0.1,0.9],[0.9,1]$ 三个子区间分别使用 32 节点 Gauss-Legendre 内部节点积分（绝不求无限端点）。
- **适用边界**：对单变量边缘分布严格适当并强化尾部权重，但逐坐标求和无法辨识跨时间/跨变量联合依赖。

## 3. 组合评分与 PSD/CND 几何性质审计

采用训练集正中位数尺度归一化 $\tilde{D}_s=D_s/(c_s+\epsilon)$ 与等权组合 $D_F=\frac{1}{3}(\tilde{D}_{ES}+\tilde{D}_{VS}+\tilde{D}_{TW})$。因 ES 在正权重下严格适当，含正权重 ES 的组合理论上保持联合分布识别能力，但组合差异不自动满足三角不等式或精确平方欧氏嵌入。

| Scenario | Divergence | Neg. Eig Mass Ratio | Is CND (Sq. Euclid) | Euclid Embedding Stress | Tri-Viol (Raw $D$) | Tri-Viol ($\sqrt{D}$) |
|---|---|---:|---|---:|---:|---:|
| A (Mean) | `sw2_sq` | 0.000e+00 | `True` | 0.0000 | 0.2025 | 0.0000 |
| A (Mean) | `es` | 0.000e+00 | `True` | 0.0000 | 0.2095 | 0.0000 |
| A (Mean) | `vs` | 0.000e+00 | `True` | 0.0000 | 0.2372 | 0.0000 |
| A (Mean) | `qs` | 3.207e-02 | `False` | 0.0354 | 0.1986 | 0.0126 |
| A (Mean) | `tw` | 8.761e-03 | `False` | 0.0092 | 0.2033 | 0.0043 |
| A (Mean) | `es_vs` | 0.000e+00 | `True` | 0.0000 | 0.1717 | 0.0000 |
| A (Mean) | `es_tw` | 2.279e-03 | `False` | 0.0023 | 0.2053 | 0.0013 |
| A (Mean) | `fcdm` | 5.643e-04 | `False` | 0.0007 | 0.1671 | 0.0007 |
| B (Variance) | `sw2_sq` | 0.000e+00 | `True` | 0.0000 | 0.3013 | 0.0000 |
| B (Variance) | `es` | 0.000e+00 | `True` | 0.0000 | 0.3059 | 0.0000 |
| B (Variance) | `vs` | 0.000e+00 | `True` | 0.0000 | 0.3231 | 0.0000 |
| B (Variance) | `qs` | 1.469e-02 | `False` | 0.0159 | 0.3149 | 0.0782 |
| B (Variance) | `tw` | 6.006e-03 | `False` | 0.0064 | 0.3083 | 0.0315 |
| B (Variance) | `es_vs` | 0.000e+00 | `True` | 0.0000 | 0.3110 | 0.0000 |
| B (Variance) | `es_tw` | 1.686e-03 | `False` | 0.0018 | 0.3032 | 0.0134 |
| B (Variance) | `fcdm` | 9.077e-04 | `False` | 0.0009 | 0.3084 | 0.0105 |
| C (Correlation) | `sw2_sq` | 0.000e+00 | `True` | 0.0000 | 0.2793 | 0.0000 |
| C (Correlation) | `es` | 0.000e+00 | `True` | 0.0000 | 0.2803 | 0.0000 |
| C (Correlation) | `vs` | 0.000e+00 | `True` | 0.0000 | 0.2815 | 0.0000 |
| C (Correlation) | `qs` | 2.756e-02 | `False` | 0.1190 | 0.0000 | 0.0105 |
| C (Correlation) | `tw` | 1.767e-01 | `False` | 0.4558 | 0.0000 | 0.0239 |
| C (Correlation) | `es_vs` | 0.000e+00 | `True` | 0.0000 | 0.2798 | 0.0000 |
| C (Correlation) | `es_tw` | 0.000e+00 | `True` | 0.0000 | 0.2803 | 0.0000 |
| C (Correlation) | `fcdm` | 0.000e+00 | `True` | 0.0000 | 0.2798 | 0.0000 |
| D (Tails) | `sw2_sq` | 0.000e+00 | `True` | 0.0000 | 0.3076 | 0.0000 |
| D (Tails) | `es` | 0.000e+00 | `True` | 0.0000 | 0.3203 | 0.0000 |
| D (Tails) | `vs` | 0.000e+00 | `True` | 0.0000 | 0.3204 | 0.0022 |
| D (Tails) | `qs` | 3.810e-03 | `False` | 0.0038 | 0.3103 | 0.0356 |
| D (Tails) | `tw` | 6.378e-04 | `False` | 0.0006 | 0.3173 | 0.0147 |
| D (Tails) | `es_vs` | 0.000e+00 | `True` | 0.0000 | 0.3188 | 0.0000 |
| D (Tails) | `es_tw` | 1.756e-04 | `False` | 0.0002 | 0.3185 | 0.0072 |
| D (Tails) | `fcdm` | 1.136e-04 | `False` | 0.0001 | 0.3202 | 0.0063 |
| E (Aux) | `sw2_sq` | 0.000e+00 | `True` | 0.0000 | 0.2994 | 0.0000 |
| E (Aux) | `es` | 0.000e+00 | `True` | 0.0000 | 0.3030 | 0.0000 |
| E (Aux) | `vs` | 0.000e+00 | `True` | 0.0000 | 0.2552 | 0.0000 |
| E (Aux) | `qs` | 3.810e-03 | `False` | 0.0038 | 0.3103 | 0.0356 |
| E (Aux) | `tw` | 6.378e-04 | `False` | 0.0006 | 0.3173 | 0.0147 |
| E (Aux) | `es_vs` | 0.000e+00 | `True` | 0.0000 | 0.2819 | 0.0000 |
| E (Aux) | `es_tw` | 1.281e-04 | `False` | 0.0001 | 0.3096 | 0.0017 |
| E (Aux) | `fcdm` | 7.379e-05 | `False` | 0.0001 | 0.2910 | 0.0011 |
