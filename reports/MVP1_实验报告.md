# DCLF-MVP1 科研实验报告：面向非平稳时间序列的局部未来条件分布估计

- **项目路径**：`/home/xyl001/zjy_work/DistDF/`
- **实验配置**：`experiment_config.yaml`（3 种非平稳合成数据 × 4 种距离方法 × 10 个随机种子 `2026–2035`）
- **计算环境**：Ubuntu 24.04.3 LTS，Conda 环境 `ZJY_python_env`（Python `3.11.18`，PyTorch `2.14.1+cu126`，CUDA Runtime `12.6`，NVIDIA Driver `570.124.06`，NVIDIA GeForce RTX 4090 `cuda:0`）

---

## 1. 研究背景与科学假设

在非平稳多变量时间序列预测与不确定性量化中，未来条件分布 $P(Y \mid X)$ 会随趋势漂移、瞬时频率演化与动态波动率显著变化。在非参数或半参数局部条件分布估计范式下，若能从历史参考库中检索与当前查询上下文 $X_i$ 在“未来分布意义下”最相似的 $K$ 个邻居，即可构造加权局部经验分布 $\hat P_i = \sum_{j \in \mathcal{N}(i)} a_{ij}\delta_{Y_j}$。

然而，传统的无监督历史距离存在结构性盲区：
1. **时域欧氏距离（Euclidean）**：容易被与未来增量无关的基线偏置、早期历史状态或零均值噪声符号随机性干扰；
2. **STFT 幅值谱距离（STFT）**：虽对局部频率与能量尺度敏感，但丢弃了相位信息，无法区分正负趋势斜率或振荡终端相位；
3. **简单等权时频拼接（Concat-Euclidean）**：虽同时包含时域与频域信息，但在高维噪声特征和无关偏置下无法自适应抑制干扰维度。

**核心科学假设**：
> 未来预测评分（Energy Score）驱动的历史上下文度量学习（Future-score Learned Metric），能否比传统欧氏距离、普通 STFT 幅值谱距离以及简单时频等权拼接（Concat-Euclidean），更准确地构建非平稳时间序列的局部未来条件分布？

本 MVP1 实验严格聚焦于“局部邻域选择与未来条件分布估计”，不引入 Transformer、Mamba 或完整深度概率预测网络，以干净地剥离度量学习本身的独立贡献。

---

## 2. 实验方法与数学定义

### 2.1 特征提取（仅基于参考集统计量标准化）

给定历史窗口 $X_i \in \mathbb{R}^{L \times D}$（$L=64, D=2$）：
- **时域特征** $F_i^{time} \in \mathbb{R}^{d_T}$（$d_T = LD = 128$）：展平后严格采用 **Reference 集**的逐维均值与标准差标准化，**禁止单窗口独立标准化**（以保留趋势斜率、振幅与波动尺度信息）。
- **STFT 幅值谱特征** $F_i^{freq} \in \mathbb{R}^{d_F}$（`nperseg=16`, `noverlap=8`, `window=hann`, `log1p(|STFT|)`，每变量 $9 \times 9 = 81$ 维，$d_F = 162$）：不含相位信息，同样严格采用 **Reference 集**统计量标准化。

### 2.2 四种对比距离方法

1. **Method 1 — Euclidean**：
   $$d_E(i, j) = \frac{1}{d_T}\|F_i^{time} - F_j^{time}\|_2^2$$
2. **Method 2 — STFT**：
   $$d_F(i, j) = \frac{1}{d_F}\|F_i^{freq} - F_j^{freq}\|_2^2$$
3. **Method 3 — Concat-Euclidean**：
   $$d_C(i, j) = \frac{1}{2} d_E(i, j) + \frac{1}{2} d_F(i, j)$$
4. **Method 4 — Future-score Learned Metric（双层非负对角 Mahalanobis 距离）**：
   - 第一层（组权重）：$\lambda_t = \sigma(\gamma),\ \lambda_f = 1 - \lambda_t$，满足 $\lambda_t, \lambda_f \ge 0,\ \lambda_t + \lambda_f = 1$；
   - 第二层（组内归一化特征权重）：$p_t = \operatorname{Softmax}(\alpha_t),\ p_f = \operatorname{Softmax}(\alpha_f)$；
   - 距离定义：
     $$d_L(i, j) = \lambda_t \sum_{k=1}^{d_T} p_{t,k}(F_{t,i,k} - F_{t,j,k})^2 + \lambda_f \sum_{k=1}^{d_F} p_{f,k}(F_{f,i,k} - F_{f,j,k})^2$$
   - 所有可学习 logits 初始化为 $0$，保证第 0 轮严格等价于 `Concat-Euclidean`。

### 2.3 未来评分驱动的优化目标与邻域构建

对查询样本 $X_i$，从独立参考库中检索 Top-$K$ 邻居 $\mathcal{N}(i)$，构造 Softmax 权重与局部经验分布：
$$a_{ij} = \frac{\exp(-d(i, j)/\tau)}{\sum_{k \in \mathcal{N}(i)} \exp(-d(i, k)/\tau)}, \qquad \hat P_i = \sum_{j \in \mathcal{N}(i)} a_{ij}\delta_{Y_j}, \qquad n_{\mathrm{eff}}(i) = \frac{1}{\sum_{j \in \mathcal{N}(i)} a_{ij}^2}$$

采用严格恰当评分规则 **Energy Score** 作为训练目标并叠加均匀分布 KL 正则项：
$$ES(\hat P_i, Y_i) = \sum_{j \in \mathcal{N}(i)} a_{ij}\|Y_j - Y_i\|_2 - \frac{1}{2}\sum_{j, k \in \mathcal{N}(i)} a_{ij} a_{ik}\|Y_j - Y_k\|_2$$
$$\mathcal{L}_{metric} = \frac{1}{B}\sum_{i=1}^B ES(\hat P_i, Y_i) + \lambda_r \Big[\operatorname{KL}(p_t \| u_t) + \operatorname{KL}(p_f \| u_f) + 0.1\,\operatorname{KL}((\lambda_t,\lambda_f)\|(0.5,0.5))\Big]$$

训练细节：Adam 优化器（`lr=0.05`, `batch_size=64`, `reg_lambda=0.015`, `train_tau=0.6`, 最多 150 epochs，Validation ES 早停 `patience=25`）。每个 Epoch 开始时基于当前权重重新计算全量距离矩阵与 Top-$K$ 索引（索引不求导，所选邻域内距离与 Softmax 权重保持完整可微）。

### 2.4 评价指标定义与 Oracle 概念辨析

- **核心指标 — Oracle Sliced Wasserstein-2（明确区分 $SW_2$ 与 $SW_2^2$）**：
  $$SW_2^2(\hat P_i, Q_i) = \frac{1}{M}\sum_{m=1}^M W_2^2(\theta_m^\top \hat P_i, \theta_m^\top Q_i), \qquad SW_2(\hat P_i, Q_i) = \sqrt{SW_2^2(\hat P_i, Q_i)}$$
  其中 $M=128$ 个随机单位投影方向 $\theta_m \in \mathbb{S}^{HD-1}$ 与 $S=512$ 个 Oracle 未来样本在四种方法间**严格共享**；局部经验分布采用 256 个分位点上的**加权广义逆 CDF** 计算一维 $W_2^2$，完整保留局部样本权重 $a_{ij}$。本报告同时汇报 **$SW_2$**（与目标 $Y$ 同量纲，作为主对比口径）与 **$SW_2^2$**（平方距离），绝不混用。
- **潜在条件 Oracle 与严格历史条件分布的区分**：本合成实验中的 Oracle 分布 $Q_i = P(Y \mid c_i)$ 定义为**已知真实潜在生成参数 $c_i$ 时的条件未来分布**。由于观测历史 $X_i$ 含有观测噪声 $\epsilon_t$，理论上最优历史后验分布为 $P(Y \mid X_i) = \int P(Y \mid c) P(c \mid X_i)\,dc \ne P(Y \mid c_i)$。因此，$SW_2(\hat P_i, P(Y \mid c_i))$ 存在不可消除的观测噪声下界，但作为四种方法在同一测试集与同一 $P(Y \mid c_i)$ 下的相对优劣标尺是完全一致且无偏的。
- **辅助指标**：独立测试集 Energy Score $ES(\hat P_i, Y_i)$、有效样本量 $n_{\mathrm{eff}}$、加权潜在参数距离 $\sum_j a_{ij} d_{\text{latent}}(c_i, c_j)$，以及局部均值/标准差相对于 Oracle 的 $L_2$ 误差。

---

## 3. 数据生成机制

所有数据集统一采用独立 Episode 生成（$L=64, H=12, D=2$），详见 `src/data_generators.py` 与 Figure 1（[Figure_1_synthetic_examples.png](../results/figures/Figure_1_synthetic_examples.png)）：

1. **Dataset A（趋势变化型，`dataset_a_trend`）**：
   - $X_t = b + s q t + \epsilon_t$，$Y_h = s q h + \eta_h$；
   - 随机偏置 $b_d \sim U(-6, 6)$（与 $Y$ 完全无关），斜率 $s \sim U(-0.15, 0.15)$，变量系数 $q=[1.0, -0.6]$，观测噪声 $\sigma_\epsilon=0.25$（变量相关 0.3），未来噪声 $\eta_h$ 为 AR(1)（$\phi=0.6$）且变量相关（0.5）的高斯过程（$\sigma_\eta=0.35$）。
2. **Dataset B（频率变化型 / Chirp，`dataset_b_frequency`）**：
   - $m_d(t) = b_d + A_d \sin(2\pi(f_0 t + \frac{1}{2}kt^2) + \phi_d)$，未来目标为相对历史末端的增量 $Y_h = m(L-1+h) - m(L-1) + \eta_h$；
   - $b_d \sim U(-2.5, 2.5)$，$A \sim U(0.8, 2.2)$，$f_0 \sim U(0.04, 0.16)$，调频率 $k \sim U(-0.0012, 0.0020)$ 且瞬时频率受限在 $[0.03, 0.35]$（无混叠），$\phi \sim U(0, 2\pi)$，第二变量幅值比 $0.8$、相移 $\pi/3$。
3. **Dataset C（重尾异方差型，`dataset_c_heteroscedastic`）**：
   - 历史波动率从 $\sigma_{\text{start}} \sim U(0.35, 1.50)$ 平滑过渡至末端波动率 $\sigma_{\text{end}} \sim U(0.35, 1.50)$，叠加随机偏置 $b_d \sim U(-3, 3)$ 与 AR(1) 持续性（$\phi_h=0.5$）；
   - 未来噪声服从多变量重尾学生 $t$ 分布：$Y \sim t_\nu(0, \sigma_{\text{end}}^2 (R_{\text{time}} \otimes R_{\text{var}}))$，自由度 $\nu=3$（均值与二阶矩有限，故 $ES$ 与 $W_2$ 均有良定义），时间相关 $\rho_t=0.65$、变量相关 $\rho_v=0.65$。

---

## 4. 数据划分与 5. 防止信息泄漏的设计

每个随机种子（`2026–2035`，共 10 个种子）通过独立的 `np.random.SeedSequence([seed, split_index])` 生成互不重叠的四组 Episode：

| 划分 | 样本数 | 用途 | 可访问标签范围 |
|---|---:|---|---|
| Reference | 600 | 局部参考库与特征标准化统计量拟合 | 仅作为参考分布样本与均值/方差基准 |
| Metric Train | 400 | Energy Score 驱动度量参数优化 | 仅访问 Reference 与 Metric Train |
| Validation | 200 | 度量训练早停与所有方法的 $\tau$ 温度选择 | 严禁参与梯度更新 |
| Test | 200 | 最终 Oracle SW2 与 Test ES 评估 | 严禁参与特征缩放、权重训练或选参 |

**工程与测试级防泄漏保障**（已由 `tests/test_data_leakage.py` 自动化验证，17 项 `pytest` 全部通过）：
1. 全局唯一 `episode_id`，并在 `build_knn_neighborhood` 与 `train_future_score_metric` 中强制断言查询集与参考集 ID 交集为空（杜绝查询自身进入邻域）；
2. `TimeFrequencyFeatureExtractor.fit()` 仅接收 Reference 历史窗口，未拟合时调用 `transform()` 直接抛出异常；
3. 专门构造了“篡改 Test 集数据后重训”测试，验证特征标准化器与学习到的度量参数 $(\lambda_t, \lambda_f, p_t, p_f)$ 与 Test 集比特级无关。

---

## 6. 四种距离的综合对比结果（主实验：$K=30$，10 种子汇总）

所有四种方法均在相同参考库（600 样本）、固定 $K=30$、相同测试查询（每种子 200 条，共 2000 条）与相同共享 Oracle 样本/投影方向下评估，并均允许在 Validation 上独立选择最优温度 $\tau \in \{0.1, 0.3, 0.6, 1.0\}$。

### 表 1：主实验汇总结果（10 个随机种子均值 ± 标准差及 95% 置信区间）

| 数据集 | 方法 | 选定 $\tau$（众数） | **Oracle $SW_2$** (Mean ± SD) | **Oracle $SW_2$ 95% CI** | **Oracle $SW_2^2$** (Mean ± SD) | **Test ES** (Mean ± SD) | 平均 $n_{\mathrm{eff}}$ | 潜在参数距离 $d_{\text{latent}}$ |
|---|---|---:|---:|---|---:|---:|---:|---:|
| **Dataset A** (趋势) | Euclidean | 0.1 | 0.2032 ± 0.0085 | [0.1971, 0.2093] | 0.0439 ± 0.0039 | 1.3338 ± 0.0264 | 22.67 | 0.1189 |
| | STFT | 1.0 | 0.5730 ± 0.0313 | [0.5506, 0.5954] | 0.4071 ± 0.0430 | 2.0534 ± 0.0606 | 29.64 | 0.3018 |
| | Concat-Euclidean | 0.3 | 0.2195 ± 0.0099 | [0.2124, 0.2266] | 0.0517 ± 0.0051 | 1.3507 ± 0.0248 | 27.33 | 0.1328 |
| | **Future-score Learned** | 0.3 | **0.1866 ± 0.0080** | **[0.1809, 0.1923]** | **0.0370 ± 0.0034** | **1.3100 ± 0.0247** | 27.37 | **0.1124** |
| **Dataset B** (频率) | Euclidean | 0.3 | 1.6045 ± 0.0579 | [1.5631, 1.6459] | 2.7015 ± 0.1805 | 4.6456 ± 0.1062 | 23.41 | 0.3705 |
| | STFT | 1.0 | 1.7884 ± 0.0645 | [1.7423, 1.8345] | 3.4006 ± 0.2488 | 4.7665 ± 0.1273 | 29.08 | 0.3327 |
| | Concat-Euclidean | 0.3 | 1.6006 ± 0.0525 | [1.5630, 1.6381] | 2.6917 ± 0.1697 | 4.2707 ± 0.0894 | 24.70 | 0.3255 |
| | **Future-score Learned** | 0.1 | **1.0461 ± 0.0257** | **[1.0277, 1.0645]** | **1.1654 ± 0.0550** | **2.6880 ± 0.0946** | 10.44 | **0.1926** |
| **Dataset C** (重尾异方差) | Euclidean | 1.0 | 1.0653 ± 0.0553 | [1.0258, 1.1049] | 1.4713 ± 0.2922 | 4.9164 ± 0.4116 | 29.70 | 0.3320 |
| | **STFT** | 1.0 | **1.0335 ± 0.0894** | [0.9696, 1.0975] | 1.4146 ± 0.3410 | **4.8611 ± 0.3987** | 29.56 | **0.2494** |
| | Concat-Euclidean | 1.0 | 1.0412 ± 0.0731 | [0.9889, 1.0935] | 1.4168 ± 0.2967 | 4.8789 ± 0.3980 | 29.65 | 0.2858 |
| | Future-score Learned | 1.0 | 1.0337 ± 0.0630 | [0.9886, 1.0788] | **1.4071 ± 0.2985** | 4.8724 ± 0.3946 | 29.61 | 0.2775 |

---

## 7. Oracle SW2 与 8. Test Energy Score 结果分析

结合 Figure 2（[Figure_2_oracle_sw2_comparison.png](../results/figures/Figure_2_oracle_sw2_comparison.png)）与 Figure 3（[Figure_3_test_energy_score.png](../results/figures/Figure_3_test_energy_score.png)）：

1. **Dataset A（趋势变化型）**：
   - STFT 幅值谱由于丢失了斜率符号（$+s$ 与 $-s$ 频谱高度相似），Oracle $SW_2$ 高达 `0.5730`（比 Euclidean 劣化 `+181.97%`），导致简单 50/50 融合的 `Concat-Euclidean`（`0.2195`）反而不如纯 Euclidean（`0.2032`）。
   - `Future-score Learned` 在 $SW_2$（`0.1866`）、$SW_2^2$（`0.0370`）、Test ES（`1.3100`）和潜在斜率距离（`0.1124`）四项指标上**全部最优**，相对 `Euclidean` 将 $SW_2$ 降低 **8.16%**（$SW_2^2$ 降低 **15.70%**），相对 `Concat-Euclidean` 降低 **14.96%**（$SW_2^2$ 降低 **28.46%**）。
2. **Dataset B（频率变化型）**：
   - 这是收益最显著的场景。纯 STFT 因缺失末端相位而表现最差（$SW_2 = 1.7884$）；Euclidean（`1.6045`）和 Concat-Euclidean（`1.6006`）受无关偏置与早期相位漂移干扰，无法在 600 条参考轨迹中准确对齐末端相位与瞬时频率，两者在 $SW_2$ 上无显著差异（$p = 0.621$）。
   - `Future-score Learned` 将 Oracle $SW_2$ 从 `1.6006` 大幅压低至 **`1.0461`**（下降 **34.64%**，$SW_2^2$ 下降 **56.70%**），Test ES 从 `4.2707` 压低至 **`2.6880`**（下降 **37.06%**），潜在参数距离从 `0.3255` 降至 **`0.1926`**（下降 **40.84%**）。
3. **Dataset C（重尾异方差型）**：
   - 纯 STFT 利用频谱能量直接刻画波动尺度，在潜在波动率距离（`0.2494` vs Euclidean `0.3320`，下降 `24.88%`）与 Test ES（`4.8611` vs `4.9164`，10/10 种子占优）上显著优于 Euclidean。
   - `Future-score Learned` 显著优于 Euclidean（$SW_2$ 下降 `2.97%`，10/10 种子占优，$p=0.0020$），略优于 `Concat-Euclidean`（$SW_2$ 下降 `0.72%`，6/10 种子占优），但**未能超过纯 STFT**（$SW_2$: `1.0337` vs `1.0335`, $p=0.988$；Test ES: `4.8724` vs `4.8611`, $p=0.117$）。

---

## 9. 统计显著性分析（配对 Bootstrap 与精确符号翻转置换检验）

对 10 个随机种子执行配对差值 $\Delta = \text{Method A} - \text{Method B}$（负值表示 A 更优），采用 10,000 次配对 Bootstrap 计算 95% 置信区间，并计算 $2^{10}=1024$ 组合的**双侧精确符号翻转置换检验 $p$ 值**（结果保存于 [pairwise_paired_bootstrap.csv](../results/summary/pairwise_paired_bootstrap.csv)）：

### 表 2：关键方法对在 Oracle $SW_2$ 与 Test ES 上的配对显著性检验（$n=10$ 种子）

| 数据集 | 对比（A vs B） | 指标 | $\bar\Delta$ (A − B) | 相对变化 | Paired Bootstrap 95% CI | 精确置换 $p$ 值 | A 胜出种子数 |
|---|---|---|---:|---:|---|---:|---:|
| **Dataset A** | STFT vs Euclidean | $SW_2$ | +0.3698 | +181.97% | [+0.3546, +0.3855] | **0.0020** | 0 / 10 |
| | **Learned vs Euclidean** | $SW_2$ | **−0.0166** | **−8.16%** | **[−0.0181, −0.0148]** | **0.0020** | **10 / 10** |
| | **Learned vs Concat** | $SW_2$ | **−0.0328** | **−14.96%** | **[−0.0342, −0.0315]** | **0.0020** | **10 / 10** |
| | **Learned vs Concat** | Test ES | **−0.0406** | **−3.01%** | **[−0.0431, −0.0384]** | **0.0020** | **10 / 10** |
| **Dataset B** | Concat vs Euclidean | $SW_2$ | −0.0039 | −0.25% | [−0.0169, +0.0120] | 0.6211 | 8 / 10 |
| | **Learned vs Euclidean** | $SW_2$ | **−0.5584** | **−34.80%** | **[−0.5874, −0.5285]** | **0.0020** | **10 / 10** |
| | **Learned vs STFT** | $SW_2$ | **−0.7423** | **−41.51%** | **[−0.7703, −0.7150]** | **0.0020** | **10 / 10** |
| | **Learned vs Concat** | $SW_2$ | **−0.5544** | **−34.64%** | **[−0.5761, −0.5328]** | **0.0020** | **10 / 10** |
| | **Learned vs Concat** | Test ES | **−1.5828** | **−37.06%** | **[−1.6508, −1.5067]** | **0.0020** | **10 / 10** |
| **Dataset C** | STFT vs Euclidean | $SW_2$ | −0.0318 | −2.99% | [−0.0574, −0.0054] | 0.0566 | 9 / 10 |
| | STFT vs Euclidean | Test ES | −0.0553 | −1.13% | [−0.0780, −0.0334] | **0.0020** | 10 / 10 |
| | Learned vs Euclidean | $SW_2$ | **−0.0317** | **−2.97%** | **[−0.0411, −0.0221]** | **0.0020** | **10 / 10** |
| | Learned vs STFT | $SW_2$ | +0.0002 | +0.02% | [−0.0194, +0.0181] | 0.9883 | 5 / 10 |
| | Learned vs Concat | $SW_2$ | −0.0075 | −0.72% | [−0.0151, −0.0004] | 0.1016 | 6 / 10 |
| | Learned vs Concat | Test ES | −0.0065 | −0.13% | [−0.0141, +0.0005] | 0.1367 | 7 / 10 |

> **关键统计结论**：在 Dataset A 与 Dataset B 上，`Future-score Learned` 相对 `Concat-Euclidean` 的优势具有极强统计显著性（10/10 种子全胜，$p = 0.00195$，达到 $n=10$ 双侧符号翻转检验的理论最小 $p$ 值），明确证明了未来评分驱动度量学习的**独立创新收益**，而非来自简单特征拼接。但在 Dataset C 上，`Learned` 相对 `Concat-Euclidean` 的 $SW_2$ 差异（$p=0.1016$）与相对 `STFT` 的差异（$p=0.9883$）均**未达到统计显著水平**。

---

## 10. 学习特征权重分析

基于 10 个随机种子的检查点平均结果（详见 [learned_weights_summary.csv](../results/summary/learned_weights_summary.csv) 与 Figure 6：[Figure_6_learned_feature_weights.png](../results/figures/Figure_6_learned_feature_weights.png)）：

| 数据集 | $\lambda_t$ (Mean ± SD) | $\lambda_f$ (Mean ± SD) | 时域前 1/4 权重 | 时域末 1/4 权重 | STFT DC 分量权重 | STFT 非 DC 权重 | STFT 后半帧权重 | $p_t$ 归一化熵 | $p_f$ 归一化熵 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dataset A | 0.590 ± 0.051 | 0.410 ± 0.051 | 25.5% | **37.0%** | 11.7% | 88.3% | 59.2% | 0.979 | 0.970 |
| Dataset B | 0.449 ± 0.021 | 0.551 ± 0.021 | **0.6%** | **95.4%** | **0.5%** | **99.5%** | **97.3%** | **0.556** | **0.609** |
| Dataset C | 0.454 ± 0.086 | 0.546 ± 0.086 | 25.5% | 24.7% | 9.1% | 90.9% | 60.3% | 0.970 | 0.961 |

**物理解释**：
1. **Dataset A 的 U 型时域权重（Figure 6 第一行）**：由于 $X_t = b + sqt + \epsilon_t$ 且度量受限于对角形式，无法直接做差分 $X_{63} - X_0$；模型自动学会提高时间组权重（$\lambda_t = 0.590$）并在时域上将权重集中于**首尾两端**（末 1/4 占 `37.0%`，首 1/4 占 `25.5%`，中段压低）——在无差分算子前提下，同时约束起点 $X_0$ 与终点 $X_{63}$ 是对角距离唯一锁定斜率 $s = (X_{63}-X_0)/(63q)$ 的最优几何策略！
2. **Dataset B 的高度结构化时频协同（Figure 6 第二行）**：模型仅靠 Energy Score 自动发现并解耦了两个物理关键量：
   - **时域权重 $p_t$**：高达 **95.4%** 集中在历史末尾 1/4（$t \in [48, 63]$），前 1/4 几乎归零（`0.6%`），精确捕获了 STFT 幅值谱丢失的**末端相位与局部切线方向**；
   - **频域权重 $p_f$**：将受无关偏置 $b$ 污染的 **DC 频带压至 `0.5%`**，并将 **97.3%** 权重集中到**历史后半段 STFT 帧的活跃中高频带（$0.12\text{–}0.25$ cycles/step）**，精确锁定末端瞬时频率 $f_{\text{end}}$ 与振幅 $A$；
   - 组权重稳定收敛在 $\lambda_t = 0.449, \lambda_f = 0.551$（跨 10 种子标准差仅 `0.021`）。
3. **Dataset C 的欠收敛现象（Figure 6 第三行）**：虽然组权重均值偏向频域（$\lambda_f = 0.546$）、STFT 略偏重后半帧（`60.3%`）与非 DC 分量（`90.9%`），但在 10 个种子中有 2 个种子（2028、2032）早停在 epoch 0，另有 2 个种子早停在 epoch 1，导致整体 $p_t, p_f$ 熵值仍接近 1（`0.970 / 0.961`），未能充分抑制冗余时域维度。在训练轮数较长的种子（如 seed 2027, `best_epoch=68`）上，$\lambda_f$ 可顺利升至 `0.748`。

---

## 11. $K$、$\tau$ 敏感性与有效样本量 $n_{\mathrm{eff}}$ 分析

结合 Figure 4（[Figure_4_k_sensitivity.png](../results/figures/Figure_4_k_sensitivity.png)）、Figure 5（[Figure_5_tau_sensitivity.png](../results/figures/Figure_5_tau_sensitivity.png)）与 Figure 7（[Figure_7_neff_vs_sw2.png](../results/figures/Figure_7_neff_vs_sw2.png)）：

1. **邻域大小 $K \in \{10, 20, 30, 50\}$ 敏感性**：
   - **Dataset A**：`Future-score Learned` 在全部四个 $K$ 值上一致最优（`0.2125 -> 0.1880 -> 0.1866 -> 0.1933`），$K=20\text{–}30$ 达到偏差-方差平衡最优；
   - **Dataset B**：由于高维相位+频率空间中近邻更稀缺，较小 $K$（$K=10$: `0.9996`, $K=20$: `1.0240`, $K=30$: `1.0461`, $K=50$: `1.0671`）误差更低，且 `Future-score Learned` 在所有 $K$ 下均大幅领先所有基线约 34%–36%；
   - **Dataset C**：在重尾 $t_3$ 分布下，估计尾部分位数的有限样本方差起主导作用，因此**所有四种方法均随 $K$ 增大而单调改善**（如 STFT 从 $K=10$ 的 `1.2562` 降至 $K=50$ 的 `0.9515`，Learned 从 `1.2480` 降至 `0.9598`）。
2. **温度参数 $\tau \in \{0.1, 0.3, 0.6, 1.0\}$ 与有效样本量 $n_{\mathrm{eff}}$ 关系**：
   - **Dataset B** 上 `Future-score Learned` 在验证集上 10/10 种子一致选择锐利温度 $\tau=0.1$（$n_{\mathrm{eff}} = 10.44 \pm 0.39$），将 $SW_2$ 从 $\tau=1.0$ 时的 `1.2951` 进一步降至 `1.0461`。这是因为当距离度量足够准确时，更集中的权重可以剔除相位偏差较大的远邻；反之对失准的 STFT 度量，锐利温度无益甚至有害（$\tau=0.1$ 时 Test ES 从 `4.76` 恶化到 `5.20`）。
   - **Dataset C** 上所有方法均偏好大温度 $\tau=1.0$（$n_{\mathrm{eff}} \approx 29.6$，接近均匀加权），因为重尾分布需要尽可能大的有效样本量以稳定尾部经验分位数估计；当 $\tau=0.1$（$n_{\mathrm{eff}} \approx 14$）时所有方法 $SW_2$ 均显著恶化约 8%–12%。

---

## 12. 条件状态分箱误差与失败案例分析

基于全部 10 种子累计 2,000 条测试查询的逐样本对比（[regime_breakdown_summary.csv](../results/summary/regime_breakdown_summary.csv)、[failure_cases_summary.csv](../results/summary/failure_cases_summary.csv) 及 Figure 8：[Figure_8_neighbor_trajectories.png](../results/figures/Figure_8_neighbor_trajectories.png)）：

1. **不同条件状态（低/中/高三等分）表现**：
   - **Dataset A（按斜率幅值 $|s|$ 分箱）**：`Future-score Learned` 在 Low / Medium / High 三个区间均最优；高斜率区间中 STFT 误差飙升至 `0.8878`（正负斜率混淆代价随 $|s|$ 线性放大），而 Learned 保持 `0.2132`。
   - **Dataset B（按末端瞬时频率 $f_{\text{end}}$ 分箱）**：高频区间（High）下 Learned 增益最大，Oracle $SW_2$ 降至 **`0.9601`**（Concat-Euclidean 为 `1.6150`，降幅达 **40.6%**），而在低频区间（Low）降幅为 **27.8%**（`1.5862 -> 1.1451`）。
   - **Dataset C（按末端波动率 $\sigma_{\text{end}}$ 分箱）**：低波动区间 Learned 略优于 STFT（`0.7373` vs `0.7438`），但高波动重尾区间（High）STFT 更优（`1.3788` vs Learned `1.4006`）。
2. **失败案例统计（以 `Future-score Learned` 相对 `Concat-Euclidean` 的逐查询 $SW_2$ 为准）**：
   - **Dataset A**：2000 条查询中 Learned 占优 **94.85%**（1897 条），劣于 Concat 仅 **5.15%**（103 条），失败时平均退化仅 `0.0068`（多发于近零斜率 $|s|$ 较小的样本，此时趋势信号弱、观测噪声占优）。
   - **Dataset B**：Learned 占优 **98.45%**（1969 条），劣于 Concat 仅 **1.55%**（31 条），失败多发于低频长周期样本（`mean_regime_when_worse = 0.109` vs `better = 0.137`），此时单窗口末尾 16 步不足以覆盖半个周期，末端相位的局部辨识度下降。
   - **Dataset C**：Learned 占优 **43.05%**（861 条），平局 **20.00%**（400 条，来自 epoch 0 早停的 2 个种子），劣于 Concat **36.95%**（739 条），且单条最差退化达 `1.5005`——原因在于极少数重尾 $t_3$ 极端离群邻居进入 Top-30 邻域后会剧烈放大 $SW_2$ 平方距离。

---

## 13. 实验局限

1. **对角 Mahalanobis 度量的表达力局限**：在 Dataset A 中，真实充分统计量是线性差分 $X_{L-1} - X_0$（与偏置 $b$ 完全正交），但对角加权无法学习特征间负相关/差分结构，只能通过 U 型端点头尾加权近似抵消 $b$。若采用低秩或一阶差分/局部去均值特征，趋势场景增益将进一步放大。
2. **Energy Score 在零均值重尾异方差场景下的高方差与弱梯度**：在 Dataset C 中，所有 Episode 的未来条件均值恒为 0，仅尺度 $\sigma_{\text{end}}$ 变化且服从 $\nu=3$ 的重尾分布。Energy Score 中的一阶欧氏范数 $\|Y_j - Y_i\|_2$ 对重尾尺度差异的信噪比远低于均值漂移，导致 200 样本验证集早停过早触发。
3. **有限参考库密度与高维维度灾难**：在 Dataset B 的四维潜在流形 $(A, f_0, k, \phi)$ 上，600 条参考轨迹仍较稀疏，故即便学到极佳度量，Oracle $SW_2$ 仍停留在 `1.046`（若扩大参考库或结合局部条件生成头可进一步逼近理论极限）。
4. **未覆盖突变/状态切换（Regime Switching）与高维真实数据**：本 MVP1 为 $D=2$ 合成单机制验证，尚未检验连续状态切换与真实多变量工业/RUL 序列。

---

## 14. 对 DCLF 后续研究的启示

1. **表征层面**：引入**显式一阶/多尺度差分特征**或轻量级低秩/线性投影层（替代纯对角权重），可直接消除无关偏置 $b$，解决对角度量在趋势场景下的几何受限问题。
2. **损失函数与优化层面**：针对重尾异方差场景（Dataset C），需探索更稳健的分布评分目标（如对数/Huber 截断距离核、多尺度核 MMD 或 $\beta \in (0, 1)$ 的广义 Energy Score $\mathbb{E}\|Y-Y'\|^\beta$），并采用验证损失平滑（EMA）或更大验证集，避免重尾噪声导致早停失灵。
3. **自适应温度与邻域规模**：实验表明，不同非平稳机制对 $(K, \tau)$ 的需求截然不同（高频相位对齐需小 $K$、锐利 $\tau$；重尾异方差需大 $K$、平滑 $\tau$）。DCLF 后续框架可将温度 $\tau$ 纳入联合可学习参数或条件化于局部密度。
4. **向真实预测模型过渡**：本实验证实“未来评分驱动的上下文度量”在无需大型神经网络的前提下即可显著对齐局部未来条件分布，为后续 DCLF 引入上下文检索增强与连续状态切换实验奠定了扎实的理论与实证基础。

---

## 15. 核心研究问题明确回答（A–H）

- **A. Future-score Learned Metric 是否优于 Euclidean？**
  **是，在全部三个数据集上均显著优于 Euclidean。** 10 个随机种子中三者胜率均为 **10/10**（精确置换 $p = 0.0020$）：Dataset A $SW_2$ 降低 `8.16%`，Dataset B 降低 `34.80%`，Dataset C 降低 `2.97%`。
- **B. 是否优于 STFT？**
  **在 Dataset A 与 B 上大幅优于 STFT，在 Dataset C 上持平（未优于）。** Dataset A 降低 `67.43%`（10/10 胜，$p=0.0020$），Dataset B 降低 `41.51%`（10/10 胜，$p=0.0020$）；Dataset C 上两者几乎完全一致（`1.0337` vs `1.0335`, $p=0.9883$, 5/10 胜）。
- **C. 是否优于 Concat-Euclidean？**
  **在 Dataset A 与 B 上高度显著优于 Concat-Euclidean，但在 Dataset C 上无统计显著优势。** Dataset A 降低 `14.96%`（10/10 胜，$p=0.0020$），Dataset B 降低 `34.64%`（10/10 胜，$p=0.0020$）；Dataset C 仅微弱下降 `0.72%`（6/10 胜，$p=0.1016$，不显著）。
- **D. 哪种非平稳场景收益最大？**
  **Dataset B（频率变化型 / Chirp）收益最大**：Oracle $SW_2$ 相对 Concat-Euclidean 下降 **34.64%**（$SW_2^2$ 下降 **56.70%**），Test ES 下降 **37.06%**，且 98.45% 的测试查询均获改善。原因在于该场景同时需要时域末端相位与频域末端瞬时频率，只有未来评分驱动学习能同时滤除无关偏置、早期历史与无相位频带歧义。
- **E. 哪种场景下没有显著收益？**
  **Dataset C（零均值重尾异方差 $t_3$ 场景）下相对纯 STFT 与 Concat-Euclidean 均无统计显著收益。** 主要原因是零均值重尾 $t_3$ 分布下 Energy Score 的有限样本梯度方差过高、验证集早停过早触发，未能有效剪除冗余时域噪声特征。
- **F. 学习到的时频权重是否具有合理解释？**
  **具有高度清晰且符合信号处理物理机理的解释。** 在 Dataset B 上自动将 95.4% 时域权重聚焦于末端 1/4 窗口以捕获相位、将 99.5% 频域权重聚焦于非 DC 活跃频带后半帧以捕获瞬时频率；在 Dataset A 上自动形成首尾 U 型权重以在对角度量约束下唯一锁定趋势斜率。
- **G. 当前结果是否足以支持核心科学假设？**
  **有条件支持（Conditionally Supported）。** 对于存在条件均值/趋势/相位-频率结构演化的非平稳过程（Dataset A & B），实验以极高统计显著性（10/10 种子全胜，$p=0.0020$）证实了未来评分驱动的度量学习能够独立于简单时频拼接大幅提升局部未来条件分布估计精度；但对于**纯零均值重尾尺度变化过程（Dataset C）**，当前标准 Energy Score + 固定早停的度量学习方案尚不足以超越直接的 STFT 频谱能量距离，需针对重尾尺度信号改进评分目标与正则/优化策略。
- **H. 是否值得继续开展连续状态切换实验？**
  **值得，但应带着明确的改进目标推进。** Dataset A/B 的强正结果证明该范式具备明确的方法论价值，且 Dataset B 的时域末段聚焦机制天然契合非平稳状态切换后的“近端状态识别”需求；在进入连续状态切换实验前，建议优先引入（1）局部差分/线性低秩特征与（2）抗重尾稳健评分损失，以同步补齐 Dataset C 暴露出的异方差短板。
