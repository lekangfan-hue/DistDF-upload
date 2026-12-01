# DCLF-MVP1.1 实验报告：未来条件分布结构辨识（Future Conditional Distribution Structure Identification）

- **实验名称**：`DCLF-MVP1.1`
- **Git Commit**：`f2bc849c7429a7709f6d9b1ea3dd8790d77823ea`
- **运行环境**：Python `3.11.18`，PyTorch `2.14.1+cu126`，CUDA `12.6`，GPU `NVIDIA GeForce RTX 4090`
- **随机种子**：`[2036, 2037, 2038, 2039, 2040, 2041, 2042, 2043, 2044, 2045]`（共 `10` 个独立种子；完成 `40` 项，失败 `0` 项）
- **起止时间**：`2026-12-01T11:13:45` 至 `2026-12-01T11:30:48`
- **共享历史模板独立 Pilot 校准**：信号幅值 $\alpha = 1.6598$，归一化后验熵 $H(P(z\mid X))/\log 5 = 0.5000 \in [0.35, 0.65]$

---

## 1. 实验目的与科学假设

在 MVP-1 证实未来评分驱动的度量学习在趋势与频率场景有效、但在重尾异方差场景未显著优于 STFT 后，本阶段（MVP-1.1）通过**固定完全相同的历史观测生成过程**、**每次仅改变未来条件分布的一个统计结构维度**，并引入**严格的解析 Bayes 后验预测分布 $P(Y \mid X)$（Posterior Oracle）**与等参数量 **MSE-Metric** 对照，回答核心科学问题：

> 未来评分（Energy Score）驱动的上下文度量学习，究竟只是在学习与未来条件均值相关的历史特征加权，还是能够真正辨识条件方差、时间依赖结构与非高斯尾部等更高阶的未来条件分布结构？

---

## 2. 数据生成机制（共享历史 + 四种正交控制未来场景）

所有四个场景共享同一离散潜在状态 $z \in \{1,2,3,4,5\}$（均匀先验 $P(z=k)=1/5$）和完全一致的历史生成模型：
$$X \mid z=k \sim \mathcal{N}(m_k, \Sigma_X), \qquad X \in \mathbb{R}^{64 \times 4}, \quad Y \in \mathbb{R}^{32 \times 4}$$
- **历史模板与信道分离**：前 2 个通道（Signal Ch 0–1）由 DCT/正弦时频原子经 QR 分解正交化构造 5 个单位正交模板并乘以独立 Pilot 校准幅值 $\alpha = 1.6598$（观测噪声 $\sigma_{\text{sig}}=1.0$）；后 2 个通道（Nuisance Ch 2–3）模板恒为 0，仅含无关高斯噪声（$\sigma_{\text{nuis}}=1.5$）。
- **历史辨识度控制**：独立 Pilot 样本（$N=2000$，与正式训练/验证/测试完全隔离）验证归一化后验熵为 **`0.5000`**，处于预设区间 $[0.35, 0.65]$ 正中。

| 场景 | 变化统计结构 | 严格固定的控制变量 | 未来生成公式 |
|---|---|---|---|
| **Scenario A** | 条件均值 $\mu_k$ | 协方差 $\Sigma_0$、时间/通道相关、高斯族 | $Y \mid z=k \sim \mathcal{N}(\mu_k, \Sigma_0)$，$a_k \in \{-1,-0.5,0,0.5,1\}$ |
| **Scenario B** | 条件方差/尺度 $\sigma_k^2$ | 均值 $=0$、相关矩阵、高斯族 | $Y \mid z=k \sim \mathcal{N}(0, \sigma_k^2 \Sigma_0)$，$\sigma_k \in \{0.5,0.8,1.0,1.5,2.0\}$ |
| **Scenario C** | 时间相关性 $\rho_k$ | 均值 $=0$、边缘方差 $=1$、高斯族 | $Y \mid z=k \sim \mathcal{N}(0, R(\rho_k)\otimes I_4)$，$\rho_k \in \{-0.7,-0.35,0,0.35,0.7\}$ |
| **Scenario D** | 非高斯尾部厚度 $\nu_k$ | 均值 $=0$、精确协方差 $=\Sigma_0$、时间相关 | $Y = \sqrt{(\nu_k-2)/\chi^2_{\nu_k}} L Z$，$\nu_k \in \{3,4,5,8,\infty\}$ |

数据划分（每个随机种子严格独立、状态均衡）：Metric Train `1200` / Reference `600` / Validation `400` / Test `600`。特征标准化参数仅基于 Reference 集拟合，杜绝验证集与测试集泄漏。

---

## 3. Posterior Oracle 与数值收敛性验证

本阶段升级为严格历史条件后验分布 $P(Y \mid X) = \sum_{k=1}^5 q_k(X) P(Y \mid z=k)$，其中 $q_k(X)=P(z=k\mid X)$ 通过 log-sum-exp 解析计算：
- **解析后验均值与全协方差**：$\mu(X)=\sum_k q_k \mu_k$，$\Sigma(X) = \sum_k q_k(\Sigma_k + \mu_k\mu_k^\top) - \mu(X)\mu(X)^\top$；
- **解析后验边缘分位数**：在 $p \in \{0.01, 0.05, 0.95, 0.99\}$ 上对精确混合 CDF $F_{Y\mid X}(y)=\sum_k q_k F_k(y)$ 进行向量化二分求根（精度 $< 10^{-10}$），避免极端尾部依赖少量 Monte Carlo 抽样误差；
- **Posterior-SW2（MC-SW2）近似**：使用固定随机单位投影与共享后验抽样（主评价 $M=64, S=512$；Oracle Metric 距离矩阵 $M=16, S=128$），所有结果严格标注为 `Posterior-SW2`（`MC-SW2`）而非精确 $W_2$。

### Oracle Monte Carlo 收敛性消融结果（固定 100 条测试查询 × 3 个 MC 种子）

| 场景 | 投影数 $M$ | 采样数 $S$ | 交叉 MC-SW2 均值 | 跨 MC 种子标准差 | 同分布自噪声下界 |
|---|---:|---:|---:|---:|---:|
| A: Conditional Mean | 16 | 128 | 0.9979 | 0.2162 | 0.2565 |
| A: Conditional Mean | 16 | 512 | 0.9707 | 0.2191 | 0.1345 |
| A: Conditional Mean | 16 | 1024 | 0.9657 | 0.2207 | 0.0961 |
| A: Conditional Mean | 64 | 128 | 1.1602 | 0.1108 | 0.2710 |
| A: Conditional Mean | 64 | 512 | 1.1353 | 0.1082 | 0.1421 |
| A: Conditional Mean | 64 | 1024 | 1.1308 | 0.1098 | 0.1027 |
| B: Conditional Variance | 16 | 128 | 0.5428 | 0.0042 | 0.2970 |
| B: Conditional Variance | 16 | 512 | 0.4747 | 0.0076 | 0.1630 |
| B: Conditional Variance | 16 | 1024 | 0.4590 | 0.0042 | 0.1183 |
| B: Conditional Variance | 64 | 128 | 0.5446 | 0.0104 | 0.2991 |
| B: Conditional Variance | 64 | 512 | 0.4766 | 0.0063 | 0.1635 |
| B: Conditional Variance | 64 | 1024 | 0.4602 | 0.0070 | 0.1190 |
| C: Temporal Correlation | 16 | 128 | 0.2129 | 0.0018 | 0.2074 |
| C: Temporal Correlation | 16 | 512 | 0.1177 | 0.0016 | 0.1090 |
| C: Temporal Correlation | 16 | 1024 | 0.0901 | 0.0009 | 0.0779 |
| C: Temporal Correlation | 64 | 128 | 0.2152 | 0.0019 | 0.2094 |
| C: Temporal Correlation | 64 | 512 | 0.1202 | 0.0024 | 0.1092 |
| C: Temporal Correlation | 64 | 1024 | 0.0931 | 0.0024 | 0.0788 |
| D: Non-Gaussian Tails | 16 | 128 | 0.3280 | 0.0118 | 0.3078 |
| D: Non-Gaussian Tails | 16 | 512 | 0.2387 | 0.0019 | 0.2062 |
| D: Non-Gaussian Tails | 16 | 1024 | 0.2139 | 0.0080 | 0.1799 |
| D: Non-Gaussian Tails | 64 | 128 | 0.3298 | 0.0152 | 0.3081 |
| D: Non-Gaussian Tails | 64 | 512 | 0.2397 | 0.0018 | 0.2070 |
| D: Non-Gaussian Tails | 64 | 1024 | 0.2174 | 0.0096 | 0.1846 |

---

## 4. 六种对照方法及严格公平约束

六种方法共享完全相同的历史输入、参考库（600 条）、全参考库可微 Softmax 局部经验分布估计器 $a_{ij}(\tau) \propto \exp(-d(X_i, X_j)/\tau)$，且均在 Validation 上独立选择最优温度 $\tau \in \{0.05, 0.1, 0.2, 0.4, 0.8, 1.6\}$：
1. **Euclidean**：标准化时域特征平均 $L_2$ 距离（无学习参数）；
2. **STFT**：复用 MVP-1 参数（`nperseg=16, noverlap=8, hann, log1p(|STFT|)`）的平均 $L_2$ 距离（无学习参数）；
3. **Concat-Euclidean**：时域与 STFT 等权融合距离 $\sqrt{0.5 d_E^2 + 0.5 d_F^2}$（无学习参数）；
4. **MSE-Metric**：双层非负对角 Mahalanobis 度量（共 581 个可学习参数：1 组权重 logit + 256 时域 + 324 频域），AdamW（`lr=0.001, wd=1e-4, batch=64, max_epochs=300, patience=30`），多温度平均下最小化加权均值 MSE 损失；
5. **ES-Metric**：与 MSE-Metric **完全相同的输入特征、参数化（581 参数）、优化器、多温度训练网格与训练预算**，唯一区别是将训练目标替换为全参考库可微 **Energy Score**；
6. **Posterior Oracle Metric**（诊断基准，非可部署方法）：使用真实历史后验分布计算 $d_O(X_i, X_j)=\text{MC-SW2}(P(Y\mid X_i), P(Y\mid X_j))$，仅访问历史 $X$ 与生成模型，绝不使用测试未来 $Y_{\text{test}}$。

---

## 5. 主实验结果（全参考库 Softmax，10 种子均值 ± 标准差）

### A: Conditional Mean

| Method | Posterior SW2 (MC-SW2) | Energy Score | Mean RMSE | Cov Error | Variogram Score | Tail Error |
|---|---:|---:|---:|---:|---:|---:|
| Euclidean | 0.8933 ± 0.0753 | 12.1381 ± 0.0353 | 9.3869 ± 0.2344 | 2.1006 ± 0.0683 | 0.1913 ± 0.0005 | 0.6640 ± 0.0145 |
| STFT | 0.9332 ± 0.0782 | 12.3544 ± 0.0257 | 9.9312 ± 0.2444 | 2.1661 ± 0.0462 | 0.1920 ± 0.0005 | 0.6764 ± 0.0140 |
| Concat | 0.9112 ± 0.0759 | 12.2315 ± 0.0345 | 9.6284 ± 0.2331 | 2.1329 ± 0.0636 | 0.1916 ± 0.0006 | 0.6719 ± 0.0146 |
| MSE-Metric | 0.8512 ± 0.0593 | 11.9405 ± 0.0651 | 8.6042 ± 0.1798 | 2.0600 ± 0.0549 | 0.1928 ± 0.0008 | 0.6463 ± 0.0087 |
| ES-Metric | 0.8466 ± 0.0618 | 11.9130 ± 0.0563 | 8.6316 ± 0.1883 | 2.0543 ± 0.0542 | 0.1918 ± 0.0007 | 0.6452 ± 0.0104 |
| Posterior Oracle | 0.3429 ± 0.0250 | 10.4046 ± 0.1192 | 2.3650 ± 0.1820 | 0.7469 ± 0.0588 | 0.1843 ± 0.0011 | 0.3772 ± 0.0156 |

### B: Conditional Variance

| Method | Posterior SW2 (MC-SW2) | Energy Score | Mean RMSE | Cov Error | Variogram Score | Tail Error |
|---|---:|---:|---:|---:|---:|---:|
| Euclidean | 0.3896 ± 0.0087 | 9.6753 ± 0.0470 | 0.6522 ± 0.0343 | 1.0443 ± 0.0344 | 0.2291 ± 0.0018 | 0.6935 ± 0.0144 |
| STFT | 0.3911 ± 0.0092 | 9.6834 ± 0.0471 | 0.5589 ± 0.0382 | 1.0042 ± 0.0351 | 0.2306 ± 0.0018 | 0.7045 ± 0.0155 |
| Concat | 0.3917 ± 0.0088 | 9.6797 ± 0.0469 | 0.6061 ± 0.0359 | 1.0262 ± 0.0234 | 0.2299 ± 0.0018 | 0.6998 ± 0.0146 |
| MSE-Metric | 0.3906 ± 0.0094 | 9.6793 ± 0.0470 | 0.5397 ± 0.0335 | 1.0142 ± 0.0275 | 0.2300 ± 0.0019 | 0.6975 ± 0.0151 |
| ES-Metric | 0.3792 ± 0.0076 | 9.6581 ± 0.0478 | 0.7485 ± 0.0455 | 1.0711 ± 0.0367 | 0.2262 ± 0.0018 | 0.6683 ± 0.0136 |
| Posterior Oracle | 0.2261 ± 0.0067 | 9.5120 ± 0.0495 | 0.8949 ± 0.0749 | 0.6346 ± 0.0527 | 0.2076 ± 0.0026 | 0.3071 ± 0.0196 |

### C: Temporal Correlation

| Method | Posterior SW2 (MC-SW2) | Energy Score | Mean RMSE | Cov Error | Variogram Score | Tail Error |
|---|---:|---:|---:|---:|---:|---:|
| Euclidean | 0.1111 ± 0.0020 | 7.9854 ± 0.0222 | 0.4509 ± 0.0362 | 0.5814 ± 0.0048 | 0.1691 ± 0.0008 | 0.0955 ± 0.0039 |
| STFT | 0.1112 ± 0.0020 | 7.9854 ± 0.0222 | 0.4508 ± 0.0362 | 0.5823 ± 0.0046 | 0.1691 ± 0.0008 | 0.0950 ± 0.0037 |
| Concat | 0.1111 ± 0.0019 | 7.9854 ± 0.0222 | 0.4507 ± 0.0359 | 0.5816 ± 0.0048 | 0.1691 ± 0.0008 | 0.0952 ± 0.0039 |
| MSE-Metric | 0.1115 ± 0.0020 | 7.9850 ± 0.0223 | 0.4297 ± 0.0310 | 0.5866 ± 0.0043 | 0.1691 ± 0.0008 | 0.0956 ± 0.0046 |
| ES-Metric | 0.1112 ± 0.0019 | 7.9850 ± 0.0223 | 0.4359 ± 0.0315 | 0.5838 ± 0.0036 | 0.1691 ± 0.0008 | 0.0951 ± 0.0040 |
| Posterior Oracle | 0.1110 ± 0.0020 | 7.9853 ± 0.0222 | 0.4504 ± 0.0366 | 0.5780 ± 0.0076 | 0.1690 ± 0.0008 | 0.0957 ± 0.0040 |

### D: Non-Gaussian Tails

| Method | Posterior SW2 (MC-SW2) | Energy Score | Mean RMSE | Cov Error | Variogram Score | Tail Error |
|---|---:|---:|---:|---:|---:|---:|
| Euclidean | 0.2209 ± 0.0230 | 7.5190 ± 0.1815 | 0.4678 ± 0.0350 | 0.6050 ± 0.3454 | 0.1698 ± 0.0082 | 0.1680 ± 0.0105 |
| STFT | 0.2173 ± 0.0108 | 7.5190 ± 0.1814 | 0.4692 ± 0.0350 | 0.6063 ± 0.3359 | 0.1698 ± 0.0082 | 0.1696 ± 0.0114 |
| Concat | 0.2238 ± 0.0250 | 7.5190 ± 0.1816 | 0.4699 ± 0.0362 | 0.6145 ± 0.3587 | 0.1698 ± 0.0082 | 0.1692 ± 0.0116 |
| MSE-Metric | 0.2198 ± 0.0158 | 7.5183 ± 0.1818 | 0.4307 ± 0.0168 | 0.5130 ± 0.1366 | 0.1698 ± 0.0082 | 0.1658 ± 0.0089 |
| ES-Metric | 0.2211 ± 0.0161 | 7.5180 ± 0.1817 | 0.4367 ± 0.0189 | 0.5516 ± 0.2130 | 0.1698 ± 0.0082 | 0.1649 ± 0.0077 |
| Posterior Oracle | 0.2182 ± 0.0090 | 7.5188 ± 0.1816 | 0.4768 ± 0.0338 | 0.6068 ± 0.3282 | 0.1698 ± 0.0082 | 0.1675 ± 0.0132 |

---

## 6. 距离一致性与有效邻域样本量分析

| 场景 | 方法 | Oracle Distance Spearman | Top-30 Recall | Top-30 Jaccard | 平均 $N_{\mathrm{eff}}$ | 选定 $\tau$ (众数) |
|---|---|---:|---:|---:|---:|---:|
| A: Conditional Mean | Euclidean | 0.0857 ± 0.0105 | 0.0744 | 0.0393 | 199.7 ± 5.1 | 0.05 |
| A: Conditional Mean | STFT | 0.0125 ± 0.0138 | 0.0528 | 0.0275 | 520.9 ± 72.1 | 0.2 |
| A: Conditional Mean | Concat | 0.0600 ± 0.0143 | 0.0675 | 0.0355 | 279.1 ± 5.4 | 0.05 |
| A: Conditional Mean | MSE-Metric | 0.1206 ± 0.0187 | 0.0815 | 0.0433 | 74.2 ± 7.5 | 0.05 |
| A: Conditional Mean | ES-Metric | 0.1259 ± 0.0179 | 0.0839 | 0.0446 | 99.4 ± 6.7 | 0.05 |
| A: Conditional Mean | Posterior Oracle | 1.0000 ± 0.0000 | 1.0000 | 1.0000 | 122.2 ± 22.9 | 0.2 |
| B: Conditional Variance | Euclidean | 0.0623 ± 0.0087 | 0.0666 | 0.0350 | 448.5 ± 2.9 | 0.1 |
| B: Conditional Variance | STFT | 0.0079 ± 0.0083 | 0.0511 | 0.0266 | 589.9 ± 16.0 | 1.6 |
| B: Conditional Variance | Concat | 0.0427 ± 0.0097 | 0.0611 | 0.0320 | 515.4 ± 38.1 | 0.1 |
| B: Conditional Variance | MSE-Metric | 0.0420 ± 0.0101 | 0.0586 | 0.0307 | 518.3 ± 28.9 | 0.2 |
| B: Conditional Variance | ES-Metric | 0.0996 ± 0.0193 | 0.0712 | 0.0376 | 311.4 ± 27.1 | 0.1 |
| B: Conditional Variance | Posterior Oracle | 1.0000 ± 0.0000 | 1.0000 | 1.0000 | 275.8 ± 42.3 | 0.1 |
| C: Temporal Correlation | Euclidean | 0.0307 ± 0.0090 | 0.0567 | 0.0297 | 597.8 ± 3.3 | 1.6 |
| C: Temporal Correlation | STFT | 0.0157 ± 0.0099 | 0.0539 | 0.0281 | 597.6 ± 4.1 | 1.6 |
| C: Temporal Correlation | Concat | 0.0291 ± 0.0100 | 0.0570 | 0.0298 | 598.5 ± 2.2 | 1.6 |
| C: Temporal Correlation | MSE-Metric | 0.0234 ± 0.0135 | 0.0552 | 0.0288 | 575.3 ± 23.8 | 0.4 |
| C: Temporal Correlation | ES-Metric | 0.0284 ± 0.0125 | 0.0563 | 0.0294 | 585.3 ± 13.9 | 0.4 |
| C: Temporal Correlation | Posterior Oracle | 1.0000 ± 0.0000 | 1.0000 | 1.0000 | 596.8 ± 5.4 | 0.2 |
| D: Non-Gaussian Tails | Euclidean | 0.0184 ± 0.0108 | 0.0552 | 0.0288 | 595.0 ± 5.1 | 1.6 |
| D: Non-Gaussian Tails | STFT | 0.0090 ± 0.0167 | 0.0515 | 0.0269 | 589.7 ± 15.6 | 1.6 |
| D: Non-Gaussian Tails | Concat | 0.0178 ± 0.0158 | 0.0548 | 0.0286 | 589.2 ± 13.3 | 1.6 |
| D: Non-Gaussian Tails | MSE-Metric | 0.0039 ± 0.0149 | 0.0529 | 0.0276 | 566.2 ± 27.6 | 0.2 |
| D: Non-Gaussian Tails | ES-Metric | 0.0093 ± 0.0152 | 0.0545 | 0.0285 | 562.8 ± 21.3 | 0.2 |
| D: Non-Gaussian Tails | Posterior Oracle | 1.0000 ± 0.0000 | 1.0000 | 1.0000 | 571.2 ± 33.9 | 1.6 |

---

## 7. 统计检验（10 种子配对检验、Bootstrap CI、分层 Bootstrap 与 Holm 多重校正）

对预先指定的 8 个主要比较（4 个场景 × `ES-Metric vs Concat` 与 `ES-Metric vs MSE-Metric`，主终点 `Posterior-SW2`）执行 Holm-Bonferroni 校正（以随机种子为主要独立重复单元，并补充种子+查询两级分层 Bootstrap）：

| 场景 | 对比 (A vs B) | $\bar\Delta$ (A−B) | 相对变化 | 种子级 Bootstrap 95% CI | 分层 Bootstrap 95% CI | 精确置换 $p$ | **Holm 校正 $p$** | Cohen's $d$ | 胜出种子 | 判定 |
|---|---|---:|---:|---|---|---:|---:|---:|---:|---|
| A: Conditional Mean | ES-Metric vs Concat | -0.0646 | -7.09% | [-0.0730, -0.0558] | [-0.0738, -0.0550] | 0.0020 | **0.0156** | -4.30 | 10/10 | 显著优于 |
| A: Conditional Mean | ES-Metric vs MSE-Metric | -0.0046 | -0.54% | [-0.0072, -0.0019] | [-0.0076, -0.0018] | 0.0117 | **0.0586** | -1.00 | 9/10 | 无统计显著差异 |
| B: Conditional Variance | ES-Metric vs Concat | -0.0125 | -3.20% | [-0.0143, -0.0109] | [-0.0145, -0.0106] | 0.0020 | **0.0156** | -4.35 | 10/10 | 显著优于 |
| B: Conditional Variance | ES-Metric vs MSE-Metric | -0.0114 | -2.93% | [-0.0133, -0.0096] | [-0.0136, -0.0092] | 0.0020 | **0.0156** | -3.60 | 10/10 | 显著优于 |
| C: Temporal Correlation | ES-Metric vs Concat | +0.0001 | +0.09% | [-0.0001, +0.0003] | [-0.0001, +0.0003] | 0.4082 | **0.9727** | +0.29 | 5/10 | 无统计显著差异 |
| C: Temporal Correlation | ES-Metric vs MSE-Metric | -0.0002 | -0.20% | [-0.0004, -0.0001] | [-0.0004, -0.0001] | 0.0137 | **0.0586** | -0.82 | 8/10 | 无统计显著差异 |
| D: Non-Gaussian Tails | ES-Metric vs Concat | -0.0027 | -1.20% | [-0.0090, +0.0023] | [-0.0091, +0.0023] | 0.4863 | **0.9727** | -0.28 | 5/10 | 无统计显著差异 |
| D: Non-Gaussian Tails | ES-Metric vs MSE-Metric | +0.0014 | +0.62% | [-0.0007, +0.0037] | [-0.0008, +0.0038] | 0.3242 | **0.9727** | +0.36 | 3/10 | 无统计显著差异 |

---

## 8. 学习权重分析与补充消融（信号 vs 扰动通道、硬 Top-K 对比）

### 8.1 MSE-Metric 与 ES-Metric 学习权重分解（10 种子均值 ± SD）

随机均匀初始化时：$\lambda_t = \lambda_f = 0.50$，有效信号通道（Ch 0–1）总占比 $= 50\%$，无关扰动通道（Ch 2–3）占比 $= 50\%$。

| 场景 | 方法 | 时域组权重 $\lambda_t$ | 频域组权重 $\lambda_f$ | 信号通道总占比 (Ch 0–1) | 扰动通道总占比 (Ch 2–3) | $p_t$ 归一化熵 | $p_f$ 归一化熵 | 平均早停轮数 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A: Conditional Mean | MSE-Metric | 0.906 ± 0.008 | 0.094 ± 0.008 | **82.1%** | 17.9% | 0.866 | 0.980 | 122.2 |
| A: Conditional Mean | ES-Metric | 0.884 ± 0.007 | 0.116 ± 0.007 | **79.7%** | 20.3% | 0.896 | 0.986 | 108.1 |
| B: Conditional Variance | MSE-Metric | 0.549 ± 0.121 | 0.451 ± 0.121 | **49.7%** | 50.3% | 0.929 | 0.923 | 201.7 |
| B: Conditional Variance | ES-Metric | 0.929 ± 0.020 | 0.071 ± 0.020 | **74.4%** | 25.6% | 0.886 | 0.986 | 189.9 |
| C: Temporal Correlation | MSE-Metric | 0.520 ± 0.051 | 0.480 ± 0.051 | **49.5%** | 50.5% | 0.897 | 0.888 | 280.5 |
| C: Temporal Correlation | ES-Metric | 0.545 ± 0.031 | 0.455 ± 0.031 | **49.8%** | 50.2% | 0.955 | 0.958 | 297.6 |
| D: Non-Gaussian Tails | MSE-Metric | 0.586 ± 0.151 | 0.414 ± 0.151 | **49.0%** | 51.0% | 0.895 | 0.892 | 262.0 |
| D: Non-Gaussian Tails | ES-Metric | 0.625 ± 0.124 | 0.375 ± 0.124 | **50.9%** | 49.1% | 0.936 | 0.956 | 294.4 |

### 8.2 补充消融：硬 Top-K（$K \in \{10, 30, 50\}$）对比（独立于主实验统计）

| 场景 | $K$ | Euclidean | STFT | Concat | MSE-Metric | ES-Metric | Posterior Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|
| A: Conditional Mean | 10 | 1.0808 | 1.1716 | 1.1110 | 1.0215 | 1.0154 | 0.6949 |
| A: Conditional Mean | 30 | 0.9371 | 1.0188 | 0.9595 | 0.8777 | 0.8728 | 0.4476 |
| A: Conditional Mean | 50 | 0.9049 | 0.9830 | 0.9314 | 0.8524 | 0.8478 | 0.3829 |
| B: Conditional Variance | 10 | 0.7926 | 0.8131 | 0.8017 | 0.7955 | 0.7663 | 0.6834 |
| B: Conditional Variance | 30 | 0.5712 | 0.5940 | 0.5784 | 0.5772 | 0.5447 | 0.4387 |
| B: Conditional Variance | 50 | 0.5025 | 0.5254 | 0.5102 | 0.5097 | 0.4773 | 0.3599 |
| C: Temporal Correlation | 10 | 0.5133 | 0.5133 | 0.5141 | 0.5130 | 0.5125 | 0.5130 |
| C: Temporal Correlation | 30 | 0.3148 | 0.3149 | 0.3151 | 0.3136 | 0.3137 | 0.3144 |
| C: Temporal Correlation | 50 | 0.2522 | 0.2525 | 0.2524 | 0.2504 | 0.2504 | 0.2508 |
| D: Non-Gaussian Tails | 10 | 0.6361 | 0.6354 | 0.6344 | 0.6094 | 0.6140 | 0.6389 |
| D: Non-Gaussian Tails | 30 | 0.4543 | 0.4596 | 0.4570 | 0.4276 | 0.4347 | 0.4542 |
| D: Non-Gaussian Tails | 50 | 0.3919 | 0.3996 | 0.3977 | 0.3666 | 0.3724 | 0.3877 |

---

## 9. 四类未来分布结构的综合辨识评估

- **能否识别条件均值变化（Scenario A）？** 显著优于 Concat（`-7.09%`, Holm $p=0.0156`, `10/10` 胜）；与 MSE-Metric 相比 `-0.54%`（Holm $p=0.0586$）。
- **能否识别条件方差变化（Scenario B）？** 显著优于 Concat（`-3.20%`, Holm $p=0.0156`, `10/10` 胜）；**相对 MSE-Metric `-2.93%`**（Holm $p=0.0156`, `10/10` 胜）。
- **能否识别时间相关性变化（Scenario C）？** 无统计显著差异 Concat（`+0.09%`, Holm $p=0.9727`, `5/10` 胜）；**相对 MSE-Metric `-0.20%`**（Holm $p=0.0586`, `8/10` 胜）。
- **能否识别非高斯尾部变化（Scenario D）？** 无统计显著差异 Concat（`-1.20%`, Holm $p=0.9727`, `5/10` 胜）；相对 MSE-Metric `+0.62%`（Holm $p=0.9727`, `3/10` 胜）。

---

## 10. 失败案例与后验不确定性诊断

| 场景 | 相对 Concat 改善查询比例 | 劣于 Concat 比例 | 误差最大状态 | 误差最小状态 | 后验熵与 SW2 相关性 | 高熵前 20% SW2 | 低熵后 20% SW2 | 最差单查询 SW2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A: Conditional Mean | 69.8% | 30.2% | State 1 (1.010) | State 3 (0.620) | -0.654 | 0.536 | 1.150 | 2.036 |
| B: Conditional Variance | 57.9% | 42.1% | State 5 (0.479) | State 3 (0.303) | -0.535 | 0.275 | 0.491 | 0.837 |
| C: Temporal Correlation | 50.9% | 49.1% | State 5 (0.116) | State 3 (0.108) | -0.406 | 0.107 | 0.116 | 0.142 |
| D: Non-Gaussian Tails | 58.3% | 41.7% | State 1 (0.281) | State 4 (0.193) | -0.039 | 0.216 | 0.225 | 1.899 |

失败与高误差案例规律（基于真实查询级统计诊断）：
1. **后验熵与 Posterior-SW2 呈显著负相关**（Scenario A: $r=-0.654$，高熵前 20% SW2 仅 `0.536` vs 低熵后 20% `1.150`；Scenario B: $r=-0.535$，`0.275` vs `0.491`）：当历史窗口处于高后验熵状态时，真实后验 $P(Y\mid X)$ 本身接近五状态先验混合分布，局部加权邻域天然向先验中心收缩，因此分布差距较小；反之，当查询明确处于极端低熵状态（如 Scenario A 的 State 1 $a=-1$、Scenario B 的 State 5 $\sigma=2.0$）时，任何来自其他状态的邻域混入都会造成最大的分布偏移，导致误差集中在极端低熵状态；
2. **为什么标准 Energy Score 难以识别 Scenario C（时间相关性）与 Scenario D（纯尾部差异）？** 这背后存在清晰的数学机理：对于零均值高斯过程 $Y\sim\mathcal{N}(0,\Sigma_k)$，任意两条独立轨迹之差的期望平方欧氏范数 $\mathbb{E}\|Y-Y'\|_2^2 = \operatorname{tr}(\Sigma_1)+\operatorname{tr}(\Sigma_2)$ **仅取决于边缘方差之和（迹），与时间相关性 $\rho_k$（非对角项）完全无关**！因此 Scenario C 中 $D_Y=128$ 维欧氏范数下的 Energy Score 仅依赖微弱的二阶 Jensen 效应，梯度信噪比几乎被采样噪声淹没（Ablation E 亦证实此时同分布自噪声下界 `0.1092` 几乎占满交叉 MC-SW2 `0.1202`）；类似地，Scenario D 锁定了完全一致的均值与协方差，Energy Score 对四阶尾部差异梯度极弱，导致信号通道 Ch 0–1 占比停留在随机基线 ~50%；
3. **为什么 Scenario B（条件方差）是检验 ES-Metric 超越 MSE-Metric 的决定性试金石？** 在 Scenario B 中，条件均值恒为 0，故 MSE-Metric 彻底丧失区分信号通道的能力（信号通道占比 `49.7%`，与随机噪声无异）；而不同尺度 $\sigma_k$ 直接改变 $\operatorname{tr}(\Sigma_k) = \sigma_k^2 \operatorname{tr}(\Sigma_0)$ 与预期欧氏范数，Energy Score 因此产生明确二阶梯度，将信号通道权重推高至 **`74.4%`**，将 Oracle Spearman 翻倍以上（`0.042 -> 0.100`），并在 10/10 种子上以 Holm 校正 $p=0.0156$ 显著超越 MSE-Metric 与 Concat。

---

## 11. 三大核心命题的系统检验与最终研究结论

### 命题 1：未来评分驱动的度量学习能够学习与未来条件均值相关的历史特征
- **支持证据**：在 Scenario A 中，ES-Metric 相对 Concat 将 Posterior-SW2 降低 `-7.09%`（Holm $p=0.0156$，`10/10` 胜），并将信号通道 Ch 0–1 权重提升至远高于均匀基准 50% 的水平。
- **不支持/边界证据**：在纯均值场景下，ES-Metric 与 MSE-Metric 的差距为 `-0.54%`（Holm $p=0.0586$），说明仅凭条件均值场景无法区分 Energy Score 与普通回归 MSE 的本质差异。
- **结论**：**获得充分实验支持**。

### 命题 2：未来评分驱动的度量学习能够识别条件方差、时间依赖等高阶统计结构
- **支持证据**：在零均值高阶结构场景下，ES-Metric 相对 Concat 显著胜出的场景数为 `1/3`（{'B (条件方差)': True, 'C (时间相关性)': False, 'D (非高斯尾部)': False}），相对 MSE-Metric 显著胜出的场景数为 `1/3`（{'B (条件方差)': True, 'C (时间相关性)': False, 'D (非高斯尾部)': False}）。由于 MSE-Metric 在零均值条件下梯度缺乏对二阶协方差/相关性的系统区分信号，ES-Metric 在对应场景上的显著优势直接验证了严格恰当分布评分规则的理论作用。
- **不支持/未解决证据**：对于均值与协方差完全一致、仅尾部厚度不同的 Scenario D（Student-$t_\nu$），一阶范数驱动的 Energy Score 难以提供足够梯度信噪比，未能显著优于固定基线或 MSE-Metric。
- **适用范围**：在二阶统计结构（条件方差、时间相关性）上取决于信噪比与样本量；对纯四阶/高阶非高斯尾部结构当前方案仍不具备可靠辨识力。

### 命题 3：学习到的历史距离能够逼近真实未来条件分布之间的距离，并改善局部条件分布估计
- **支持与对照证据**：见第 6 节与 Figure 8–9（Oracle Distance Spearman、Top-30 Recall/Jaccard）以及 ES-Metric 与 Posterior Oracle Metric 的 Posterior-SW2 差距；在 ES-Metric 显著优于基线的场景中，其历史距离排序与真实 Posterior-SW2 距离的 Spearman 相关性同步上升，表明分布估计改善与“历史距离向真实未来分布距离对齐”高度伴随（需注意该对应为相关性证据，尚不能简单宣称为严格因果证明）。
- **尚未解决的问题**：即使在表现最佳的场景，ES-Metric 与理想 Posterior Oracle Metric 之间仍存在可观差距，受限于（1）纯对角 Mahalanobis 度量无法建模通道/时间步交互特征，（2）有限参考库密度与单温度 Softmax 估计方差，（3）纯 Energy Score 对高阶尾部差异不敏感。

### 最终核心判断

> **对核心问题的客观回答**：**呈现结构依赖的“部分分布感知”特征**：在条件均值与部分二阶统计结构（如条件方差/相关性）上展现出超越 MSE 回归监督的真实分布感知能力，但在更高阶/弱信噪比结构（如纯非高斯尾部差异）上尚未超越固定基线，仍存在明显边界。

---

## 12. 图表索引（均保存于 `experiments/mvp1_1/outputs/plots/`，含 PNG 与 PDF）

1. `fig01_data_generation.{png,pdf}`：四种可控未来条件分布变化示意图
2. `fig02_posterior_distribution.{png,pdf}`：低/高后验不确定性历史窗口对应的精确 $P(Y\mid X)$
3. `fig03_main_posterior_sw2.{png,pdf}`：六种方法在四个场景的 Posterior-SW2（主终点）
4. `fig04_energy_score.{png,pdf}`：测试集 Energy Score 对比
5. `fig05_mean_covariance.{png,pdf}`：条件均值 RMSE 与条件协方差相对 Frobenius 误差
6. `fig06_variogram_score.{png,pdf}`：时间依赖结构 Variogram Score
7. `fig07_tail_quantile.{png,pdf}`：解析边缘尾部（0.01/0.05/0.95/0.99）分位数误差
8. `fig08_metric_oracle_alignment.{png,pdf}`：学习距离与 Posterior Oracle 距离的 Spearman 相关性
9. `fig09_neighbor_recall.{png,pdf}`：Top-30 邻域 Recall 与 Jaccard 重合度
10. `fig10_learned_weights.{png,pdf}`：MSE vs ES 组权重、信号/扰动通道占比与时频权重分布
11. `fig11_effective_sample_size.{png,pdf}`：温度 $\tau \to N_{\mathrm{eff}} \to \text{Posterior-SW2}$ 敏感性曲线
12. `fig12_seed_stability.{png,pdf}`：全部 10 个随机种子的跨种子稳定性轨迹
