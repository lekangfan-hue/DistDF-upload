# DCLF-MVP1.2 核心科学结论

> 本文所有结论严格基于零 Monte Carlo 噪声的解析 Posterior Oracle (`float64`, `M=128, L=512`) 重新评价结果，严格区分统计相关性与机制因果性，并将可学习方法与未学习基线（`Concat`、`Euclidean`）同步对比，避免将对照模型退化误判为目标模型进步。

## 1. MVP-1.1 的 C 场景（时间相关性）没有提升，是否是 Oracle 精度不足导致？

- **Oracle 测量噪声确已彻底消除**：在解析 Oracle 下，场景 C 的异类/同类距离比达到 `1.80x`，且未学习基线 `Euclidean` 的 Spearman 从 MVP-1.1（MC Oracle）的 `0.0307` 跃升至 **`0.0769`**（提升 2.5 倍）。这证实 MVP-1.1 的 MC 噪声确实严重衰减了排序相关性测量。
- **重评价真实表现**：在消除 Oracle 噪声后，各方法 Distance Spearman 为：`Euclidean=0.0769` > `ES-Metric=0.0554` ≈ `Concat=0.0544` > `MSE-Metric=0.0432`。
  - `ES-Metric vs Concat`：Distance Spearman 差值 `+0.0010`（无统计显著差异 (raw p=0.6035, Holm p=0.6680, 4/10 seeds)），Recall@30 差值 `-0.0016`（无统计显著差异 (raw p=0.0508, Holm p=0.1016, 2/10 seeds)），Local SW2 仅微小下降 `-0.0003`（`-0.41%`，且受限于有限样本方差，连 `Posterior Oracle*` 也仅达 `0.0795`）。
  - `ES-Metric vs MSE-Metric`：Local SW2 差值 `-0.0001`（无统计显著差异 (raw p=0.4922, Holm p=0.8008, 3/10 seeds)）。虽然 `ES-Metric` 的 Spearman 高于 `MSE-Metric`（`+0.0122`, Holm p=`0.0234`），但**关键原因在于 `MSE-Metric` 在零均值纯相关性数据上追逐噪声、相对 `Concat` 显著退化了 `-0.0113`（`-20.7%`, Holm p=`0.0469`）**，而非 `ES-Metric` 学到了时间相关性结构（`ES-Metric` 既未显著超越 `Concat`，也显著弱于纯时域 `Euclidean`）。
- **明确回答**：**不是由 Oracle 精度不足导致**。解析 Oracle 清晰揭示了双重根本瓶颈：(1) 一阶欧氏 Energy Score 对零均值同边缘方差 AR(1) 相关性差异的训练梯度过弱，未能推动度量超越初始 `Concat` 或 `Euclidean`；(2) 在参考库规模 $N=600$ 下，加权经验分布的有限样本估计方差（`~0.08`）大于纯相关性分布差异（`~0.0445`），导致连 `Posterior Oracle*` 都不得不选择 $N_{\text{eff}}\approx 595$。

## 2. MVP-1.1 的 D 场景（非高斯尾部）没有提升，是否是 Oracle 精度不足导致？

- **Oracle 测量噪声确已彻底消除**：采用协方差标准化 Student-$t$ 解析投影与 $L=512$ 网格后，场景 D 异类/同类距离比达 `1.81x`，未学习基线 `Euclidean` 的 Spearman 从 MVP-1.1 的 `0.0184` 跃升至 **`0.0681`**（提升 3.7 倍）。
- **重评价真实表现**：各方法 Distance Spearman 为：`Euclidean=0.0681` > `Concat=0.0482` ≥ `ES-Metric=0.0450` > `MSE-Metric=0.0277`。
  - `ES-Metric vs Concat`：Distance Spearman 差值 `-0.0032`（无统计显著差异 (raw p=0.2930, Holm p=0.6680, 3/10 seeds)），Recall@30 差值 `+0.0002`（无统计显著差异 (raw p=0.8398, Holm p=0.8398, 5/10 seeds)），Local SW2 差值 `-0.0090`（名义显著但未过 Holm 校正 (raw p=0.0312, Holm p=0.1250, 8/10 seeds)）。
  - `ES-Metric vs MSE-Metric`：Local SW2 差值 `+0.0125`（无统计显著差异 (raw p=0.2324, Holm p=0.6973, 3/10 seeds)）。与场景 C 相同，`ES` 的 Spearman 高于 `MSE`（`+0.0173`）完全是因为 **`MSE-Metric` 在重尾噪声下严重过拟合、相对 `Concat` 退化了 `-0.0206`（`-42.6%`, 0/10 seeds, Holm p=`0.0234`）**，而非 `ES-Metric` 学会了尾部结构。
- **明确回答**：**不是由 Oracle 精度不足导致**。在零均值、同协方差的 Student-$t$ 场景中，标准 Energy Score 对高阶尾部形态的梯度信噪比不足以学到超越 `Concat`/`Euclidean` 的距离结构，且重尾极值在个别种子（如 `2036`、`2042`）引入了较大的有限样本 SW2 方差。

## 3. ES-Metric 是否真正改善了历史距离与未来条件分布距离的一致性？

必须严格按分布结构类型区分回答，且必须同时对比 `Concat`（学习起点）与 `MSE-Metric`：
- **A (Mean)**：ES vs Concat Spearman `+0.0661` (统计显著改善 (Holm p=0.0234, 10/10 seeds))，Recall@30 `+0.0175` (统计显著改善 (Holm p=0.0234, 10/10 seeds))；ES vs MSE Spearman `+0.0057` (统计显著改善 (Holm p=0.0234, 9/10 seeds))，Recall@30 `+0.0027` (统计显著改善 (Holm p=0.0234, 10/10 seeds))。
- **B (Variance)**：ES vs Concat Spearman `+0.0579` (统计显著改善 (Holm p=0.0234, 10/10 seeds))，Recall@30 `+0.0108` (统计显著改善 (Holm p=0.0234, 10/10 seeds))；ES vs MSE Spearman `+0.0611` (统计显著改善 (Holm p=0.0234, 10/10 seeds))，Recall@30 `+0.0137` (统计显著改善 (Holm p=0.0234, 10/10 seeds))。
- **C (Correlation)**：ES vs Concat Spearman `+0.0010` (无统计显著差异 (raw p=0.6035, Holm p=0.6680, 4/10 seeds))，Recall@30 `-0.0016` (无统计显著差异 (raw p=0.0508, Holm p=0.1016, 2/10 seeds))；ES vs MSE Spearman `+0.0122` (统计显著改善 (Holm p=0.0234, 10/10 seeds))，Recall@30 `+0.0040` (统计显著改善 (Holm p=0.0234, 10/10 seeds))。
- **D (Tails)**：ES vs Concat Spearman `-0.0032` (无统计显著差异 (raw p=0.2930, Holm p=0.6680, 3/10 seeds))，Recall@30 `+0.0002` (无统计显著差异 (raw p=0.8398, Holm p=0.8398, 5/10 seeds))；ES vs MSE Spearman `+0.0173` (统计显著改善 (Holm p=0.0234, 9/10 seeds))，Recall@30 `+0.0042` (统计显著改善 (Holm p=0.0469, 8/10 seeds))。
- **小结**：**在场景 A（条件均值）与场景 B（条件方差）中确实显著改善了距离一致性**（Spearman 相对 `Concat` 分别翻倍 `+105.9%` 与 `+119.0%`，10/10 seeds）；**在场景 C（时间相关性）与场景 D（非高斯尾部）中并未超越 `Concat` 或 `Euclidean`**。

## 4. ES-Metric 的方差场景（场景 B）优势是否仍然成立？

- **Val-Selected $\tau$ Local SW2**：`ES - MSE = -0.0115` (`-3.13%`, 统计显著改善 (Holm p=0.0234, 10/10 seeds))；`ES - Concat = -0.0129` (`-3.49%`, 统计显著改善 (Holm p=0.0234, 10/10 seeds))。
- **距离排序一致性**：`ES - MSE` Spearman = `+0.0611` (`+134.6%`, 统计显著改善 (Holm p=0.0234, 10/10 seeds))，Recall@30 = `+0.0137` (`+22.2%`, 统计显著改善 (Holm p=0.0234, 10/10 seeds))。
- **Matched-$N_{\text{eff}}$ 诊断控制**：在固定 $N_{\text{eff}}=100$ 下 `ES - MSE = -0.0321` (`-7.62%`, raw sign-flip p=`0.0020`, `10/10` seeds)；在固定 $N_{\text{eff}}=300$ 下 `ES - MSE = -0.0193` (`-5.14%`, raw sign-flip p=`0.0020`, `10/10` seeds)。
- **明确回答**：**完全成立，且在零 MC 噪声解析 Oracle 和 Matched-$N_{\text{eff}}$ 控制下证据更加坚实**。当所有方法强制匹配相同的有效邻域样本量时，ES-Metric 对 MSE-Metric 的 SW2 优势反而从 `-3.13%` 扩大至 `-7.62%`（10/10 seeds），直接排除了“优势仅来源于 $\tau$ 选择或 $N_{\text{eff}}$ 差异”的混淆解释。

## 5. MSE-Metric 是否已经能够解释大部分性能提升？

- **在条件均值变化场景（A）**：`MSE - Concat` Local SW2 = `-0.0555`（统计显著改善 (Holm p=0.0234, 10/10 seeds)），占 `ES - Concat` 总改善（`-0.0607`）的 **`91.4%`**。不过在消除 MC 噪声后，解析 Oracle 检出了 `ES-Metric` 相对 `MSE-Metric` 存在微小但稳健的额外优势：`Local SW2 -0.0052`（统计显著改善 (Holm p=0.0352, 9/10 seeds)），`Spearman +0.0057`（统计显著改善 (Holm p=0.0234, 9/10 seeds)），Matched-$N_{\text{eff}}=100$ 下 `-0.0029`（9/10 seeds）。总体而言，**均值场景下 MSE 已解释约九成增益**。
- **在条件方差变化场景（B）**：**MSE-Metric 完全不能解释性能提升**。由于各状态条件均值恒为零，MSE 监督不仅无法提升排序（Spearman `0.0454` 略低于 Concat `0.0487`，Recall@30 显著低于 Concat），反而由 `ES-Metric` 独立贡献了全部距离对齐与局部 SW2 改善。
- **在时间相关性（C）与非高斯尾部（D）场景**：MSE-Metric 不仅无效，还因在零均值/重尾目标上过拟合而显著破坏距离排序（相对 Concat 退化 `-20.7%` 与 `-42.6%`）；ES-Metric 虽避免了严重退化，但同样未能学出有效增益。

## 6. 证据清单：已支持 vs 尚未支持

### 已获得充分实验支持的能力
1. **条件均值结构识别（场景 A）**：MSE-Metric 与 ES-Metric 均显著提升距离排序一致性（Spearman 翻倍）与局部条件分布估计精度（10/10 seeds, Holm p<0.05），且解析 Oracle 下 ES-Metric 相对 MSE-Metric 具有微小但显著的额外优势（9–10/10 seeds）。
2. **条件方差/尺度结构识别（场景 B）**：ES-Metric 在零均值纯异方差场景下全面且显著地超越 MSE-Metric 与所有固定距离（SW2 `-3.13%`、Spearman `+134.6%`、Recall@30 `+22.2%`、Matched-$N_{\text{eff}}=100$ 下 SW2 `-7.62%`，全部 10/10 seeds 胜出且通过 Holm 校正）。
3. **零 MC 噪声解析 Oracle 诊断能力**：`float64` 解析 Oracle 彻底消除了 MVP-1.1 的估计噪声，将 C、D 场景的可测基线排序相关性提升 2.5–3.7 倍，使“评估精度瓶颈”与“方法学习瓶颈”得以严格解耦。

### 尚未获得实验支持的能力
1. **时间自相关结构识别（场景 C）**：ES-Metric 未能在排序一致性或 Recall 上超越未学习 `Concat`（Holm p=0.668）或纯时域 `Euclidean`（`0.0554 < 0.0769`），且在 Local SW2 上与 MSE-Metric 无显著差异（Holm p=0.801）。
2. **非高斯重尾结构识别（场景 D）**：ES-Metric 未能超越 `Concat`（Spearman `0.0450 < 0.0482`, Holm p=0.668）或 `Euclidean`（`0.0681`），Local SW2 与 MSE-Metric 及 Concat 均无 Holm 显著优势。
3. **完整未来条件分布感知**：当前数据不支持“现有 DCLF/ES-Metric 已能捕获任意高阶条件分布结构”的结论。

## 7. 最终科学判断

**核心问题：当前 DCLF 是否已经从未来评分驱动的监督式特征加权，发展为具有未来条件分布感知能力的上下文度量学习方法？**

**基于高精度解析 Oracle 重新验证数据的明确判断：DCLF 已跨越“纯一阶条件均值监督式特征加权”的边界，具备了可复现的“一阶均值 + 二阶尺度（条件方差）”部分条件分布感知能力；但尚未发展为“完整未来条件分布感知”的上下文度量学习方法。**

- **超越一阶监督加权的实证依据**：在条件均值恒为零的场景 B 中，一阶 MSE 监督彻底失效，而基于严格真评分规则（Energy Score）的 ES-Metric 在 10/10 个种子上显著提升了与真实未来条件分布距离的 Spearman（`+134.6%`）、Recall@30（`+22.2%`）并显著降低了局部条件分布 SW2（Val-selected `-3.13%`，Matched-$N_{\text{eff}}=100$ 下 `-7.62%`）。这证明 DCLF 的学习机制确实利用了超出条件均值之外的二阶分布尺度信息。
- **尚未达到完整分布感知的实证边界**：在排除 MVP-1.1 MC Oracle 噪声之后，场景 C（时间自相关结构）与场景 D（同协方差非高斯尾部）中 ES-Metric 均未能超越未学习基线（`Concat` 与 `Euclidean`）。这一负结果并非测量误差，而是当前评分规则（单尺度欧氏 Energy Score）与轻量对角特征加权度量族对高阶相关/尾部结构梯度灵敏度不足的直接反映。

## 8. 下一阶段最值得开展的实验方向

1. **面向时间相关性（场景 C）的结构敏感评分规则**：将可微 Variogram Score 或多尺度/频域 Energy Score 引入度量训练目标，直接提升零均值同边缘方差条件下对跨时间自相关矩阵的梯度信噪比，同时在评估端对比 $N_{\text{ref}}\in\{600, 2000\}$ 以量化有限样本方差阈值。
2. **面向非高斯尾部（场景 D）的尾部加权真评分规则**：测试 Tail-Weighted CRPS（twCRPS）、分位数投影 Energy Score 或调节核指数 $\beta\in(0,2)$，检验在保持严格真评分性质前提下能否为重尾差异提供稳定梯度，并加入稳健梯度裁剪防止 $\nu=3$ 极值主导。
3. **度量族与特征空间解耦消融（对角加权 vs 低秩 Mahalanobis）**：注意在 C、D 场景中纯时域 `Euclidean` 的 Spearman（`0.077`, `0.068`）均显著高于拼接了 STFT 的 `Concat`（`0.054`, `0.048`），说明当前对角加权下冗余频域维度稀释了有效信号；下一阶段应检验特征选择/稀疏正则与低秩协方差度量是否能释放高阶分布可辨识性。
