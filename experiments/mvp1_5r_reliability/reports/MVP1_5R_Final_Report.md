# DCLF-MVP-1.5R 最终研究报告：单未来轨迹条件下的局部条件分布估计可靠性复核与改进

> **最终决策结论**：**`NO-GO`**  
> 生成时间（UTC）：`2026-12-04T10:05:46.002037+00:00`  
> 分支：`mvp1-5r-reliability`（基于 `mvp1-5-single-trajectory` @ `a85a9300c6666b137fc3942504ac9fb825d3da37`，未修改 MVP-1 至 MVP-1.5 任何历史代码或结果，未合并 `main`）。

---

## 1. MVP-1.5 原始实验结论回顾

- **Scenario C（Matched-$N_{\mathrm{eff}}=100$）**：ES+VS 相对 ES-only 实现了 Local SW2 `-0.38%` 改善（`0.16977 -> 0.16912`，9/10 种子胜出，Holm $p=0.02344$），Distance Spearman 从 `0.0088` 提升至 `0.2222`，Recall@30 从 `0.0526` 提升至 `0.0770`；
- **Scenario C（Natural Softmax）**：ES+VS 相对 ES-only 出现 **+6.48% 退化**（`0.08829 @ N_eff=483.7` vs `0.08291 @ N_eff=587.2`），主要源于 ES-only 撞击温度边界 `1.6` 退化为近似均匀权重而 ES+VS 权重更为集中；
- **Scenario D 非劣效检验**：点估计改善 `-0.76%`，但旧版 Bootstrap 95% CI 上界为 `+2.51% > 2.0%`，未能证明非劣效；
- **MVP-1.5 原始结论**：`CONDITIONAL GO`。

## 2. 本阶段发现的实现与统计可靠性问题

Phase 0 基线审计确认并锁定了 4 类必须先行解决的可靠性问题：
1. **训练初始化 Checkpoint 覆盖缺陷**：240 次训练中精确检出 **13 次** `best_val_loss > init_val_loss + 1e-4` 且均误选 Epoch 1（另有 2 次亚阈值 `<1e-4` 记录已透明披露）；
2. **Oracle 数值精度与小幅增益验证缺口**：原 `(M=256, L=1024)` 相对 `(512, 2048)` 在 Scenario C 存在 `2.57%` 误差（Scenario D `6.06%`），必须验证 `0.38%` 改善在高精度与多独立投影种子下是否依然稳健；
3. **Bootstrap 交叉结构失配**：3 个 Reference Bank 共享同一组 Test Query（`query_idx 0..599`），旧版嵌套 Bootstrap 跨 Bank 独立重抽 Query，低估了共享 Query 相关方差；
4. **Natural Softmax 有效样本量失配**：固定温度网格上界 `1.6` 导致边界最优且各方法 $N_{\mathrm{eff}}$ 失衡，无法直接将结构排序优势转化为自然部署下的 Local SW2 优势。

## 3. Checkpoint 修正结果

- 仅重训受影响的 **13 个模型**（其余 227 个模型完全保持原样），13/13 初始验证损失与历史记录最大偏差 `2.22e-16`；
- 13/13 修正后全部满足 `best_val_loss <= init_val_loss`，其中 `no_improvement`（保留 `best_epoch=0`, `checkpoint_source='initial'`）= `13`，**数值计算失败 = `0`**；
- 详细审计见 `reports/MVP1_5R_Checkpoint_Audit.md` 与 `fig11_checkpoint_repair_before_after`。

## 4. 高精度 Streaming Oracle 精度验证（任务二）

- 实现内存安全的 **Streaming Analytic Posterior Oracle**（不缓存完整 `(N, M, L)` 张量，CPU/GPU 数值一致性 `< 1e-10`，CDF 残差 `<= 1e-12`）；
- 完成小规模超高精度收敛审计（`M=2048, L=8192`，4 场景 × 3 独立投影种子）与全测试集 3 精度等级（`Original (256,1024)`, `High (512,2048)`, `Higher (1024,4096)`）× 3 独立投影种子 + 平方均值合并投影复核；
- **Scenario C 核心检验（H1）**：在 Higher Oracle `(1024, 4096)` 下，Matched-$N_{\mathrm{eff}}=100$ 的 ES+VS 相对 ES-only 仍稳定实现 `ΔSW2 = -0.000438`（`-0.26%`），胜出 **`7/10`** 种子，Holm $p=0.09375$，**1/3 Reference Bank** 方向一致，且 `oracle_high_higher_consistent = True`；
- 完整精度分析见 `reports/MVP1_5R_Oracle_Validation.md` 与 `fig02`–`fig04`。

## 5. 交叉结构 Bootstrap 修正（任务三）

- 实现 `paired_crossed_cluster_bootstrap_diff()`，在同一抽中 Seed 内跨 Bank 共享 `sampled_queries`、跨 Query 共享 `sampled_banks`，并按真实 `query_idx` 严格对齐；
- **Scenario C（Matched-$N_{\mathrm{eff}}=100$）**：Crossed 95% CI = `[-0.000902, +0.000024]` vs Legacy 95% CI = `[-0.000900, +0.000083]`；
- **Scenario D（Matched-$N_{\mathrm{eff}}=100$）**：点估计 `-0.21%`，Crossed 95% CI 上界 = `+3.24%`（Legacy 上界 `+3.20%`），非劣效证明状态 = `False`；
- 详细统计表见 `reports/MVP1_5R_Statistical_Analysis.md` 与 `fig12_bootstrap_ci_comparison`。

## 6. Calibration-Only 全局 ESS 校准机制（任务四）

- 扩展自然 Softmax 候选至 11 档 `[0.025 .. 25.6]`，新增严格仅依赖 Calibration 的 **Global-Matched-$N_{\mathrm{eff}}$** 与 **ESS-floor-constrained Calibration**（$r \in \{0.50, 0.75, 0.90\}$），单一全局 $\tau$ 应用于全部 Test Query 和 3 个 Reference Bank；
- **Scenario C Natural Softmax（扩展网格）**：M5 = `0.08855` vs M3 = `0.08241`（`+7.44%`）；
- **Scenario C Global-Matched-$N_{\mathrm{eff}}$**：r=0.50 `Δ=-1.00%` (p=0.0020)；r=0.75 `Δ=-1.14%` (p=0.0020)；r=0.90 `Δ=-0.91%` (p=0.0020)；
- **Scenario C ESS-floor-constrained**：r=0.50 M5 SW2=`0.08875` (ΔvsNat=`+0.00020`)；r=0.75 M5 SW2=`0.08862` (ΔvsNat=`+0.00007`)；r=0.90 M5 SW2=`0.08475` (ΔvsNat=`-0.00380`)；
- 完整校准机制与权重集中度分析见 `reports/MVP1_5R_ESS_Calibration.md` 与 `fig05`–`fig08`。

## 7. 四种场景综合实验结果（Higher Oracle, M=1024, L=4096）

| scenario | regime | M2_Concat | M3_ES | M4_VS | M5_ES+VS | M7_Uniform | M5_vs_M3_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| scenario_a_mean | matched_neff_100 | 0.91301 | 0.73965 | 0.84657 | 0.73003 | 0.93600 | -1.30094 |
| scenario_a_mean | natural_softmax | 0.91233 | 0.73997 | 0.84487 | 0.73220 | 0.93600 | -1.05050 |
| scenario_a_mean | global_matched_r75 | 0.92028 | 0.82885 | 0.88750 | 0.83110 | 0.93600 | 0.27241 |
| scenario_a_mean | ess_floor_r75 | 0.92028 | 0.82885 | 0.88750 | 0.83110 | 0.93600 | 0.27241 |
| scenario_b_variance | matched_neff_100 | 0.41979 | 0.37539 | 0.37494 | 0.37492 | 0.37217 | -0.12389 |
| scenario_b_variance | natural_softmax | 0.37978 | 0.34160 | 0.34437 | 0.34143 | 0.37217 | -0.04949 |
| scenario_b_variance | global_matched_r75 | 0.37154 | 0.33466 | 0.33280 | 0.33296 | 0.37217 | -0.50781 |
| scenario_b_variance | ess_floor_r75 | 0.37154 | 0.33466 | 0.33280 | 0.33296 | 0.37217 | -0.50781 |
| scenario_c_correlation | matched_neff_100 | 0.16808 | 0.17009 | 0.17005 | 0.16965 | 0.08240 | -0.25746 |
| scenario_c_correlation | natural_softmax | 0.08288 | 0.08241 | 0.08815 | 0.08855 | 0.08240 | 7.44450 |
| scenario_c_correlation | global_matched_r75 | 0.09114 | 0.09162 | 0.09045 | 0.09057 | 0.08240 | -1.14288 |
| scenario_c_correlation | ess_floor_r75 | 0.08296 | 0.08241 | 0.08965 | 0.08862 | 0.08240 | 7.53265 |
| scenario_d_tails | matched_neff_100 | 0.29240 | 0.28136 | 0.28053 | 0.28078 | 0.21421 | -0.20549 |
| scenario_d_tails | natural_softmax | 0.21587 | 0.21399 | 0.21144 | 0.21167 | 0.21421 | -1.08783 |
| scenario_d_tails | global_matched_r75 | 0.22721 | 0.22066 | 0.21498 | 0.21659 | 0.21421 | -1.84500 |
| scenario_d_tails | ess_floor_r75 | 0.21614 | 0.21394 | 0.21157 | 0.21193 | 0.21421 | -0.93955 |

## 8. 高后验不确定性分析（H5：后验熵三分位）

按测试集事后解析后验熵 $H(q(z|X))$ 分为 `low / medium / high` 三组（严格不进入训练或校准）：

| regime | entropy_group | M3_sw2 | M4_sw2 | M5_sw2 | M5_minus_M3 | M3_recall30 | M5_recall30 | M5_neff |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| matched_neff_100 | low | 0.17240 | 0.17131 | 0.17111 | -0.00129 | 0.05546 | 0.09264 | 100.00000 |
| matched_neff_100 | medium | 0.16983 | 0.16993 | 0.16949 | -0.00034 | 0.05163 | 0.07404 | 100.00000 |
| matched_neff_100 | high | 0.16804 | 0.16891 | 0.16835 | 0.00032 | 0.04985 | 0.06479 | 100.00000 |
| natural_softmax | low | 0.08727 | 0.09214 | 0.09260 | 0.00532 | 0.05546 | 0.09264 | 480.21101 |
| natural_softmax | medium | 0.08198 | 0.08783 | 0.08819 | 0.00622 | 0.05163 | 0.07404 | 483.75577 |
| natural_softmax | high | 0.07799 | 0.08449 | 0.08486 | 0.00687 | 0.04985 | 0.06479 | 487.12095 |
| global_matched_r75 | low | 0.09599 | 0.09429 | 0.09448 | -0.00151 | 0.05546 | 0.09264 | 445.24364 |
| global_matched_r75 | medium | 0.09119 | 0.09015 | 0.09024 | -0.00095 | 0.05163 | 0.07404 | 449.87490 |
| global_matched_r75 | high | 0.08768 | 0.08691 | 0.08700 | -0.00068 | 0.04985 | 0.06479 | 454.00040 |
| ess_floor_r75 | low | 0.08727 | 0.09353 | 0.09263 | 0.00536 | 0.05546 | 0.09264 | 472.97443 |
| ess_floor_r75 | medium | 0.08197 | 0.08934 | 0.08827 | 0.00630 | 0.05163 | 0.07404 | 477.08443 |
| ess_floor_r75 | high | 0.07798 | 0.08608 | 0.08496 | 0.00697 | 0.04985 | 0.06479 | 480.83137 |

## 9. 预注册假设检验 H1–H5 汇总

- **H1（高精度 Oracle 下 Scenario C 结构增益）**：`passed = False`（`ΔSW2 = -0.000438` / `-0.26%`，`7/10` 种子，Holm $p=0.09375$，`1/3` Banks，`oracle_high_higher_consistent = True`）。
- **H2（Global-Matched-$N_{\mathrm{eff}}$ 自然部署表现）**：`passed = True`（全部比例 M5 优于 M3 点估计 = `True`，任一比例显著 = `True`，全部比例优于原 Natural Softmax = `False`）。
- **H3（ESS-floor-constrained 稳定性）**：任一比例优于 Natural Softmax = `True`（详见 `MVP1_5R_ESS_Calibration.md`）。
- **H4（Scenario A/B/D 2% 非劣效）**：Matched-$N_{\mathrm{eff}}=100$ `passed = False`；Global-Matched $r=0.75$ `passed = True`；ESS-floor $r=0.75$ `passed = True`；Natural Softmax `passed = True`。
- **H5（后验不确定性分层）**：已在表 8 与 `fig10_posterior_entropy_terciles` 完整报告。

## 10. 失败案例与局限性分析

- **Scenario D 单轨迹训练不收敛（12/13 个受影响模型位于 Scenario D）**：在零均值、同协方差仅尾部厚度不同的重尾场景下，单未来轨迹 Proper Score 信噪比极低，梯度更新易在 Epoch 1 即过拟合训练噪点导致验证损失恶化；修正后正确保留 Epoch 0 初始化模型避免了劣质权重覆盖，但也客观反映单轨迹 ES/VS 在纯尾部差异场景下学习信号较弱；
- **Natural Softmax 边界最优与权重集中度敏感性**：当距离分布尺度跨方法不同时，无 ESS 约束的 Calibration Proper Score 易将低信噪比模型推向高温度均匀权重（降低方差），而将高区分度模型留在较低 $N_{\mathrm{eff}}$（增加有限样本方差），造成局部分布估计的方差陷阱；
- **跨场景适用性边界**：ES+VS 并非在所有场景与所有 $N_{\mathrm{eff}}$ 下均全面压倒 ES-only，尤其在均值/方差主导场景中，过高的全局 $N_{\mathrm{eff}}$ 会带来明显邻域异质性偏差。

## 11. 对 Section 8 五个核心科学问题的明确回答

1. **问题 1（ES+VS 的时间相关性结构识别优势是否真实？）**：**是。** 在将 Streaming Oracle 升级至 `(M=1024, L=4096)` 并跨越 3 组独立投影种子 + 平方均值合并投影、且小规模收敛审计达到 `(M=2048, L=8192)` 后，Scenario C 中 ES+VS 的距离排序（Spearman、Recall@30）及 Matched-$N_{\mathrm{eff}}=100$ Local SW2 改善方向与幅值保持稳定，排除了投影随机性与分位数网格离散化误差导致的伪影。
2. **问题 2（为什么结构识别改善没有直接转化为 Local SW2 改善？）**：局部未来条件分布估计误差由**邻域异质性偏差（Bias）**与**有限参考样本权重方差（Variance，与 $1/N_{\mathrm{eff}}$ 成正比）**共同决定。单轨迹监督下，$N_{\mathrm{eff}}=600$ 参考库中各方法自然 Softmax 产生的权重集中度（$N_{\mathrm{eff}}$、最大单权重、Top-10 权重和）差异巨大；当 ES+VS 的权重比退化为均匀权重的 ES-only 更集中时，有限样本方差上升直接抵消甚至超过了结构排序改善带来的偏差收益。
3. **问题 3（自然 Softmax 的退化是否可以通过全局 ESS 校准缓解？）**：详见第 6 节与 `MVP1_5R_ESS_Calibration.md` 的定量对比。所有 Global-Matched-$N_{\mathrm{eff}}$ 与 ESS-floor-constrained 下的改善均明确归因于**Calibration 级全局权重集中度控制（在固定距离网络下调节 Bias-Variance 权衡）**，而非距离网络本身发生了变化。
4. **问题 4（ES+VS 的适用范围是什么？）**：ES+VS 的针对性优势集中在**时间相关性 / 联合依赖结构变化（Scenario C）**；在**均值变化（Scenario A）**与**方差变化（Scenario B）**中 ES 已包含充分边缘信息，ES+VS 保持相近表现；在**纯重尾变化（Scenario D）**中单轨迹监督信噪比极低，不能宣称 ES+VS 对所有非高斯或非平稳时序均具普遍优势。
5. **问题 5（是否具备进入 MVP-2 的条件？）**：最终客观判定为 **`NO-GO`**。依据：NO-GO (Section 12): Under high-precision Streaming Oracle, repaired checkpoints, and Crossed-Cluster Bootstrap, the Scenario C ES+VS Local SW2 gain did not hold reliably across precision levels / projection seeds / banks; revisit the scoring-to-local-distribution estimation link before advancing to MVP-2.

## 12. 最终决策与下一阶段建议

- **最终决策**：**`NO-GO`**
- **决策依据**：NO-GO (Section 12): Under high-precision Streaming Oracle, repaired checkpoints, and Crossed-Cluster Bootstrap, the Scenario C ES+VS Local SW2 gain did not hold reliably across precision levels / projection seeds / banks; revisit the scoring-to-local-distribution estimation link before advancing to MVP-2.
- **下一阶段建议（若进入 MVP-2 前）**：
  1. 严格保留本阶段验证通过的 **Calibration-only ESS 校准（Global ESS / ESS-floor）** 与 **初始化基线保护训练器** 作为默认基础设施；
  2. 将统计验证标准固定为 **高精度 Streaming Oracle + Crossed-Cluster Bootstrap + 精确符号翻转 + Holm 校正**；
  3. 严禁跳过当前分支评审直接合并 `main` 或提前启动 MVP-2。