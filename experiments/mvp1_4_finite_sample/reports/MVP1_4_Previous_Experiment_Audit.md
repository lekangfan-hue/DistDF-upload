# DCLF-MVP-1.4 Phase 0：MVP-1.3 历史实验可靠性复核报告

- **生成时间 (UTC)**：2026-12-03T08:20:17.318553+00:00
- **当前 Git Commit**：`84d7919430851ce6c607a32456736d1c92476ad0`（分支 `main`）
- **MVP-1.3 最终 Commit**：`84d7919430851ce6c607a32456736d1c92476ad0`
- **工作区是否干净**：`False`
- **历史权重核验**：MVP-1.3 `.pt` 权重 `280/280`，MVP-1.1 `.npz` 权重 `80/80`
- **哈希存证**：共记录 `53` 个 MVP-1.3 配置、源代码、脚本、报告与统计表 SHA256（详见 `outputs/audit/mvp1_3_provenance_audit.json`）

## 1. 历史数据生成与维度一致性说明

- 历史窗口长度：`L = 64`，通道数 `C_X = 4`
- 未来窗口长度：`H = 32`，通道数 `C_Y = 4`（总维度 `D_Y = 128`）
- 潜在状态数：`K = 5`，等先验 `1/5`；数据划分：`Train=1200 / Ref=600 / Val=400 / Test=600`；随机种子：`2036–2045`。
- **严格衔接说明**：MVP-1.4 任务书 5.2 节提及历史窗口 32，但第 2 节明确要求“不修改历史数据生成机制、不修改 A/B/C/D 场景原始参数、保留 MVP-1.2 解析 Posterior Oracle”。与 MVP-1.3 一致，本阶段严格保留历史 `history_length=64` 与原划分以确保与 MVP-1.1/1.2/1.3 绝对可比。

## 2. Pair Sampling 审计与三种采样策略对照（Section 4.1）

### 2.1 代码核查结论
- 经核查 `experiments/mvp1_3_structure_scoring/scripts/run_metric_training.py`（L176–L191），MVP-1.3 确实使用了 **FCDM 目标距离中位数分层采样（`M2_fcdm_stratified`）** 构造所有学习型方法共享的训练/验证 pair 集。
- **M2 复现性抽检**（`scenario_a_mean`, seed=2036, `es_metric`）：原 val loss=`0.330161` (epoch 47)，复现=`0.330192` (epoch 56)，绝对差异=`3.08e-05`。

### 2.2 M0（Uniform）vs M1（ES-Stratified）vs M2（FCDM-Stratified）10-Seed 对比

- 在 4 场景 × 4 方法 × 2 对照（M0 vs M2、M1 vs M2）× 5 指标共 **160** 项配对置换检验中，Holm 校正显著项（`p_holm < 0.05`）：**0 / 160**。
- 跨所有场景与方法，采样策略变更引起的最大 Local SW2 均值变化为 **`0.00428`**，最大 Distance Spearman 均值变化为 **`0.00498`**。

| 场景 | 方法 | M0_uniform (Sp / SW2) | M1_es_strat (Sp / SW2) | M2_fcdm_strat (Sp / SW2) |
|---|---|---:|---:|---:|
| `scenario_a_mean` | `es_metric` | 0.6808 / 0.5078 | 0.6770 / 0.5098 | 0.6758 / 0.5107 |
| `scenario_a_mean` | `vs_metric` | 0.3360 / 0.6504 | 0.3316 / 0.6553 | 0.3319 / 0.6547 |
| `scenario_a_mean` | `tw_metric` | 0.6913 / 0.4988 | 0.6898 / 0.5013 | 0.6879 / 0.5018 |
| `scenario_a_mean` | `fcdm` | 0.6606 / 0.4945 | 0.6547 / 0.4980 | 0.6567 / 0.4974 |
| `scenario_b_variance` | `es_metric` | 0.5781 / 0.2662 | 0.5771 / 0.2666 | 0.5777 / 0.2663 |
| `scenario_b_variance` | `vs_metric` | 0.5779 / 0.2650 | 0.5767 / 0.2655 | 0.5770 / 0.2655 |
| `scenario_b_variance` | `tw_metric` | 0.5883 / 0.2636 | 0.5856 / 0.2632 | 0.5869 / 0.2629 |
| `scenario_b_variance` | `fcdm` | 0.5820 / 0.2649 | 0.5806 / 0.2650 | 0.5781 / 0.2653 |
| `scenario_c_correlation` | `es_metric` | 0.6271 / 0.0839 | 0.6252 / 0.0840 | 0.6267 / 0.0839 |
| `scenario_c_correlation` | `vs_metric` | 0.6276 / 0.0838 | 0.6278 / 0.0838 | 0.6266 / 0.0839 |
| `scenario_c_correlation` | `tw_metric` | 0.0073 / 0.0810 | 0.0097 / 0.0810 | 0.0096 / 0.0810 |
| `scenario_c_correlation` | `fcdm` | 0.6233 / 0.0819 | 0.6216 / 0.0820 | 0.6228 / 0.0820 |
| `scenario_d_tails` | `es_metric` | 0.5843 / 0.1725 | 0.5863 / 0.1739 | 0.5867 / 0.1734 |
| `scenario_d_tails` | `vs_metric` | 0.5808 / 0.1720 | 0.5796 / 0.1740 | 0.5805 / 0.1735 |
| `scenario_d_tails` | `tw_metric` | 0.5856 / 0.1717 | 0.5858 / 0.1741 | 0.5870 / 0.1740 |
| `scenario_d_tails` | `fcdm` | 0.5861 / 0.1714 | 0.5855 / 0.1740 | 0.5855 / 0.1736 |

### 2.3 FCDM vs ES-Metric 结论在不同采样策略下的稳健性

| 场景 | 采样策略 | 指标 | FCDM | ES-Metric | 差值 (FCDM−ES) | `p_raw` |
|---|---|---|---:|---:|---:|---:|
| `scenario_a_mean` | `M0_uniform` | `distance_spearman` | 0.6606 | 0.6808 | -0.0202 | 0.0020 |
| `scenario_a_mean` | `M0_uniform` | `local_sw2` | 0.4945 | 0.5078 | -0.0133 | 0.0078 |
| `scenario_a_mean` | `M1_es_stratified` | `distance_spearman` | 0.6547 | 0.6770 | -0.0224 | 0.0020 |
| `scenario_a_mean` | `M1_es_stratified` | `local_sw2` | 0.4980 | 0.5098 | -0.0118 | 0.0039 |
| `scenario_a_mean` | `M2_fcdm_stratified` | `distance_spearman` | 0.6567 | 0.6758 | -0.0191 | 0.0039 |
| `scenario_a_mean` | `M2_fcdm_stratified` | `local_sw2` | 0.4974 | 0.5107 | -0.0133 | 0.0039 |
| `scenario_b_variance` | `M0_uniform` | `distance_spearman` | 0.5820 | 0.5781 | +0.0039 | 0.0078 |
| `scenario_b_variance` | `M0_uniform` | `local_sw2` | 0.2649 | 0.2662 | -0.0012 | 0.0566 |
| `scenario_b_variance` | `M1_es_stratified` | `distance_spearman` | 0.5806 | 0.5771 | +0.0035 | 0.0664 |
| `scenario_b_variance` | `M1_es_stratified` | `local_sw2` | 0.2650 | 0.2666 | -0.0015 | 0.0059 |
| `scenario_b_variance` | `M2_fcdm_stratified` | `distance_spearman` | 0.5781 | 0.5777 | +0.0005 | 0.8770 |
| `scenario_b_variance` | `M2_fcdm_stratified` | `local_sw2` | 0.2653 | 0.2663 | -0.0010 | 0.0918 |
| `scenario_c_correlation` | `M0_uniform` | `distance_spearman` | 0.6233 | 0.6271 | -0.0038 | 0.0195 |
| `scenario_c_correlation` | `M0_uniform` | `local_sw2` | 0.0819 | 0.0839 | -0.0019 | 0.0020 |
| `scenario_c_correlation` | `M1_es_stratified` | `distance_spearman` | 0.6216 | 0.6252 | -0.0036 | 0.0176 |
| `scenario_c_correlation` | `M1_es_stratified` | `local_sw2` | 0.0820 | 0.0840 | -0.0020 | 0.0020 |
| `scenario_c_correlation` | `M2_fcdm_stratified` | `distance_spearman` | 0.6228 | 0.6267 | -0.0038 | 0.0273 |
| `scenario_c_correlation` | `M2_fcdm_stratified` | `local_sw2` | 0.0820 | 0.0839 | -0.0019 | 0.0020 |
| `scenario_d_tails` | `M0_uniform` | `distance_spearman` | 0.5861 | 0.5843 | +0.0018 | 0.2148 |
| `scenario_d_tails` | `M0_uniform` | `local_sw2` | 0.1714 | 0.1725 | -0.0011 | 0.4844 |
| `scenario_d_tails` | `M1_es_stratified` | `distance_spearman` | 0.5855 | 0.5863 | -0.0008 | 0.5254 |
| `scenario_d_tails` | `M1_es_stratified` | `local_sw2` | 0.1740 | 0.1739 | +0.0000 | 0.8887 |
| `scenario_d_tails` | `M2_fcdm_stratified` | `distance_spearman` | 0.5855 | 0.5867 | -0.0012 | 0.2422 |
| `scenario_d_tails` | `M2_fcdm_stratified` | `local_sw2` | 0.1736 | 0.1734 | +0.0002 | 0.6016 |

## 3. 扩展 Matched-ESS 审计（`N_eff in {300, 500, 550}`, Section 4.2）

- 参考库大小 `N_ref = 600`，所有目标 `N_eff in {300, 500, 550}` 全部可行：`True`；全量最大 ESS 绝对误差：`4.5475e-13`（预设容差 `<= 0.25`）。
- 关键背景：MVP-1.3 仅测试了 `N_eff in {100, 300}`，而 C、D 场景默认验证选出的 ESS 位于 `526–598` 区间，因此 `500` 与 `550` 直接覆盖了 C、D 的实际工作区。

| 场景 | 控制条件 | 方法 | 实际 ESS | 平均 tau | 95%质量邻域数 | Local SW2 | Local VS | Local TWCRPS |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `scenario_a_mean` | `default` | `euclidean` | 199.7 | 0.05 | 427.9 | 0.8372 | 0.0859 | 0.1734 |
| `scenario_a_mean` | `default` | `mse_metric` | 74.2 | 0.05 | 280.8 | 0.8013 | 0.0917 | 0.1578 |
| `scenario_a_mean` | `default` | `es_metric` | 174.0 | 0.2 | 300.8 | 0.5241 | 0.0494 | 0.0689 |
| `scenario_a_mean` | `default` | `vs_metric` | 152.6 | 0.19 | 272.7 | 0.6691 | 0.0359 | 0.1079 |
| `scenario_a_mean` | `default` | `tw_metric` | 159.3 | 0.19 | 280.9 | 0.5158 | 0.0494 | 0.0669 |
| `scenario_a_mean` | `default` | `fcdm` | 160.7 | 0.2 | 304.2 | 0.5130 | 0.0376 | 0.0649 |
| `scenario_a_mean` | `default` | `posterior_oracle` | 106.7 | 0.2 | 218.8 | 0.2893 | 0.0205 | 0.0211 |
| `scenario_a_mean` | `matched_300` | `euclidean` | 300.0 | 0.06393 | 472.2 | 0.8422 | 0.0863 | 0.1758 |
| `scenario_a_mean` | `matched_300` | `mse_metric` | 300.0 | 0.1005 | 460.1 | 0.8197 | 0.0863 | 0.1657 |
| `scenario_a_mean` | `matched_300` | `es_metric` | 300.0 | 0.3411 | 425.9 | 0.6269 | 0.0622 | 0.0986 |
| `scenario_a_mean` | `matched_300` | `vs_metric` | 300.0 | 0.3568 | 430.8 | 0.7446 | 0.0470 | 0.1334 |
| `scenario_a_mean` | `matched_300` | `tw_metric` | 300.0 | 0.3462 | 425.6 | 0.6216 | 0.0614 | 0.0968 |
| `scenario_a_mean` | `matched_300` | `fcdm` | 300.0 | 0.3484 | 441.2 | 0.6281 | 0.0520 | 0.0975 |
| `scenario_a_mean` | `matched_300` | `posterior_oracle` | 300.0 | 0.4796 | 437.5 | 0.5067 | 0.0447 | 0.0667 |
| `scenario_a_mean` | `matched_500` | `euclidean` | 500.0 | 0.1265 | 533.1 | 0.8567 | 0.0893 | 0.1826 |
| `scenario_a_mean` | `matched_500` | `mse_metric` | 500.0 | 0.207 | 529.5 | 0.8460 | 0.0894 | 0.1775 |
| `scenario_a_mean` | `matched_500` | `es_metric` | 500.0 | 0.7916 | 523.4 | 0.7391 | 0.0772 | 0.1375 |
| `scenario_a_mean` | `matched_500` | `vs_metric` | 500.0 | 0.8205 | 526.6 | 0.8073 | 0.0660 | 0.1603 |
| `scenario_a_mean` | `matched_500` | `tw_metric` | 500.0 | 0.8043 | 523.5 | 0.7365 | 0.0767 | 0.1366 |
| `scenario_a_mean` | `matched_500` | `fcdm` | 500.0 | 0.775 | 526.1 | 0.7416 | 0.0707 | 0.1377 |
| `scenario_a_mean` | `matched_500` | `posterior_oracle` | 500.0 | 1.059 | 526.0 | 0.6820 | 0.0693 | 0.1197 |
| `scenario_a_mean` | `matched_550` | `euclidean` | 550.0 | 0.1835 | 547.2 | 0.8621 | 0.0905 | 0.1851 |
| `scenario_a_mean` | `matched_550` | `mse_metric` | 550.0 | 0.3046 | 545.3 | 0.8549 | 0.0906 | 0.1816 |
| `scenario_a_mean` | `matched_550` | `es_metric` | 550.0 | 1.196 | 542.8 | 0.7794 | 0.0822 | 0.1527 |
| `scenario_a_mean` | `matched_550` | `vs_metric` | 550.0 | 1.231 | 544.6 | 0.8280 | 0.0736 | 0.1695 |
| `scenario_a_mean` | `matched_550` | `tw_metric` | 550.0 | 1.215 | 542.9 | 0.7776 | 0.0818 | 0.1520 |
| `scenario_a_mean` | `matched_550` | `fcdm` | 550.0 | 1.158 | 543.8 | 0.7814 | 0.0774 | 0.1529 |
| `scenario_a_mean` | `matched_550` | `posterior_oracle` | 550.0 | 1.577 | 544.3 | 0.7406 | 0.0770 | 0.1398 |
| `scenario_b_variance` | `default` | `euclidean` | 448.5 | 0.1 | 519.2 | 0.3657 | 0.1410 | 0.0352 |
| `scenario_b_variance` | `default` | `mse_metric` | 518.3 | 0.17 | 536.6 | 0.3663 | 0.1461 | 0.0359 |
| `scenario_b_variance` | `default` | `es_metric` | 325.1 | 0.4 | 400.8 | 0.2675 | 0.0564 | 0.0172 |
| `scenario_b_variance` | `default` | `vs_metric` | 312.3 | 0.4 | 386.7 | 0.2666 | 0.0553 | 0.0172 |
| `scenario_b_variance` | `default` | `tw_metric` | 326.6 | 0.4 | 402.7 | 0.2651 | 0.0562 | 0.0171 |
| `scenario_b_variance` | `default` | `fcdm` | 322.7 | 0.4 | 396.7 | 0.2669 | 0.0562 | 0.0172 |
| `scenario_b_variance` | `default` | `posterior_oracle` | 308.4 | 0.2 | 392.8 | 0.1955 | 0.0163 | 0.0082 |
| `scenario_b_variance` | `matched_300` | `euclidean` | 300.0 | 0.06393 | 472.2 | 0.3720 | 0.1376 | 0.0355 |
| `scenario_b_variance` | `matched_300` | `mse_metric` | 300.0 | 0.07069 | 465.3 | 0.3751 | 0.1441 | 0.0368 |
| `scenario_b_variance` | `matched_300` | `es_metric` | 300.0 | 0.3761 | 390.7 | 0.2785 | 0.0655 | 0.0190 |
| `scenario_b_variance` | `matched_300` | `vs_metric` | 300.0 | 0.3973 | 386.7 | 0.2771 | 0.0656 | 0.0191 |
| `scenario_b_variance` | `matched_300` | `tw_metric` | 300.0 | 0.3733 | 391.0 | 0.2756 | 0.0650 | 0.0188 |
| `scenario_b_variance` | `matched_300` | `fcdm` | 300.0 | 0.3798 | 388.2 | 0.2776 | 0.0654 | 0.0190 |
| `scenario_b_variance` | `matched_300` | `posterior_oracle` | 300.0 | 0.2009 | 396.4 | 0.2099 | 0.0306 | 0.0105 |
| `scenario_b_variance` | `matched_500` | `euclidean` | 500.0 | 0.1265 | 533.1 | 0.3651 | 0.1426 | 0.0353 |
| `scenario_b_variance` | `matched_500` | `mse_metric` | 500.0 | 0.1432 | 530.9 | 0.3662 | 0.1459 | 0.0359 |
| `scenario_b_variance` | `matched_500` | `es_metric` | 500.0 | 0.9892 | 517.6 | 0.3085 | 0.0963 | 0.0247 |
| `scenario_b_variance` | `matched_500` | `vs_metric` | 500.0 | 1.063 | 517.4 | 0.3071 | 0.0962 | 0.0247 |
| `scenario_b_variance` | `matched_500` | `tw_metric` | 500.0 | 0.9796 | 518.2 | 0.3068 | 0.0959 | 0.0246 |
| `scenario_b_variance` | `matched_500` | `fcdm` | 500.0 | 1.009 | 517.4 | 0.3078 | 0.0963 | 0.0247 |
| `scenario_b_variance` | `matched_500` | `posterior_oracle` | 500.0 | 0.5208 | 517.7 | 0.2678 | 0.0737 | 0.0192 |
| `scenario_b_variance` | `matched_550` | `euclidean` | 550.0 | 0.1835 | 547.2 | 0.3652 | 0.1445 | 0.0356 |
| `scenario_b_variance` | `matched_550` | `mse_metric` | 550.0 | 0.2095 | 546.0 | 0.3659 | 0.1468 | 0.0360 |
| `scenario_b_variance` | `matched_550` | `es_metric` | 550.0 | 1.533 | 540.6 | 0.3247 | 0.1105 | 0.0278 |
| `scenario_b_variance` | `matched_550` | `vs_metric` | 550.0 | 1.652 | 540.7 | 0.3237 | 0.1103 | 0.0277 |
| `scenario_b_variance` | `matched_550` | `tw_metric` | 550.0 | 1.516 | 541.0 | 0.3236 | 0.1102 | 0.0277 |
| `scenario_b_variance` | `matched_550` | `fcdm` | 550.0 | 1.565 | 540.5 | 0.3242 | 0.1105 | 0.0278 |
| `scenario_b_variance` | `matched_550` | `posterior_oracle` | 550.0 | 0.8046 | 540.4 | 0.2965 | 0.0937 | 0.0237 |
| `scenario_c_correlation` | `default` | `euclidean` | 597.8 | 1.32 | 566.9 | 0.0807 | 0.0122 | 0.0015 |
| `scenario_c_correlation` | `default` | `mse_metric` | 575.3 | 0.44 | 555.7 | 0.0806 | 0.0122 | 0.0015 |
| `scenario_c_correlation` | `default` | `es_metric` | 559.0 | 1.6 | 545.8 | 0.0805 | 0.0097 | 0.0016 |
| `scenario_c_correlation` | `default` | `vs_metric` | 558.5 | 1.6 | 546.3 | 0.0806 | 0.0096 | 0.0016 |
| `scenario_c_correlation` | `default` | `tw_metric` | 596.1 | 1.52 | 565.0 | 0.0809 | 0.0123 | 0.0015 |
| `scenario_c_correlation` | `default` | `fcdm` | 566.7 | 1.6 | 549.7 | 0.0803 | 0.0099 | 0.0016 |
| `scenario_c_correlation` | `default` | `posterior_oracle` | 594.9 | 0.54 | 564.4 | 0.0800 | 0.0111 | 0.0015 |
| `scenario_c_correlation` | `matched_300` | `euclidean` | 300.0 | 0.06393 | 472.2 | 0.1049 | 0.0124 | 0.0030 |
| `scenario_c_correlation` | `matched_300` | `mse_metric` | 300.0 | 0.07682 | 464.4 | 0.1015 | 0.0129 | 0.0027 |
| `scenario_c_correlation` | `matched_300` | `es_metric` | 300.0 | 0.3633 | 406.5 | 0.1025 | 0.0075 | 0.0030 |
| `scenario_c_correlation` | `matched_300` | `vs_metric` | 300.0 | 0.3755 | 412.2 | 0.1024 | 0.0074 | 0.0030 |
| `scenario_c_correlation` | `matched_300` | `tw_metric` | 300.0 | 0.123 | 460.0 | 0.1061 | 0.0134 | 0.0030 |
| `scenario_c_correlation` | `matched_300` | `fcdm` | 300.0 | 0.3295 | 410.0 | 0.1025 | 0.0074 | 0.0030 |
| `scenario_c_correlation` | `matched_300` | `posterior_oracle` | 300.0 | 0.02013 | 409.7 | 0.1013 | 0.0052 | 0.0030 |
| `scenario_c_correlation` | `matched_500` | `euclidean` | 500.0 | 0.1265 | 533.1 | 0.0858 | 0.0120 | 0.0018 |
| `scenario_c_correlation` | `matched_500` | `mse_metric` | 500.0 | 0.156 | 530.7 | 0.0834 | 0.0122 | 0.0017 |
| `scenario_c_correlation` | `matched_500` | `es_metric` | 500.0 | 0.9046 | 518.9 | 0.0835 | 0.0090 | 0.0018 |
| `scenario_c_correlation` | `matched_500` | `vs_metric` | 500.0 | 0.9184 | 520.9 | 0.0835 | 0.0089 | 0.0018 |
| `scenario_c_correlation` | `matched_500` | `tw_metric` | 500.0 | 0.2536 | 529.7 | 0.0864 | 0.0125 | 0.0018 |
| `scenario_c_correlation` | `matched_500` | `fcdm` | 500.0 | 0.8111 | 520.7 | 0.0835 | 0.0089 | 0.0018 |
| `scenario_c_correlation` | `matched_500` | `posterior_oracle` | 500.0 | 0.04915 | 517.9 | 0.0826 | 0.0077 | 0.0018 |
| `scenario_c_correlation` | `matched_550` | `euclidean` | 550.0 | 0.1835 | 547.2 | 0.0828 | 0.0120 | 0.0017 |
| `scenario_c_correlation` | `matched_550` | `mse_metric` | 550.0 | 0.2284 | 545.8 | 0.0811 | 0.0122 | 0.0015 |
| `scenario_c_correlation` | `matched_550` | `es_metric` | 550.0 | 1.39 | 540.7 | 0.0811 | 0.0098 | 0.0016 |
| `scenario_c_correlation` | `matched_550` | `vs_metric` | 550.0 | 1.403 | 541.7 | 0.0811 | 0.0098 | 0.0016 |
| `scenario_c_correlation` | `matched_550` | `tw_metric` | 550.0 | 0.373 | 545.3 | 0.0833 | 0.0124 | 0.0017 |
| `scenario_c_correlation` | `matched_550` | `fcdm` | 550.0 | 1.24 | 541.7 | 0.0811 | 0.0098 | 0.0016 |
| `scenario_c_correlation` | `matched_550` | `posterior_oracle` | 550.0 | 0.07519 | 540.1 | 0.0804 | 0.0089 | 0.0016 |
| `scenario_d_tails` | `default` | `euclidean` | 595.0 | 1.04 | 565.1 | 0.1783 | 0.0038 | 0.0028 |
| `scenario_d_tails` | `default` | `mse_metric` | 566.2 | 0.48 | 552.3 | 0.1616 | 0.0038 | 0.0027 |
| `scenario_d_tails` | `default` | `es_metric` | 527.6 | 1.44 | 530.0 | 0.1722 | 0.0033 | 0.0027 |
| `scenario_d_tails` | `default` | `vs_metric` | 535.0 | 1.52 | 533.5 | 0.1713 | 0.0033 | 0.0027 |
| `scenario_d_tails` | `default` | `tw_metric` | 527.9 | 1.44 | 530.1 | 0.1722 | 0.0033 | 0.0027 |
| `scenario_d_tails` | `default` | `fcdm` | 526.7 | 1.44 | 529.4 | 0.1720 | 0.0033 | 0.0027 |
| `scenario_d_tails` | `default` | `posterior_oracle` | 530.5 | 0.16 | 531.8 | 0.1679 | 0.0030 | 0.0025 |
| `scenario_d_tails` | `matched_300` | `euclidean` | 300.0 | 0.06393 | 472.2 | 0.2022 | 0.0049 | 0.0044 |
| `scenario_d_tails` | `matched_300` | `mse_metric` | 300.0 | 0.07949 | 462.5 | 0.1740 | 0.0047 | 0.0040 |
| `scenario_d_tails` | `matched_300` | `es_metric` | 300.0 | 0.3942 | 390.3 | 0.1884 | 0.0038 | 0.0039 |
| `scenario_d_tails` | `matched_300` | `vs_metric` | 300.0 | 0.4025 | 390.7 | 0.1875 | 0.0038 | 0.0039 |
| `scenario_d_tails` | `matched_300` | `tw_metric` | 300.0 | 0.3922 | 390.2 | 0.1891 | 0.0038 | 0.0038 |
| `scenario_d_tails` | `matched_300` | `fcdm` | 300.0 | 0.3966 | 389.9 | 0.1886 | 0.0038 | 0.0039 |
| `scenario_d_tails` | `matched_300` | `posterior_oracle` | 300.0 | 0.04135 | 391.9 | 0.1826 | 0.0032 | 0.0036 |
| `scenario_d_tails` | `matched_500` | `euclidean` | 500.0 | 0.1265 | 533.1 | 0.1817 | 0.0040 | 0.0031 |
| `scenario_d_tails` | `matched_500` | `mse_metric` | 500.0 | 0.1624 | 530.1 | 0.1612 | 0.0039 | 0.0028 |
| `scenario_d_tails` | `matched_500` | `es_metric` | 500.0 | 1.039 | 515.8 | 0.1733 | 0.0034 | 0.0028 |
| `scenario_d_tails` | `matched_500` | `vs_metric` | 500.0 | 1.064 | 515.5 | 0.1731 | 0.0034 | 0.0028 |
| `scenario_d_tails` | `matched_500` | `tw_metric` | 500.0 | 1.035 | 515.6 | 0.1738 | 0.0033 | 0.0028 |
| `scenario_d_tails` | `matched_500` | `fcdm` | 500.0 | 1.048 | 515.5 | 0.1735 | 0.0034 | 0.0028 |
| `scenario_d_tails` | `matched_500` | `posterior_oracle` | 500.0 | 0.1078 | 514.9 | 0.1697 | 0.0030 | 0.0026 |
| `scenario_d_tails` | `matched_550` | `euclidean` | 550.0 | 0.1835 | 547.2 | 0.1783 | 0.0039 | 0.0029 |
| `scenario_d_tails` | `matched_550` | `mse_metric` | 550.0 | 0.2383 | 545.6 | 0.1632 | 0.0038 | 0.0027 |
| `scenario_d_tails` | `matched_550` | `es_metric` | 550.0 | 1.616 | 539.4 | 0.1699 | 0.0034 | 0.0027 |
| `scenario_d_tails` | `matched_550` | `vs_metric` | 550.0 | 1.658 | 539.2 | 0.1695 | 0.0034 | 0.0027 |
| `scenario_d_tails` | `matched_550` | `tw_metric` | 550.0 | 1.611 | 539.3 | 0.1701 | 0.0034 | 0.0027 |
| `scenario_d_tails` | `matched_550` | `fcdm` | 550.0 | 1.633 | 539.2 | 0.1699 | 0.0034 | 0.0027 |
| `scenario_d_tails` | `matched_550` | `posterior_oracle` | 550.0 | 0.1672 | 538.9 | 0.1675 | 0.0031 | 0.0026 |

## 4. Phase 0 综合判定（回答 Section 4.3 四项核心问题）

1. **MVP-1.3 哪些结论可以保留**：
   - Oracle 级四类评分敏感性结构（ES 整体辨识、VS 识别时间依赖、QS/TWCRPS 仅识别边缘与尾部而在 C 场景严格为 0）与采样策略无关，完全保留。
   - A/B 场景下所有分布感知学习型度量（ES/VS/TW/FCDM）相比 Euclidean 与 MSE-Metric 的大幅优势在 M0/M1/M2 三种采样策略及所有 Matched-ESS 控制下均完全稳健保留。
   - C/D 场景下 `Local SW2` 与 `Local Tail Error` 的局限性在 `Matched-ESS = 300, 500, 550` 下依然成立：即使将 ESS 精确对齐到 C/D 实际工作区（500/550），FCDM 仍未获得相对 ES-Metric 的稳定 SW2 或尾部优势。
2. **哪些结论可能受到采样策略影响**：
   - 经 10-seed 严格配对对照，M0（Uniform）/ M1（ES-Stratified）与 M2（FCDM-Stratified）间共检测到 `0/160` 项 Holm 显著差异，最大 SW2 漂移 `0.00428`、最大 Spearman 漂移 `0.00498`。未发现经 Holm 校正显著的方法排序反转；但为消除方法学耦合疑虑，将 MVP-1.3 的 FCDM 分层采样标注为实验细节并在本阶段严格改为无偏随机抽样（辅以仅用于评估的分层集）。
3. **Matched-ESS 是否充分**：
   - 补充 `N_eff in {300, 500, 550}` 后，覆盖范围延伸至参考库容量 `600` 的 `91.7%`，全部可行且误差 `<= 4.5475e-13`，充分覆盖 A/B/C/D 四类场景默认工作区。
4. **是否需要重跑 MVP-1.3 历史实验**：
   - 否。M0/M1/M2 对照与扩展 Matched-ESS 均已在独立目录 `experiments/mvp1_4_finite_sample/outputs/audit/` 完整保存，MVP-1.3 历史主结论未被推翻，可安全进入 Phase 1 有限样本评分估计实验。
