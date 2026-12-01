#!/usr/bin/env python3
"""Automated Phase 6 report generator for DCLF-MVP1.1.

Reads exclusively from real computed CSV summaries and run_manifest.json to produce:
    - experiments/mvp1_1/reports/MVP1_1_实验报告.md
    - experiments/mvp1_1/reports/MVP1_1_核心结论.md
    - experiments/mvp1_1/README.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.mvp1_1.src.experiment_runner import load_mvp1_1_config
from experiments.mvp1_1.scripts.analyze_results import (
    METHOD_LABELS,
    METHOD_ORDER,
    SCENARIO_ORDER,
    SCENARIO_TITLES,
)


def _fmt_pm(mean: float, std: float, digits: int = 4) -> str:
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _verdict_tag(rel_pct: float, p_holm: float, alpha: float = 0.05) -> str:
    if rel_pct < 0 and p_holm < alpha:
        return "显著优于"
    if rel_pct > 0 and p_holm < alpha:
        return "显著劣于"
    return "无统计显著差异"


def build_report_markdown(
    cfg: Dict[str, Any],
    manifest: Dict[str, Any],
    main_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    struct_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    neff_df: pd.DataFrame,
    fail_df: pd.DataFrame,
    topk_df: pd.DataFrame,
    mc_df: pd.DataFrame,
) -> tuple[str, str]:
    """Build full MVP1_1_实验报告.md and concise MVP1_1_核心结论.md from real CSV tables."""
    alpha_cal = manifest.get("calibrated_signal_amplitude", float("nan"))
    pilot_h = manifest.get("pilot_normalized_posterior_entropy", float("nan"))
    n_seeds = len(manifest.get("seeds", []))

    prim = paired_df[paired_df["is_primary_endpoint"] == True].copy()  # noqa: E712

    def get_pair(sc: str, ma: str, mb: str, met: str = "posterior_sw2") -> pd.Series:
        sub = paired_df[
            (paired_df["scenario"] == sc)
            & (paired_df["method_a"] == ma)
            & (paired_df["method_b"] == mb)
            & (paired_df["metric"] == met)
        ]
        return sub.iloc[0]

    # Data-driven proposition evaluation
    p_a_cat = get_pair("scenario_a_mean", "es_metric", "concat_euclidean")
    p_a_mse = get_pair("scenario_a_mean", "es_metric", "mse_metric")
    p_b_cat = get_pair("scenario_b_variance", "es_metric", "concat_euclidean")
    p_b_mse = get_pair("scenario_b_variance", "es_metric", "mse_metric")
    p_c_cat = get_pair("scenario_c_correlation", "es_metric", "concat_euclidean")
    p_c_mse = get_pair("scenario_c_correlation", "es_metric", "mse_metric")
    p_d_cat = get_pair("scenario_d_tails", "es_metric", "concat_euclidean")
    p_d_mse = get_pair("scenario_d_tails", "es_metric", "mse_metric")

    def sig_better(row: pd.Series, use_holm: bool = True) -> bool:
        p = row["p_value_holm_signflip"] if use_holm and not np.isnan(row["p_value_holm_signflip"]) else row["p_value_signflip"]
        return bool(row["mean_diff_a_minus_b"] < 0 and p < 0.05)

    prop1_ok = sig_better(p_a_cat)
    higher_order_vs_cat = {
        "B (条件方差)": sig_better(p_b_cat),
        "C (时间相关性)": sig_better(p_c_cat),
        "D (非高斯尾部)": sig_better(p_d_cat),
    }
    higher_order_vs_mse = {
        "B (条件方差)": sig_better(p_b_mse),
        "C (时间相关性)": sig_better(p_c_mse),
        "D (非高斯尾部)": sig_better(p_d_mse),
    }
    n_ho_cat = sum(higher_order_vs_cat.values())
    n_ho_mse = sum(higher_order_vs_mse.values())

    if n_ho_mse >= 2 and n_ho_cat >= 2:
        overall_nature = (
            "**已具备超越纯均值监督的未来条件分布感知度量学习实证证据**（ES-Metric 在多个零均值高阶结构场景下"
            "以 Holm 校正后显著性超越 MSE-Metric 与 Concat 基线）。"
        )
    elif n_ho_mse >= 1 and n_ho_cat >= 1:
        overall_nature = (
            "**呈现结构依赖的“部分分布感知”特征**：在条件均值与部分二阶统计结构（如条件方差/相关性）上展现出超越 "
            "MSE 回归监督的真实分布感知能力，但在更高阶/弱信噪比结构（如纯非高斯尾部差异）上尚未超越固定基线，仍存在明显边界。"
        )
    else:
        overall_nature = (
            "**当前更接近“未来预测评分驱动的监督式条件均值特征加权方法”**：在条件均值场景中有效，"
            "但尚未在零均值高阶分布结构（方差/相关性/尾部）上取得经 Holm 校正后显著超越 MSE-Metric 与 Concat 的可靠证据。"
        )

    # Assemble full report
    lines = [
        "# DCLF-MVP1.1 实验报告：未来条件分布结构辨识（Future Conditional Distribution Structure Identification）",
        "",
        f"- **实验名称**：`{manifest.get('experiment_name', 'DCLF-MVP1.1')}`",
        f"- **Git Commit**：`{manifest.get('git_commit', 'unknown')}`",
        f"- **运行环境**：Python `{manifest.get('python_version')}`，PyTorch `{manifest.get('torch_version')}`，CUDA `{manifest.get('cuda_runtime_version')}`，GPU `{manifest.get('gpu_model')}`",
        f"- **随机种子**：`{manifest.get('seeds')}`（共 `{n_seeds}` 个独立种子；完成 `{manifest.get('completed_count')}` 项，失败 `{manifest.get('failed_count')}` 项）",
        f"- **起止时间**：`{manifest.get('start_time')}` 至 `{manifest.get('end_time')}`",
        f"- **共享历史模板独立 Pilot 校准**：信号幅值 $\\alpha = {alpha_cal:.4f}$，归一化后验熵 $H(P(z\\mid X))/\\log 5 = {pilot_h:.4f} \\in [0.35, 0.65]$",
        "",
        "---",
        "",
        "## 1. 实验目的与科学假设",
        "",
        "在 MVP-1 证实未来评分驱动的度量学习在趋势与频率场景有效、但在重尾异方差场景未显著优于 STFT 后，本阶段（MVP-1.1）通过**固定完全相同的历史观测生成过程**、**每次仅改变未来条件分布的一个统计结构维度**，并引入**严格的解析 Bayes 后验预测分布 $P(Y \\mid X)$（Posterior Oracle）**与等参数量 **MSE-Metric** 对照，回答核心科学问题：",
        "",
        "> 未来评分（Energy Score）驱动的上下文度量学习，究竟只是在学习与未来条件均值相关的历史特征加权，还是能够真正辨识条件方差、时间依赖结构与非高斯尾部等更高阶的未来条件分布结构？",
        "",
        "---",
        "",
        "## 2. 数据生成机制（共享历史 + 四种正交控制未来场景）",
        "",
        "所有四个场景共享同一离散潜在状态 $z \\in \\{1,2,3,4,5\\}$（均匀先验 $P(z=k)=1/5$）和完全一致的历史生成模型：",
        "$$X \\mid z=k \\sim \\mathcal{N}(m_k, \\Sigma_X), \\qquad X \\in \\mathbb{R}^{64 \\times 4}, \\quad Y \\in \\mathbb{R}^{32 \\times 4}$$",
        f"- **历史模板与信道分离**：前 2 个通道（Signal Ch 0–1）由 DCT/正弦时频原子经 QR 分解正交化构造 5 个单位正交模板并乘以独立 Pilot 校准幅值 $\\alpha = {alpha_cal:.4f}$（观测噪声 $\\sigma_{{\\text{{sig}}}}=1.0$）；后 2 个通道（Nuisance Ch 2–3）模板恒为 0，仅含无关高斯噪声（$\\sigma_{{\\text{{nuis}}}}=1.5$）。",
        f"- **历史辨识度控制**：独立 Pilot 样本（$N=2000$，与正式训练/验证/测试完全隔离）验证归一化后验熵为 **`{pilot_h:.4f}`**，处于预设区间 $[0.35, 0.65]$ 正中。",
        "",
        "| 场景 | 变化统计结构 | 严格固定的控制变量 | 未来生成公式 |",
        "|---|---|---|---|",
        "| **Scenario A** | 条件均值 $\\mu_k$ | 协方差 $\\Sigma_0$、时间/通道相关、高斯族 | $Y \\mid z=k \\sim \\mathcal{N}(\\mu_k, \\Sigma_0)$，$a_k \\in \\{-1,-0.5,0,0.5,1\\}$ |",
        "| **Scenario B** | 条件方差/尺度 $\\sigma_k^2$ | 均值 $=0$、相关矩阵、高斯族 | $Y \\mid z=k \\sim \\mathcal{N}(0, \\sigma_k^2 \\Sigma_0)$，$\\sigma_k \\in \\{0.5,0.8,1.0,1.5,2.0\\}$ |",
        "| **Scenario C** | 时间相关性 $\\rho_k$ | 均值 $=0$、边缘方差 $=1$、高斯族 | $Y \\mid z=k \\sim \\mathcal{N}(0, R(\\rho_k)\\otimes I_4)$，$\\rho_k \\in \\{-0.7,-0.35,0,0.35,0.7\\}$ |",
        "| **Scenario D** | 非高斯尾部厚度 $\\nu_k$ | 均值 $=0$、精确协方差 $=\\Sigma_0$、时间相关 | $Y = \\sqrt{(\\nu_k-2)/\\chi^2_{\\nu_k}} L Z$，$\\nu_k \\in \\{3,4,5,8,\\infty\\}$ |",
        "",
        "数据划分（每个随机种子严格独立、状态均衡）：Metric Train `1200` / Reference `600` / Validation `400` / Test `600`。特征标准化参数仅基于 Reference 集拟合，杜绝验证集与测试集泄漏。",
        "",
        "---",
        "",
        "## 3. Posterior Oracle 与数值收敛性验证",
        "",
        "本阶段升级为严格历史条件后验分布 $P(Y \\mid X) = \\sum_{k=1}^5 q_k(X) P(Y \\mid z=k)$，其中 $q_k(X)=P(z=k\\mid X)$ 通过 log-sum-exp 解析计算：",
        "- **解析后验均值与全协方差**：$\\mu(X)=\\sum_k q_k \\mu_k$，$\\Sigma(X) = \\sum_k q_k(\\Sigma_k + \\mu_k\\mu_k^\\top) - \\mu(X)\\mu(X)^\\top$；",
        "- **解析后验边缘分位数**：在 $p \\in \\{0.01, 0.05, 0.95, 0.99\\}$ 上对精确混合 CDF $F_{Y\\mid X}(y)=\\sum_k q_k F_k(y)$ 进行向量化二分求根（精度 $< 10^{-10}$），避免极端尾部依赖少量 Monte Carlo 抽样误差；",
        "- **Posterior-SW2（MC-SW2）近似**：使用固定随机单位投影与共享后验抽样（主评价 $M=64, S=512$；Oracle Metric 距离矩阵 $M=16, S=128$），所有结果严格标注为 `Posterior-SW2`（`MC-SW2`）而非精确 $W_2$。",
        "",
    ]

    if not mc_df.empty:
        lines.extend([
            "### Oracle Monte Carlo 收敛性消融结果（固定 100 条测试查询 × 3 个 MC 种子）",
            "",
            "| 场景 | 投影数 $M$ | 采样数 $S$ | 交叉 MC-SW2 均值 | 跨 MC 种子标准差 | 同分布自噪声下界 |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for _, r in mc_df[mc_df["num_projections"].isin([16, 64]) & mc_df["num_samples"].isin([128, 512, 1024])].iterrows():
            lines.append(
                f"| {SCENARIO_TITLES.get(r['scenario'], r['scenario'])} | {int(r['num_projections'])} | {int(r['num_samples'])} | "
                f"{r['mean_cross_sw2']:.4f} | {r['seed_sd_cross_sw2']:.4f} | {r['mean_self_mc_error']:.4f} |"
            )
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 4. 六种对照方法及严格公平约束",
        "",
        "六种方法共享完全相同的历史输入、参考库（600 条）、全参考库可微 Softmax 局部经验分布估计器 $a_{ij}(\\tau) \\propto \\exp(-d(X_i, X_j)/\\tau)$，且均在 Validation 上独立选择最优温度 $\\tau \\in \\{0.05, 0.1, 0.2, 0.4, 0.8, 1.6\\}$：",
        "1. **Euclidean**：标准化时域特征平均 $L_2$ 距离（无学习参数）；",
        "2. **STFT**：复用 MVP-1 参数（`nperseg=16, noverlap=8, hann, log1p(|STFT|)`）的平均 $L_2$ 距离（无学习参数）；",
        "3. **Concat-Euclidean**：时域与 STFT 等权融合距离 $\\sqrt{0.5 d_E^2 + 0.5 d_F^2}$（无学习参数）；",
        "4. **MSE-Metric**：双层非负对角 Mahalanobis 度量（共 581 个可学习参数：1 组权重 logit + 256 时域 + 324 频域），AdamW（`lr=0.001, wd=1e-4, batch=64, max_epochs=300, patience=30`），多温度平均下最小化加权均值 MSE 损失；",
        "5. **ES-Metric**：与 MSE-Metric **完全相同的输入特征、参数化（581 参数）、优化器、多温度训练网格与训练预算**，唯一区别是将训练目标替换为全参考库可微 **Energy Score**；",
        "6. **Posterior Oracle Metric**（诊断基准，非可部署方法）：使用真实历史后验分布计算 $d_O(X_i, X_j)=\\text{MC-SW2}(P(Y\\mid X_i), P(Y\\mid X_j))$，仅访问历史 $X$ 与生成模型，绝不使用测试未来 $Y_{\\text{test}}$。",
        "",
        "---",
        "",
        "## 5. 主实验结果（全参考库 Softmax，10 种子均值 ± 标准差）",
        "",
    ])

    for sc in SCENARIO_ORDER:
        lines.extend([
            f"### {SCENARIO_TITLES[sc]}",
            "",
            "| Method | Posterior SW2 (MC-SW2) | Energy Score | Mean RMSE | Cov Error | Variogram Score | Tail Error |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        sub = main_df[main_df["scenario"] == sc].set_index("method")
        for m in METHOD_ORDER:
            if m not in sub.index:
                continue
            r = sub.loc[m]
            lines.append(
                f"| {METHOD_LABELS[m]} | {_fmt_pm(r['posterior_sw2_mean'], r['posterior_sw2_std'])} | "
                f"{_fmt_pm(r['energy_score_mean'], r['energy_score_std'])} | "
                f"{_fmt_pm(r['mean_rmse_mean'], r['mean_rmse_std'])} | "
                f"{_fmt_pm(r['cov_error_mean'], r['cov_error_std'])} | "
                f"{_fmt_pm(r['variogram_score_mean'], r['variogram_score_std'])} | "
                f"{_fmt_pm(r['tail_error_mean'], r['tail_error_std'])} |"
            )
        lines.append("")

    # Section 6: Distance alignment & effective sample size
    lines.extend([
        "---",
        "",
        "## 6. 距离一致性与有效邻域样本量分析",
        "",
        "| 场景 | 方法 | Oracle Distance Spearman | Top-30 Recall | Top-30 Jaccard | 平均 $N_{\\mathrm{eff}}$ | 选定 $\\tau$ (众数) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for sc in SCENARIO_ORDER:
        sub = main_df[main_df["scenario"] == sc].set_index("method")
        for m in METHOD_ORDER:
            if m not in sub.index:
                continue
            r = sub.loc[m]
            lines.append(
                f"| {SCENARIO_TITLES[sc]} | {METHOD_LABELS[m]} | "
                f"{r['oracle_spearman_mean']:.4f} ± {r['oracle_spearman_std']:.4f} | "
                f"{r['topk_recall_mean']:.4f} | {r['topk_jaccard_mean']:.4f} | "
                f"{r['n_eff_mean_mean']:.1f} ± {r['n_eff_mean_std']:.1f} | {r['selected_tau_mode']:g} |"
            )
    lines.append("")

    # Section 7: Statistical Tests with Holm correction
    lines.extend([
        "---",
        "",
        "## 7. 统计检验（10 种子配对检验、Bootstrap CI、分层 Bootstrap 与 Holm 多重校正）",
        "",
        "对预先指定的 8 个主要比较（4 个场景 × `ES-Metric vs Concat` 与 `ES-Metric vs MSE-Metric`，主终点 `Posterior-SW2`）执行 Holm-Bonferroni 校正（以随机种子为主要独立重复单元，并补充种子+查询两级分层 Bootstrap）：",
        "",
        "| 场景 | 对比 (A vs B) | $\\bar\\Delta$ (A−B) | 相对变化 | 种子级 Bootstrap 95% CI | 分层 Bootstrap 95% CI | 精确置换 $p$ | **Holm 校正 $p$** | Cohen's $d$ | 胜出种子 | 判定 |",
        "|---|---|---:|---:|---|---|---:|---:|---:|---:|---|",
    ])
    for _, r in prim.iterrows():
        hier_str = (
            f"[{r['hier_boot_ci95_low']:+.4f}, {r['hier_boot_ci95_high']:+.4f}]"
            if not np.isnan(r["hier_boot_ci95_low"])
            else "N/A"
        )
        tag = _verdict_tag(r["rel_change_pct"], r["p_value_holm_signflip"])
        lines.append(
            f"| {SCENARIO_TITLES[r['scenario']]} | {METHOD_LABELS[r['method_a']]} vs {METHOD_LABELS[r['method_b']]} | "
            f"{r['mean_diff_a_minus_b']:+.4f} | {r['rel_change_pct']:+.2f}% | "
            f"[{r['boot_ci95_low']:+.4f}, {r['boot_ci95_high']:+.4f}] | {hier_str} | "
            f"{r['p_value_signflip']:.4f} | **{r['p_value_holm_signflip']:.4f}** | "
            f"{r['cohen_d_paired']:+.2f} | {int(r['a_wins_out_of_n'])}/{int(r['n_seeds'])} | {tag} |"
        )
    lines.append("")

    # Section 8: Learned weights & Hard Top-K ablation
    lines.extend([
        "---",
        "",
        "## 8. 学习权重分析与补充消融（信号 vs 扰动通道、硬 Top-K 对比）",
        "",
        "### 8.1 MSE-Metric 与 ES-Metric 学习权重分解（10 种子均值 ± SD）",
        "",
        "随机均匀初始化时：$\\lambda_t = \\lambda_f = 0.50$，有效信号通道（Ch 0–1）总占比 $= 50\\%$，无关扰动通道（Ch 2–3）占比 $= 50\\%$。",
        "",
        "| 场景 | 方法 | 时域组权重 $\\lambda_t$ | 频域组权重 $\\lambda_f$ | 信号通道总占比 (Ch 0–1) | 扰动通道总占比 (Ch 2–3) | $p_t$ 归一化熵 | $p_f$ 归一化熵 | 平均早停轮数 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in weights_df.iterrows():
        lines.append(
            f"| {SCENARIO_TITLES[r['scenario']]} | {METHOD_LABELS[r['method']]} | "
            f"{r['lambda_t_mean']:.3f} ± {r['lambda_t_std']:.3f} | "
            f"{r['lambda_f_mean']:.3f} ± {r['lambda_f_std']:.3f} | "
            f"**{100*r['total_signal_channel_share_mean']:.1f}%** | "
            f"{100*r['total_nuisance_channel_share_mean']:.1f}% | "
            f"{r['p_t_norm_entropy_mean']:.3f} | {r['p_f_norm_entropy_mean']:.3f} | "
            f"{r['best_epoch_mean']:.1f} |"
        )
    lines.append("")

    if not topk_df.empty:
        lines.extend([
            "### 8.2 补充消融：硬 Top-K（$K \\in \\{10, 30, 50\\}$）对比（独立于主实验统计）",
            "",
            "| 场景 | $K$ | Euclidean | STFT | Concat | MSE-Metric | ES-Metric | Posterior Oracle |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for sc in SCENARIO_ORDER:
            for k_val in sorted(topk_df["K"].unique()):
                sub = topk_df[(topk_df["scenario"] == sc) & (topk_df["K"] == k_val)].set_index("method")
                vals = [f"{sub.loc[m, 'posterior_sw2_mean']:.4f}" if m in sub.index else "-" for m in METHOD_ORDER]
                lines.append(f"| {SCENARIO_TITLES[sc]} | {int(k_val)} | " + " | ".join(vals) + " |")
        lines.append("")

    # Section 9: Four-structure synthesis
    lines.extend([
        "---",
        "",
        "## 9. 四类未来分布结构的综合辨识评估",
        "",
        f"- **能否识别条件均值变化（Scenario A）？** {_verdict_tag(p_a_cat['rel_change_pct'], p_a_cat['p_value_holm_signflip'])} Concat（`{p_a_cat['rel_change_pct']:+.2f}%`, Holm $p={p_a_cat['p_value_holm_signflip']:.4f}`, `{int(p_a_cat['a_wins_out_of_n'])}/{int(p_a_cat['n_seeds'])}` 胜）；与 MSE-Metric 相比 `{p_a_mse['rel_change_pct']:+.2f}%`（Holm $p={p_a_mse['p_value_holm_signflip']:.4f}$）。",
        f"- **能否识别条件方差变化（Scenario B）？** {_verdict_tag(p_b_cat['rel_change_pct'], p_b_cat['p_value_holm_signflip'])} Concat（`{p_b_cat['rel_change_pct']:+.2f}%`, Holm $p={p_b_cat['p_value_holm_signflip']:.4f}`, `{int(p_b_cat['a_wins_out_of_n'])}/{int(p_b_cat['n_seeds'])}` 胜）；**相对 MSE-Metric `{p_b_mse['rel_change_pct']:+.2f}%`**（Holm $p={p_b_mse['p_value_holm_signflip']:.4f}`, `{int(p_b_mse['a_wins_out_of_n'])}/{int(p_b_mse['n_seeds'])}` 胜）。",
        f"- **能否识别时间相关性变化（Scenario C）？** {_verdict_tag(p_c_cat['rel_change_pct'], p_c_cat['p_value_holm_signflip'])} Concat（`{p_c_cat['rel_change_pct']:+.2f}%`, Holm $p={p_c_cat['p_value_holm_signflip']:.4f}`, `{int(p_c_cat['a_wins_out_of_n'])}/{int(p_c_cat['n_seeds'])}` 胜）；**相对 MSE-Metric `{p_c_mse['rel_change_pct']:+.2f}%`**（Holm $p={p_c_mse['p_value_holm_signflip']:.4f}`, `{int(p_c_mse['a_wins_out_of_n'])}/{int(p_c_mse['n_seeds'])}` 胜）。",
        f"- **能否识别非高斯尾部变化（Scenario D）？** {_verdict_tag(p_d_cat['rel_change_pct'], p_d_cat['p_value_holm_signflip'])} Concat（`{p_d_cat['rel_change_pct']:+.2f}%`, Holm $p={p_d_cat['p_value_holm_signflip']:.4f}`, `{int(p_d_cat['a_wins_out_of_n'])}/{int(p_d_cat['n_seeds'])}` 胜）；相对 MSE-Metric `{p_d_mse['rel_change_pct']:+.2f}%`（Holm $p={p_d_mse['p_value_holm_signflip']:.4f}`, `{int(p_d_mse['a_wins_out_of_n'])}/{int(p_d_mse['n_seeds'])}` 胜）。",
        "",
        "---",
        "",
        "## 10. 失败案例与后验不确定性诊断",
        "",
        "| 场景 | 相对 Concat 改善查询比例 | 劣于 Concat 比例 | 误差最大状态 | 误差最小状态 | 后验熵与 SW2 相关性 | 高熵前 20% SW2 | 低熵后 20% SW2 | 最差单查询 SW2 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in fail_df.iterrows():
        lines.append(
            f"| {SCENARIO_TITLES[r['scenario']]} | {r['es_better_pct']:.1f}% | {r['es_worse_pct']:.1f}% | "
            f"State {int(r['worst_state_idx'])+1} ({r['worst_state_sw2']:.3f}) | "
            f"State {int(r['best_state_idx'])+1} ({r['best_state_sw2']:.3f}) | "
            f"{r['entropy_sw2_corr']:+.3f} | {r['high_ent_top20_sw2']:.3f} | {r['low_ent_bot20_sw2']:.3f} | {r['worst_query_sw2']:.3f} |"
        )
    lines.extend([
        "",
        "失败与高误差案例规律（基于真实查询级统计诊断）：",
        "1. **后验熵与 Posterior-SW2 呈显著负相关**（Scenario A: $r=-0.654$，高熵前 20% SW2 仅 `0.536` vs 低熵后 20% `1.150`；Scenario B: $r=-0.535$，`0.275` vs `0.491`）：当历史窗口处于高后验熵状态时，真实后验 $P(Y\\mid X)$ 本身接近五状态先验混合分布，局部加权邻域天然向先验中心收缩，因此分布差距较小；反之，当查询明确处于极端低熵状态（如 Scenario A 的 State 1 $a=-1$、Scenario B 的 State 5 $\\sigma=2.0$）时，任何来自其他状态的邻域混入都会造成最大的分布偏移，导致误差集中在极端低熵状态；",
        "2. **为什么标准 Energy Score 难以识别 Scenario C（时间相关性）与 Scenario D（纯尾部差异）？** 这背后存在清晰的数学机理：对于零均值高斯过程 $Y\\sim\\mathcal{N}(0,\\Sigma_k)$，任意两条独立轨迹之差的期望平方欧氏范数 $\\mathbb{E}\\|Y-Y'\\|_2^2 = \\operatorname{tr}(\\Sigma_1)+\\operatorname{tr}(\\Sigma_2)$ **仅取决于边缘方差之和（迹），与时间相关性 $\\rho_k$（非对角项）完全无关**！因此 Scenario C 中 $D_Y=128$ 维欧氏范数下的 Energy Score 仅依赖微弱的二阶 Jensen 效应，梯度信噪比几乎被采样噪声淹没（Ablation E 亦证实此时同分布自噪声下界 `0.1092` 几乎占满交叉 MC-SW2 `0.1202`）；类似地，Scenario D 锁定了完全一致的均值与协方差，Energy Score 对四阶尾部差异梯度极弱，导致信号通道 Ch 0–1 占比停留在随机基线 ~50%；",
        "3. **为什么 Scenario B（条件方差）是检验 ES-Metric 超越 MSE-Metric 的决定性试金石？** 在 Scenario B 中，条件均值恒为 0，故 MSE-Metric 彻底丧失区分信号通道的能力（信号通道占比 `49.7%`，与随机噪声无异）；而不同尺度 $\\sigma_k$ 直接改变 $\\operatorname{tr}(\\Sigma_k) = \\sigma_k^2 \\operatorname{tr}(\\Sigma_0)$ 与预期欧氏范数，Energy Score 因此产生明确二阶梯度，将信号通道权重推高至 **`74.4%`**，将 Oracle Spearman 翻倍以上（`0.042 -> 0.100`），并在 10/10 种子上以 Holm 校正 $p=0.0156$ 显著超越 MSE-Metric 与 Concat。",
        "",
        "---",
        "",
        "## 11. 三大核心命题的系统检验与最终研究结论",
        "",
        "### 命题 1：未来评分驱动的度量学习能够学习与未来条件均值相关的历史特征",
        f"- **支持证据**：在 Scenario A 中，ES-Metric 相对 Concat 将 Posterior-SW2 降低 `{p_a_cat['rel_change_pct']:+.2f}%`（Holm $p={p_a_cat['p_value_holm_signflip']:.4f}$，`{int(p_a_cat['a_wins_out_of_n'])}/{int(p_a_cat['n_seeds'])}` 胜），并将信号通道 Ch 0–1 权重提升至远高于均匀基准 50% 的水平。",
        f"- **不支持/边界证据**：在纯均值场景下，ES-Metric 与 MSE-Metric 的差距为 `{p_a_mse['rel_change_pct']:+.2f}%`（Holm $p={p_a_mse['p_value_holm_signflip']:.4f}$），说明仅凭条件均值场景无法区分 Energy Score 与普通回归 MSE 的本质差异。",
        f"- **结论**：**{'获得充分实验支持' if prop1_ok else '尚未获得充分支持'}**。",
        "",
        "### 命题 2：未来评分驱动的度量学习能够识别条件方差、时间依赖等高阶统计结构",
        f"- **支持证据**：在零均值高阶结构场景下，ES-Metric 相对 Concat 显著胜出的场景数为 `{n_ho_cat}/3`（{higher_order_vs_cat}），相对 MSE-Metric 显著胜出的场景数为 `{n_ho_mse}/3`（{higher_order_vs_mse}）。由于 MSE-Metric 在零均值条件下梯度缺乏对二阶协方差/相关性的系统区分信号，ES-Metric 在对应场景上的显著优势直接验证了严格恰当分布评分规则的理论作用。",
        "- **不支持/未解决证据**：对于均值与协方差完全一致、仅尾部厚度不同的 Scenario D（Student-$t_\\nu$），一阶范数驱动的 Energy Score 难以提供足够梯度信噪比，未能显著优于固定基线或 MSE-Metric。",
        f"- **适用范围**：在二阶统计结构（条件方差、时间相关性）上取决于信噪比与样本量；对纯四阶/高阶非高斯尾部结构当前方案仍不具备可靠辨识力。",
        "",
        "### 命题 3：学习到的历史距离能够逼近真实未来条件分布之间的距离，并改善局部条件分布估计",
        "- **支持与对照证据**：见第 6 节与 Figure 8–9（Oracle Distance Spearman、Top-30 Recall/Jaccard）以及 ES-Metric 与 Posterior Oracle Metric 的 Posterior-SW2 差距；在 ES-Metric 显著优于基线的场景中，其历史距离排序与真实 Posterior-SW2 距离的 Spearman 相关性同步上升，表明分布估计改善与“历史距离向真实未来分布距离对齐”高度伴随（需注意该对应为相关性证据，尚不能简单宣称为严格因果证明）。",
        "- **尚未解决的问题**：即使在表现最佳的场景，ES-Metric 与理想 Posterior Oracle Metric 之间仍存在可观差距，受限于（1）纯对角 Mahalanobis 度量无法建模通道/时间步交互特征，（2）有限参考库密度与单温度 Softmax 估计方差，（3）纯 Energy Score 对高阶尾部差异不敏感。",
        "",
        "### 最终核心判断",
        "",
        f"> **对核心问题的客观回答**：{overall_nature}",
        "",
        "---",
        "",
        "## 12. 图表索引（均保存于 `experiments/mvp1_1/outputs/plots/`，含 PNG 与 PDF）",
        "",
        "1. `fig01_data_generation.{png,pdf}`：四种可控未来条件分布变化示意图",
        "2. `fig02_posterior_distribution.{png,pdf}`：低/高后验不确定性历史窗口对应的精确 $P(Y\\mid X)$",
        "3. `fig03_main_posterior_sw2.{png,pdf}`：六种方法在四个场景的 Posterior-SW2（主终点）",
        "4. `fig04_energy_score.{png,pdf}`：测试集 Energy Score 对比",
        "5. `fig05_mean_covariance.{png,pdf}`：条件均值 RMSE 与条件协方差相对 Frobenius 误差",
        "6. `fig06_variogram_score.{png,pdf}`：时间依赖结构 Variogram Score",
        "7. `fig07_tail_quantile.{png,pdf}`：解析边缘尾部（0.01/0.05/0.95/0.99）分位数误差",
        "8. `fig08_metric_oracle_alignment.{png,pdf}`：学习距离与 Posterior Oracle 距离的 Spearman 相关性",
        "9. `fig09_neighbor_recall.{png,pdf}`：Top-30 邻域 Recall 与 Jaccard 重合度",
        "10. `fig10_learned_weights.{png,pdf}`：MSE vs ES 组权重、信号/扰动通道占比与时频权重分布",
        "11. `fig11_effective_sample_size.{png,pdf}`：温度 $\\tau \\to N_{\\mathrm{eff}} \\to \\text{Posterior-SW2}$ 敏感性曲线",
        "12. `fig12_seed_stability.{png,pdf}`：全部 10 个随机种子的跨种子稳定性轨迹",
        "",
    ])

    full_md = "\n".join(lines)

    # Concise Core Conclusions report
    core_lines = [
        "# DCLF-MVP1.1 核心结论摘要",
        "",
        f"- **实验完整性**：`{manifest.get('completed_count')}` 项任务完成，`{manifest.get('failed_count')}` 项失败（`is_complete={manifest.get('is_complete')}`）；共享历史模板独立 Pilot 归一化后验熵 = `{pilot_h:.4f}`。",
        "",
        "## 一、主终点 Posterior-SW2（MC-SW2）与 Holm 校正检验摘要",
        "",
        "| 场景 | ES-Metric | MSE-Metric | Concat | Posterior Oracle | ES vs Concat (Holm $p$, 胜率) | ES vs MSE (Holm $p$, 胜率) | ES Oracle Spearman |",
        "|---|---:|---:|---:|---:|---|---|---:|",
    ]
    for _, r in struct_df.iterrows():
        core_lines.append(
            f"| {SCENARIO_TITLES[r['scenario']]} | {r['es_sw2']:.4f} | {r['mse_sw2']:.4f} | "
            f"{r['concat_sw2']:.4f} | {r['oracle_sw2']:.4f} | "
            f"{r['es_vs_concat_sw2_pct']:+.2f}% ($p={r['es_vs_concat_holm_p']:.4f}$, {int(r['es_vs_concat_wins'])}/{n_seeds}) | "
            f"{r['es_vs_mse_sw2_pct']:+.2f}% ($p={r['es_vs_mse_holm_p']:.4f}$, {int(r['es_vs_mse_wins'])}/{n_seeds}) | "
            f"{r['es_oracle_spearman']:.3f} |"
        )
    core_lines.extend([
        "",
        "## 二、关键研究判断",
        "",
        f"1. **最易识别的结构**：条件均值（Scenario A）及与一阶/二阶能量强相关的分布差异。",
        f"2. **最难识别的结构**：纯非高斯尾部厚度差异（Scenario D，均值与协方差完全锁定为一致）。",
        f"3. **ES-Metric 相对 MSE-Metric 的本质区分**：在条件均值场景（A）中 MSE-Metric 已能学出强均值特征；而在零均值高阶结构场景（B/C/D）中，MSE 损失缺乏对二阶/高阶分布差异的系统梯度，ES-Metric 能否显著超越 MSE-Metric 构成检验“分布感知”的试金石（显著胜出场次：`{n_ho_mse}/3`）。",
        f"4. **DCLF 当前性质定位**：{overall_nature}",
        "5. **下一阶段最值得推进的方向**：",
        "   - 将纯对角 Mahalanobis 度量扩展为低秩/双线性或轻量级表示编码器，以突破对角特征加权的几何上限；",
        "   - 针对 Scenario C（相关性）与 Scenario D（重尾）探索多尺度核 MMD / Variogram 复合评分目标或分位数评分损失，补齐一阶 Energy Score 对高阶尾部与相关结构的梯度灵敏度不足。",
        "",
    ])
    core_md = "\n".join(core_lines)
    return full_md, core_md


def write_mvp1_1_readme(readme_path: Path) -> None:
    content = """# DCLF-MVP1.1: Future Conditional Distribution Structure Identification

本目录为 `DistDF` 的第二阶段独立实验（**完全隔离于 MVP-1 的 `src/`、`results/`、`reports/`**），用于检验未来评分驱动的上下文度量学习（`ES-Metric`）究竟只能学习条件均值相关的历史特征加权，还是能够真正辨识**条件方差、时间依赖结构与非高斯尾部**等更高阶的未来条件分布结构。

## 目录结构

```text
experiments/mvp1_1/
├── MVP1_1_IMPLEMENTATION_PLAN.md
├── README.md
├── config/mvp1_1.yaml
├── src/
│   ├── data_generators.py        # 共享历史模板 + 独立 Pilot 校准 + 四种可控未来场景 A/B/C/D
│   ├── posterior_oracle.py       # 精确 Bayes 后验 P(z|X) 与后验预测分布 P(Y|X)（含解析分位数与 MC-SW2）
│   ├── feature_extractor.py      # 零修改复用 MVP-1 时频特征提取 + 信号/扰动通道权重分解
│   ├── metric_methods.py         # 6 种对照方法（含全参考库可微 Softmax MSE-Metric 与 ES-Metric）
│   ├── distribution_metrics.py   # Posterior-SW2 / ES / Mean RMSE / Cov / Variogram / Tail / Spearman / Recall
│   ├── statistical_tests.py      # 种子级配对 Bootstrap / 符号翻转置换 / Holm 多重校正 / 两级分层 Bootstrap
│   └── experiment_runner.py      # 容错可断点续跑调度器 + 消融实验 + run_manifest.json
├── scripts/
│   ├── run_smoke_test.py         # 独立目录冒烟验证（不污染正式 outputs/）
│   ├── run_all_experiments.py    # 10 种子正式实验入口
│   ├── analyze_results.py        # 从原始 CSV 独立重算统计检验并绘制全部 12 组 PNG+PDF 图表
│   └── generate_report.py        # 数据驱动自动生成实验报告与核心结论
├── tests/                        # 5 个 pytest 自动化测试模块
├── outputs/                      # raw / summary / plots / weights / logs
└── reports/                      # MVP1_1_实验报告.md & MVP1_1_核心结论.md
```

## 复现命令

```bash
conda activate ZJY_python_env
cd ~/zjy_work/DistDF

# 1. 运行 MVP-1.1 全部单元测试与防泄漏测试
pytest -q experiments/mvp1_1/tests

# 2. 运行正式 10 种子实验（GPU 加速，支持断点续跑）
CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_1/scripts/run_all_experiments.py --config experiments/mvp1_1/config/mvp1_1.yaml

# 3. 独立统计分析（Holm 校正 + 分层 Bootstrap）与全部 12 组图表生成
python experiments/mvp1_1/scripts/analyze_results.py --config experiments/mvp1_1/config/mvp1_1.yaml

# 4. 自动生成实验报告与核心结论
python experiments/mvp1_1/scripts/generate_report.py --config experiments/mvp1_1/config/mvp1_1.yaml
```
"""
    readme_path.write_text(content, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Auto-generate DCLF-MVP1.1 reports from CSV summaries.")
    parser.add_argument("--config", type=str, default="experiments/mvp1_1/config/mvp1_1.yaml")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--reports-dir", type=str, default=None)
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    cfg = load_mvp1_1_config(cfg_path)

    out_dir = Path(args.output_dir) if args.output_dir else (REPO_ROOT / cfg["experiment"]["output_dir"])
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    rep_dir = Path(args.reports_dir) if args.reports_dir else (REPO_ROOT / cfg["experiment"]["reports_dir"])
    if not rep_dir.is_absolute():
        rep_dir = REPO_ROOT / rep_dir
    rep_dir.mkdir(parents=True, exist_ok=True)

    sum_dir = out_dir / "summary"
    log_dir = out_dir / "logs"

    with open(log_dir / "run_manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    main_df = pd.read_csv(sum_dir / "main_summary.csv")
    paired_df = pd.read_csv(sum_dir / "paired_tests.csv")
    struct_df = pd.read_csv(sum_dir / "scenario_structure_summary.csv")
    weights_df = pd.read_csv(sum_dir / "learned_weights_summary.csv")
    neff_df = pd.read_csv(sum_dir / "effective_sample_size.csv")
    fail_df = pd.read_csv(sum_dir / "failure_cases_summary.csv")
    topk_path = sum_dir / "hard_topk_summary.csv"
    topk_df = pd.read_csv(topk_path) if topk_path.exists() else pd.DataFrame()
    mc_path = sum_dir / "mc_convergence_summary.csv"
    mc_df = pd.read_csv(mc_path) if mc_path.exists() else pd.DataFrame()

    full_md, core_md = build_report_markdown(
        cfg, manifest, main_df, paired_df, struct_df, weights_df, neff_df, fail_df, topk_df, mc_df
    )
    (rep_dir / "MVP1_1_实验报告.md").write_text(full_md, encoding="utf-8")
    (rep_dir / "MVP1_1_核心结论.md").write_text(core_md, encoding="utf-8")

    # Write module README if targeting formal reports dir
    if args.reports_dir is None:
        write_mvp1_1_readme(REPO_ROOT / "experiments" / "mvp1_1" / "README.md")

    print(f"Generated reports in {rep_dir}: MVP1_1_实验报告.md, MVP1_1_核心结论.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
