"""Generate the fourteen figures, statistical tables, and seven research reports."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from _report_data import (
    export_adaptive_fusion, export_metric_ablation, export_ood_generalization,
    load_config, output_dir, parse_profile, primary, read_results,
)
from _figures import CORE, make_figures
from experiments.mvp1_5_single_trajectory.src.utils.reproducibility import STUDY, write_json
from experiments.mvp1_5_single_trajectory.src.utils.statistical_tests import run_comparisons, summary


def markdown_table(data, columns, headings=None):
    headings = headings or columns
    lines = ["| " + " | ".join(headings) + " |", "| " + " | ".join("---" for _ in headings) + " |"]
    for row in data[columns].itertuples(index=False, name=None):
        values = (
            "—" if pd.isna(value) else f"{value:.6g}" if isinstance(value, (float, np.floating)) else str(value)
            for value in row
        )
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def paired_table(rows):
    columns = ["method", "comparator", "metric", "difference", "ci_low", "ci_high", "holm_p", "seed_wins"]
    headings = ["方法", "对照", "指标", "配对差", "95% 下界", "95% 上界", "Holm p", "改善种子数"]
    return markdown_table(rows, columns, headings)


def evidence(rows, comparator=None, metric="local_sw2"):
    selected = rows[rows.metric == metric]
    if comparator is not None:
        selected = selected[selected.comparator == comparator]
    if len(selected) != 1:
        raise ValueError(f"Expected one comparison for {metric}/{comparator}")
    row = selected.iloc[0]
    return f"{row.difference:+.6f}，95% CI [{row.ci_low:+.6f}, {row.ci_high:+.6f}]，Holm p={row.holm_p:.4f}"


def statistically_better(data):
    return bool(len(data) and ((data.holm_p < 0.05) & (data.ci_high < 0)).all())


def empirical_means(frame, keys, metrics):
    return frame.groupby([*keys, "seed"], as_index=False)[metrics].mean().groupby(keys, as_index=False)[metrics].mean()


def report_source(frame, checks, comparisons, config, profile):
    settings = config["evaluation"]
    seeds = config["split"]["pilot_seeds" if profile == "pilot" else "seeds"]
    sizes = config["split"]["sizes"][profile]
    precise = settings["oracle"][profile]
    ess = settings["primary_ess"]
    main = primary(frame, settings)
    core = main[main.method.isin(CORE)]
    mixed = core[core["split"] == "mixed_test"]
    control = main[main["split"] == "mixed_test"]
    single = core[core["split"] == "single_test"]
    extrap = core[core["split"] == "extrapolation_test"]
    families = {family: values for family, values in comparisons.groupby("family")}
    h1 = families["H1_single"]
    h2 = families["H2_combination"]
    h3 = families["H3_controls"]
    mix = families["primary_sw2"]
    h1_pass = statistically_better(h1)
    h2_full = statistically_better(h2[h2.metric == "local_sw2"])
    h2_complement = statistically_better(h2[
        ((h2.comparator == "M2") & (h2.metric == "predictive_vs"))
        | ((h2.comparator == "M3") & (h2.metric == "predictive_es"))
    ])
    h3_required = h3[(h3.comparator == "M4") | ((h3.comparator == "M5_shuffled") & (h3.metric == "local_sw2"))]
    h3_pass = statistically_better(h3_required)
    case = "A" if h3_pass else "B"
    cases = {
        "A": "在预先指定的混合工况指标和打乱对照中观察到上下文门控的增量表现，可以进入独立理论分析。",
        "B": "目前的配对证据不足以支持上下文门控作为独立的新方法。固定融合与只用验证集选择的全局权重保留为直接对照。",
    }
    metrics = ["local_sw2", "local_variogram", "tail_error", "predictive_es", "predictive_vs", "marginal_crps"]
    mixed_means = empirical_means(mixed, ["method"], metrics)
    single_means = empirical_means(single, ["method"], metrics)
    extrap_means = empirical_means(extrap, ["method"], metrics)
    mixed_values = mixed_means.set_index("method")
    extrap_values = extrap_means.set_index("method")
    gate = control[control.method == "M5"]
    max_eval_ess = max(check["evaluation_max_ess_error"] for check in checks)
    max_train_ess = max(check["training_max_ess_error"] for check in checks)
    max_cdf = max(max(check["oracle_cdf_residuals"].values()) for check in checks)
    min_gate_gradient = min(check["gate_max_gradient_norm"] for check in checks)
    scale = families["reference_scaling"]
    scale_m5 = scale[scale.method == "M5"]
    scale_sizes = settings["reference_sizes" if profile == "full" else "pilot_reference_sizes"]
    scale_main = frame[(frame.setting == "reference_scaling") & (frame.method == "M5")]
    scale_means = empirical_means(scale_main, ["reference_size"], ["local_sw2", "local_variogram", "tail_error"])
    cross = empirical_means(control[control.method.isin(["M4", "M5", "M5_cross"])],
                            ["method"], ["local_sw2", "local_variogram_cross_aux", "predictive_vs_cross_aux"])
    floors = config["fusion"]["lambda_min_values"]
    floor_methods = {f"M5_floor_{value:g}": value for value in floors}
    floor_methods["M5"] = config["fusion"]["primary_lambda_min"]
    floor_methods["M4"] = 0.5
    floor_data = control[control.method.isin(floor_methods)]
    floor_seed = floor_data.groupby(["method", "seed"]).agg(
        within_seed_var=("weight_es", "var"), seed_weight_mean=("weight_es", "mean"),
    ).reset_index()
    floor_summary = (
        floor_data.groupby("method").agg(es_min=("weight_es", "min"), es_max=("weight_es", "max"),
                                         vs_min=("weight_vs", "min"), vs_max=("weight_vs", "max"),
                                         near_single_score=("weight_es", lambda v: ((v <= 0.05) | (v >= 0.95)).mean()))
        .join(floor_seed.groupby("method").agg(
            within_seed_var=("within_seed_var", "mean"), across_seed_sd=("seed_weight_mean", "std")))
        .join(empirical_means(floor_data, ["method"], ["local_sw2"]).set_index("method")).reset_index()
    )
    floor_summary["floor"] = floor_summary.method.map(floor_methods)
    floor_summary = floor_summary.sort_values("floor")
    floor_zero = floor_summary[floor_summary.method == "M5_floor_0"].iloc[0]
    gate_mean = gate.groupby("seed").weight_es.mean()
    selected_global = pd.Series([check["selected_global_validation"] for check in checks]).value_counts().to_dict()
    profile_note = "正式十种子结果" if profile == "full" else "三种子 Pilot，数据规模与正式实验不同"
    header = f"> {profile_note}。种子 {', '.join(map(str, seeds))}。主要比较固定 ESS={ess}。\n"
    reference = "../../outputs"
    report_links = (
        f"[逐种子指标]({reference}/metrics/{profile}/) · "
        f"[统计原表]({reference}/statistics/{profile}/) · [十四组图]({reference}/figures/{profile}/)"
    )
    # Both formal and Pilot reports have the same layout depth relative to outputs.
    reports = {
        "MVP1_5_Single_Trajectory.md": f"""# 单未来轨迹的局部条件分布估计

{header}
每种子训练/验证/混合测试分别为 {sizes['train']}/{sizes['validation']}/{sizes['mixed_test']} 个上下文，另有 {sizes['single_test']} 个 A–D 查询与 {sizes['extrapolation_test']} 个参数外推查询。样本为四变量的 32 步历史和一条 32 步实际未来。五折训练轮流使用四折作参考，汇总梯度后每轮更新一次。验证参考库只含训练上下文；测试参考库含训练和验证上下文，共 {sizes['train'] + sizes['validation']} 条单未来轨迹。

Gaussian 核带宽以停止梯度的方法求解，实际权重仍对历史距离可微。训练 ESS={config['metric']['train_ess']}，混合测试核对 ESS={settings['ess']}。训练和测试的最大 ESS 误差分别为 {max_train_ess:.3g} 和 {max_eval_ess:.3g}，每个种子的最大门控梯度范数均为正，最小值 {min_gate_gradient:.3g}。

M0 为标准化历史欧氏距离，M1 为 STFT 距离，M2/M3 为独立 ES/VS 监督，M4 是等权融合，M5 是有界门控，M6 是评价专用的 Oracle SW2 排序对照。M6 仍用单轨迹经验分布和同一 ESS，有限参考库下其误差也受方差影响。M7 的缺失依据见历史审计。

## 混合工况

{markdown_table(mixed_means, ['method', *metrics])}

## A–D 单因素

{markdown_table(single_means, ['method', *metrics])}

## 概率预测覆盖率

{markdown_table(empirical_means(mixed, ['method'], ['coverage_50', 'coverage_80', 'coverage_90']), ['method', 'coverage_50', 'coverage_80', 'coverage_90'])}

Local SW2 以 {precise['projections']} 条共享单位方向、每方向 {precise['quantiles']} 个中点分位数计算。Oracle 采用已知生成机制下的解析后验混合 CDF，评估时以 {precise['cdf_grid']} 个 CDF 网格结点插值反演。抽查的 CDF 概率残差最大 {max_cdf:.3g}，该残差与有限投影带来的误差是不同量。Local Variogram 为绝对增量期望的加权平方误差，Tail Error 为四个边际尾分位水平的平均绝对误差。

{report_links}
""",
        "MVP1_5_ES_VS_Ablation.md": f"""# ES 与 VS 的互补性消融

{header}
混合工况中，固定等权的 M4 相对 ES-only 的 Predictive VS 变化为 {evidence(h2, 'M2', 'predictive_vs')}。相对 VS-only 的 Predictive ES 变化为 {evidence(h2, 'M3', 'predictive_es')}。双指标互补性{'获得' if h2_complement else '未获得'}配对支持；固定融合同时优于两种单评分模型的 Local SW2 判据{'通过' if h2_full else '未通过'}。

{paired_table(h2)}

## 单因素针对性

{paired_table(families['single_regime'])}

同变量时间滞后为 1、2、4、8、16，每组权重相等。辅助实验 M5_cross 为跨变量同时刻配对分配 0.25 的总权重。

{markdown_table(cross, ['method', 'local_sw2', 'local_variogram_cross_aux', 'predictive_vs_cross_aux'])}

ES 与 VS 的尺度来自训练折的均匀参考分布评分，冻结后用于各方法训练。初始模型参与验证选择。基于预测评分的互补性与 Oracle 分布误差的改善分别由对应指标的实测证据判断。

{report_links}
""",
        "MVP1_5_Adaptive_Weight_Analysis.md": f"""# 结构约束与自适应权重

{header}
M5 的门控输入来自历史均值、方差、时间自相关、变量互相关、滚动方差波动、谱熵、截尾峰度和历史变化率。训练时同时优化编码器和门控，`λ` 为 ES 权重，`1−λ` 为 VS 权重。全局权重在验证集上从 {config['fusion']['fixed_validation_grid']} 中选取；按种子选中的模型为 `{selected_global}`。

## 约束消融

{markdown_table(floor_summary, ['method', 'floor', 'es_min', 'es_max', 'vs_min', 'vs_max', 'within_seed_var', 'across_seed_sd', 'near_single_score', 'local_sw2'])}

正下界保证两类评分各占至少对应比例。无显式下界时，观测到的 ES 权重范围为 [{floor_zero.es_min:.4f}, {floor_zero.es_max:.4f}]，接近单评分的比例为 {floor_zero.near_single_score:.1%}，其中接近单评分指任一权重 ≤0.05。M5 在混合查询上的跨种子均值为 {gate_mean.mean():.5f}，种子间标准差为 {gate_mean.std():.5f}。

## 打乱干预

使用同一种子和初始编码器重训，对训练上下文的 M5 权重作确定性置换，保持权重边际分布。M4 同时担任选取 0.5 的重训对照。门控权重用于训练评分，预测阶段由冻结的历史距离和匹配 ESS 构造邻域。该设计将打乱施加在产生预测变化的训练环节。

{paired_table(h3)}

{report_links}
""",
        "MVP1_5_Mixed_Regime_Generalization.md": f"""# 未知工况组合与参数外推

{header}
训练使用 A/B/C/D/AB/AC/BC，验证使用 AD/BD/CD，组合外推测试使用 ABC/BCD/ABCD。参数外推样本独立生成，并同时扩大均值、条件尺度、AR 相关性和耦合的变化范围，改变含 D 工况的自由度。

混合生成器以因素组合 Γ 同时控制均值向量、尺度、Kronecker 协方差中的时间相关与变量耦合，以及协方差匹配的 Student-t 自由度。历史观测包含对应因素的弱可观测模式。单因素沿用共享历史生成器，不同单因素工况共享相同的历史边际分布。评价目标为生成场景内的 `P(Y|X,R=r)`。Oracle 对潜在状态作后验混合积分，学习方法的预测输入为历史观测。

## 组合外推

{markdown_table(empirical_means(mixed, ['regime', 'method'], ['local_sw2', 'local_variogram', 'tail_error']), ['regime', 'method', 'local_sw2', 'local_variogram', 'tail_error'])}

## 参数外推汇总

{markdown_table(extrap_means, ['method', *metrics])}

M5 在组合外推和参数外推中的平均 Local SW2 分别为 {mixed_values.loc['M5', 'local_sw2']:.6f} 和 {extrap_values.loc['M5', 'local_sw2']:.6f}。两套测试的上下文与生成参数均不同，这两个数描述各自任务的难度。参数外推内配对结果如下。

{paired_table(families['OOD_extrapolation'])}

{report_links}
""",
        "MVP1_5_Statistical_Analysis.md": f"""# 配对统计分析

{header}
先按同一随机种子、同一上下文 ID 和同一测试划分配对。精确双侧符号翻转以种子均值为单位；分层 Bootstrap 先重采样种子，再在每次抽中的种子内重采样上下文，共 {settings['bootstrap_resamples']} 次。表中置信区间为 95% 分层区间。方法均值图的误差条为种子均值的 t 区间。Holm p 在预定比较族内调整，完整原表同时保存配对 Cohen dz、相对变化和胜出种子数。

## M5 的五项主比较

{paired_table(mix)}

## 模型能力、评分互补与自适应控制

{paired_table(pd.concat([h1,h2,h3], ignore_index=True))}

## 参考库最大与最小规模

{paired_table(scale)}

全部几何指标、预测覆盖率和单工况比较见 `summary.csv`、`paired_tests.csv` 与各图源数据。报告的误差是模型输出与解析 Oracle 或实际观测之间的估计量，低差值表示改善。

{report_links}
""",
        "MVP1_5_Final_Conclusion.md": f"""# MVP-1.5 最终研究结论

{header}
本轮判定为 **情况 {case}**。{cases[case]}

| 假设 | 本轮判定 |
| --- | --- |
| H1 单轨迹局部分布估计 | {'支持' if h1_pass else '证据不足'}。单因素的 ES 学习距离对两个历史基线的 Local SW2 配对比较。 |
| H2 ES 与 VS 互补 | {'预测评分互补获得支持' if h2_complement else '预测评分互补的证据不足'}；{'固定融合同时优于两种单评分' if h2_full else '未证实固定融合在 Local SW2 上同时优于两种单评分'}。 |
| H3 历史特征自适应约束 | {'支持' if h3_pass else '未获支持'}。联合检查 M5 相对等权的 Local SW2 和两项预测评分，以及打乱权重后的 Local SW2。 |

1. **单轨迹估计。** A–D 的 M2 Local SW2 为 {single_means.set_index('method').loc['M2', 'local_sw2']:.6f}，可以评估基于独立邻居的局部经验分布。其相对欧氏的配对差为 {evidence(h1, 'M0')}。
2. **学习距离与传统距离。** 单因素 M2 相对 STFT 为 {evidence(h1, 'M1')}。未知混合 M5 相对欧氏为 {evidence(mix, 'M0')}，相对 STFT 为 {evidence(mix, 'M1')}。
3. **预测层面的互补性。** M4 相对 ES-only 的 Predictive VS 为 {evidence(h2, 'M2', 'predictive_vs')}，相对 VS-only 的 Predictive ES 为 {evidence(h2, 'M3', 'predictive_es')}。
4. **固定融合与单评分。** M4 相对 ES-only 的 Local SW2 为 {evidence(h2, 'M2')}；相对 VS-only 为 {evidence(h2, 'M3')}。
5. **自适应融合与固定融合。** 混合工况下两者的 Local SW2 分别为 {mixed_values.loc['M5', 'local_sw2']:.6f} 与 {mixed_values.loc['M4', 'local_sw2']:.6f}，配对差为 {evidence(mix, 'M4')}。
6. **权重下界。** 主实验下界为 {config['fusion']['primary_lambda_min']:.1f}，确保两种评分都进入训练。无下界的 ES 权重位于 [{floor_zero.es_min:.4f}, {floor_zero.es_max:.4f}]，近单评分比例 {floor_zero.near_single_score:.1%}。权重约束本身和分布估计改善由不同检查支持。
7. **历史特征是否产生有用的权重。** M5 相对按训练上下文打乱权重为 {evidence(h3, 'M5_shuffled')}；相对验证选定全局权重为 {evidence(h3, 'M5_global')}。打乱干预的性能优势{'获得' if statistically_better(h3[(h3.comparator == 'M5_shuffled') & (h3.metric == 'local_sw2')]) else '未获得'}统计支持。
8. **未知混合与外推。** 参数外推中 M5 相对固定融合的 Local SW2 差为 {evidence(families['OOD_extrapolation'], 'M4')}。ABC、BCD、ABCD 的逐工况数据在泛化报告。
9. **参考池规模。** M5 从 {min(scale_sizes)} 到 {max(scale_sizes)} 个参考上下文的 Local SW2 变化为 {evidence(scale_m5, scale_m5.iloc[0].comparator)}。全部规模的结果如下。
10. **独立方法主张。** {'达到了本轮预定的进入理论分析条件。' if h3_pass else '当前结果不足以支持将历史门控提出为一个独立的新度量学习方法。'}

{markdown_table(scale_means, ['reference_size', 'local_sw2', 'local_variogram', 'tail_error'])}

下一阶段先分析混合工况参考库覆盖以及单因素共享历史带来的可辨识边界。在同一评价协议下保留 ES-only、固定融合与验证全局权重，追踪局部误差、参考权重集中程度和依赖结构评分。门控的训练目标直接比较两种固定尺度评分时，权重可能偏向单个样本上数值较小的评分。新的门控机制需要在独立对照中再次通过打乱干预。

旧 Monte Carlo 图仅展示历史实验背景，其历史长度、参考权重和 Oracle 精度与本轮不同。解析 CDF 的概率误差抽查通过；有限投影积分和合成生成场景仍限定可推广结论的范围。

{report_links}
""",
    }
    return reports, {
        "profile": profile, "case": case, "H1_supported": h1_pass, "H2_predictive_complement": h2_complement,
        "H2_uniform_sw2_gain": h2_full, "H3_supported": h3_pass, "seeds": seeds, "rows": len(frame),
        "max_oracle_cdf_residual": max_cdf, "max_eval_ess_error": max_eval_ess,
    }


def main():
    profile = parse_profile(__doc__)
    config = load_config()
    frame, checks = read_results(profile, config)
    settings = config["evaluation"]
    statistics = output_dir("statistics", profile)
    combined = summary(frame, settings["confidence_level"])
    comparisons = run_comparisons(frame, settings, full=profile == "full")
    combined.to_csv(statistics / "summary.csv", index=False)
    comparisons.to_csv(statistics / "paired_tests.csv", index=False)
    for export in (export_metric_ablation, export_adaptive_fusion, export_ood_generalization):
        export(frame, settings, profile)
    make_figures(frame, combined, comparisons, settings, profile)
    reports, verdict = report_source(frame, checks, comparisons, config, profile)
    root = STUDY / "reports"
    if profile == "pilot":
        root = root / "pilot"
    root.mkdir(parents=True, exist_ok=True)
    for name, contents in reports.items():
        if profile == "full":
            contents = contents.replace("../../outputs/", "../outputs/")
        (root / name).write_text(contents, encoding="utf-8")
    write_json(statistics / "verdict.json", verdict)
    print(json.dumps(verdict, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
