"""Generate P1.1 research figures and the Pilot review report."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.ucg_geometry.src.p11_statistics import contrasts, summarize
from experiments.ucg_geometry.src.p11_metrics import assess

METHODS = ("Bootstrap", "Subsampling", "Ensemble")
COLORS = dict(zip(METHODS, ("#256c82", "#bc6340", "#638248"), strict=True))
GAP_ORDER = ("Near-tie", "Medium-gap", "Large-gap")


def _find(table, **fields):
    for name, value in fields.items():
        table = table[table[name] == value]
    return table


def _value(table, **fields):
    row = _find(table, **fields)
    if len(row) != 1:
        raise ValueError(f"Expected one estimate, found {len(row)} at {fields}")
    return row.iloc[0]


def _formatted(row):
    return f"{row['mean']:.4f} [{row.ci_low:.4f}, {row.ci_high:.4f}]"


def _comparison(row):
    return f"{row.difference:+.4f} [{row.ci_low:+.4f}, {row.ci_high:+.4f}]"


def _table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |",
                      *["| " + " | ".join(map(str, row)) + " |" for row in rows]])


def _save(figure, folder, name):
    for ext in ("png", "pdf"):
        figure.savefig(folder / f"{name}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(figure)


def matched_vote_summary(output, config, profile):
    """Use equally many observational probability votes without rerunning any estimator."""
    rows = []
    for seed in profile["seeds"]:
        with np.load(output / f"seed{seed}_distances.npz", allow_pickle=False) as archive:
            panel_count = sum(name.endswith("_b0_oracle") for name in archive.files)
            for panel in range(panel_count):
                for bank in range(config["bank_count"]):
                    prefix = f"c{panel}_b{bank}"
                    truth = archive[f"{prefix}_oracle"]
                    coarse = archive[f"{prefix}_oracle_coarse"]
                    empirical = f"{prefix}_m0_r1"
                    table = {name: archive[f"{empirical}_{name}"] for name in ("point", "heldout", *METHODS)}
                    for method in METHODS:
                        table[method] = table[method][:, :profile["ensemble_draws"]]
                    for result in assess(table, truth, coarse, profile["candidates"], config["gap_cutoffs"],
                                         config["reliability_bins"], config["interval_coverage"]):
                        if result["kind"] == "ranking" and result["gap"] == "All":
                            rows.append(dict(result, seed=seed, bank=bank, regime_index=panel,
                                             protocol="single_observed", M=0, R=1))
    summaries, _, _ = summarize(pd.DataFrame(rows), config, profile)
    return summaries


def make_figures(frame, summaries, calibration, folder, profile):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.2})
    m, r = max(profile["history_budget"]), max(profile["future_budget"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, target in zip(axes, ("Independent repeat", "Oracle"), strict=True):
        ax.plot([0, 1], [0, 1], color="#8b9397", linestyle="--")
        for method in METHODS:
            part = _find(calibration, protocol="single_observed", target=target, gap="All", method=method).sort_values("predicted")
            ax.errorbar(part.predicted, part.observed, yerr=np.maximum(
                0, np.stack([part.observed - part.ci_low, part.ci_high - part.observed])),
                color=COLORS[method], marker="o", linewidth=1, capsize=2, label=method)
        ax.set(xlim=(0, 1), ylim=(0, 1), title=target, xlabel="Predicted probability", ylabel="Observed frequency")
    axes[-1].legend(frameon=False)
    _save(fig, folder, "reliability_diagram")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for ax, metric, label in zip(axes, ("mean_squared_error", "future_variance"),
                                 ("Distance MSE", "Conditional future variance"), strict=True):
        for h in profile["history_budget"]:
            data = _find(summaries, protocol="factorial", method="Bootstrap", metric=metric, M=h).sort_values("R")
            ax.errorbar(data.R, data["mean"], yerr=np.maximum(0, np.stack([data["mean"]-data.ci_low, data.ci_high-data["mean"]])),
                        marker="o", label=f"M={h}")
        ax.set(xlabel="Future trajectories per cloud (R)", ylabel=label, xticks=profile["future_budget"])
    axes[0].legend(frameon=False)
    _save(fig, folder, "budget_distance_error")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for ax, m_budget in zip(axes, (min(profile["history_budget"]), m), strict=True):
        for r_budget in profile["future_budget"]:
            table = _find(summaries, protocol="factorial", method="Bootstrap", target="Oracle",
                          metric="point_ranking_error", M=m_budget, R=r_budget)
            part = table.set_index("gap").reindex(GAP_ORDER)
            ax.errorbar(range(3), part["mean"], yerr=np.maximum(0, np.stack(
                [part["mean"]-part.ci_low, part.ci_high-part["mean"]])), marker="o", label=f"R={r_budget}")
        ax.set(xticks=range(3), xticklabels=GAP_ORDER, title=f"M={m_budget}", ylabel="Point rank error")
    axes[-1].legend(frameon=False)
    _save(fig, folder, "gap_ranking_error")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    anchor = _find(frame, protocol="factorial", method="Bootstrap", kind="distance", M=m, R=r)
    axes[0].hist(anchor.bias, bins=22, color=COLORS["Bootstrap"])
    axes[0].axvline(0, color="#444444", linewidth=1)
    axes[0].set(xlabel="Query mean distance bias", ylabel="Reference-bank/query cells")
    for method in METHODS:
        observed = _find(frame, protocol="single_observed", method=method, kind="distance")
        axes[1].scatter(observed.predicted_variance, observed.replicate_squared_difference, s=9, alpha=0.35,
                        color=COLORS[method], label=method)
    axes[1].set(xlabel="Resampling variance", ylabel="Independent bank squared difference", xscale="log", yscale="log")
    axes[1].legend(frameon=False)
    _save(fig, folder, "distance_uncertainty")


def generate_report(frame, output: Path, study: Path, config: dict, profile_name: str):
    profile = config[profile_name]
    summary, calibration, boot = summarize(frame, config, profile)
    comparison = contrasts(boot, profile)
    summary.to_csv(output / "cluster_summary.csv", index=False)
    calibration.to_csv(output / "reliability_bins.csv", index=False)
    comparison.to_csv(output / "paired_contrasts.csv", index=False)
    matched = matched_vote_summary(output, config, profile)
    matched.to_csv(output / "matched_vote_summary.csv", index=False)
    scenario = []
    for (split, regime), group in frame.groupby(["split", "regime"]):
        scoped, _, _ = summarize(group.assign(regime_index=0), config, profile)
        scenario.append(scoped.assign(split=split, regime=regime))
    pd.concat(scenario, ignore_index=True).to_csv(output / "summary_by_regime.csv", index=False)
    folder = output / "figures"
    folder.mkdir(exist_ok=True)
    make_figures(frame, summary, calibration, folder, profile)
    reports = study / "reports"
    reports.mkdir(exist_ok=True)
    single = _find(summary, protocol="single_observed", M=0, R=1, gap="All")
    metrics = ("brier", "log_loss", "ece", "accuracy")
    ranking_table = [
        [method, event, *[_formatted(_value(single, method=method, target=event, metric=metric)) for metric in metrics]]
        for event in ("Independent repeat", "Oracle") for method in METHODS
    ]
    uncertainty_table = [
        [method, *[_formatted(_value(single, method=method, target="distance", metric=metric))
                   for metric in ("predicted_variance", "coverage_heldout", "uncertainty_error_spearman", "kendall", "spearman")]]
        for method in METHODS
    ]
    comparison = comparison.set_index(["contrast", "metric"])
    m, r = max(profile["history_budget"]), max(profile["future_budget"])
    min_m, min_r = min(profile["history_budget"]), min(profile["future_budget"])
    anchor = _find(summary, protocol="factorial", method="Bootstrap", M=m, R=r)
    gaps = _find(anchor, target="Oracle", metric="point_ranking_error")
    gap_table = [[gap, _formatted(_value(gaps, gap=gap))] for gap in GAP_ORDER]
    budget_labels = (f"Bootstrap: M {m} minus {min_m} at R={r}", f"Bootstrap: R {r} minus {min_r} at M={m}")
    budget_table = [[label.replace("Bootstrap: ", ""), metric, _comparison(comparison.loc[(label, metric)])]
                    for label in budget_labels
                    for metric in ("mean_squared_error", "future_variance", "adjusted_history_variance", "ranking_error")]
    independent = _find(single, target="Independent repeat", metric="brier")
    matched_table = [[method, *[_formatted(_value(matched, method=method, target=target, metric="brier"))
                               for target in ("Independent repeat", "Oracle")]] for method in METHODS]
    nominal = config["interval_coverage"]
    best = independent.sort_values("mean").iloc[0]
    baseline = _value(single, method="Bootstrap", target="Independent repeat", metric="brier_gain_vs_half")
    cv = _value(single, method="Bootstrap", target="distance", metric="coverage_heldout")
    agreement = [_value(single, method="Bootstrap", target="distance", metric=f"variance_agreement_{method.lower()}")
                 for method in METHODS[1:]]
    diagnostic = _value(single, method="Bootstrap", target="distance", metric="uncertainty_error_spearman")
    mode = "三种子 Pilot" if profile_name == "pilot" else "正式十种子实验"
    note = ("区间仅反映这三个 Pilot 种子的分层重抽样，正式实验仍待审查。" if profile_name == "pilot"
            else "统计单位为正式种子和其中交叉的参考库、查询。")
    out_path = f"../outputs/p1_1/{profile_name}"
    content = f"""# UCG P1.1 {mode} 审查

种子为 {', '.join(map(str, profile['seeds']))}，覆盖 A、B、C、D、混合工况和参数外推，共 {frame.regime_index.nunique()} 个场景切片。{note}

## 数据与估计对象

析因试验以固定历史锚点定义目标条件分布。每个 M 从独立的加噪历史测量中取均值，噪声按冻结生成器的历史通道尺度产生。生成器以该均值为证据，在相同历史重复内生成 R 条独立完整轨迹。独立的评估云与生成排序票的云使用不同随机流。每个 R 使用同一角色云的轨迹前缀。该干预考察同一个固定历史的重复测量精度。

单轨迹试验从训练和验证档案分配 {config['bank_count']} 对互不重叠的观测库，每库 {profile['donor_bank_size']} 个上下文，每个上下文只读一条已观测未来。固定历史欧氏核带宽，ESS 为 {config['kernel_ess']}。估计库与评估库共用查询及候选历史，使用各自参考观测。Bootstrap 重抽完整参考上下文，Subsampling 用一半参考规模衡量扰动，Ensemble 用 {profile['ensemble_draws']} 个互斥参考折。析因试验中的 Ensemble 使用独立模拟云，作为重复采样对照。候选比较共享锚点和同一次重抽。概率使用各方法的实际重抽次数，分辨率和向 0.5 收缩的程度随方法变化。

排序概率取同向次数的对称平滑频率。独立重复方向用于评价排序可重复性，Oracle 总体方向用于评价几何方向。一次排行中所有距离共享同一投影格。Oracle 标签在估计完成后用于打分，分桶边界在运行前固定为 {config['gap_cutoffs']}。粗细分位网格方向稳定子集另有结果。Kendall 和 Spearman 由重抽的平均距离排行计算。

所有区间均为种子重采样及种子内的 Reference Bank × Query 交叉 Bootstrap。查询在每个场景内重采样，同一次种子抽样中所有参考库共享该查询样本。先在每个查询内汇总共用锚点的候选对和重复云。参考候选集合视为固定设计条件。ECE 和可靠性图从重抽后的分箱充分统计量重算。

## 单轨迹排序校准

表中每项为均值与 95% 区间。

{_table(['方法', '目标事件', 'Brier', 'Log Loss', 'ECE', 'Pairwise Accuracy'], ranking_table)}

{_table(['方法', '距离方差估计', '独立库覆盖率', '方差与误差 Spearman', 'Oracle Kendall', 'Oracle Spearman'], uncertainty_table)}

各方法使用相同的前 {profile['ensemble_draws']} 次距离重复与相同频率平滑时，Brier 如下。原始参考预算、有效支持规模和重抽机制仍随方法变化。[等票数敏感性]({out_path}/matched_vote_summary.csv)

{_table(['方法', '独立重复 Brier', 'Oracle Brier'], matched_table)}

## 历史证据和未来采样

最高预算 M={m}、R={r} 的原始估计排序误差按真实间隔分桶。

{_table(['间隔', '排序错误率'], gap_table)}

{_table(['配对变化', '指标', '差和 95% 区间'], budget_table)}

## 五个审查问题

1. **A 单轨迹校准。** {'本样本下，独立重复排序的 Brier 高于 0.5 常数概率基线，校准证据不足。' if (independent['mean'] > 0.25).all() else '独立重复排序的校准需结合区间与 Brier 基线共同判断。'} Bootstrap 的 Brier 改善量为 {_formatted(baseline)}，正值表示优于基线。名义 {nominal:.0%} 的距离区间对独立参考库距离的实际覆盖为 {_formatted(cv)}，方差估计与独立库平方误差的相关为 {_formatted(diagnostic)}。
2. **B 三方法一致性。** Bootstrap 与 Subsampling 的逐查询方差排序相关为 {_formatted(agreement[0])}，与 Ensemble 为 {_formatted(agreement[1])}。报告同时保留方差水平和区间宽度，三类方法的有效参考规模和扰动目标各有定义。
3. **C 间隔解释。** 上表记录 Near-tie、Medium-gap、Large-gap 的错误率。按场景分层结果及配对间隔差保存在数据表中，可检查变化方向在各场景内是否一致。
4. **D M 与 R。** 同历史重复内的未来方差与扣除云均值抽样成分后的历史间方差分别估计。历史间修正后可能出现负的有限样本估计。交互估计和所有预算均在配对对照表。
5. **E 后续候选。** 全票数比较中独立重复 Brier 最低为 {best.method}，{_formatted(best)}。当前结果未确定可用于几何学习的校准估计器。Bootstrap 可作为使用原参考预算的扰动基准，正式阶段需同时复核区间覆盖率、概率校准和不同工况的稳定性。

[总体统计]({out_path}/cluster_summary.csv) · [配对比较]({out_path}/paired_contrasts.csv) · [逐场景统计]({out_path}/summary_by_regime.csv) · [可靠性图]({out_path}/figures/reliability_diagram.pdf) · [距离不确定性]({out_path}/figures/distance_uncertainty.pdf)
"""
    path = reports / ("UCG_P1.1_Pilot.md" if profile_name == "pilot" else "UCG_P1.1.md")
    path.write_text(content, encoding="utf-8")
    print(path, flush=True)
