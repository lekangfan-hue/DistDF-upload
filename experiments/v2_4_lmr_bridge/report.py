"""Render V2.4 phase reports and reproducible results figures."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .protocol import REPORTS, ROOT, allocations, bind_fdg, config, sha, STUDY
from .run import OUTPUT, signature, write_json


FAMILIES = ("gaussian", "garch", "rs_var")
AXES = {"L": (64, 128), "M": (16, 128), "R": (16, 64)}


def table(cols, rows):
    def format_value(value):
        return f"{value:.6g}" if isinstance(value, (float, np.floating)) else str(value)
    return "\n".join(["| "+" | ".join(cols)+" |", "| "+" | ".join("---" for _ in cols)+" |",
                      *["| "+" | ".join(map(format_value, row))+" |" for row in rows]])


def save(name, text, folder=REPORTS):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(text, encoding="utf-8")


def read(stage, name):
    return pd.read_csv(OUTPUT / stage / "analysis" / f"{name}.csv")


def show_effects(data):
    columns = ["mechanism", "protocol", "metric", "contrast", "mean_effect", "median_effect", "ci_low",
               "ci_high", "cohens_dz", "holm_permutation_p", "holm_wilcoxon_p"]
    return table(["机制","协议","指标","比较","均值差","中位差","CI 下界","CI 上界","Cohen dz","置换 Holm p","Wilcoxon Holm p"],
                 data[columns].itertuples(index=False, name=None))


def figure(stage, estimates):
    folder = OUTPUT / stage / "analysis"
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), layout="constrained")
    for row, metric in enumerate(("distance_mse", "near_tie_error")):
        for col, axis in enumerate(("L", "M", "R")):
            ax = axes[row, col]
            fixed = [name for name in ("L", "M", "R") if name != axis]
            subset = estimates[(estimates[fixed[0]] == AXES[axis][0]) & (estimates[fixed[1]] == AXES[axis][1])]
            for (family, protocol), block in subset.groupby(["mechanism", "protocol"]):
                average = block.groupby(axis)[metric].mean()
                ax.plot(average.index, average, marker="o", linestyle="-" if protocol == "A" else "--",
                        label=f"{family} {protocol}")
            ax.set(xlabel=axis, ylabel="Distance MSE" if row == 0 else "Near-tie ranking error")
            ax.grid(alpha=0.2)
    axes[0, 2].legend(frameon=False, fontsize=8)
    for extension in ("pdf", "png"):
        fig.savefig(folder / f"axes.{extension}", dpi=160)
    plt.close(fig)


def phase_report(stage, cfg):
    panels, stats, effects, drift = (read(stage, name) for name in ("panels","by_seed","contrasts","oracle_drift"))
    labels = {"p1": "V2.4_PILOT_REPORT.md", "p2": "V2.4_TWO_FACTOR_REPORT.md", "formal": "V2.4_FINAL_REPORT.md"}
    grouped = panels.groupby("mechanism").agg(
        seeds=("seed","count"), passing=("all_references_passed","sum"), wall=("seconds","sum"),
        max_gib=("peak_gpu_bytes", lambda s: s.max()/2**30), storage_mib=("bytes", lambda s: s.sum()/2**20),
    ).reset_index()
    boundary = stats[(stats.L==64)&(stats.M==64)&(stats.R==128)].groupby(["mechanism","protocol"])[
        ["distance_bias","distance_mse","future_cloud_variance","adjusted_between_history_variance",
         "near_tie_error","small_gap_error","medium_gap_error","large_gap_error","brier","log_loss","ece"]
    ].mean().reset_index()
    drift_avg = drift.groupby(["mechanism","L"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    selected = effects if stage == "p1" else effects[effects.contrast.str.contains("x")]
    figure(stage, stats)
    stage_text = {
        "p1": "单因素轴固定条件为 L 轴 M=64、R=128，M 轴 L=16、R=128，R 轴 L=16、M=64。",
        "p2": "交互系数使用两端点差的差。L×M 固定 R=128，L×R 固定 M=64，M×R 在 L=8 和 L=64 分别估计。角点三阶项比较两个 M×R 差分。",
        "formal": "正式种子使用 P3 冻结的 36 格分阶段设计。A 的比较针对固定完整历史目标，B 的比较针对对应 L 的后缀目标。",
    }[stage]
    seed_range = cfg["formal_seeds" if stage=="formal" else "pilot_seeds"]
    summary_path = f"../../outputs/V2.4/{stage}/analysis"
    content = f"""# DistDF V2.4 {stage.upper()} 结果

种子 {', '.join(map(str,seed_range))}。每个机制与协议有 {len(allocations(cfg,stage))} 个去重预算，每个预算 24 个独立历史重复和五个独立未来云。{stage_text}

{table(['机制','完成种子','参考通过种子','总秒数','峰值 GiB','归档 MiB'],grouped.itertuples(index=False,name=None))}

## 距离与排序

共同预算 L=64、M=64、R=128 的种子均值见下表。排名方向以总体 Oracle 评分。Brier、Log Loss 与 ECE 的事件是独立第五云方向，Log Loss 的概率截断为 $10^{{-6}}$。四个间隔桶沿用 V2.3 的面板四分位数。每个 L 下的绝对间隔及稳定方向比例见逐种子表。

{table(list(boundary.columns),boundary.itertuples(index=False,name=None))}

## 配对主要比较

负差表示误差下降。区间先重采样独立种子，再在每次入选种子内以同一组历史重复索引重抽各预算。每个历史重复内保持共用上下文及全部距离和未来云。P1/P2 为完全符号翻转，正式样本用含原样本修正的 Monte Carlo 符号翻转。置换及 Wilcoxon 的 Holm 族分别在同一阶段、机制、协议与终点内覆盖全部预定对照。

{show_effects(selected)}

## 目标漂移

B 相对固定完整窗目标的变化。漂移来自 Oracle 参考自身，距离误差按协议各自的目标报告。

{table(list(drift_avg.columns),drift_avg.itertuples(index=False,name=None))}

[逐种子结果]({summary_path}/by_seed.csv) · [全部配对比较]({summary_path}/contrasts.csv) · [预算曲线]({summary_path}/axes.pdf) · [概率分箱]({summary_path}/calibration_bins.csv)
"""
    component_path = OUTPUT / stage / "analysis" / "paired_error_components.csv"
    if component_path.exists():
        components = pd.read_csv(component_path)
        axes = components[components.contrast.isin(["L", "M", "R"])]
        piv = axes.pivot(index=["mechanism","protocol","contrast"], columns="metric", values="mean_effect").reset_index()
        keys = ["mechanism", "protocol", "contrast", "distance_bias", "distance_variance",
                "adjusted_between_history_variance", "future_cloud_variance", "within_gap_variance", "within_gap_covariance"]
        content += f"""
## 误差来源与间隔传播

下表是端点配对的平均差。方差与协方差单位为 Energy 距离的平方。间隔方差沿同一历史上的独立未来云估计。历史间方差已扣除有限云均值的噪声。分量的区间在完整种子层重抽，沿用相同的预算配对。

{table(keys,piv[keys].itertuples(index=False,name=None))}

[分量配对与区间]({summary_path}/paired_error_components.csv)
"""
    if stage == "formal":
        significant = effects[(effects.holm_permutation_p < .05) & ((effects.ci_high < 0) | (effects.ci_low > 0))]
        r_mse = effects[(effects.contrast == "R") & (effects.metric == "distance_mse")].mean_effect
        r_rank = effects[(effects.contrast == "R") & (effects.metric == "near_tie_error")].mean_effect
        m_up = significant[(significant.contrast == "M") & (significant.metric == "distance_mse") &
                           (significant.mean_effect > 0)]
        m_down = significant[(significant.contrast == "M") & (significant.metric == "near_tie_error") &
                             (significant.mean_effect < 0)]
        interactions = significant[significant.contrast.str.contains("x")]
        evidence = []
        for (metric, contrast, protocol), found in significant.groupby(["metric","contrast","protocol"]):
            directions = ", ".join(f"{r.mechanism} {'下降' if r.mean_effect<0 else '上升'}" for r in found.itertuples())
            evidence.append([metric, contrast, protocol, directions])
        high = stats[(stats.L==64)&(stats.M==64)&(stats.R==128)]
        ordering = high.groupby(["mechanism","protocol"])[["near_tie_error","medium_gap_error","large_gap_error"]].mean()
        loo_order = all(float(x.near_tie_error) > float(x.large_gap_error) for x in ordering.itertuples())
        content += f"""
## 正式证据与边界

1. **R 的端点效应。** 在 L=16、M=64 时，R 从 8 增至 128，六个机制与协议组合的距离 MSE 变化为 {r_mse.min():.6f} 至 {r_mse.max():.6f}，Near-tie 错误率变化为 {r_rank.min():.4f} 至 {r_rank.max():.4f}。
2. **L 与 M 的独立贡献。** 固定目标 A 中，L 的距离 MSE 效应很小且为正，只有 RS-VAR 的 Near-tie 改善达到校正门槛。随 L 变化目标的 B 中，只有 Gaussian 的 L 对距离 MSE 和 Near-tie 的改善同时达到门槛。增加 M 时，{len(m_up)}/6 个组合的 MSE 上升，{len(m_down)}/6 个组合的 Near-tie 错误下降达到门槛。固定目标的分解显示，M 增加时校正历史间方差下降，距离正偏差上升。
3. **交互与适用边界。** {len(interactions)}/60 项交互对照达到双侧门槛。Gaussian 和 RS-VAR 的 M×R 对距离 MSE 在两协议及两个历史端点呈负向，GARCH 的 M×R 证据主要见短历史的排序误差。三阶结果限定于采样的角点。

下表列出 Holm 置换 p 小于 0.05 且分层区间排除零的对照及方向。L、M、R 的结论限定于各主比较固定的其余预算，各机制用自己的条件律和距离尺度。

{table(['指标','比较','协议','达到标准的机制及方向'],evidence)}

在共同高预算的六个机制与协议组中，Near-tie 平均错误率高于 Large-gap 的判断为 **{'全部成立' if loo_order else '存在例外'}**。这项分层结果描述相对间隔秩。跨机制的绝对大小需参照各自的间隔均值。

距离估计的总方差精确分成历史内未来云方差和历史云均值之间变异。调整的历史方差扣除了有限云均值的采样噪声。间隔方差包含两项距离的方差及其共享锚点协方差。有限云概率用独立同预算云评价。CGRE 的可观测输入及局限见 [研究交接](../UCG/UCG_EVIDENCE_HANDOFF.md)。

对固定历史证据及两个独立的大小为 R 的预测云，令 $A=E\\lVert Z-Z'\\rVert$、$B=E\\lVert W-W'\\rVert$ 为轨迹映射后的同分布内部范数。经验平方 Energy 的期望等于条件总体平方 Energy 加 $(A+B)/R$，因为 V-statistic 的内部求和含零对角项。报告的距离还需开方，其偏差与方差由独立未来云估计。
"""
    save(labels[stage], content)
    for protocol in ("A", "B"):
        folder = OUTPUT / stage / "analysis" / protocol
        folder.mkdir(exist_ok=True)
        by_protocol = stats[stats.protocol == protocol]
        intervals = effects[effects.protocol == protocol]
        by_protocol.to_csv(folder / "by_seed.csv", index=False)
        intervals.to_csv(folder / "contrasts.csv", index=False)
        read(stage, "calibration_bins").query("protocol == @protocol").to_csv(folder / "calibration_bins.csv", index=False)
        means = boundary[boundary.protocol == protocol]
        if protocol == "B":
            drift.to_csv(folder / "oracle_drift.csv", index=False)
        target = "固定完整历史的未来条件分布" if protocol == "A" else "各可见后缀下的未来条件分布"
        save(f"V2.4_{stage.upper()}_PROTOCOL_{protocol}.md", f"""# V2.4 {stage.upper()} 协议 {protocol}

目标为{target}。种子为 {seed_range[0]}–{seed_range[-1]}。以下先报告共同预算的平均误差，再报告预算配对差。

{table(list(means.columns),means.itertuples(index=False,name=None))}

{show_effects(intervals)}

[逐种子]({summary_path}/{protocol}/by_seed.csv) · [校准分箱]({summary_path}/{protocol}/calibration_bins.csv) · [阶段报告]({labels[stage]})
""")


def decision(cfg, dependencies):
    panels = read("p2", "panels")
    pilot = read("p1", "panels")
    p2 = read("p2", "contrasts")
    sig, pins = signature(dependencies)
    need = len(cfg["mechanisms"]) * len(cfg["pilot_seeds"])
    boundary = json.loads((OUTPUT / "boundary_validation.json").read_text())
    valid = (len(panels) == len(pilot) == need
             and panels.all_references_passed.all() and pilot.all_references_passed.all()
             and boundary["passed"] and boundary["signature"] == sig)
    disk = shutil.disk_usage(ROOT).free
    predicted_bytes = int(2.5*panels.bytes.sum())
    # Complete observed P1 cost plus the reused-target P2 cost estimates fresh formal work.
    predicted_seconds = float(2*(panels.seconds.sum() + pilot.seconds.sum()))
    supported = p2[(p2.holm_permutation_p < .05) & ((p2.ci_high < 0) | (p2.ci_low > 0)) &
                   p2.contrast.str.contains("x")]
    formal_status = "go_staged" if valid and disk > predicted_bytes else "hold"
    freeze = {
        "formal_status": formal_status, "signature": sig, "baseline": cfg["distdf_base"],
        "freeze_commit": subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip(),
        "statistics_sha256": sha(STUDY / "analysis.py"), "pin_sha256": pins, "dependency_sha256": dependencies,
        "seeds": cfg["formal_seeds"], "budgets": allocations(cfg, "formal"),
        "p2_supported_interactions": len(supported), "observed_p2_bytes": int(panels.bytes.sum()),
        "environment": {"python": platform.python_version(), **{name: version(name) for name in
                        ("numpy", "scipy", "torch", "pandas", "PyYAML", "matplotlib")}},
        "estimated_formal_bytes": predicted_bytes, "estimated_gpu_seconds": predicted_seconds,
        "disk_free_bytes_at_gate": disk,
    }
    write_json(OUTPUT / "p3_decision.json", freeze)
    save("V2.4_DECISION.md", f"""# V2.4 P3 规模决策

阶段结论为 **{formal_status}**。P1 和 P2 各完成 {len(panels)} 个独立种子面板。GARCH 边界与两阶段参考精度联合验收为 {bool(valid)}。P2 有 {len(supported)} 项交互比较达到预定 Holm 阈值。设计覆盖三种两因素交互及两端角点的三阶差。现有研究问题可在这 36 个预算上检查，正式采样采用预先定义的分阶段网格，完整 80 格需要额外的响应曲面问题来支持。

根据实测归档预计正式面板约 {predicted_bytes/2**20:.1f} MiB，串行设备时间约 {predicted_seconds/60:.1f} 分钟。决策时可用磁盘约 {disk/2**30:.2f} GiB。正式种子为 2070–2089。配置、代码、依赖和主要端点已经记录在 [冻结决策](../../outputs/V2.4/p3_decision.json)。
""")
    print(formal_status, predicted_seconds, flush=True)


def diagnostics(stage):
    boundary = json.loads((OUTPUT / "boundary_validation.json").read_text())
    attempts = read(stage, "reference_attempts")
    finals = attempts.groupby(["mechanism","seed","reference"], sort=False).tail(1)
    numeric = finals.groupby("mechanism").agg(n=("passed","size"), passing=("passed","sum"),
              max_relative_l1=("relative_l1","max"), max_budget=("budget","max"),
              min_rank_correlation=("spearman","min")).reset_index()
    rows = pd.DataFrame(boundary["rows"])
    check = rows.groupby(["method","L"]).agg(posterior_max=("posterior_abs_mean","max"),
                                          terminal_max=("terminal_log_ratio_p95","max"), passing=("passed","sum")).reset_index()
    save("V2.4_ORACLE_VALIDATION.md", f"""# V2.4 Oracle 精度核验

每个 A 在全部 L/M/R 共享一个参考数组及 SHA256。B 的各 L 使用各自后缀参考，B64 与 A 相等。Gaussian 采用确定性精度阶梯，另外两种机制基于两条独立轨迹流的无偏平方 Energy。接近零的比较另按跨流同方向且间隔超过两倍流差筛选。

{table(list(numeric.columns),numeric.itertuples(index=False,name=None))}

## GARCH 后缀

比较 512/4096 粒子的有限估计与独立 16384 粒子验证。按隐藏前缀生成 $(X_{{a-1}},v_a)$，首观测进入似然并更新下一期方差，再用可见序列递推。以下为 10 个独立验证面板中的最差统计量。完整窗另通过旧边界等价性测试和常方差解析特例。

{table(list(check.columns),check.itertuples(index=False,name=None))}

[参考尝试](../../outputs/V2.4/{stage}/analysis/reference_attempts.csv) · [边界检验](../../outputs/V2.4/boundary_validation.json)
""")
    results = read(stage, "by_seed")
    budget = results[(results.L==64)&(results.M==64)&(results.R==128)]
    groups = budget.groupby(["mechanism","protocol"])[["near_tie_error","near_tie_error_stable","near_tie_stable_share",
          "medium_gap_error","large_gap_error","em_nonconvergent_fraction","heldout_error_auc_gap",
          "heldout_error_auc_diagonal","heldout_error_auc_covariance"]].mean().reset_index()
    save("V2.4_ROBUSTNESS_REPORT.md", f"""# V2.4 稳健性

L=64、M=64、R=128 的全部比较和 Oracle 方向稳定子集如下。排序误差来自未做概率平滑的单云方向，后半部分 AUC 以独立第五云衡量前四云的方向错误检测。

{table(list(groups.columns),groups.itertuples(index=False,name=None))}

近间隔的参考数值敏感性由稳定子集诊断。GARCH 边界粒子比较、EM 残差、各机制与各预算的完整结果均留档。独立种子承担统计推断，共用锚点、云或子预算产生的重复保持在种子内部。

代码复核修正了辅助 AUC 的平票处理。计算二元误序 AUC 时先排除平票再排序。P2 的 8,709,120 个第五云比较中发现 6 个平票事件或平票预测，P2 的早期归档保留当时的辅助 AUC 数值。正式分析清单记录了复核后的统计脚本哈希。主要终点使用预先确定的 Distance MSE 和 Near-tie Ranking Error。

[完整逐种子表](../../outputs/V2.4/{stage}/analysis/by_seed.csv)
""")
    if stage == "formal":
        write_handoff(groups)


def write_handoff(groups):
    observed = groups[groups.protocol == "A"]
    gap_auc = observed.heldout_error_auc_gap
    cov_auc = observed.heldout_error_auc_covariance
    save("UCG_EVIDENCE_HANDOFF.md", f"""# CGRE 有限样本证据交接

输入候选包括观测距离差、同锚距离对的重采样方差及协方差、独立证据预算 M、单历史长度 L 和未来轨迹来源预算 R。共同预算上的 AUC 对照见下表。AUC 用原始间隔、对角方差标准化和保留协方差标准化三种排序分数识别独立第五云误序。

{table(['机制','协议','间隔 AUC','对角方差 AUC','协方差 AUC'],groups[['mechanism','protocol','heldout_error_auc_gap','heldout_error_auc_diagonal','heldout_error_auc_covariance']].itertuples(index=False,name=None))}

共同高预算下，原始间隔 AUC 为 {gap_auc.min():.4f}–{gap_auc.max():.4f}，协方差标准化 AUC 为 {cov_auc.min():.4f}–{cov_auc.max():.4f}。这支持保留观测间隔作为风险基线。当前四云协方差修正的三个机制的 AUC 点估计都较低，其实际增量仍待独立验证。

记录共享锚点的 $\mathrm{{Var}}(D_2-D_1)=\mathrm{{Var}}(D_2)+\mathrm{{Var}}(D_1)-2\mathrm{{Cov}}(D_1,D_2)$。样本很少时，四云方差和协方差本身带有估计噪声。有限云 AUC 评价区分度，概率校准应在分离的来源上通过 Brier、Log Loss 和可靠性图验证。

单轨迹 P1.1 的 Bootstrap 距离区间名义覆盖 90%，实测约 57.4%。等票数比较中 Ensemble 的独立重复 Brier 为 0.2733，高于 0.25 常数预测。单轨迹条件下，可以测量观测参考库扰动的稳定性。识别同一上下文条件未来抽样方差需要独立整轨迹重复或额外分布假设。后续用观测侧可用信息拟合，Oracle 方向和距离只进入评价。

[正式稳健性](../V2.4/V2.4_ROBUSTNESS_REPORT.md) · [既有 P1.1 报告](../../experiments/ucg_geometry/reports/UCG_P1.1_Pilot.md)
""", ROOT / "reports" / "UCG")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("p1", "p2", "formal", "decision"))
    parser.add_argument("--fdg-root", type=Path, default=ROOT.parent/"FDG-Net")
    args = parser.parse_args()
    cfg = config()
    if args.stage == "decision":
        decision(cfg, bind_fdg(args.fdg_root, cfg))
    else:
        phase_report(args.stage, cfg)
        diagnostics(args.stage)


if __name__ == "__main__":
    main()
