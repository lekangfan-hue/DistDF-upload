"""Audit the four predecessor experiments before generating new observations."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.mvp1_5_single_trajectory.src.utils.reproducibility import (
    ROOT, STUDY, load_config, output_dir, sha256, write_json,
)

HISTORICAL = {
    "MVP-1.1": [
        "experiments/mvp1_1/config/mvp1_1.yaml",
        "experiments/mvp1_1/src/data_generators.py",
        "experiments/mvp1_1/src/posterior_oracle.py",
    ],
    "MVP-1.2": [
        "experiments/mvp1_2_oracle_validation/config/oracle_validation.yaml",
        "experiments/mvp1_2_oracle_validation/src/posterior_cdf.py",
        "experiments/mvp1_2_oracle_validation/src/posterior_quantile.py",
    ],
    "MVP-1.3": [
        "experiments/mvp1_3_structure_scoring/config/experiment_config.yaml",
        "experiments/mvp1_3_structure_scoring/config/score_config.yaml",
        "experiments/mvp1_3_structure_scoring/src/scoring/variogram_score.py",
    ],
    "MVP-1.4": [
        "experiments/mvp1_4_finite_sample/README.md",
        "experiments/mvp1_4_finite_sample/reports/MVP1_4_Final_Conclusion.md",
        "experiments/mvp1_4_finite_sample/src/analysis/confidence_intervals.py",
    ],
}


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-head", help="Revision in the original working tree at task start")
    args = parser.parse_args()
    config = load_config()
    source = git("rev-parse", "HEAD")
    keys = {
        stage: {path: sha256(ROOT / path) for path in paths}
        for stage, paths in HISTORICAL.items()
    }
    FDAR_candidates = [
        line for line in git("ls-tree", "-r", "--name-only", source, "experiments").splitlines()
        if "fdar" in line.lower()
    ]
    fdar_commits = git("log", "--all", "--oneline", "--regexp-ignore-case", "--grep=FDAR").splitlines()
    config_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in sorted((STUDY / "config").glob("*.yaml"))}
    audit = {
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_base": source,
        "original_workspace_head": args.source_head or source,
        "branch": git("branch", "--show-current"),
        "entry_status": git("status", "--short", "--branch", "--untracked-files=normal"),
        "recent_commits": git("log", "-10", "--oneline"),
        "historical_sha256": keys,
        "config_sha256": config_hashes,
        "seeds": config["split"]["seeds"],
        "fdar": {"candidate_paths": FDAR_candidates, "candidate_commits": fdar_commits, "eligible": False},
    }
    write_json(output_dir("logs", "audit") / "previous_experiments.json", audit)
    rows = ["| 历史阶段 | 文件 | SHA256 |", "| --- | --- | --- |"]
    for stage, hashes in keys.items():
        rows.extend(f"| {stage} | `{path}` | `{value}` |" for path, value in hashes.items())
    cfg_lines = "\n".join(f"- `{path}` — `{value}`" for path, value in config_hashes.items())
    text = f"""# MVP-1.5 历史实验审计

实验基于 `{source}`，工作分支为 `{audit["branch"]}`。原工作树任务起点为 `{audit["original_workspace_head"]}`。新实验在独立稀疏工作树中运行，历史数据可通过 Git 读取。

- MVP-1.1 提供 A/B/C/D、共享历史观测模型和未来采样。保留四变量、32 步未来、潜在状态数与未来分布参数。按本次要求将历史窗口从旧配置的 64 步设为 32 步，使用历史模板算法重新校准信号幅值。
- MVP-1.2 提供精确条件混合分布和一维投影 CDF。新实验分别使用生成器和评价接口，生成数据时每条历史仅观测一条未来，评价时才计算后验。
- MVP-1.3 提供同变量时间滞后组 1、2、4、8、16 及等组归一化。训练全部采用本次的单观测交叉拟合。
- MVP-1.4 提供 Holm 校正与配对重采样思路。保留种子 2036–2045。本次训练使用新划分和训练评分尺度。
- FDAR 的文件路径线索数为 {len(FDAR_candidates)}，提交主题线索数为 {len(fdar_commits)}。仓库内缺少可核对的同等条件实现及训练清单，M7 不进入比较。记录的训练方法仅使用本实验观测。
- 旧 Monte Carlo 数值只作为不同协议的历史背景，从旧提交的结果 CSV 取值并单独标注。

## 关键文件

{chr(10).join(rows)}

## 新实验配置

{cfg_lines}
"""
    destination = STUDY / "reports" / "MVP1_5_Previous_Audit.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text, encoding="utf-8")
    print(destination)
    print(json.dumps(audit["fdar"], ensure_ascii=False))


if __name__ == "__main__":
    main()
