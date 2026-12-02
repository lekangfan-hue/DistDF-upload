# DCLF-MVP-1.3 历史实验审计报告（Provenance Audit）

- **审计时间 (UTC)**: `2026-12-01T09:17:43.946945+00:00`
- **当前 Git 分支 / HEAD**: `main` / `78438499f90094999985d0ba25a282cc50d522cc`
- **HEAD 提交信息**: `Add DCLF-MVP1.2 Analytic Posterior Oracle validation and 10-seed re-evaluation`
- **历史代码保护校验**: MVP-1 核心目录干净=`True` | MVP-1.1 干净=`True` | MVP-1.2 干净=`True`

## 1. Git 提交历史与 Manifest 对应关系

最近 5 条提交记录：
```text
7843849 Add DCLF-MVP1.2 Analytic Posterior Oracle validation and 10-seed re-evaluation
11e50d2 feat(DCLF-MVP1.1): add future conditional distribution structure identification experiment
f2bc849 feat(DCLF-MVP1): complete local future conditional distribution estimation experiment
```

- **MVP-1.1 Manifest**: 记录 `git_commit = f2bc849...`（在实验完成后统一提交为 `11e50d2`），`40/40` 任务完整，原始配置与 `mvp1_1.yaml` 一致。
- **MVP-1.2 Manifest**: 记录 `git_commit = 11e50d2...`（在实验完成后统一提交为 `7843849`），`40/40` 任务完整。核对 `mvp1_2_manifest.json` 中记录的源文件 SHA256 与当前磁盘文件：
  - 差异项数量：`1`（注：`generate_report.py` 在 Phase 6 润色图表后于 `7843849` 提交，所有核心计算与统计模块哈希 100% 一致；详见下方说明）。
  - `DIFF: experiments/mvp1_2_oracle_validation/scripts/generate_report.py (manifest=e4044d7f208a vs disk=017018a24e94)`

## 2. 历史模型权重完整性

- 检查目录：`experiments/mvp1_1/outputs/weights/learned_parameters/`
- 结果：**80 / 80** 个 `.npz` 权重文件全部存在、结构有效且无 NaN/Inf。
- MVP-1.3 中的 `M1 (MSE-Metric)` 将直接只读加载上述历史权重，不重训、不修改原有基线。

## 3. 历史基准指标复核（MVP-1.2 解析 Oracle 基准）

| 场景 | 方法 | Local SW2 ↓ | Distance Spearman ↑ | Recall@30 ↑ |
|---|---|---:|---:|---:|
| `scenario_a_mean` | `euclidean` | 0.8529 | 0.0888 | 0.0752 |
| `scenario_a_mean` | `mse_metric` | 0.8150 | 0.1227 | 0.0825 |
| `scenario_a_mean` | `es_metric` | 0.8098 | 0.1284 | 0.0851 |
| `scenario_b_variance` | `euclidean` | 0.3661 | 0.0689 | 0.0708 |
| `scenario_b_variance` | `mse_metric` | 0.3671 | 0.0454 | 0.0614 |
| `scenario_b_variance` | `es_metric` | 0.3556 | 0.1065 | 0.0751 |
| `scenario_c_correlation` | `euclidean` | 0.0802 | 0.0769 | 0.0724 |
| `scenario_c_correlation` | `mse_metric` | 0.0801 | 0.0432 | 0.0594 |
| `scenario_c_correlation` | `es_metric` | 0.0799 | 0.0554 | 0.0634 |
| `scenario_d_tails` | `euclidean` | 0.1748 | 0.0681 | 0.0698 |
| `scenario_d_tails` | `mse_metric` | 0.1537 | 0.0277 | 0.0593 |
| `scenario_d_tails` | `es_metric` | 0.1662 | 0.0450 | 0.0635 |

复核确认 Scenario B 历史基准完全吻合：
- `MSE-Metric`: Local SW2=`0.3671`, Spearman=`0.0454`, Recall@30=`0.0614`
- `ES-Metric`: Local SW2=`0.3556`, Spearman=`0.1065`, Recall@30=`0.0751`

## 4. 历史配置与 MVP-1.3 参数对齐说明（严格遵循不静默修改原则）

| 参数项 | 任务书示例默认值 | 历史 MVP-1.1 / 1.2 实际值 | MVP-1.3 采用值与原因 |
|---|---:|---:|---|
| `history_length` | 32 | **64** | **严格保留 64**（维持相同历史生成模型与 80 个历史权重兼容性） |
| `history_channels` | 4 | **4** | 一致（4） |
| `prediction_length` | 32 | **32** | 一致（32） |
| `metric_train_size` | 1200 | **1200** | 一致（1200） |
| `reference_size` | 600 | **600** | 一致（600） |
| `validation_size` | 400 | **400** | 一致（400） |
| `test_size` | 64 (子集) / 600 | **600** | **Oracle 诊断沿用 64×128 子集；正式度量评价严格保留全部 600 测试查询 × 600 参考库** |
| `seeds` | 2036–2045 | **2036–2045** | 一致（10 种子） |
| `M1 (MSE-Metric)` 架构 | 统一编码器对比 | `TwoLevelDiagonalMetric` (370 参数) | **M1 严格保留历史权重不修改**；M2–M7 使用统一 `f_phi + A_theta` 架构（32 维嵌入），另单列辅助 `Mean-only-Control` 消融架构差异 |

## 5. 关键历史文件 SHA256 清单

| 文件路径 | SHA256 (前 16 位) |
|---|---|
| `experiments/mvp1_1/config/mvp1_1.yaml` | `f90f7a9015b79c16` |
| `experiments/mvp1_1/src/__init__.py` | `e37a808bb352cfc8` |
| `experiments/mvp1_1/src/data_generators.py` | `3c3ae935b983f9a9` |
| `experiments/mvp1_1/src/distribution_metrics.py` | `a0d01b258fe21b0e` |
| `experiments/mvp1_1/src/experiment_runner.py` | `24daa000112a334d` |
| `experiments/mvp1_1/src/feature_extractor.py` | `636368ae535b8454` |
| `experiments/mvp1_1/src/metric_methods.py` | `11f61eef915825bb` |
| `experiments/mvp1_1/src/posterior_oracle.py` | `dc779aa7ce775a70` |
| `experiments/mvp1_1/src/statistical_tests.py` | `c72e6f3eac3622d9` |
| `experiments/mvp1_1/scripts/analyze_results.py` | `886134660f3d0261` |
| `experiments/mvp1_1/scripts/generate_report.py` | `2247669597b2325e` |
| `experiments/mvp1_1/scripts/run_all_experiments.py` | `83284e8ba7ee1e73` |
| `experiments/mvp1_1/scripts/run_smoke_test.py` | `7020114789d53600` |
| `experiments/mvp1_2_oracle_validation/config/oracle_validation.yaml` | `464b3ba2c50870b0` |
| `experiments/mvp1_2_oracle_validation/src/__init__.py` | `278649e51911e510` |
| `experiments/mvp1_2_oracle_validation/src/analytic_sliced_wasserstein.py` | `37807e569f508140` |
| `experiments/mvp1_2_oracle_validation/src/distance_alignment.py` | `9bc8b108b354f0ed` |
| `experiments/mvp1_2_oracle_validation/src/metric_re_evaluation.py` | `71e5307d89e81916` |
| `experiments/mvp1_2_oracle_validation/src/numerical_validation.py` | `82315d70b9d89579` |
| `experiments/mvp1_2_oracle_validation/src/oracle_validation.py` | `f684b9e06352a31e` |
| `experiments/mvp1_2_oracle_validation/src/posterior_cdf.py` | `69202c368fb078eb` |
| `experiments/mvp1_2_oracle_validation/src/posterior_quantile.py` | `ba825261144b35bc` |
| `experiments/mvp1_2_oracle_validation/src/statistical_analysis.py` | `8c63f77a6911cabb` |
| `experiments/mvp1_2_oracle_validation/scripts/audit_mvp1_1.py` | `36beb37ce9978151` |
| `experiments/mvp1_2_oracle_validation/scripts/generate_report.py` | `017018a24e9474cb` |
| `experiments/mvp1_2_oracle_validation/scripts/run_convergence.py` | `6bfd98d1a71c0029` |
| `experiments/mvp1_2_oracle_validation/scripts/run_metric_reevaluation.py` | `2625991f732b2454` |
| `experiments/mvp1_2_oracle_validation/scripts/run_oracle_tests.py` | `3b48682b8035931c` |
| `experiments/mvp1_3_structure_scoring/config/experiment_config.yaml` | `8c09777e49b8c24a` |
| `experiments/mvp1_3_structure_scoring/config/metric_config.yaml` | `050dd33d16df3c0c` |
| `experiments/mvp1_3_structure_scoring/config/oracle_config.yaml` | `46b3117b959686ca` |
| `experiments/mvp1_3_structure_scoring/config/score_config.yaml` | `ff9aea07dd753e3e` |