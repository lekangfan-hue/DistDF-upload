# DCLF-MVP1.2 Phase 0：历史实验溯源与完整性审计报告（Provenance Audit）

- **审计时间**：`2026-12-01T14:22:55`
- **Git 分支**：`main`
- **当前 `HEAD` Commit**：`11e50d28e3fa50b18f94a6897d4d9ca61654ca31`
- **MVP-1.2 配置哈希（SHA256）**：`5e579bb71611d29a400fd34fe59b42ff6e2fc84fdf507fb694e29fd218ab0a38`

---

## 1. Git 提交历史与 MVP-1.1 Manifest 对应关系审计（重要发现）

| 审计项 | 实测值 | 说明 |
|---|---|---|
| MVP-1 提交（`f2bc849`） | `f2bc849c7429a7709f6d9b1ea3dd8790d77823ea` | 根提交，仅包含 MVP-1 源码、测试、结果与报告 |
| MVP-1.1 提交（`11e50d28`） | `11e50d28e3fa50b18f94a6897d4d9ca61654ca31` | 直接子提交（`parent == f2bc849`: `True`），新增 `experiments/mvp1_1/` 全部 505 个文件 |
| `experiments/mvp1_1/outputs/logs/run_manifest.json` 记录的 `git_commit` | `f2bc849c7429a7709f6d9b1ea3dd8790d77823ea` | **存在提交时间差（Pre-commit Execution Discrepancy）** |
| `mvp1_1.yaml` 与 `run_manifest.json['config']` 一致性 | `True` | 配置完全一致 |
| MVP-1.1 运行完整性 | `completed=40, failed=0, is_complete=True` | 4 场景 × 10 种子全部完成 |

### 复现性问题如实记录（不修改历史 Manifest）

1. **发现的溯源偏差**：`experiments/mvp1_1/outputs/logs/run_manifest.json` 中记录的 `git_commit` 为 `f2bc849c7429a7709f6d9b1ea3dd8790d77823ea`（即 MVP-1 提交），而非包含 MVP-1.1 代码的 `11e50d28e3fa50b18f94a6897d4d9ca61654ca31`。
2. **成因核查**：MVP-1.1 正式实验在 `2026-12-01 11:13:45–11:30:48` 执行时，`experiments/mvp1_1/` 尚未执行 `git commit`，因此 `git rev-parse HEAD` 捕获到的是父提交 `f2bc849`；全部实验、分析与报告完成后，代码与全部产物一并于提交 `11e50d28` 入库。
3. **处理原则**：严格保留历史 `run_manifest.json` 原貌不做篡改；确认当前 `11e50d28` 中的 `config/mvp1_1.yaml` 与 `run_manifest.json['config']` 逐项一致，且全部原始训练权重与原始 CSV 均完整入库在 `11e50d28` 中。同时在本次 MVP-1.2 中记录全部关键源文件的 SHA256 哈希以保证精确溯源。

---

## 2. 已保存模型权重（`learned_parameters/*.npz`）完整性审计

- **预期权重检查点总数**：`80`（4 场景 × 10 种子 `2036–2045` × `{mse_metric, es_metric}`）
- **校验通过数量**：**`80 / 80`**（全部包含 `lambda_t`, `lambda_f`, `p_t`, `p_f`, `history_shape`, `stft_shape`，无 NaN/Inf，非负且归一化误差 $<10^-5$）
- **异常文件数**：`0`
- **结论**：Phase 4 重新评价可直接**原样加载 MVP-1.1 保存的全部 80 组原始模型权重**，无需重训，确保与 MVP-1.1 历史运行严格对齐。

---

## 3. 关键源文件 SHA256 指纹清单（MVP-1.1 @ `11e50d28`）

| 文件路径 | SHA256 |
|---|---|
| `experiments/mvp1_1/config/mvp1_1.yaml` | `f90f7a9015b79c16ebccee24206e218faceb63ae8861670e27b4709e263e661b` |
| `experiments/mvp1_1/outputs/logs/run_manifest.json` | `573eebe3858a1a368113e9e88e99279c657e559f18666d8b832424eb1258eca8` |
| `experiments/mvp1_1/scripts/analyze_results.py` | `886134660f3d02615aefbca22a2792ab4edec8a0b2e7de4a3ac8f9bfbd722a5d` |
| `experiments/mvp1_1/scripts/generate_report.py` | `2247669597b2325ee7a0fd5aab57e7086de214d21e6fa35e4d76a1431a0392e4` |
| `experiments/mvp1_1/scripts/run_all_experiments.py` | `83284e8ba7ee1e73230b1254fe8e41b6bacbcaefb2f8ef8f223dde9a80cf9784` |
| `experiments/mvp1_1/scripts/run_smoke_test.py` | `7020114789d53600734333f8c3690186248ff00eef572b38b65e61c540d147a7` |
| `experiments/mvp1_1/src/__init__.py` | `e37a808bb352cfc8c306c6393173285b3a86328ef358c645b811b49950052517` |
| `experiments/mvp1_1/src/data_generators.py` | `3c3ae935b983f9a9f32802e4b98b05670f73b216873a54ff9d3a6fe2cca76840` |
| `experiments/mvp1_1/src/distribution_metrics.py` | `a0d01b258fe21b0e78187a7e38cef13a712cc2ad013117e8f0182a4a4553209d` |
| `experiments/mvp1_1/src/experiment_runner.py` | `24daa000112a334da0b3a908cd93b5d2e7b8b1ef1efd6b5d44a8bdf2bf874f35` |
| `experiments/mvp1_1/src/feature_extractor.py` | `636368ae535b845453e65988f087365655c6ffe7609f2b5799592e4e6f8fb9d6` |
| `experiments/mvp1_1/src/metric_methods.py` | `11f61eef915825bb351797f0b8563c18f6030ff71c951d78627a302db6496003` |
| `experiments/mvp1_1/src/posterior_oracle.py` | `dc779aa7ce775a700642e36449bc28a818038b27514bcd5013d5a9e34cfa5ffa` |
| `experiments/mvp1_1/src/statistical_tests.py` | `c72e6f3eac3622d995fc3ce804419c199b60a4bfdbd5e241ba0c127873fd7909` |
