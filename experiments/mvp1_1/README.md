# DCLF-MVP1.1: Future Conditional Distribution Structure Identification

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
