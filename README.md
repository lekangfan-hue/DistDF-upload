# DCLF-MVP1: Local Future Conditional Distribution Estimation for Non-Stationary Time Series

本工程用于验证核心科学假设：

> **未来预测评分（Energy Score）驱动的历史上下文度量学习，能否比传统欧氏距离、普通 STFT 幅值谱距离及简单时频等权拼接（Concat-Euclidean），更准确地构建非平稳时间序列的局部未来条件分布？**

## 目录结构

```text
DistDF/
├── README.md
├── requirements.txt
├── experiment_config.yaml
├── src/
│   ├── __init__.py
│   ├── data_generators.py       # 三种非平稳合成数据生成器与潜在参数条件 Oracle 采样器
│   ├── feature_extractor.py     # 参考集统计标准化时域与 STFT 对数幅值谱特征提取
│   ├── distance_metrics.py      # Euclidean / STFT / Concat-Euclidean / Learned 距离计算
│   ├── metric_learning.py       # 双层非负对角 Mahalanobis 度量与 Energy Score 优化
│   ├── neighborhood.py          # KNN 邻域构建、Softmax 权重、有效样本量与验证集选参
│   ├── oracle_distribution.py   # 共享 Oracle 样本与共享随机投影方向管理
│   ├── evaluation_metrics.py    # 加权 1D W2、Oracle SW2/SW2²、测试 Energy Score 与邻域质量
│   ├── experiment_runner.py     # 单数据集/单种子/全量实验调度、断点续跑与日志记录
│   └── visualization.py         # 论文级 Matplotlib 图表生成（Figure 1–8，PNG + PDF）
├── scripts/
│   ├── smoke_test.py            # 快速端到端冒烟验证
│   ├── run_experiment.py        # 正式实验执行入口
│   └── analyze_results.py       # 统计显著性分析、汇总表与全部图表生成
├── tests/                       # pytest 单元测试与信息泄漏专项测试
├── results/                     # raw / summary / figures / checkpoints / logs
└── reports/
    └── MVP1_实验报告.md
```

## 快速运行

```bash
conda activate ZJY_python_env
cd ~/zjy_work/DistDF

# 1. 冒烟测试
python scripts/smoke_test.py

# 2. 单元测试与信息泄漏检查
pytest -q

# 3. 运行完整 10 种子正式实验（支持断点续跑；也可指定 --dataset / --seeds）
python scripts/run_experiment.py --config experiment_config.yaml

# 4. 统计分析与图表生成
python scripts/analyze_results.py --config experiment_config.yaml
```
