# DistDF MVP-1.5 单轨迹自适应分布几何实验

本实验用单条已观测未来、五折交叉拟合与匹配 ESS 局部分布估计，比较历史欧氏、STFT、ES、VS、固定融合和有界门控。学习距离是 32 维嵌入上的欧氏范数，嵌入可以把不同历史映射到同一点。Gaussian 核使用该范数的平方，所有方法应用同一 ESS 控制。

A–D 复用历史生成机制。混合工况以组合 \(\Gamma\) 选择均值、尺度、时间相关、变量耦合和尾厚，并在混合历史中加入弱因素模式。参数外推改变各区间。评价 Oracle 的目标为生成场景内的 \(P(Y\mid X,R=r)\)，只在冻结训练模型后用于参考分布、结构误差及距离排序。训练接口仅接收训练和验证观测。

## 复现

在独立工作树的仓库根目录执行。PyTorch、NumPy、SciPy、pandas、PyYAML、Matplotlib 和 pytest 已通过本次环境验证，正式运行使用 CUDA。

```bash
conda activate ZJY_python_env
study=experiments/mvp1_5_single_trajectory

python "$study/scripts/audit_previous.py"
python "$study/scripts/generate_dataset.py" --pilot
python -m pytest "$study/tests" -v
python "$study/scripts/run_single_trajectory.py" --pilot
python "$study/scripts/run_single_trajectory.py" --full

python "$study/scripts/run_metric_ablation.py"
python "$study/scripts/run_adaptive_fusion.py"
python "$study/scripts/run_ood_generalization.py"
python "$study/scripts/generate_report.py"
```

`run_single_trajectory.py --full` 按所选种子生成缺少的数据。用 `--seeds` 为不同 GPU 分配不重叠的种子。已完成的种子通过源文件、数据和输出 SHA256 核对后跳过。消融与泛化已包含在正式运行中，后续命令导出相应切片。

## 结果入口

- [历史审计](reports/MVP1_5_Previous_Audit.md) 和 [最终结论](reports/MVP1_5_Final_Conclusion.md)
- [十种子评价](outputs/metrics/full/) 与 [完整统计](outputs/statistics/full/)
- [14 组 PNG/PDF/CSV](outputs/figures/full/)
- [数据生成记录](outputs/datasets/full/) 和 [数据隔离与逐轮训练日志](outputs/logs/full/)
- [模型检查点](outputs/checkpoints/full/) 与 [主要设置的预测](outputs/predictions/full/)

主设置的预测归档保存查询 ID、参考 ID、条件均值和尾分位预测。M5 另保存完整参考权重。由于只在训练损失中使用门控，打乱对照保持原始门控权重的边际分布并重训编码器。

M0/M1 使用仅在 Training 拟合的特征统计量，M2–M5 使用同一历史编码器和切分。M6 是评价专用的 Oracle 近邻对照。历史审计记录了 M7 的复现状态。统计表保留所有目标 ESS、预测覆盖率、几何排名和按种子的效应量。
