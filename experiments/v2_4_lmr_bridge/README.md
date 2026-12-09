# DistDF V2.4 L/M/R

固定基线为 `9762998`。合成数据生成和 V2.3 轨迹 Energy 来自只读 FDG-Net 提交 `1edc81f63e893e3632a04d5786a372b69ca3fdc9`。请将该工作树放在 DistDF 相邻位置，或给入口传入 `--fdg-root`。路由到两张 GPU 时，同一阶段及机制可按 `--seeds` 分发互不重叠的种子。

```bash
conda activate ZJY_python_env
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python -m pytest -q -p no:cacheprovider experiments/v2_4_lmr_bridge/tests
python -m experiments.v2_4_lmr_bridge.run validate --device cuda:0
python -m experiments.v2_4_lmr_bridge.run p1 --family gaussian --device cuda:0
python -m experiments.v2_4_lmr_bridge.run p1 --family garch --device cuda:0
python -m experiments.v2_4_lmr_bridge.run p1 --family rs_var --device cuda:0
python -m experiments.v2_4_lmr_bridge.analysis p1
python -m experiments.v2_4_lmr_bridge.report p1
```

P2 对每种机制调用同一入口的 `p2` 参数，使用已核验的 P1 面板，随后运行 `analysis p2`、`report p2` 和 `report decision`。冻结决策通过后，正式计划使用 `formal` 参数。各成功面板可依 SHA256 续跑。实验文件位于 `outputs/V2.4`，分析报告位于 `reports/V2.4`。

归档中的 `d_A_L_M_R` 和 `d_B_L_M_R` 分别是固定目标和后缀目标协议的距离张量，轴为历史重复、未来云、距离对。A 的 Oracle 数组在同一面板内固定。B64 与 A 共享完整窗参考。每个种子的 JSON 记录实际运行时间、显存、软件版本、参考精度及各个文件的校验值。分析下的 A、B 目录分别保留各协议的统计表。
