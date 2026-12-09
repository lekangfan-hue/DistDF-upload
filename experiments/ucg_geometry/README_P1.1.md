# UCG P1.1

实验基线是 `a5c91b6`，本工作树从 P0 发布提交 `f8c15ec` 建立。P1.1 的新配置、脚本、测试和结果都位于本目录。

## Pilot

在 DistDF 仓库根目录执行。设置 `--baseline-root` 指向持有原始自适应实验数据档案的工作树。读取前会核对 P0 冻结清单的 SHA256。三个种子的逐查询汇总与原始距离重复分别保存；完结文件记录校验值、随机根构造和参考上下文 ID。

```bash
conda activate ZJY_python_env
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python -m pytest -q -p no:cacheprovider experiments/ucg_geometry/tests
python experiments/ucg_geometry/scripts/run_p1_1.py --profile pilot --seeds 2036
python experiments/ucg_geometry/scripts/run_p1_1.py --profile pilot
```

输出位于 `outputs/p1_1/pilot/`。匹配源代码指纹和归档哈希的种子可以续跑。汇总可用 `--summarize-only` 重建。正式十种子入口为 `--profile full`，在 Pilot 审查后使用。

## 统计定义

- 历史测量由固定锚点加独立通道噪声生成，取 M 条的均值。以该证据条件化模拟器，在同一历史重复内生成不同未来云。R 条完整轨迹来自同一角色云的前缀。
- 单轨迹估计采用原档案的历史欧氏核和固定 ESS。三对估计与评估库的上下文均互斥，预测不读取测试未来标签。单轨迹统计行的 `M=0` 表示历史测量析因轴在该协议中不适用，`R=1` 表示每个参考上下文的一条未来。
- 未来云重复方差和历史间方差分别估计。参考库 Bootstrap、半库子采样和互斥折集成分别量化各自的扰动。排序事件使用同锚比较。独立重复方向和 Oracle 总体方向各自打分。
- 推断以种子为外层，种子内交叉重抽 Reference Bank 与 Query。重抽 Query 时保留工况分层。用同一组重抽样计算配对预算差和概率校准。候选参考上下文集合固定于各试验面板。

[Pilot 审查](reports/UCG_P1.1_Pilot.md)
