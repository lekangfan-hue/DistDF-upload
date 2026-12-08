# MVP-1.5 历史实验审计

实验基于 `d99c5ec6d0f77869d3d72bb64d3bf57bc17766c8`，工作分支为 `mvp1-5-adaptive-geometry`。原工作树任务起点为 `c341b6bc79a11fdefcac459e7e63748cd8278c4d`。新实验在独立稀疏工作树中运行，历史数据可通过 Git 读取。

- MVP-1.1 提供 A/B/C/D、共享历史观测模型和未来采样。保留四变量、32 步未来、潜在状态数与未来分布参数。按本次要求将历史窗口从旧配置的 64 步设为 32 步，使用历史模板算法重新校准信号幅值。
- MVP-1.2 提供精确条件混合分布和一维投影 CDF。新实验分别使用生成器和评价接口，生成数据时每条历史仅观测一条未来，评价时才计算后验。
- MVP-1.3 提供同变量时间滞后组 1、2、4、8、16 及等组归一化。训练全部采用本次的单观测交叉拟合。
- MVP-1.4 提供 Holm 校正与配对重采样思路。保留种子 2036–2045。本次训练使用新划分和训练评分尺度。
- FDAR 的文件路径线索数为 0，提交主题线索数为 0。仓库内缺少可核对的同等条件实现及训练清单，M7 不进入比较。记录的训练方法仅使用本实验观测。
- 旧 Monte Carlo 数值只作为不同协议的历史背景，从旧提交的结果 CSV 取值并单独标注。

## 关键文件

| 历史阶段 | 文件 | SHA256 |
| --- | --- | --- |
| MVP-1.1 | `experiments/mvp1_1/config/mvp1_1.yaml` | `f90f7a9015b79c16ebccee24206e218faceb63ae8861670e27b4709e263e661b` |
| MVP-1.1 | `experiments/mvp1_1/src/data_generators.py` | `3c3ae935b983f9a9f32802e4b98b05670f73b216873a54ff9d3a6fe2cca76840` |
| MVP-1.1 | `experiments/mvp1_1/src/posterior_oracle.py` | `dc779aa7ce775a700642e36449bc28a818038b27514bcd5013d5a9e34cfa5ffa` |
| MVP-1.2 | `experiments/mvp1_2_oracle_validation/config/oracle_validation.yaml` | `464b3ba2c50870b00772c7f23b619ff11f69ff9fcd294ab57b58a48363a44ce9` |
| MVP-1.2 | `experiments/mvp1_2_oracle_validation/src/posterior_cdf.py` | `69202c368fb078eb9527c7ea49cdbb5b24a03bf4cd9a4e780e66119d5b2bc6ad` |
| MVP-1.2 | `experiments/mvp1_2_oracle_validation/src/posterior_quantile.py` | `ba825261144b35bc706a187efbc574dbe6fd0bad96026b48f4d979a408d18974` |
| MVP-1.3 | `experiments/mvp1_3_structure_scoring/config/experiment_config.yaml` | `8c09777e49b8c24a480fad976f8128063b929dfd15fdb469ee971cc38006e859` |
| MVP-1.3 | `experiments/mvp1_3_structure_scoring/config/score_config.yaml` | `ff9aea07dd753e3eee1140c77e1f715e467e9e6fe43bd162d3ec97d0e2961d7f` |
| MVP-1.3 | `experiments/mvp1_3_structure_scoring/src/scoring/variogram_score.py` | `2a7f6243bcf2216862f918f542fdabd153673f1104c458348facefe4ef1c2f74` |
| MVP-1.4 | `experiments/mvp1_4_finite_sample/README.md` | `47318be4edf340400a25c2b3e5dec278ae440c77d1fd61f14d78d1733e89e43c` |
| MVP-1.4 | `experiments/mvp1_4_finite_sample/reports/MVP1_4_Final_Conclusion.md` | `ad94de7202c2dcf7b4cb92f376ea31a367a8a5bb211cd91ddbdb4dc60cd20deb` |
| MVP-1.4 | `experiments/mvp1_4_finite_sample/src/analysis/confidence_intervals.py` | `c7aa0325071cae66ad195ae8d84b7a9a466ac478ed1f40ac5d8dce503be4a92f` |

## 新实验配置

- `experiments/mvp1_5_single_trajectory/config/data_config.yaml` — `d4924b071ca7822a95d384c8975b30a25781d3d72d403eb5ff348cce81fb514a`
- `experiments/mvp1_5_single_trajectory/config/evaluation_config.yaml` — `ed07693c81616fad3f3e7edd387473f72d0e9a89a5319a460ca2319bf633b350`
- `experiments/mvp1_5_single_trajectory/config/fusion_config.yaml` — `66501d26d933757d5d2fcf1b3b23cd5ba1ebfc9f9c0553b1d2bc40956a84e5a1`
- `experiments/mvp1_5_single_trajectory/config/metric_config.yaml` — `86d4ae59431db81c7fdb257b3e96921ee9c55b0de72d823de0cc67b9e8cadf87`
- `experiments/mvp1_5_single_trajectory/config/scoring_config.yaml` — `257275eb31437b7c84ecae6817a1638ac403afa0b068da313601b012763a3a44`
- `experiments/mvp1_5_single_trajectory/config/split_config.yaml` — `6da7a97de0ad0a744bae7afa22e4b7673948696c653ed11a639dc9761ee02650`
