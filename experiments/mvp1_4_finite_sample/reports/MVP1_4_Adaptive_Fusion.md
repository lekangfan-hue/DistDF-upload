# DCLF-MVP-1.4：自适应评分融合可行性实验报告（F0–F5）

- **生成时间 (UTC)**：2026-12-03T15:11:41.606097+00:00
- **严格防泄漏设计**：尺度归一化仅在 `train` 集拟合；融合权重与偏差修正仅在 `val`（Calibration）集估计；最终结果全部在独立上下文 ID 的 `test_random`（主）与 `test_stratified`（辅）上报告。
- **理论上界与可部署方案区分**：带 `oracle_ub` 标记的方法使用了 Calibration 集 Oracle 信息，仅作为理论上界参考；`F4_reliability_feasible`、`F5_covariance_feasible`、`F5_covariance_bias_corr` 完全不依赖任何 Oracle，为可部署方案。

## 1. 六类融合策略核心性能比较（`test_random`, `n = 16, 64, 256`, 10-seed 均值）

| 场景 | `n` | 方法 | 理论上界 | SW2 RMSE | SW2 Spearman | SW2 PairAcc | Recall@30 | Self-Target RMSE | 权重 `(ES, VS, QS, TW)` |
|---|---:|---|---|---:|---:|---:|---:|---:|---|
| `scenario_a_mean` | 16 | `F0_es_only` | `False` | 1.1696 | 0.9006 | 0.8655 | 0.6215 | 0.3915 | `(1.00, 0.00, 0.00, 0.00)` |
| `scenario_a_mean` | 16 | `F1_equal_3` | `False` | 1.2459 | 0.8558 | 0.8348 | 0.6353 | 0.3529 | `(0.33, 0.33, 0.00, 0.33)` |
| `scenario_a_mean` | 16 | `F2_equal_4` | `False` | 1.2283 | 0.8726 | 0.8458 | 0.6378 | 0.3707 | `(0.25, 0.25, 0.25, 0.25)` |
| `scenario_a_mean` | 16 | `F3_global_oracle_ub` | `True` | 1.1694 | 0.9005 | 0.8654 | 0.6226 | 0.3909 | `(1.00, 0.00, 0.00, 0.00)` |
| `scenario_a_mean` | 16 | `F4_reliability_feasible` | `False` | 1.2373 | 0.8676 | 0.8425 | 0.6372 | 0.3639 | `(0.26, 0.28, 0.22, 0.23)` |
| `scenario_a_mean` | 16 | `F4_reliability_oracle_ub` | `True` | 1.2411 | 0.8643 | 0.8402 | 0.6369 | 0.3604 | `(0.28, 0.29, 0.21, 0.21)` |
| `scenario_a_mean` | 16 | `F5_covariance_bias_corr` | `False` | 1.3196 | 0.7996 | 0.8019 | 0.6141 | 0.3342 | `(0.48, 0.52, 0.00, 0.00)` |
| `scenario_a_mean` | 16 | `F5_covariance_feasible` | `False` | 1.3211 | 0.7996 | 0.8019 | 0.6141 | 0.3342 | `(0.48, 0.52, 0.00, 0.00)` |
| `scenario_a_mean` | 16 | `F5_covariance_oracle_ub` | `True` | 1.3209 | 0.7997 | 0.8020 | 0.6142 | 0.3342 | `(0.48, 0.52, 0.00, 0.00)` |
| `scenario_a_mean` | 64 | `F0_es_only` | `False` | 1.0535 | 0.9632 | 0.9197 | 0.7986 | 0.2056 | `(1.00, 0.00, 0.00, 0.00)` |
| `scenario_a_mean` | 64 | `F1_equal_3` | `False` | 1.1448 | 0.9133 | 0.8740 | 0.7808 | 0.1847 | `(0.33, 0.33, 0.00, 0.33)` |
| `scenario_a_mean` | 64 | `F2_equal_4` | `False` | 1.1257 | 0.9319 | 0.8890 | 0.7923 | 0.1943 | `(0.25, 0.25, 0.25, 0.25)` |
| `scenario_a_mean` | 64 | `F3_global_oracle_ub` | `True` | 1.0534 | 0.9632 | 0.9197 | 0.7990 | 0.2055 | `(1.00, 0.00, 0.00, 0.00)` |
| `scenario_a_mean` | 64 | `F4_reliability_feasible` | `False` | 1.1385 | 0.9245 | 0.8827 | 0.7885 | 0.1898 | `(0.27, 0.29, 0.22, 0.23)` |
| `scenario_a_mean` | 64 | `F4_reliability_oracle_ub` | `True` | 1.1406 | 0.9227 | 0.8813 | 0.7877 | 0.1890 | `(0.28, 0.29, 0.21, 0.22)` |
| `scenario_a_mean` | 64 | `F5_covariance_bias_corr` | `False` | 1.2325 | 0.8503 | 0.8316 | 0.7492 | 0.1741 | `(0.47, 0.53, 0.00, 0.00)` |
| `scenario_a_mean` | 64 | `F5_covariance_feasible` | `False` | 1.2329 | 0.8503 | 0.8316 | 0.7492 | 0.1741 | `(0.47, 0.53, 0.00, 0.00)` |
| `scenario_a_mean` | 64 | `F5_covariance_oracle_ub` | `True` | 1.2332 | 0.8503 | 0.8315 | 0.7493 | 0.1741 | `(0.47, 0.53, 0.00, 0.00)` |
| `scenario_a_mean` | 256 | `F0_es_only` | `False` | 1.0208 | 0.9797 | 0.9411 | 0.8679 | 0.1037 | `(1.00, 0.00, 0.00, 0.00)` |
| `scenario_a_mean` | 256 | `F1_equal_3` | `False` | 1.1161 | 0.9286 | 0.8868 | 0.8285 | 0.0927 | `(0.33, 0.33, 0.00, 0.33)` |
| `scenario_a_mean` | 256 | `F2_equal_4` | `False` | 1.0967 | 0.9476 | 0.9038 | 0.8476 | 0.0974 | `(0.25, 0.25, 0.25, 0.25)` |
| `scenario_a_mean` | 256 | `F3_global_oracle_ub` | `True` | 1.0208 | 0.9797 | 0.9411 | 0.8679 | 0.1037 | `(1.00, 0.00, 0.00, 0.00)` |
| `scenario_a_mean` | 256 | `F4_reliability_feasible` | `False` | 1.1119 | 0.9394 | 0.8962 | 0.8400 | 0.0951 | `(0.27, 0.29, 0.21, 0.23)` |
| `scenario_a_mean` | 256 | `F4_reliability_oracle_ub` | `True` | 1.1125 | 0.9389 | 0.8957 | 0.8396 | 0.0950 | `(0.27, 0.29, 0.21, 0.23)` |
| `scenario_a_mean` | 256 | `F5_covariance_bias_corr` | `False` | 1.2114 | 0.8629 | 0.8403 | 0.7831 | 0.0876 | `(0.47, 0.53, 0.00, 0.00)` |
| `scenario_a_mean` | 256 | `F5_covariance_feasible` | `False` | 1.2116 | 0.8629 | 0.8403 | 0.7831 | 0.0876 | `(0.47, 0.53, 0.00, 0.00)` |
| `scenario_a_mean` | 256 | `F5_covariance_oracle_ub` | `True` | 1.2117 | 0.8630 | 0.8403 | 0.7831 | 0.0876 | `(0.47, 0.53, 0.00, 0.00)` |
| `scenario_b_variance` | 16 | `F0_es_only` | `False` | 0.9527 | 0.8043 | 0.8073 | 0.2934 | 0.4428 | `(1.00, 0.00, 0.00, 0.00)` |
| `scenario_b_variance` | 16 | `F1_equal_3` | `False` | 0.9392 | 0.8369 | 0.8251 | 0.3057 | 0.4168 | `(0.33, 0.33, 0.00, 0.33)` |
| `scenario_b_variance` | 16 | `F2_equal_4` | `False` | 0.9346 | 0.8357 | 0.8243 | 0.3035 | 0.4225 | `(0.25, 0.25, 0.25, 0.25)` |
| `scenario_b_variance` | 16 | `F3_global_oracle_ub` | `True` | 0.9254 | 0.8311 | 0.8215 | 0.2937 | 0.4546 | `(0.00, 0.08, 0.92, 0.00)` |
| `scenario_b_variance` | 16 | `F4_reliability_feasible` | `False` | 0.9350 | 0.8373 | 0.8252 | 0.3038 | 0.4206 | `(0.24, 0.28, 0.24, 0.24)` |
| `scenario_b_variance` | 16 | `F4_reliability_oracle_ub` | `True` | 0.9352 | 0.8373 | 0.8253 | 0.3040 | 0.4202 | `(0.24, 0.29, 0.22, 0.25)` |
| `scenario_b_variance` | 16 | `F5_covariance_bias_corr` | `False` | 0.9390 | 0.8511 | 0.8333 | 0.2704 | 0.4058 | `(0.09, 0.80, 0.11, 0.00)` |
| `scenario_b_variance` | 16 | `F5_covariance_feasible` | `False` | 0.9503 | 0.8511 | 0.8333 | 0.2704 | 0.4061 | `(0.09, 0.80, 0.11, 0.00)` |
| `scenario_b_variance` | 16 | `F5_covariance_oracle_ub` | `True` | 0.9523 | 0.8508 | 0.8332 | 0.2717 | 0.4055 | `(0.13, 0.82, 0.02, 0.03)` |
| `scenario_b_variance` | 64 | `F0_es_only` | `False` | 0.8173 | 0.9238 | 0.8815 | 0.5084 | 0.2201 | `(1.00, 0.00, 0.00, 0.00)` |
| `scenario_b_variance` | 64 | `F1_equal_3` | `False` | 0.8151 | 0.9424 | 0.8979 | 0.5475 | 0.2158 | `(0.33, 0.33, 0.00, 0.33)` |
| `scenario_b_variance` | 64 | `F2_equal_4` | `False` | 0.8052 | 0.9432 | 0.8986 | 0.5412 | 0.2160 | `(0.25, 0.25, 0.25, 0.25)` |
| `scenario_b_variance` | 64 | `F3_global_oracle_ub` | `True` | 0.7818 | 0.9404 | 0.8956 | 0.5037 | 0.2235 | `(0.02, 0.00, 0.98, 0.00)` |
| `scenario_b_variance` | 64 | `F4_reliability_feasible` | `False` | 0.8058 | 0.9433 | 0.8987 | 0.5412 | 0.2158 | `(0.25, 0.26, 0.25, 0.24)` |
| `scenario_b_variance` | 64 | `F4_reliability_oracle_ub` | `True` | 0.8061 | 0.9433 | 0.8987 | 0.5414 | 0.2158 | `(0.25, 0.27, 0.24, 0.24)` |
| `scenario_b_variance` | 64 | `F5_covariance_bias_corr` | `False` | 0.8192 | 0.9428 | 0.8994 | 0.5000 | 0.2133 | `(0.08, 0.64, 0.29, 0.00)` |
| `scenario_b_variance` | 64 | `F5_covariance_feasible` | `False` | 0.8255 | 0.9428 | 0.8994 | 0.5000 | 0.2134 | `(0.08, 0.64, 0.29, 0.00)` |
| `scenario_b_variance` | 64 | `F5_covariance_oracle_ub` | `True` | 0.8319 | 0.9424 | 0.8990 | 0.5028 | 0.2131 | `(0.11, 0.69, 0.16, 0.03)` |
| `scenario_b_variance` | 256 | `F0_es_only` | `False` | 0.7830 | 0.9546 | 0.9091 | 0.6975 | 0.1090 | `(1.00, 0.00, 0.00, 0.00)` |
| `scenario_b_variance` | 256 | `F1_equal_3` | `False` | 0.7811 | 0.9704 | 0.9278 | 0.7341 | 0.1085 | `(0.33, 0.33, 0.00, 0.33)` |
| `scenario_b_variance` | 256 | `F2_equal_4` | `False` | 0.7696 | 0.9716 | 0.9293 | 0.7306 | 0.1083 | `(0.25, 0.25, 0.25, 0.25)` |
| `scenario_b_variance` | 256 | `F3_global_oracle_ub` | `True` | 0.7437 | 0.9688 | 0.9253 | 0.6853 | 0.1101 | `(0.05, 0.00, 0.95, 0.00)` |
| `scenario_b_variance` | 256 | `F4_reliability_feasible` | `False` | 0.7701 | 0.9716 | 0.9293 | 0.7302 | 0.1083 | `(0.25, 0.26, 0.25, 0.24)` |
| `scenario_b_variance` | 256 | `F4_reliability_oracle_ub` | `True` | 0.7703 | 0.9716 | 0.9292 | 0.7299 | 0.1083 | `(0.25, 0.26, 0.25, 0.24)` |
| `scenario_b_variance` | 256 | `F5_covariance_bias_corr` | `False` | 0.7851 | 0.9682 | 0.9268 | 0.6634 | 0.1073 | `(0.15, 0.53, 0.32, 0.00)` |
| `scenario_b_variance` | 256 | `F5_covariance_feasible` | `False` | 0.7866 | 0.9682 | 0.9268 | 0.6634 | 0.1073 | `(0.15, 0.53, 0.32, 0.00)` |
| `scenario_b_variance` | 256 | `F5_covariance_oracle_ub` | `True` | 0.7895 | 0.9679 | 0.9265 | 0.6631 | 0.1072 | `(0.17, 0.55, 0.28, 0.00)` |
| `scenario_c_correlation` | 16 | `F0_es_only` | `False` | 2.1240 | 0.0649 | 0.5217 | 0.1197 | 0.9978 | `(1.00, 0.00, 0.00, 0.00)` |
| `scenario_c_correlation` | 16 | `F1_equal_3` | `False` | 1.6920 | 0.3722 | 0.6273 | 0.1760 | 0.6733 | `(0.33, 0.33, 0.00, 0.33)` |
| `scenario_c_correlation` | 16 | `F2_equal_4` | `False` | 1.8138 | 0.2694 | 0.5912 | 0.1559 | 0.7385 | `(0.25, 0.25, 0.25, 0.25)` |
| `scenario_c_correlation` | 16 | `F3_global_oracle_ub` | `True` | 1.0289 | 0.7886 | 0.7972 | 0.3040 | 0.5025 | `(0.00, 1.00, 0.00, 0.00)` |
| `scenario_c_correlation` | 16 | `F4_reliability_feasible` | `False` | 1.4059 | 0.6048 | 0.7155 | 0.2270 | 0.5197 | `(0.14, 0.57, 0.14, 0.14)` |
| `scenario_c_correlation` | 16 | `F4_reliability_oracle_ub` | `True` | 1.1570 | 0.7548 | 0.7809 | 0.2850 | 0.4538 | `(0.20, 0.80, 0.00, 0.00)` |
| `scenario_c_correlation` | 16 | `F5_covariance_bias_corr` | `False` | 1.1523 | 0.7568 | 0.7819 | 0.2858 | 0.4538 | `(0.18, 0.81, 0.01, 0.00)` |
| `scenario_c_correlation` | 16 | `F5_covariance_feasible` | `False` | 1.1525 | 0.7568 | 0.7819 | 0.2858 | 0.4538 | `(0.18, 0.81, 0.01, 0.00)` |
| `scenario_c_correlation` | 16 | `F5_covariance_oracle_ub` | `True` | 1.1502 | 0.7578 | 0.7823 | 0.2864 | 0.4538 | `(0.19, 0.81, 0.00, 0.00)` |
| `scenario_c_correlation` | 64 | `F0_es_only` | `False` | 1.8544 | 0.2618 | 0.5886 | 0.1572 | 0.9608 | `(1.00, 0.00, 0.00, 0.00)` |
| `scenario_c_correlation` | 64 | `F1_equal_3` | `False` | 1.5494 | 0.4856 | 0.6693 | 0.2022 | 0.6342 | `(0.33, 0.33, 0.00, 0.33)` |
| `scenario_c_correlation` | 64 | `F2_equal_4` | `False` | 1.7037 | 0.3636 | 0.6244 | 0.1751 | 0.7045 | `(0.25, 0.25, 0.25, 0.25)` |
| `scenario_c_correlation` | 64 | `F3_global_oracle_ub` | `True` | 0.8433 | 0.9390 | 0.8915 | 0.5559 | 0.2421 | `(0.00, 1.00, 0.00, 0.00)` |
| `scenario_c_correlation` | 64 | `F4_reliability_feasible` | `False` | 0.9597 | 0.9003 | 0.8628 | 0.4297 | 0.2571 | `(0.05, 0.85, 0.05, 0.05)` |
| `scenario_c_correlation` | 64 | `F4_reliability_oracle_ub` | `True` | 0.8729 | 0.9338 | 0.8873 | 0.5280 | 0.2381 | `(0.06, 0.94, 0.00, 0.00)` |
| `scenario_c_correlation` | 64 | `F5_covariance_bias_corr` | `False` | 0.8693 | 0.9350 | 0.8882 | 0.5360 | 0.2376 | `(0.04, 0.95, 0.01, 0.00)` |
| `scenario_c_correlation` | 64 | `F5_covariance_feasible` | `False` | 0.8697 | 0.9350 | 0.8882 | 0.5360 | 0.2376 | `(0.04, 0.95, 0.01, 0.00)` |
| `scenario_c_correlation` | 64 | `F5_covariance_oracle_ub` | `True` | 0.8655 | 0.9360 | 0.8890 | 0.5414 | 0.2378 | `(0.05, 0.95, 0.00, 0.00)` |
| `scenario_c_correlation` | 256 | `F0_es_only` | `False` | 1.1799 | 0.6748 | 0.7472 | 0.2534 | 0.6415 | `(1.00, 0.00, 0.00, 0.00)` |
| `scenario_c_correlation` | 256 | `F1_equal_3` | `False` | 1.3112 | 0.6507 | 0.7362 | 0.2461 | 0.5253 | `(0.33, 0.33, 0.00, 0.33)` |
| `scenario_c_correlation` | 256 | `F2_equal_4` | `False` | 1.5198 | 0.5066 | 0.6774 | 0.2053 | 0.6227 | `(0.25, 0.25, 0.25, 0.25)` |
| `scenario_c_correlation` | 256 | `F3_global_oracle_ub` | `True` | 0.7995 | 0.9732 | 0.9282 | 0.8082 | 0.1183 | `(0.00, 1.00, 0.00, 0.00)` |
| `scenario_c_correlation` | 256 | `F4_reliability_feasible` | `False` | 0.8237 | 0.9683 | 0.9212 | 0.6958 | 0.1227 | `(0.03, 0.94, 0.01, 0.01)` |
| `scenario_c_correlation` | 256 | `F4_reliability_oracle_ub` | `True` | 0.8036 | 0.9727 | 0.9272 | 0.7756 | 0.1187 | `(0.03, 0.97, 0.00, 0.00)` |
| `scenario_c_correlation` | 256 | `F5_covariance_bias_corr` | `False` | 0.8049 | 0.9728 | 0.9275 | 0.7945 | 0.1180 | `(0.00, 0.99, 0.00, 0.00)` |
| `scenario_c_correlation` | 256 | `F5_covariance_feasible` | `False` | 0.8053 | 0.9728 | 0.9275 | 0.7945 | 0.1180 | `(0.00, 0.99, 0.00, 0.00)` |
| `scenario_c_correlation` | 256 | `F5_covariance_oracle_ub` | `True` | 0.8007 | 0.9733 | 0.9283 | 0.8029 | 0.1181 | `(0.01, 0.99, 0.00, 0.00)` |
| `scenario_d_tails` | 16 | `F0_es_only` | `False` | 1.7947 | 0.2006 | 0.5675 | 0.1249 | 0.9678 | `(1.00, 0.00, 0.00, 0.00)` |
| `scenario_d_tails` | 16 | `F1_equal_3` | `False` | 1.7773 | 0.1914 | 0.5644 | 0.1160 | 0.8469 | `(0.33, 0.33, 0.00, 0.33)` |
| `scenario_d_tails` | 16 | `F2_equal_4` | `False` | 1.7836 | 0.1883 | 0.5633 | 0.1156 | 0.8676 | `(0.25, 0.25, 0.25, 0.25)` |
| `scenario_d_tails` | 16 | `F3_global_oracle_ub` | `True` | 1.7685 | 0.1977 | 0.5666 | 0.1196 | 0.8487 | `(0.68, 0.31, 0.00, 0.00)` |
| `scenario_d_tails` | 16 | `F4_reliability_feasible` | `False` | 1.7833 | 0.1882 | 0.5633 | 0.1156 | 0.8655 | `(0.25, 0.26, 0.25, 0.25)` |
| `scenario_d_tails` | 16 | `F4_reliability_oracle_ub` | `True` | 1.7833 | 0.1882 | 0.5633 | 0.1156 | 0.8654 | `(0.25, 0.26, 0.25, 0.25)` |
| `scenario_d_tails` | 16 | `F5_covariance_bias_corr` | `False` | 1.7775 | 0.1899 | 0.5639 | 0.1131 | 0.8270 | `(0.48, 0.51, 0.01, 0.00)` |
| `scenario_d_tails` | 16 | `F5_covariance_feasible` | `False` | 1.7804 | 0.1899 | 0.5639 | 0.1131 | 0.8268 | `(0.48, 0.51, 0.01, 0.00)` |
| `scenario_d_tails` | 16 | `F5_covariance_oracle_ub` | `True` | 1.7804 | 0.1899 | 0.5639 | 0.1131 | 0.8269 | `(0.48, 0.51, 0.01, 0.00)` |
| `scenario_d_tails` | 64 | `F0_es_only` | `False` | 1.3123 | 0.5258 | 0.6839 | 0.1787 | 0.7739 | `(1.00, 0.00, 0.00, 0.00)` |
| `scenario_d_tails` | 64 | `F1_equal_3` | `False` | 1.4009 | 0.4868 | 0.6687 | 0.1708 | 0.7597 | `(0.33, 0.33, 0.00, 0.33)` |
| `scenario_d_tails` | 64 | `F2_equal_4` | `False` | 1.4105 | 0.4744 | 0.6640 | 0.1678 | 0.7731 | `(0.25, 0.25, 0.25, 0.25)` |
| `scenario_d_tails` | 64 | `F3_global_oracle_ub` | `True` | 1.3123 | 0.5258 | 0.6839 | 0.1787 | 0.7739 | `(1.00, 0.00, 0.00, 0.00)` |
| `scenario_d_tails` | 64 | `F4_reliability_feasible` | `False` | 1.3989 | 0.4810 | 0.6665 | 0.1697 | 0.7713 | `(0.29, 0.20, 0.24, 0.26)` |
| `scenario_d_tails` | 64 | `F4_reliability_oracle_ub` | `True` | 1.3988 | 0.4811 | 0.6666 | 0.1698 | 0.7711 | `(0.30, 0.20, 0.24, 0.26)` |
| `scenario_d_tails` | 64 | `F5_covariance_bias_corr` | `False` | 1.3528 | 0.5111 | 0.6780 | 0.1738 | 0.7416 | `(0.72, 0.28, 0.00, 0.00)` |
| `scenario_d_tails` | 64 | `F5_covariance_feasible` | `False` | 1.3556 | 0.5111 | 0.6780 | 0.1738 | 0.7415 | `(0.72, 0.28, 0.00, 0.00)` |
| `scenario_d_tails` | 64 | `F5_covariance_oracle_ub` | `True` | 1.3557 | 0.5111 | 0.6780 | 0.1737 | 0.7415 | `(0.72, 0.28, 0.00, 0.00)` |
| `scenario_d_tails` | 256 | `F0_es_only` | `False` | 0.9124 | 0.8267 | 0.8190 | 0.2886 | 0.4329 | `(1.00, 0.00, 0.00, 0.00)` |
| `scenario_d_tails` | 256 | `F1_equal_3` | `False` | 1.0164 | 0.7901 | 0.7978 | 0.2778 | 0.5154 | `(0.33, 0.33, 0.00, 0.33)` |
| `scenario_d_tails` | 256 | `F2_equal_4` | `False` | 1.0307 | 0.7774 | 0.7911 | 0.2658 | 0.5271 | `(0.25, 0.25, 0.25, 0.25)` |
| `scenario_d_tails` | 256 | `F3_global_oracle_ub` | `True` | 0.9124 | 0.8267 | 0.8190 | 0.2886 | 0.4329 | `(1.00, 0.00, 0.00, 0.00)` |
| `scenario_d_tails` | 256 | `F4_reliability_feasible` | `False` | 0.9951 | 0.7935 | 0.7998 | 0.2725 | 0.4985 | `(0.38, 0.14, 0.21, 0.27)` |
| `scenario_d_tails` | 256 | `F4_reliability_oracle_ub` | `True` | 0.9951 | 0.7936 | 0.7998 | 0.2725 | 0.4985 | `(0.38, 0.14, 0.21, 0.27)` |
| `scenario_d_tails` | 256 | `F5_covariance_bias_corr` | `False` | 0.9116 | 0.8267 | 0.8190 | 0.2886 | 0.4329 | `(1.00, 0.00, 0.00, 0.00)` |
| `scenario_d_tails` | 256 | `F5_covariance_feasible` | `False` | 0.9124 | 0.8267 | 0.8190 | 0.2886 | 0.4329 | `(1.00, 0.00, 0.00, 0.00)` |
| `scenario_d_tails` | 256 | `F5_covariance_oracle_ub` | `True` | 0.9124 | 0.8267 | 0.8190 | 0.2886 | 0.4329 | `(1.00, 0.00, 0.00, 0.00)` |

## 2. 融合策略配对置换检验（Holm 校正，`n = 16, 64, 256`）

| 场景 | `n` | 比较 | 指标 | 均值 A | 均值 B | 差值 (A−B) | `p_holm` | 显著 |
|---|---:|---|---|---:|---:|---:|---:|---|
| `scenario_a_mean` | 16 | `F1_equal_3 vs F0_es_only` | `sw2_rmse_global` | 1.2459 | 1.1696 | +0.0764 | 0.0195 | `True` |
| `scenario_a_mean` | 16 | `F1_equal_3 vs F0_es_only` | `sw2_spearman` | 0.8558 | 0.9006 | -0.0448 | 0.0195 | `True` |
| `scenario_a_mean` | 16 | `F1_equal_3 vs F0_es_only` | `self_target_rmse` | 0.3529 | 0.3915 | -0.0386 | 0.0195 | `True` |
| `scenario_a_mean` | 16 | `F3_global_oracle_ub vs F0_es_only` | `sw2_rmse_global` | 1.1694 | 1.1696 | -0.0002 | 1.0000 | `False` |
| `scenario_a_mean` | 16 | `F3_global_oracle_ub vs F0_es_only` | `sw2_spearman` | 0.9005 | 0.9006 | -0.0001 | 0.5000 | `False` |
| `scenario_a_mean` | 16 | `F3_global_oracle_ub vs F0_es_only` | `self_target_rmse` | 0.3909 | 0.3915 | -0.0006 | 0.5000 | `False` |
| `scenario_a_mean` | 16 | `F4_reliability_feasible vs F0_es_only` | `sw2_rmse_global` | 1.2373 | 1.1696 | +0.0677 | 0.0195 | `True` |
| `scenario_a_mean` | 16 | `F4_reliability_feasible vs F0_es_only` | `sw2_spearman` | 0.8676 | 0.9006 | -0.0330 | 0.0195 | `True` |
| `scenario_a_mean` | 16 | `F4_reliability_feasible vs F0_es_only` | `self_target_rmse` | 0.3639 | 0.3915 | -0.0275 | 0.0195 | `True` |
| `scenario_a_mean` | 16 | `F4_reliability_feasible vs F1_equal_3` | `sw2_rmse_global` | 1.2373 | 1.2459 | -0.0086 | 0.0312 | `True` |
| `scenario_a_mean` | 16 | `F4_reliability_feasible vs F1_equal_3` | `sw2_spearman` | 0.8676 | 0.8558 | +0.0118 | 0.0195 | `True` |
| `scenario_a_mean` | 16 | `F4_reliability_feasible vs F1_equal_3` | `self_target_rmse` | 0.3639 | 0.3529 | +0.0111 | 0.0195 | `True` |
| `scenario_a_mean` | 16 | `F5_covariance_feasible vs F0_es_only` | `sw2_rmse_global` | 1.3211 | 1.1696 | +0.1516 | 0.0195 | `True` |
| `scenario_a_mean` | 16 | `F5_covariance_feasible vs F0_es_only` | `sw2_spearman` | 0.7996 | 0.9006 | -0.1010 | 0.0195 | `True` |
| `scenario_a_mean` | 16 | `F5_covariance_feasible vs F0_es_only` | `self_target_rmse` | 0.3342 | 0.3915 | -0.0573 | 0.0195 | `True` |
| `scenario_a_mean` | 16 | `F5_covariance_feasible vs F1_equal_3` | `sw2_rmse_global` | 1.3211 | 1.2459 | +0.0752 | 0.0195 | `True` |
| `scenario_a_mean` | 16 | `F5_covariance_feasible vs F1_equal_3` | `sw2_spearman` | 0.7996 | 0.8558 | -0.0562 | 0.0195 | `True` |
| `scenario_a_mean` | 16 | `F5_covariance_feasible vs F1_equal_3` | `self_target_rmse` | 0.3342 | 0.3529 | -0.0187 | 0.0195 | `True` |
| `scenario_a_mean` | 16 | `F5_covariance_oracle_ub vs F0_es_only` | `sw2_rmse_global` | 1.3209 | 1.1696 | +0.1513 | 0.0195 | `True` |
| `scenario_a_mean` | 16 | `F5_covariance_oracle_ub vs F0_es_only` | `sw2_spearman` | 0.7997 | 0.9006 | -0.1009 | 0.0195 | `True` |
| `scenario_a_mean` | 16 | `F5_covariance_oracle_ub vs F0_es_only` | `self_target_rmse` | 0.3342 | 0.3915 | -0.0573 | 0.0195 | `True` |
| `scenario_a_mean` | 64 | `F1_equal_3 vs F0_es_only` | `sw2_rmse_global` | 1.1448 | 1.0535 | +0.0913 | 0.0195 | `True` |
| `scenario_a_mean` | 64 | `F1_equal_3 vs F0_es_only` | `sw2_spearman` | 0.9133 | 0.9632 | -0.0499 | 0.0195 | `True` |
| `scenario_a_mean` | 64 | `F1_equal_3 vs F0_es_only` | `self_target_rmse` | 0.1847 | 0.2056 | -0.0209 | 0.0195 | `True` |
| `scenario_a_mean` | 64 | `F3_global_oracle_ub vs F0_es_only` | `sw2_rmse_global` | 1.0534 | 1.0535 | -0.0001 | 1.0000 | `False` |
| `scenario_a_mean` | 64 | `F3_global_oracle_ub vs F0_es_only` | `sw2_spearman` | 0.9632 | 0.9632 | -0.0000 | 1.0000 | `False` |
| `scenario_a_mean` | 64 | `F3_global_oracle_ub vs F0_es_only` | `self_target_rmse` | 0.2055 | 0.2056 | -0.0001 | 1.0000 | `False` |
| `scenario_a_mean` | 64 | `F4_reliability_feasible vs F0_es_only` | `sw2_rmse_global` | 1.1385 | 1.0535 | +0.0850 | 0.0195 | `True` |
| `scenario_a_mean` | 64 | `F4_reliability_feasible vs F0_es_only` | `sw2_spearman` | 0.9245 | 0.9632 | -0.0387 | 0.0195 | `True` |
| `scenario_a_mean` | 64 | `F4_reliability_feasible vs F0_es_only` | `self_target_rmse` | 0.1898 | 0.2056 | -0.0158 | 0.0195 | `True` |
| `scenario_a_mean` | 64 | `F4_reliability_feasible vs F1_equal_3` | `sw2_rmse_global` | 1.1385 | 1.1448 | -0.0063 | 0.1797 | `False` |
| `scenario_a_mean` | 64 | `F4_reliability_feasible vs F1_equal_3` | `sw2_spearman` | 0.9245 | 0.9133 | +0.0112 | 0.0234 | `True` |
| `scenario_a_mean` | 64 | `F4_reliability_feasible vs F1_equal_3` | `self_target_rmse` | 0.1898 | 0.1847 | +0.0051 | 0.0195 | `True` |
| `scenario_a_mean` | 64 | `F5_covariance_feasible vs F0_es_only` | `sw2_rmse_global` | 1.2329 | 1.0535 | +0.1794 | 0.0195 | `True` |
| `scenario_a_mean` | 64 | `F5_covariance_feasible vs F0_es_only` | `sw2_spearman` | 0.8503 | 0.9632 | -0.1129 | 0.0195 | `True` |
| `scenario_a_mean` | 64 | `F5_covariance_feasible vs F0_es_only` | `self_target_rmse` | 0.1741 | 0.2056 | -0.0315 | 0.0195 | `True` |
| `scenario_a_mean` | 64 | `F5_covariance_feasible vs F1_equal_3` | `sw2_rmse_global` | 1.2329 | 1.1448 | +0.0881 | 0.0195 | `True` |
| `scenario_a_mean` | 64 | `F5_covariance_feasible vs F1_equal_3` | `sw2_spearman` | 0.8503 | 0.9133 | -0.0630 | 0.0195 | `True` |
| `scenario_a_mean` | 64 | `F5_covariance_feasible vs F1_equal_3` | `self_target_rmse` | 0.1741 | 0.1847 | -0.0106 | 0.0195 | `True` |
| `scenario_a_mean` | 64 | `F5_covariance_oracle_ub vs F0_es_only` | `sw2_rmse_global` | 1.2332 | 1.0535 | +0.1797 | 0.0195 | `True` |
| `scenario_a_mean` | 64 | `F5_covariance_oracle_ub vs F0_es_only` | `sw2_spearman` | 0.8503 | 0.9632 | -0.1129 | 0.0195 | `True` |
| `scenario_a_mean` | 64 | `F5_covariance_oracle_ub vs F0_es_only` | `self_target_rmse` | 0.1741 | 0.2056 | -0.0315 | 0.0195 | `True` |
| `scenario_a_mean` | 256 | `F1_equal_3 vs F0_es_only` | `sw2_rmse_global` | 1.1161 | 1.0208 | +0.0953 | 0.0195 | `True` |
| `scenario_a_mean` | 256 | `F1_equal_3 vs F0_es_only` | `sw2_spearman` | 0.9286 | 0.9797 | -0.0512 | 0.0195 | `True` |
| `scenario_a_mean` | 256 | `F1_equal_3 vs F0_es_only` | `self_target_rmse` | 0.0927 | 0.1037 | -0.0110 | 0.0195 | `True` |
| `scenario_a_mean` | 256 | `F3_global_oracle_ub vs F0_es_only` | `sw2_rmse_global` | 1.0208 | 1.0208 | -0.0000 | 1.0000 | `False` |
| `scenario_a_mean` | 256 | `F3_global_oracle_ub vs F0_es_only` | `sw2_spearman` | 0.9797 | 0.9797 | -0.0000 | 1.0000 | `False` |
| `scenario_a_mean` | 256 | `F3_global_oracle_ub vs F0_es_only` | `self_target_rmse` | 0.1037 | 0.1037 | -0.0000 | 1.0000 | `False` |
| `scenario_a_mean` | 256 | `F4_reliability_feasible vs F0_es_only` | `sw2_rmse_global` | 1.1119 | 1.0208 | +0.0911 | 0.0195 | `True` |
| `scenario_a_mean` | 256 | `F4_reliability_feasible vs F0_es_only` | `sw2_spearman` | 0.9394 | 0.9797 | -0.0403 | 0.0195 | `True` |
| `scenario_a_mean` | 256 | `F4_reliability_feasible vs F0_es_only` | `self_target_rmse` | 0.0951 | 0.1037 | -0.0086 | 0.0195 | `True` |
| `scenario_a_mean` | 256 | `F4_reliability_feasible vs F1_equal_3` | `sw2_rmse_global` | 1.1119 | 1.1161 | -0.0042 | 0.6836 | `False` |
| `scenario_a_mean` | 256 | `F4_reliability_feasible vs F1_equal_3` | `sw2_spearman` | 0.9394 | 0.9286 | +0.0109 | 0.0586 | `False` |
| `scenario_a_mean` | 256 | `F4_reliability_feasible vs F1_equal_3` | `self_target_rmse` | 0.0951 | 0.0927 | +0.0024 | 0.0195 | `True` |
| `scenario_a_mean` | 256 | `F5_covariance_feasible vs F0_es_only` | `sw2_rmse_global` | 1.2116 | 1.0208 | +0.1908 | 0.0195 | `True` |
| `scenario_a_mean` | 256 | `F5_covariance_feasible vs F0_es_only` | `sw2_spearman` | 0.8629 | 0.9797 | -0.1168 | 0.0195 | `True` |
| `scenario_a_mean` | 256 | `F5_covariance_feasible vs F0_es_only` | `self_target_rmse` | 0.0876 | 0.1037 | -0.0161 | 0.0195 | `True` |
| `scenario_a_mean` | 256 | `F5_covariance_feasible vs F1_equal_3` | `sw2_rmse_global` | 1.2116 | 1.1161 | +0.0955 | 0.0195 | `True` |
| `scenario_a_mean` | 256 | `F5_covariance_feasible vs F1_equal_3` | `sw2_spearman` | 0.8629 | 0.9286 | -0.0657 | 0.0195 | `True` |
| `scenario_a_mean` | 256 | `F5_covariance_feasible vs F1_equal_3` | `self_target_rmse` | 0.0876 | 0.0927 | -0.0051 | 0.0195 | `True` |
| `scenario_a_mean` | 256 | `F5_covariance_oracle_ub vs F0_es_only` | `sw2_rmse_global` | 1.2117 | 1.0208 | +0.1909 | 0.0195 | `True` |
| `scenario_a_mean` | 256 | `F5_covariance_oracle_ub vs F0_es_only` | `sw2_spearman` | 0.8630 | 0.9797 | -0.1168 | 0.0195 | `True` |
| `scenario_a_mean` | 256 | `F5_covariance_oracle_ub vs F0_es_only` | `self_target_rmse` | 0.0876 | 0.1037 | -0.0161 | 0.0195 | `True` |
| `scenario_b_variance` | 16 | `F1_equal_3 vs F0_es_only` | `sw2_rmse_global` | 0.9392 | 0.9527 | -0.0135 | 0.0195 | `True` |
| `scenario_b_variance` | 16 | `F1_equal_3 vs F0_es_only` | `sw2_spearman` | 0.8369 | 0.8043 | +0.0326 | 0.0195 | `True` |
| `scenario_b_variance` | 16 | `F1_equal_3 vs F0_es_only` | `self_target_rmse` | 0.4168 | 0.4428 | -0.0260 | 0.0195 | `True` |
| `scenario_b_variance` | 16 | `F3_global_oracle_ub vs F0_es_only` | `sw2_rmse_global` | 0.9254 | 0.9527 | -0.0273 | 0.0195 | `True` |
| `scenario_b_variance` | 16 | `F3_global_oracle_ub vs F0_es_only` | `sw2_spearman` | 0.8311 | 0.8043 | +0.0267 | 0.0195 | `True` |
| `scenario_b_variance` | 16 | `F3_global_oracle_ub vs F0_es_only` | `self_target_rmse` | 0.4546 | 0.4428 | +0.0118 | 0.0195 | `True` |
| `scenario_b_variance` | 16 | `F4_reliability_feasible vs F0_es_only` | `sw2_rmse_global` | 0.9350 | 0.9527 | -0.0177 | 0.0195 | `True` |
| `scenario_b_variance` | 16 | `F4_reliability_feasible vs F0_es_only` | `sw2_spearman` | 0.8373 | 0.8043 | +0.0329 | 0.0195 | `True` |
| `scenario_b_variance` | 16 | `F4_reliability_feasible vs F0_es_only` | `self_target_rmse` | 0.4206 | 0.4428 | -0.0222 | 0.0195 | `True` |
| `scenario_b_variance` | 16 | `F4_reliability_feasible vs F1_equal_3` | `sw2_rmse_global` | 0.9350 | 0.9392 | -0.0042 | 0.0195 | `True` |
| `scenario_b_variance` | 16 | `F4_reliability_feasible vs F1_equal_3` | `sw2_spearman` | 0.8373 | 0.8369 | +0.0003 | 0.0195 | `True` |
| `scenario_b_variance` | 16 | `F4_reliability_feasible vs F1_equal_3` | `self_target_rmse` | 0.4206 | 0.4168 | +0.0038 | 0.0195 | `True` |
| `scenario_b_variance` | 16 | `F5_covariance_feasible vs F0_es_only` | `sw2_rmse_global` | 0.9503 | 0.9527 | -0.0024 | 1.0000 | `False` |
| `scenario_b_variance` | 16 | `F5_covariance_feasible vs F0_es_only` | `sw2_spearman` | 0.8511 | 0.8043 | +0.0468 | 0.0195 | `True` |
| `scenario_b_variance` | 16 | `F5_covariance_feasible vs F0_es_only` | `self_target_rmse` | 0.4061 | 0.4428 | -0.0367 | 0.0195 | `True` |
| `scenario_b_variance` | 16 | `F5_covariance_feasible vs F1_equal_3` | `sw2_rmse_global` | 0.9503 | 0.9392 | +0.0111 | 0.0195 | `True` |
| `scenario_b_variance` | 16 | `F5_covariance_feasible vs F1_equal_3` | `sw2_spearman` | 0.8511 | 0.8369 | +0.0142 | 0.0195 | `True` |
| `scenario_b_variance` | 16 | `F5_covariance_feasible vs F1_equal_3` | `self_target_rmse` | 0.4061 | 0.4168 | -0.0107 | 0.0195 | `True` |
| `scenario_b_variance` | 16 | `F5_covariance_oracle_ub vs F0_es_only` | `sw2_rmse_global` | 0.9523 | 0.9527 | -0.0004 | 1.0000 | `False` |
| `scenario_b_variance` | 16 | `F5_covariance_oracle_ub vs F0_es_only` | `sw2_spearman` | 0.8508 | 0.8043 | +0.0465 | 0.0195 | `True` |
| `scenario_b_variance` | 16 | `F5_covariance_oracle_ub vs F0_es_only` | `self_target_rmse` | 0.4055 | 0.4428 | -0.0372 | 0.0195 | `True` |
| `scenario_b_variance` | 64 | `F1_equal_3 vs F0_es_only` | `sw2_rmse_global` | 0.8151 | 0.8173 | -0.0022 | 0.7734 | `False` |
| `scenario_b_variance` | 64 | `F1_equal_3 vs F0_es_only` | `sw2_spearman` | 0.9424 | 0.9238 | +0.0186 | 0.0195 | `True` |
| `scenario_b_variance` | 64 | `F1_equal_3 vs F0_es_only` | `self_target_rmse` | 0.2158 | 0.2201 | -0.0043 | 0.0195 | `True` |
| `scenario_b_variance` | 64 | `F3_global_oracle_ub vs F0_es_only` | `sw2_rmse_global` | 0.7818 | 0.8173 | -0.0356 | 0.0195 | `True` |
| `scenario_b_variance` | 64 | `F3_global_oracle_ub vs F0_es_only` | `sw2_spearman` | 0.9404 | 0.9238 | +0.0167 | 0.0195 | `True` |
| `scenario_b_variance` | 64 | `F3_global_oracle_ub vs F0_es_only` | `self_target_rmse` | 0.2235 | 0.2201 | +0.0034 | 0.0195 | `True` |
| `scenario_b_variance` | 64 | `F4_reliability_feasible vs F0_es_only` | `sw2_rmse_global` | 0.8058 | 0.8173 | -0.0115 | 0.0195 | `True` |
| `scenario_b_variance` | 64 | `F4_reliability_feasible vs F0_es_only` | `sw2_spearman` | 0.9433 | 0.9238 | +0.0196 | 0.0195 | `True` |
| `scenario_b_variance` | 64 | `F4_reliability_feasible vs F0_es_only` | `self_target_rmse` | 0.2158 | 0.2201 | -0.0043 | 0.0195 | `True` |
| `scenario_b_variance` | 64 | `F4_reliability_feasible vs F1_equal_3` | `sw2_rmse_global` | 0.8058 | 0.8151 | -0.0093 | 0.0195 | `True` |
| `scenario_b_variance` | 64 | `F4_reliability_feasible vs F1_equal_3` | `sw2_spearman` | 0.9433 | 0.9424 | +0.0009 | 0.0195 | `True` |
| `scenario_b_variance` | 64 | `F4_reliability_feasible vs F1_equal_3` | `self_target_rmse` | 0.2158 | 0.2158 | +0.0001 | 0.6797 | `False` |
| `scenario_b_variance` | 64 | `F5_covariance_feasible vs F0_es_only` | `sw2_rmse_global` | 0.8255 | 0.8173 | +0.0082 | 0.7734 | `False` |
| `scenario_b_variance` | 64 | `F5_covariance_feasible vs F0_es_only` | `sw2_spearman` | 0.9428 | 0.9238 | +0.0190 | 0.0195 | `True` |
| `scenario_b_variance` | 64 | `F5_covariance_feasible vs F0_es_only` | `self_target_rmse` | 0.2134 | 0.2201 | -0.0067 | 0.0195 | `True` |
| `scenario_b_variance` | 64 | `F5_covariance_feasible vs F1_equal_3` | `sw2_rmse_global` | 0.8255 | 0.8151 | +0.0104 | 0.4297 | `False` |
| `scenario_b_variance` | 64 | `F5_covariance_feasible vs F1_equal_3` | `sw2_spearman` | 0.9428 | 0.9424 | +0.0004 | 0.6074 | `False` |
| `scenario_b_variance` | 64 | `F5_covariance_feasible vs F1_equal_3` | `self_target_rmse` | 0.2134 | 0.2158 | -0.0023 | 0.0195 | `True` |
| `scenario_b_variance` | 64 | `F5_covariance_oracle_ub vs F0_es_only` | `sw2_rmse_global` | 0.8319 | 0.8173 | +0.0146 | 0.2148 | `False` |
| `scenario_b_variance` | 64 | `F5_covariance_oracle_ub vs F0_es_only` | `sw2_spearman` | 0.9424 | 0.9238 | +0.0186 | 0.0195 | `True` |
| `scenario_b_variance` | 64 | `F5_covariance_oracle_ub vs F0_es_only` | `self_target_rmse` | 0.2131 | 0.2201 | -0.0070 | 0.0195 | `True` |
| `scenario_b_variance` | 256 | `F1_equal_3 vs F0_es_only` | `sw2_rmse_global` | 0.7811 | 0.7830 | -0.0019 | 1.0000 | `False` |
| `scenario_b_variance` | 256 | `F1_equal_3 vs F0_es_only` | `sw2_spearman` | 0.9704 | 0.9546 | +0.0158 | 0.0195 | `True` |
| `scenario_b_variance` | 256 | `F1_equal_3 vs F0_es_only` | `self_target_rmse` | 0.1085 | 0.1090 | -0.0005 | 0.3633 | `False` |
| `scenario_b_variance` | 256 | `F3_global_oracle_ub vs F0_es_only` | `sw2_rmse_global` | 0.7437 | 0.7830 | -0.0394 | 0.0195 | `True` |
| `scenario_b_variance` | 256 | `F3_global_oracle_ub vs F0_es_only` | `sw2_spearman` | 0.9688 | 0.9546 | +0.0141 | 0.0195 | `True` |
| `scenario_b_variance` | 256 | `F3_global_oracle_ub vs F0_es_only` | `self_target_rmse` | 0.1101 | 0.1090 | +0.0011 | 0.3633 | `False` |
| `scenario_b_variance` | 256 | `F4_reliability_feasible vs F0_es_only` | `sw2_rmse_global` | 0.7701 | 0.7830 | -0.0129 | 0.0195 | `True` |
| `scenario_b_variance` | 256 | `F4_reliability_feasible vs F0_es_only` | `sw2_spearman` | 0.9716 | 0.9546 | +0.0170 | 0.0195 | `True` |
| `scenario_b_variance` | 256 | `F4_reliability_feasible vs F0_es_only` | `self_target_rmse` | 0.1083 | 0.1090 | -0.0007 | 0.3633 | `False` |
| `scenario_b_variance` | 256 | `F4_reliability_feasible vs F1_equal_3` | `sw2_rmse_global` | 0.7701 | 0.7811 | -0.0110 | 0.0195 | `True` |
| `scenario_b_variance` | 256 | `F4_reliability_feasible vs F1_equal_3` | `sw2_spearman` | 0.9716 | 0.9704 | +0.0011 | 0.0195 | `True` |
| `scenario_b_variance` | 256 | `F4_reliability_feasible vs F1_equal_3` | `self_target_rmse` | 0.1083 | 0.1085 | -0.0002 | 0.3633 | `False` |
| `scenario_b_variance` | 256 | `F5_covariance_feasible vs F0_es_only` | `sw2_rmse_global` | 0.7866 | 0.7830 | +0.0036 | 1.0000 | `False` |
| `scenario_b_variance` | 256 | `F5_covariance_feasible vs F0_es_only` | `sw2_spearman` | 0.9682 | 0.9546 | +0.0136 | 0.0195 | `True` |
| `scenario_b_variance` | 256 | `F5_covariance_feasible vs F0_es_only` | `self_target_rmse` | 0.1073 | 0.1090 | -0.0017 | 0.0195 | `True` |
| `scenario_b_variance` | 256 | `F5_covariance_feasible vs F1_equal_3` | `sw2_rmse_global` | 0.7866 | 0.7811 | +0.0055 | 1.0000 | `False` |
| `scenario_b_variance` | 256 | `F5_covariance_feasible vs F1_equal_3` | `sw2_spearman` | 0.9682 | 0.9704 | -0.0022 | 0.0664 | `False` |
| `scenario_b_variance` | 256 | `F5_covariance_feasible vs F1_equal_3` | `self_target_rmse` | 0.1073 | 0.1085 | -0.0012 | 0.0195 | `True` |
| `scenario_b_variance` | 256 | `F5_covariance_oracle_ub vs F0_es_only` | `sw2_rmse_global` | 0.7895 | 0.7830 | +0.0064 | 1.0000 | `False` |
| `scenario_b_variance` | 256 | `F5_covariance_oracle_ub vs F0_es_only` | `sw2_spearman` | 0.9679 | 0.9546 | +0.0133 | 0.0195 | `True` |
| `scenario_b_variance` | 256 | `F5_covariance_oracle_ub vs F0_es_only` | `self_target_rmse` | 0.1072 | 0.1090 | -0.0018 | 0.0195 | `True` |
| `scenario_c_correlation` | 16 | `F1_equal_3 vs F0_es_only` | `sw2_rmse_global` | 1.6920 | 2.1240 | -0.4320 | 0.0195 | `True` |
| `scenario_c_correlation` | 16 | `F1_equal_3 vs F0_es_only` | `sw2_spearman` | 0.3722 | 0.0649 | +0.3073 | 0.0195 | `True` |
| `scenario_c_correlation` | 16 | `F1_equal_3 vs F0_es_only` | `self_target_rmse` | 0.6733 | 0.9978 | -0.3245 | 0.0195 | `True` |
| `scenario_c_correlation` | 16 | `F3_global_oracle_ub vs F0_es_only` | `sw2_rmse_global` | 1.0289 | 2.1240 | -1.0951 | 0.0195 | `True` |
| `scenario_c_correlation` | 16 | `F3_global_oracle_ub vs F0_es_only` | `sw2_spearman` | 0.7886 | 0.0649 | +0.7237 | 0.0195 | `True` |
| `scenario_c_correlation` | 16 | `F3_global_oracle_ub vs F0_es_only` | `self_target_rmse` | 0.5025 | 0.9978 | -0.4952 | 0.0195 | `True` |
| `scenario_c_correlation` | 16 | `F4_reliability_feasible vs F0_es_only` | `sw2_rmse_global` | 1.4059 | 2.1240 | -0.7181 | 0.0195 | `True` |
| `scenario_c_correlation` | 16 | `F4_reliability_feasible vs F0_es_only` | `sw2_spearman` | 0.6048 | 0.0649 | +0.5400 | 0.0195 | `True` |
| `scenario_c_correlation` | 16 | `F4_reliability_feasible vs F0_es_only` | `self_target_rmse` | 0.5197 | 0.9978 | -0.4781 | 0.0195 | `True` |
| `scenario_c_correlation` | 16 | `F4_reliability_feasible vs F1_equal_3` | `sw2_rmse_global` | 1.4059 | 1.6920 | -0.2861 | 0.0195 | `True` |
| `scenario_c_correlation` | 16 | `F4_reliability_feasible vs F1_equal_3` | `sw2_spearman` | 0.6048 | 0.3722 | +0.2326 | 0.0195 | `True` |
| `scenario_c_correlation` | 16 | `F4_reliability_feasible vs F1_equal_3` | `self_target_rmse` | 0.5197 | 0.6733 | -0.1535 | 0.0195 | `True` |
| `scenario_c_correlation` | 16 | `F5_covariance_feasible vs F0_es_only` | `sw2_rmse_global` | 1.1525 | 2.1240 | -0.9715 | 0.0195 | `True` |
| `scenario_c_correlation` | 16 | `F5_covariance_feasible vs F0_es_only` | `sw2_spearman` | 0.7568 | 0.0649 | +0.6919 | 0.0195 | `True` |
| `scenario_c_correlation` | 16 | `F5_covariance_feasible vs F0_es_only` | `self_target_rmse` | 0.4538 | 0.9978 | -0.5440 | 0.0195 | `True` |
| `scenario_c_correlation` | 16 | `F5_covariance_feasible vs F1_equal_3` | `sw2_rmse_global` | 1.1525 | 1.6920 | -0.5395 | 0.0195 | `True` |
| `scenario_c_correlation` | 16 | `F5_covariance_feasible vs F1_equal_3` | `sw2_spearman` | 0.7568 | 0.3722 | +0.3846 | 0.0195 | `True` |
| `scenario_c_correlation` | 16 | `F5_covariance_feasible vs F1_equal_3` | `self_target_rmse` | 0.4538 | 0.6733 | -0.2195 | 0.0195 | `True` |
| `scenario_c_correlation` | 16 | `F5_covariance_oracle_ub vs F0_es_only` | `sw2_rmse_global` | 1.1502 | 2.1240 | -0.9738 | 0.0195 | `True` |
| `scenario_c_correlation` | 16 | `F5_covariance_oracle_ub vs F0_es_only` | `sw2_spearman` | 0.7578 | 0.0649 | +0.6929 | 0.0195 | `True` |
| `scenario_c_correlation` | 16 | `F5_covariance_oracle_ub vs F0_es_only` | `self_target_rmse` | 0.4538 | 0.9978 | -0.5440 | 0.0195 | `True` |
| `scenario_c_correlation` | 64 | `F1_equal_3 vs F0_es_only` | `sw2_rmse_global` | 1.5494 | 1.8544 | -0.3050 | 0.0195 | `True` |
| `scenario_c_correlation` | 64 | `F1_equal_3 vs F0_es_only` | `sw2_spearman` | 0.4856 | 0.2618 | +0.2238 | 0.0195 | `True` |
| `scenario_c_correlation` | 64 | `F1_equal_3 vs F0_es_only` | `self_target_rmse` | 0.6342 | 0.9608 | -0.3266 | 0.0195 | `True` |
| `scenario_c_correlation` | 64 | `F3_global_oracle_ub vs F0_es_only` | `sw2_rmse_global` | 0.8433 | 1.8544 | -1.0111 | 0.0195 | `True` |
| `scenario_c_correlation` | 64 | `F3_global_oracle_ub vs F0_es_only` | `sw2_spearman` | 0.9390 | 0.2618 | +0.6772 | 0.0195 | `True` |
| `scenario_c_correlation` | 64 | `F3_global_oracle_ub vs F0_es_only` | `self_target_rmse` | 0.2421 | 0.9608 | -0.7186 | 0.0195 | `True` |
| `scenario_c_correlation` | 64 | `F4_reliability_feasible vs F0_es_only` | `sw2_rmse_global` | 0.9597 | 1.8544 | -0.8947 | 0.0195 | `True` |
| `scenario_c_correlation` | 64 | `F4_reliability_feasible vs F0_es_only` | `sw2_spearman` | 0.9003 | 0.2618 | +0.6385 | 0.0195 | `True` |
| `scenario_c_correlation` | 64 | `F4_reliability_feasible vs F0_es_only` | `self_target_rmse` | 0.2571 | 0.9608 | -0.7037 | 0.0195 | `True` |
| `scenario_c_correlation` | 64 | `F4_reliability_feasible vs F1_equal_3` | `sw2_rmse_global` | 0.9597 | 1.5494 | -0.5897 | 0.0195 | `True` |
| `scenario_c_correlation` | 64 | `F4_reliability_feasible vs F1_equal_3` | `sw2_spearman` | 0.9003 | 0.4856 | +0.4146 | 0.0195 | `True` |
| `scenario_c_correlation` | 64 | `F4_reliability_feasible vs F1_equal_3` | `self_target_rmse` | 0.2571 | 0.6342 | -0.3771 | 0.0195 | `True` |
| `scenario_c_correlation` | 64 | `F5_covariance_feasible vs F0_es_only` | `sw2_rmse_global` | 0.8697 | 1.8544 | -0.9846 | 0.0195 | `True` |
| `scenario_c_correlation` | 64 | `F5_covariance_feasible vs F0_es_only` | `sw2_spearman` | 0.9350 | 0.2618 | +0.6732 | 0.0195 | `True` |
| `scenario_c_correlation` | 64 | `F5_covariance_feasible vs F0_es_only` | `self_target_rmse` | 0.2376 | 0.9608 | -0.7232 | 0.0195 | `True` |
| `scenario_c_correlation` | 64 | `F5_covariance_feasible vs F1_equal_3` | `sw2_rmse_global` | 0.8697 | 1.5494 | -0.6796 | 0.0195 | `True` |
| `scenario_c_correlation` | 64 | `F5_covariance_feasible vs F1_equal_3` | `sw2_spearman` | 0.9350 | 0.4856 | +0.4494 | 0.0195 | `True` |
| `scenario_c_correlation` | 64 | `F5_covariance_feasible vs F1_equal_3` | `self_target_rmse` | 0.2376 | 0.6342 | -0.3966 | 0.0195 | `True` |
| `scenario_c_correlation` | 64 | `F5_covariance_oracle_ub vs F0_es_only` | `sw2_rmse_global` | 0.8655 | 1.8544 | -0.9889 | 0.0195 | `True` |
| `scenario_c_correlation` | 64 | `F5_covariance_oracle_ub vs F0_es_only` | `sw2_spearman` | 0.9360 | 0.2618 | +0.6742 | 0.0195 | `True` |
| `scenario_c_correlation` | 64 | `F5_covariance_oracle_ub vs F0_es_only` | `self_target_rmse` | 0.2378 | 0.9608 | -0.7230 | 0.0195 | `True` |
| `scenario_c_correlation` | 256 | `F1_equal_3 vs F0_es_only` | `sw2_rmse_global` | 1.3112 | 1.1799 | +0.1314 | 0.0195 | `True` |
| `scenario_c_correlation` | 256 | `F1_equal_3 vs F0_es_only` | `sw2_spearman` | 0.6507 | 0.6748 | -0.0241 | 0.0195 | `True` |
| `scenario_c_correlation` | 256 | `F1_equal_3 vs F0_es_only` | `self_target_rmse` | 0.5253 | 0.6415 | -0.1163 | 0.0195 | `True` |
| `scenario_c_correlation` | 256 | `F3_global_oracle_ub vs F0_es_only` | `sw2_rmse_global` | 0.7995 | 1.1799 | -0.3804 | 0.0195 | `True` |
| `scenario_c_correlation` | 256 | `F3_global_oracle_ub vs F0_es_only` | `sw2_spearman` | 0.9732 | 0.6748 | +0.2984 | 0.0195 | `True` |
| `scenario_c_correlation` | 256 | `F3_global_oracle_ub vs F0_es_only` | `self_target_rmse` | 0.1183 | 0.6415 | -0.5232 | 0.0195 | `True` |
| `scenario_c_correlation` | 256 | `F4_reliability_feasible vs F0_es_only` | `sw2_rmse_global` | 0.8237 | 1.1799 | -0.3561 | 0.0195 | `True` |
| `scenario_c_correlation` | 256 | `F4_reliability_feasible vs F0_es_only` | `sw2_spearman` | 0.9683 | 0.6748 | +0.2936 | 0.0195 | `True` |
| `scenario_c_correlation` | 256 | `F4_reliability_feasible vs F0_es_only` | `self_target_rmse` | 0.1227 | 0.6415 | -0.5188 | 0.0195 | `True` |
| `scenario_c_correlation` | 256 | `F4_reliability_feasible vs F1_equal_3` | `sw2_rmse_global` | 0.8237 | 1.3112 | -0.4875 | 0.0195 | `True` |
| `scenario_c_correlation` | 256 | `F4_reliability_feasible vs F1_equal_3` | `sw2_spearman` | 0.9683 | 0.6507 | +0.3176 | 0.0195 | `True` |
| `scenario_c_correlation` | 256 | `F4_reliability_feasible vs F1_equal_3` | `self_target_rmse` | 0.1227 | 0.5253 | -0.4026 | 0.0195 | `True` |
| `scenario_c_correlation` | 256 | `F5_covariance_feasible vs F0_es_only` | `sw2_rmse_global` | 0.8053 | 1.1799 | -0.3746 | 0.0195 | `True` |
| `scenario_c_correlation` | 256 | `F5_covariance_feasible vs F0_es_only` | `sw2_spearman` | 0.9728 | 0.6748 | +0.2980 | 0.0195 | `True` |
| `scenario_c_correlation` | 256 | `F5_covariance_feasible vs F0_es_only` | `self_target_rmse` | 0.1180 | 0.6415 | -0.5236 | 0.0195 | `True` |
| `scenario_c_correlation` | 256 | `F5_covariance_feasible vs F1_equal_3` | `sw2_rmse_global` | 0.8053 | 1.3112 | -0.5060 | 0.0195 | `True` |
| `scenario_c_correlation` | 256 | `F5_covariance_feasible vs F1_equal_3` | `sw2_spearman` | 0.9728 | 0.6507 | +0.3221 | 0.0195 | `True` |
| `scenario_c_correlation` | 256 | `F5_covariance_feasible vs F1_equal_3` | `self_target_rmse` | 0.1180 | 0.5253 | -0.4073 | 0.0195 | `True` |
| `scenario_c_correlation` | 256 | `F5_covariance_oracle_ub vs F0_es_only` | `sw2_rmse_global` | 0.8007 | 1.1799 | -0.3791 | 0.0195 | `True` |
| `scenario_c_correlation` | 256 | `F5_covariance_oracle_ub vs F0_es_only` | `sw2_spearman` | 0.9733 | 0.6748 | +0.2985 | 0.0195 | `True` |
| `scenario_c_correlation` | 256 | `F5_covariance_oracle_ub vs F0_es_only` | `self_target_rmse` | 0.1181 | 0.6415 | -0.5234 | 0.0195 | `True` |
| `scenario_d_tails` | 16 | `F1_equal_3 vs F0_es_only` | `sw2_rmse_global` | 1.7773 | 1.7947 | -0.0174 | 0.0195 | `True` |
| `scenario_d_tails` | 16 | `F1_equal_3 vs F0_es_only` | `sw2_spearman` | 0.1914 | 0.2006 | -0.0092 | 0.0195 | `True` |
| `scenario_d_tails` | 16 | `F1_equal_3 vs F0_es_only` | `self_target_rmse` | 0.8469 | 0.9678 | -0.1209 | 0.0195 | `True` |
| `scenario_d_tails` | 16 | `F3_global_oracle_ub vs F0_es_only` | `sw2_rmse_global` | 1.7685 | 1.7947 | -0.0261 | 0.0195 | `True` |
| `scenario_d_tails` | 16 | `F3_global_oracle_ub vs F0_es_only` | `sw2_spearman` | 0.1977 | 0.2006 | -0.0029 | 0.0195 | `True` |
| `scenario_d_tails` | 16 | `F3_global_oracle_ub vs F0_es_only` | `self_target_rmse` | 0.8487 | 0.9678 | -0.1191 | 0.0195 | `True` |
| `scenario_d_tails` | 16 | `F4_reliability_feasible vs F0_es_only` | `sw2_rmse_global` | 1.7833 | 1.7947 | -0.0113 | 0.0273 | `True` |
| `scenario_d_tails` | 16 | `F4_reliability_feasible vs F0_es_only` | `sw2_spearman` | 0.1882 | 0.2006 | -0.0124 | 0.0195 | `True` |
| `scenario_d_tails` | 16 | `F4_reliability_feasible vs F0_es_only` | `self_target_rmse` | 0.8655 | 0.9678 | -0.1023 | 0.0195 | `True` |
| `scenario_d_tails` | 16 | `F4_reliability_feasible vs F1_equal_3` | `sw2_rmse_global` | 1.7833 | 1.7773 | +0.0061 | 0.0195 | `True` |
| `scenario_d_tails` | 16 | `F4_reliability_feasible vs F1_equal_3` | `sw2_spearman` | 0.1882 | 0.1914 | -0.0032 | 0.0195 | `True` |
| `scenario_d_tails` | 16 | `F4_reliability_feasible vs F1_equal_3` | `self_target_rmse` | 0.8655 | 0.8469 | +0.0186 | 0.0195 | `True` |
| `scenario_d_tails` | 16 | `F5_covariance_feasible vs F0_es_only` | `sw2_rmse_global` | 1.7804 | 1.7947 | -0.0142 | 0.0312 | `True` |
| `scenario_d_tails` | 16 | `F5_covariance_feasible vs F0_es_only` | `sw2_spearman` | 0.1899 | 0.2006 | -0.0107 | 0.0195 | `True` |
| `scenario_d_tails` | 16 | `F5_covariance_feasible vs F0_es_only` | `self_target_rmse` | 0.8268 | 0.9678 | -0.1410 | 0.0195 | `True` |
| `scenario_d_tails` | 16 | `F5_covariance_feasible vs F1_equal_3` | `sw2_rmse_global` | 1.7804 | 1.7773 | +0.0032 | 0.0840 | `False` |
| `scenario_d_tails` | 16 | `F5_covariance_feasible vs F1_equal_3` | `sw2_spearman` | 0.1899 | 0.1914 | -0.0015 | 0.0898 | `False` |
| `scenario_d_tails` | 16 | `F5_covariance_feasible vs F1_equal_3` | `self_target_rmse` | 0.8268 | 0.8469 | -0.0201 | 0.0195 | `True` |
| `scenario_d_tails` | 16 | `F5_covariance_oracle_ub vs F0_es_only` | `sw2_rmse_global` | 1.7804 | 1.7947 | -0.0142 | 0.0312 | `True` |
| `scenario_d_tails` | 16 | `F5_covariance_oracle_ub vs F0_es_only` | `sw2_spearman` | 0.1899 | 0.2006 | -0.0107 | 0.0195 | `True` |
| `scenario_d_tails` | 16 | `F5_covariance_oracle_ub vs F0_es_only` | `self_target_rmse` | 0.8269 | 0.9678 | -0.1409 | 0.0195 | `True` |
| `scenario_d_tails` | 64 | `F1_equal_3 vs F0_es_only` | `sw2_rmse_global` | 1.4009 | 1.3123 | +0.0886 | 0.0195 | `True` |
| `scenario_d_tails` | 64 | `F1_equal_3 vs F0_es_only` | `sw2_spearman` | 0.4868 | 0.5258 | -0.0389 | 0.0195 | `True` |
| `scenario_d_tails` | 64 | `F1_equal_3 vs F0_es_only` | `self_target_rmse` | 0.7597 | 0.7739 | -0.0142 | 0.0879 | `False` |
| `scenario_d_tails` | 64 | `F3_global_oracle_ub vs F0_es_only` | `sw2_rmse_global` | 1.3123 | 1.3123 | +0.0000 | 1.0000 | `False` |
| `scenario_d_tails` | 64 | `F3_global_oracle_ub vs F0_es_only` | `sw2_spearman` | 0.5258 | 0.5258 | +0.0000 | 1.0000 | `False` |
| `scenario_d_tails` | 64 | `F3_global_oracle_ub vs F0_es_only` | `self_target_rmse` | 0.7739 | 0.7739 | -0.0000 | 1.0000 | `False` |
| `scenario_d_tails` | 64 | `F4_reliability_feasible vs F0_es_only` | `sw2_rmse_global` | 1.3989 | 1.3123 | +0.0866 | 0.0195 | `True` |
| `scenario_d_tails` | 64 | `F4_reliability_feasible vs F0_es_only` | `sw2_spearman` | 0.4810 | 0.5258 | -0.0448 | 0.0195 | `True` |
| `scenario_d_tails` | 64 | `F4_reliability_feasible vs F0_es_only` | `self_target_rmse` | 0.7713 | 0.7739 | -0.0026 | 1.0000 | `False` |
| `scenario_d_tails` | 64 | `F4_reliability_feasible vs F1_equal_3` | `sw2_rmse_global` | 1.3989 | 1.4009 | -0.0021 | 0.0977 | `False` |
| `scenario_d_tails` | 64 | `F4_reliability_feasible vs F1_equal_3` | `sw2_spearman` | 0.4810 | 0.4868 | -0.0058 | 0.0195 | `True` |
| `scenario_d_tails` | 64 | `F4_reliability_feasible vs F1_equal_3` | `self_target_rmse` | 0.7713 | 0.7597 | +0.0116 | 0.0195 | `True` |
| `scenario_d_tails` | 64 | `F5_covariance_feasible vs F0_es_only` | `sw2_rmse_global` | 1.3556 | 1.3123 | +0.0433 | 0.0195 | `True` |
| `scenario_d_tails` | 64 | `F5_covariance_feasible vs F0_es_only` | `sw2_spearman` | 0.5111 | 0.5258 | -0.0146 | 0.0195 | `True` |
| `scenario_d_tails` | 64 | `F5_covariance_feasible vs F0_es_only` | `self_target_rmse` | 0.7415 | 0.7739 | -0.0324 | 0.0195 | `True` |
| `scenario_d_tails` | 64 | `F5_covariance_feasible vs F1_equal_3` | `sw2_rmse_global` | 1.3556 | 1.4009 | -0.0453 | 0.0195 | `True` |
| `scenario_d_tails` | 64 | `F5_covariance_feasible vs F1_equal_3` | `sw2_spearman` | 0.5111 | 0.4868 | +0.0243 | 0.0195 | `True` |
| `scenario_d_tails` | 64 | `F5_covariance_feasible vs F1_equal_3` | `self_target_rmse` | 0.7415 | 0.7597 | -0.0182 | 0.0195 | `True` |
| `scenario_d_tails` | 64 | `F5_covariance_oracle_ub vs F0_es_only` | `sw2_rmse_global` | 1.3557 | 1.3123 | +0.0434 | 0.0195 | `True` |
| `scenario_d_tails` | 64 | `F5_covariance_oracle_ub vs F0_es_only` | `sw2_spearman` | 0.5111 | 0.5258 | -0.0146 | 0.0195 | `True` |
| `scenario_d_tails` | 64 | `F5_covariance_oracle_ub vs F0_es_only` | `self_target_rmse` | 0.7415 | 0.7739 | -0.0324 | 0.0195 | `True` |
| `scenario_d_tails` | 256 | `F1_equal_3 vs F0_es_only` | `sw2_rmse_global` | 1.0164 | 0.9124 | +0.1040 | 0.0195 | `True` |
| `scenario_d_tails` | 256 | `F1_equal_3 vs F0_es_only` | `sw2_spearman` | 0.7901 | 0.8267 | -0.0366 | 0.0195 | `True` |
| `scenario_d_tails` | 256 | `F1_equal_3 vs F0_es_only` | `self_target_rmse` | 0.5154 | 0.4329 | +0.0825 | 0.0195 | `True` |
| `scenario_d_tails` | 256 | `F3_global_oracle_ub vs F0_es_only` | `sw2_rmse_global` | 0.9124 | 0.9124 | +0.0000 | 1.0000 | `False` |
| `scenario_d_tails` | 256 | `F3_global_oracle_ub vs F0_es_only` | `sw2_spearman` | 0.8267 | 0.8267 | +0.0000 | 1.0000 | `False` |
| `scenario_d_tails` | 256 | `F3_global_oracle_ub vs F0_es_only` | `self_target_rmse` | 0.4329 | 0.4329 | +0.0000 | 1.0000 | `False` |
| `scenario_d_tails` | 256 | `F4_reliability_feasible vs F0_es_only` | `sw2_rmse_global` | 0.9951 | 0.9124 | +0.0827 | 0.0195 | `True` |
| `scenario_d_tails` | 256 | `F4_reliability_feasible vs F0_es_only` | `sw2_spearman` | 0.7935 | 0.8267 | -0.0332 | 0.0195 | `True` |
| `scenario_d_tails` | 256 | `F4_reliability_feasible vs F0_es_only` | `self_target_rmse` | 0.4985 | 0.4329 | +0.0656 | 0.0195 | `True` |
| `scenario_d_tails` | 256 | `F4_reliability_feasible vs F1_equal_3` | `sw2_rmse_global` | 0.9951 | 1.0164 | -0.0212 | 0.0195 | `True` |
| `scenario_d_tails` | 256 | `F4_reliability_feasible vs F1_equal_3` | `sw2_spearman` | 0.7935 | 0.7901 | +0.0034 | 0.0195 | `True` |
| `scenario_d_tails` | 256 | `F4_reliability_feasible vs F1_equal_3` | `self_target_rmse` | 0.4985 | 0.5154 | -0.0169 | 0.0195 | `True` |
| `scenario_d_tails` | 256 | `F5_covariance_feasible vs F0_es_only` | `sw2_rmse_global` | 0.9124 | 0.9124 | +0.0000 | 1.0000 | `False` |
| `scenario_d_tails` | 256 | `F5_covariance_feasible vs F0_es_only` | `sw2_spearman` | 0.8267 | 0.8267 | +0.0000 | 1.0000 | `False` |
| `scenario_d_tails` | 256 | `F5_covariance_feasible vs F0_es_only` | `self_target_rmse` | 0.4329 | 0.4329 | +0.0000 | 1.0000 | `False` |
| `scenario_d_tails` | 256 | `F5_covariance_feasible vs F1_equal_3` | `sw2_rmse_global` | 0.9124 | 1.0164 | -0.1040 | 0.0195 | `True` |
| `scenario_d_tails` | 256 | `F5_covariance_feasible vs F1_equal_3` | `sw2_spearman` | 0.8267 | 0.7901 | +0.0366 | 0.0195 | `True` |
| `scenario_d_tails` | 256 | `F5_covariance_feasible vs F1_equal_3` | `self_target_rmse` | 0.4329 | 0.5154 | -0.0825 | 0.0195 | `True` |
| `scenario_d_tails` | 256 | `F5_covariance_oracle_ub vs F0_es_only` | `sw2_rmse_global` | 0.9124 | 0.9124 | +0.0000 | 1.0000 | `False` |
| `scenario_d_tails` | 256 | `F5_covariance_oracle_ub vs F0_es_only` | `sw2_spearman` | 0.8267 | 0.8267 | +0.0000 | 1.0000 | `False` |
| `scenario_d_tails` | 256 | `F5_covariance_oracle_ub vs F0_es_only` | `self_target_rmse` | 0.4329 | 0.4329 | +0.0000 | 1.0000 | `False` |

## 3. 跨场景权重变化与稳定性（`n = 64`）

| 方法 | 跨场景 L1 离散度 | 同场景跨种子平均 Std |
|---|---:|---:|
| `F0_es_only` | 0.0000 | 0.0000 |
| `F1_equal_3` | 0.0000 | 0.0000 |
| `F2_equal_4` | 0.0000 | 0.0000 |
| `F3_global_oracle_ub` | 1.2346 | 0.0069 |
| `F4_reliability_feasible` | 0.4494 | 0.0114 |
| `F4_reliability_oracle_ub` | 0.5147 | 0.0097 |
| `F5_covariance_bias_corr` | 0.5703 | 0.0496 |
| `F5_covariance_feasible` | 0.5703 | 0.0496 |
| `F5_covariance_oracle_ub` | 0.5404 | 0.0478 |
