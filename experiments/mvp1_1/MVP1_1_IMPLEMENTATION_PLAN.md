# DCLF-MVP1.1 Implementation Plan

## 1. Project Protection & Isolation Policy
- **Zero modifications to MVP-1**: All existing files under `src/`, `scripts/`, `tests/`, `results/`, `reports/`, and `experiment_config.yaml` remain strictly untouched so MVP-1 results (`f2bc849`) stay 100% reproducible.
- **Isolated workspace**: All MVP-1.1 configs, code, unit tests, raw/summary outputs, plots, logs, and reports reside exclusively inside `experiments/mvp1_1/`.
- **Compute isolation**: GPU 0 currently carries an active external job (~97% util); GPU 1 (RTX 4090, 24 GiB) is idle (0% util) and will be used via `CUDA_VISIBLE_DEVICES=1` with `accelerator: auto`.

## 2. Reused vs. New Modules

### Reused directly from MVP-1 (read-only imports, no edits)
- `src.feature_extractor.TimeFrequencyFeatureExtractor`: preserves exact MVP-1 STFT configuration (`nperseg=16, noverlap=8, window=hann, log1p_magnitude`) and Reference-only standardization.
- `src.metric_learning.TwoLevelDiagonalMetric`: exact same two-level non-negative diagonal Mahalanobis parameterization ($\lambda_t, \lambda_f, p_t, p_f$) used by both `MSE-Metric` and `ES-Metric` for strict parameter parity.
- `src.oracle_distribution.sample_unit_projections`: isotropic unit-sphere projection sampling.
- `src.evaluation_metrics.exact_weighted_1d_w2_sq`: analytical 1D weighted $W_2^2$ reference for unit-testing fast GPU/CPU weighted quantile computation.

### New modules under `experiments/mvp1_1/`
1. `config/mvp1_1.yaml`: Fixed configuration covering 4 scenarios (A/B/C/D), 10 seeds (`2036–2045`), split sizes (`1200/600/400/600`), 6 methods, temperature grid `{0.05, 0.1, 0.2, 0.4, 0.8, 1.6}`, Holm-corrected testing, and ablations.
2. `src/data_generators.py`:
   - Shared 5-state discrete latent space ($z \in \{0..4\}$, uniform prior $1/5$) and shared history template generator ($X \in \mathbb{R}^{64 \times 4}$: QR-orthonormalized DCT/sinusoidal templates on channels 0–1, pure nuisance noise on channels 2–3, known noise covariance $\Sigma_X$).
   - Independent Pilot calibration routine ensuring normalized posterior entropy $H(P(z \mid X)) / \log 5 \in [0.35, 0.65]$ (targeting $\approx 0.50$).
   - Four controlled future generators ($Y \in \mathbb{R}^{32 \times 4}$):
     - **A (Mean)**: $Y \mid z=k \sim \mathcal{N}(\mu_k, \Sigma_0)$, constant covariance & Gaussianity.
     - **B (Variance)**: $Y \mid z=k \sim \mathcal{N}(0, \sigma_k^2 \Sigma_0)$, $\sigma_k \in \{0.5, 0.8, 1.0, 1.5, 2.0\}$, zero mean & constant correlation.
     - **C (Correlation)**: $Y \mid z=k \sim \mathcal{N}(0, R(\rho_k) \otimes I_4)$, $\rho_k \in \{-0.7, -0.35, 0.0, 0.35, 0.7\}$, zero mean, unit marginal variance, explicit SPD verification.
     - **D (Tails)**: $Y \mid z=k \sim \sqrt{(\nu_k-2)/\chi^2_{\nu_k}} L Z$, $\nu_k \in \{3, 4, 5, 8, \infty\}$, zero mean & exact identical covariance $\Sigma_0$.
3. `src/posterior_oracle.py`:
   - Exact log-sum-exp `posterior_prob(X)` = $P(z \mid X)$.
   - Exact mixture `posterior_mean(X)` and law-of-total-covariance `posterior_covariance(X)`.
   - Exact analytical mixture marginal CDF inversion `posterior_quantiles(X)` (vectorized bisection, $< 10^{-9}$ precision, no MC error at 0.01/0.99 quantiles).
   - `posterior_predictive_samples(X, n)` and batched GPU/CPU `posterior_sliced_wasserstein(X1, X2)` (`MC-SW2`) with caching and convergence check.
4. `src/feature_extractor.py`: Thin adapter wrapping MVP-1 `TimeFrequencyFeatureExtractor` for 4-channel histories ($d_T = 256$, $d_F = 324$) with strict training-side-only fitting and per-channel / per-time / per-frequency weight decomposition helpers.
5. `src/metric_methods.py`:
   - 6 compared methods on identical splits, reference library, and full-reference Softmax distribution estimator:
     1. `euclidean`
     2. `stft`
     3. `concat_euclidean`
     4. `mse_metric` (AdamW, multi-temperature training, Validation early stopping)
     5. `es_metric` (exact same architecture, feature input, parameter count, optimizer, and budget as `mse_metric`, trained with Energy Score)
     6. `posterior_oracle` ($d_O(X_i, X_j) = \text{MC-SW2}(P(Y \mid X_i), P(Y \mid X_j))$)
   - Supplementary hard Top-$K$ ($K \in \{10, 30, 50\}$) ablation helper kept strictly separate from main statistics.
6. `src/distribution_metrics.py`:
   - `Posterior-SW2` (`MC-SW2`), Test `Energy Score`, `Mean RMSE`, `Cov Error` (relative Frobenius) & `Corr Error`, `Variogram Score` ($p=0.5$, lags $\{1, 2, 4, 8, 16\}$), analytical `Tail Quantile Error` ($q_{0.01}, q_{0.05}, q_{0.95}, q_{0.99}$) & `Tail Coverage Error`, `Oracle Distance Spearman`, `Top-K Recall` & `Top-K Jaccard`, and `Effective Sample Size` ($N_{\text{eff}}$).
7. `src/statistical_tests.py`:
   - Seed-level paired differences, 10,000-resample paired Bootstrap 95% CI, exact sign-flip permutation p-values, paired Cohen's $d$, win counts, Holm-Bonferroni correction across the 8 pre-specified primary comparisons (`ES vs Concat` and `ES vs MSE` across 4 scenarios), plus two-level hierarchical (seed + query) Bootstrap.
8. `src/experiment_runner.py`:
   - Resilient per-seed execution with checkpoint resume, fault isolation (single-seed failure logged without aborting remaining seeds), `environment.json`, and `run_manifest.json` (Git commit, versions, GPU, timings, status).
9. `scripts/`: `run_smoke_test.py`, `run_all_experiments.py`, `analyze_results.py`, `generate_report.py`.
10. `tests/`: `test_generators.py`, `test_posterior_oracle.py`, `test_metrics.py`, `test_no_leakage.py`, `test_reproducibility.py`.

## 3. Execution Order
Phase 0 (Plan & Config) → Phase 1 (Generators + Pilot Calibration + Posterior Oracle) → Phase 2 (Six Methods + Metrics + Runner) → Unit Tests (`pytest`) & Phase 3 (Isolated Smoke Test) → Phase 4 (Full 10-seed Formal Experiments + Ablations) → Phase 5 (Independent Statistical Analysis & 12 PNG/PDF Figures) → Phase 6 (Automated Report `MVP1_1_实验报告.md` & `MVP1_1_核心结论.md` & Verification).
