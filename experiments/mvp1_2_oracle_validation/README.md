# DCLF-MVP1.2: Oracle Precision and Metric Alignment Validation

Independent validation stage for **DCLF-MVP1.1**. Replaces the Monte Carlo Sliced-Wasserstein Posterior Oracle with a zero-MC-noise, `float64` **Analytic Posterior Oracle** (Cholesky + log-sum-exp posterior, exact Gaussian and covariance-standardized Student-$t$ projected mixture CDFs, vectorized bisection quantile inversion with CDF residual `< 1e-7`, and Quantile Embeddings $\Psi(X)$), and re-evaluates all 6 MVP-1.1 methods across all 10 seeds (`2036–2045`) directly from the 80 saved original weights.

## Provenance & Integrity Guarantees

- **Git Commit**: `11e50d28e3fa50b18f94a6897d4d9ca61654ca31`
- **Config SHA256**: `464b3ba2c50870b00772c7f23b619ff11f69ff9fcd294ab57b58a48363a44ce9`
- **Analytic Oracle Settings**: `float64`, `M=128`, `L=512`, `tol=1e-07`
- **Zero Mutation**: All MVP-1 (`src/`, `results/`, `reports/`) and MVP-1.1 (`experiments/mvp1_1/`) source code, manifests, weights, and results remain untouched.
- **Zero Retraining & Zero Leakage**: Re-evaluation loads all 80 original `.npz` checkpoints read-only; temperature $\tau$ is selected strictly on Validation Energy Score.

## Reproduction Commands

```bash
conda activate ZJY_python_env
cd ~/zjy_work/DistDF

# Phase 0: Provenance Audit
python experiments/mvp1_2_oracle_validation/scripts/audit_mvp1_1.py

# Phase 2: Unit & Mathematical Verification (21 tests)
CUDA_VISIBLE_DEVICES=1 pytest experiments/mvp1_2_oracle_validation/tests -v

# Phase 3: Oracle Numerical Convergence Study
CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_2_oracle_validation/scripts/run_convergence.py

# Phase 4 & 5: Full 10-Seed Metric Re-evaluation & Statistical Analysis
CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_2_oracle_validation/scripts/run_metric_reevaluation.py

# Phase 6: Automated 12 Figures (PNG + PDF) & 3 Reports
python experiments/mvp1_2_oracle_validation/scripts/generate_report.py
```

## Generated Reports

- `reports/MVP1_2_Provenance_Audit.md`
- `reports/MVP1_2_Oracle验证报告.md`
- `reports/MVP1_2_方法重新评价.md`
- `reports/MVP1_2_核心结论.md`
