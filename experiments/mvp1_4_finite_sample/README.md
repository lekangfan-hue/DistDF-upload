# DCLF-MVP-1.4: Finite-Sample Estimation and Reliability-aware Fusion of Future Distribution Scores

## Reproduction Pipeline (Strict Order)
```bash
pytest experiments/mvp1_4_finite_sample/tests -v
CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_4_finite_sample/scripts/audit_mvp1_3.py --part all
CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_4_finite_sample/scripts/run_finite_sample.py --part all
python experiments/mvp1_4_finite_sample/scripts/run_error_covariance.py
python experiments/mvp1_4_finite_sample/scripts/run_fusion.py
python experiments/mvp1_4_finite_sample/scripts/run_sample_complexity.py
python experiments/mvp1_4_finite_sample/scripts/generate_report.py
```

## Generated Reports
- `reports/MVP1_4_Previous_Experiment_Audit.md` / `reports/MVP1_4_Audit_Report.md`
- `reports/MVP1_4_Finite_Sample_Estimation.md`
- `reports/MVP1_4_Ranking_Stability.md`
- `reports/MVP1_4_Score_Error_Covariance.md` / `reports/MVP1_4_Error_Covariance.md`
- `reports/MVP1_4_Adaptive_Fusion.md`
- `reports/MVP1_4_Final_Conclusion.md`

Generated figures (`outputs/plots/fig01`–`fig18`, PNG + PDF + CSV): 18 figures.
