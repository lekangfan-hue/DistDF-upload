# DCLF-MVP-1.3: Structure-sensitive Scoring for Future Conditional Distribution-aware Metric Learning

Independent research module investigating four proper scoring rules (`ES`, `VS`, `QS`, `TWCRPS`) and their normalized combinations (`ES+VS`, `ES+TW`, `FCDM = ES+VS+TW`) under an Analytic Posterior Oracle (`float64`) and unified Oracle-supervised metric learning protocol across Scenarios A/B/C/D (plus auxiliary interaction Scenario E) and 10 seeds (`2036–2045`).

## Reproduction Pipeline (Strict Order)

```bash
conda activate ZJY_python_env
cd ~/zjy_work/DistDF

# Phase 0: Historical Provenance Audit
python experiments/mvp1_3_structure_scoring/scripts/audit_previous_experiments.py

# Phase 1: Mathematical & Numerical Unit Tests (37 tests)
CUDA_VISIBLE_DEVICES=1 pytest experiments/mvp1_3_structure_scoring/tests -v

# Phase 2: Oracle Convergence, ES QMC (2^12..2^18) & Score Sensitivity Gate
CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_3_structure_scoring/scripts/run_oracle_validation.py
CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_3_structure_scoring/scripts/run_score_diagnostics.py

# Phase 3: Unified Metric Learning (8 Methods + Mean-Only Control, 10 Seeds)
CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_3_structure_scoring/scripts/run_metric_training.py

# Phase 4: Full Evaluation, Matched-ESS & Statistical Analysis
CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_3_structure_scoring/scripts/run_metric_evaluation.py

# Phase 5: Sample Efficiency (N_ref in {150, 300, 600, 1200})
CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_3_structure_scoring/scripts/run_sample_efficiency.py

# Phase 6: 18 Figures (PNG + PDF) & 6 Automated Reports
python experiments/mvp1_3_structure_scoring/scripts/generate_report.py
```

## Generated Reports

- `reports/MVP1_3_Provenance_Audit.md`
- `reports/MVP1_3_Score_Mathematics.md`
- `reports/MVP1_3_Oracle_Diagnostics.md`
- `reports/MVP1_3_Metric_Learning.md`
- `reports/MVP1_3_Statistical_Analysis.md`
- `reports/MVP1_3_Final_Conclusion.md`
