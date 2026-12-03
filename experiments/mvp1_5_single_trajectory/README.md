# DCLF-MVP-1.5: Single-Trajectory Local Conditional Distribution Learning

Branch: `mvp1-5-single-trajectory` | Decision: **`CONDITIONAL GO`**

## Commands
```bash
pytest experiments/mvp1_5_single_trajectory/tests -v
CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_5_single_trajectory/scripts/run_smoke.py
CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_5_single_trajectory/scripts/run_experiment.py --phase pilot
CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_5_single_trajectory/scripts/run_experiment.py --phase formal
python experiments/mvp1_5_single_trajectory/scripts/analyze_results.py --phase formal
python experiments/mvp1_5_single_trajectory/scripts/generate_report.py
```

## Reports
- `reports/MVP1_5_Final_Report.md`
- `reports/MVP1_5_Statistical_Analysis.md`
- `reports/MVP1_5_Oracle_Audit.md`
- `reports/MVP1_5_Method_Ablation.md`
