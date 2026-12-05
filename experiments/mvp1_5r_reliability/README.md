# DCLF-MVP-1.5R: Reliability Refinement of Single-Trajectory Local Conditional Distribution Learning

- **Branch**: `mvp1-5r-reliability` (branched from `mvp1-5-single-trajectory` @ `a85a9300c6666b137fc3942504ac9fb825d3da37`, NOT merged to `main`)
- **Historical Protection**: MVP-1 through MVP-1.5 directories are strictly read-only.
- **Objective Decision**: **`NO-GO`**

## Phased Execution Commands

```bash
# Phase 0: Baseline Audit
python experiments/mvp1_5r_reliability/scripts/audit_baseline.py

# Phase 1: Checkpoint Repair (13 affected models only)
python experiments/mvp1_5r_reliability/scripts/repair_checkpoints.py --dry-run
CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_5r_reliability/scripts/repair_checkpoints.py

# Phase 2: High-Precision Streaming Oracle Re-Audit
CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_5r_reliability/scripts/run_oracle_precision.py --phase smoke
CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_5r_reliability/scripts/run_oracle_precision.py --phase formal

# Phase 3: Strictly Calibration-Only ESS Calibration
CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_5r_reliability/scripts/run_ess_calibration.py --phase smoke
CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_5r_reliability/scripts/run_ess_calibration.py --phase formal

# Phase 4: Full Reliability Evaluation
CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_5r_reliability/scripts/run_reliability_evaluation.py --phase formal

# Phase 5: Crossed-Cluster Bootstrap, 12 Figures (PNG+PDF), and 5 Reports
python experiments/mvp1_5r_reliability/scripts/generate_report.py
```

## Key Deliverables

- `reports/MVP1_5R_Final_Report.md`
- `reports/MVP1_5R_Oracle_Validation.md`
- `reports/MVP1_5R_Checkpoint_Audit.md`
- `reports/MVP1_5R_ESS_Calibration.md`
- `reports/MVP1_5R_Statistical_Analysis.md`
- `outputs/figures/fig01..fig12.{png,pdf}`
- `outputs/summaries/hypothesis_verdict.json`
