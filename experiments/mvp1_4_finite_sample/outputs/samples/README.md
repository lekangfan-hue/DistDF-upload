# Local Replicate Archive (`outputs/samples/`)

The 40 compressed Monte Carlo replicate tensors (`*_replicates.npz`, ~781 MB total) are excluded from Git via `.gitignore` to keep repository size manageable while retaining all derived CSV tables, covariance matrices, fusion results, statistical tests, plots, checkpoints, and reports.

To regenerate them deterministically:
```bash
CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_4_finite_sample/scripts/run_finite_sample.py --part run
```
