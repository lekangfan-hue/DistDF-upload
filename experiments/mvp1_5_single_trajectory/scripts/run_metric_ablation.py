"""Export the ES, VS, fixed, adaptive, and cross-variable comparisons."""
from _report_data import export_metric_ablation, run_export

if __name__ == "__main__":
    run_export(export_metric_ablation, __doc__)
