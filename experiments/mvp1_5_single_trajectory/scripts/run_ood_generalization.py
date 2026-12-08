"""Export unseen-combination and parameter-extrapolation results."""
from _report_data import export_ood_generalization, run_export

if __name__ == "__main__":
    run_export(export_ood_generalization, __doc__)
