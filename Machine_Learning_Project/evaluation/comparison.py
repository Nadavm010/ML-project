"""Shared model-comparison helpers."""

import pandas as pd


def comparison_table(results):
    """Build the same comparison table used in the notebooks.

    Classification results use keys accuracy/macro_f1/weighted_f1 and are
    reported as test_accuracy/macro_f1/weighted_f1, sorted by test accuracy.
    Regression results (MAE/RMSE/R2) are sorted by RMSE.
    """
    if results and "accuracy" in next(iter(results.values())):
        return pd.DataFrame({
            name: {
                "test_accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "weighted_f1": m["weighted_f1"],
            }
            for name, m in results.items()
        }).T.sort_values("test_accuracy", ascending=False)
    frame = pd.DataFrame(results).T
    if "RMSE" in frame.columns:
        return frame.sort_values("RMSE")
    return frame
