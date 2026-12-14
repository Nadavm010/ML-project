"""Evaluate Linear Regression on the held-out set."""

from evaluation.metrics import regression_metrics


def evaluate(y_true, y_pred):
    """Return MAE, RMSE and R^2 for the numerical regression task."""
    return regression_metrics(y_true, y_pred)
