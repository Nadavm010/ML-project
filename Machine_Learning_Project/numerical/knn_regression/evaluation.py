"""Evaluate KNN Regressor on the held-out set."""

from evaluation.metrics import regression_metrics


def evaluate(y_true, y_pred):
    return regression_metrics(y_true, y_pred)
