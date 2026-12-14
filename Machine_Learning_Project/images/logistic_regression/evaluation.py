"""Evaluate the image Logistic Regression classifier."""

from evaluation.metrics import evaluate_classifier


def evaluate(y_true, y_pred, class_names):
    return evaluate_classifier(y_true, y_pred, class_names)
