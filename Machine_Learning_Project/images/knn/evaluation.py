"""Evaluate the image KNN classifier."""

from evaluation.metrics import evaluate_classifier


def evaluate(y_true, y_pred, class_names):
    return evaluate_classifier(y_true, y_pred, class_names)
