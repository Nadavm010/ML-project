"""Evaluate the text Linear SVM."""

from evaluation.metrics import evaluate_classifier


def evaluate(y_true, y_pred, class_names=("ham", "spam")):
    return evaluate_classifier(y_true, y_pred, list(class_names))
