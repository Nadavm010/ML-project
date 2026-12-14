"""Tune text Logistic Regression on the validation split only."""

import pandas as pd
from sklearn.metrics import accuracy_score

from text.logistic_regression.train import build_model


def tune(X_train, y_train, X_val, y_val,
         C_values=(0.01, 0.1, 1.0, 5.0, 10.0), random_state=42):
    rows = []
    for C in C_values:
        model = build_model(C, random_state).fit(X_train, y_train)
        rows.append({"C": C, "val_accuracy": accuracy_score(y_val, model.predict(X_val))})
    history = pd.DataFrame(rows)
    best_C = float(history.sort_values(["val_accuracy", "C"], ascending=[False, True]).iloc[0]["C"])
    return build_model(best_C, random_state).fit(X_train, y_train), history, best_C


tune_logistic_regression = tune
