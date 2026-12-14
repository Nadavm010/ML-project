"""Tune image Logistic Regression on the validation split only."""

import pandas as pd
from sklearn.metrics import accuracy_score

from images.logistic_regression.train import build_model


def tune(X_train, y_train, X_val, y_val,
         C_values=(0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0),
         max_iter=1000, random_state=42):
    rows = []
    for C in C_values:
        model = build_model(C=C, max_iter=max_iter, random_state=random_state)
        model.fit(X_train, y_train)
        rows.append({"C": C, "val_accuracy": accuracy_score(y_val, model.predict(X_val))})
    history = pd.DataFrame(rows)
    best = history.sort_values(["val_accuracy", "C"], ascending=[False, True]).iloc[0]
    best_model = build_model(float(best["C"]), max_iter, random_state).fit(X_train, y_train)
    return best_model, history, float(best["C"])

tune_logistic_regression = tune
