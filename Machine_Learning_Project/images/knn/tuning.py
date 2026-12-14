"""Tune image KNN (k, weights and distance metric) on validation only."""

import pandas as pd
from sklearn.metrics import accuracy_score

from images.knn.train import build_model


def tune(X_train, y_train, X_val, y_val,
         k_values=(1, 3, 5, 7, 9, 11, 15, 21),
         weight_values=("uniform", "distance"),
         metric_values=("cosine", "euclidean")):
    rows = []
    for metric in metric_values:
        for weights in weight_values:
            for k in k_values:
                model = build_model(k, weights, metric).fit(X_train, y_train)
                rows.append({
                    "n_neighbors": k,
                    "weights": weights,
                    "metric": metric,
                    "val_accuracy": accuracy_score(y_val, model.predict(X_val)),
                })
    history = pd.DataFrame(rows)
    best = history.sort_values(
        ["val_accuracy", "n_neighbors", "weights", "metric"],
        ascending=[False, True, True, True],
    ).iloc[0]
    best_model = build_model(int(best["n_neighbors"]), best["weights"], best["metric"]).fit(X_train, y_train)
    return best_model, history, int(best["n_neighbors"]), best["weights"], best["metric"]

tune_knn = tune
