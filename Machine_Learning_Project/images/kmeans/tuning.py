"""Tune the number of K-Means clusters on validation accuracy only."""

import pandas as pd
from sklearn.metrics import accuracy_score, silhouette_score

from images.kmeans.train import fit_with_mapping
from images.kmeans.evaluation import mapped_predict


def tune(X_train, y_train, X_val, y_val,
         n_clusters_values=(3, 4, 5, 6, 8), random_state=42, n_init=10):
    rows = []
    for n_clusters in n_clusters_values:
        model, mapping, _, fallback = fit_with_mapping(
            X_train, y_train, n_clusters, random_state, n_init
        )
        pred, clusters = mapped_predict(model, mapping, X_val, fallback)
        rows.append({
            "n_clusters": n_clusters,
            "val_accuracy": accuracy_score(y_val, pred),
            "val_silhouette": silhouette_score(X_val, clusters),
        })
    history = pd.DataFrame(rows)
    best_n = int(history.sort_values(["val_accuracy", "n_clusters"], ascending=[False, True]).iloc[0]["n_clusters"])
    best_model, mapping, sizes, fallback = fit_with_mapping(
        X_train, y_train, best_n, random_state, n_init
    )
    return best_model, mapping, sizes, fallback, history, best_n

tune_kmeans = tune
