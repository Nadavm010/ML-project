"""Tune KNN Regressor hyperparameters on the validation split only."""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from numerical.knn_regression.train import build_model


def tune(X_train, y_train, X_valid, y_valid,
         k_values=(1, 3, 5, 7, 11, 15, 21, 31),
         weight_values=("uniform", "distance")):
    """Grid search k and weights, selecting the smallest validation RMSE."""
    rows = []
    for weights in weight_values:
        for k in k_values:
            model = build_model(k, weights).fit(X_train, y_train)
            pred = model.predict(X_valid)
            rows.append({
                "n_neighbors": k,
                "weights": weights,
                "val_rmse": np.sqrt(mean_squared_error(y_valid, pred)),
                "val_mae": mean_absolute_error(y_valid, pred),
                "val_r2": r2_score(y_valid, pred),
            })
    history = pd.DataFrame(rows)
    best = history.sort_values(["val_rmse", "n_neighbors", "weights"],
                               ascending=[True, True, True]).iloc[0]
    best_model = build_model(int(best["n_neighbors"]), best["weights"]).fit(X_train, y_train)
    return best_model, history, int(best["n_neighbors"]), best["weights"]

tune_knn = tune
