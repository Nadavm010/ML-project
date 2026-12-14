"""Linear Regression tuning (not applicable for plain OLS).

The model has no hyperparameters in our implementation, so the validation set is
used only for reporting. All hyperparameter selection happens for KNN.
"""

import pandas as pd

from numerical.linear_regression.train import train_model


def tune(X_train, y_train, X_valid, y_valid):
    model = train_model(X_train, y_train)
    history = pd.DataFrame([{"model": "LinearRegression", "note": "no hyperparameters to tune"}])
    return model, history
