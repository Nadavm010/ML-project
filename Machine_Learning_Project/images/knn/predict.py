"""Load and use a saved image KNN classifier."""

import joblib


def predict(model, X):
    return model.predict(X)


def load_model(path):
    return joblib.load(path)
