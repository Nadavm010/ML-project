"""Load and use a saved text Linear SVM."""

import joblib


def predict(model, X):
    return model.predict(X)


def load_model(path):
    return joblib.load(path)
