"""Load and use a saved text Logistic Regression model."""

import joblib


def predict(model, X):
    return model.predict(X)


def load_model(path):
    return joblib.load(path)
