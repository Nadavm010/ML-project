"""Load and use a saved image Logistic Regression model."""

import joblib
import numpy as np


def predict(model, X):
    return model.predict(X)


def predict_proba(model, X):
    return model.predict_proba(X)[0]


def load_model(path):
    return joblib.load(path)


def predicted_class(model, X, classes):
    return classes[int(np.argmax(predict_proba(model, X)))]
