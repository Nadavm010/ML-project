"""Load a saved K-Means model and map its clusters to flower names."""

import json

import joblib
import numpy as np


def load_assets(model_path, mapping_path, classes):
    model = joblib.load(model_path)
    with open(mapping_path) as handle:
        mapping = {int(k): int(v) for k, v in json.load(handle).items()}
    return model, mapping


def predict(model, mapping, X, classes):
    cluster = int(model.predict(X)[0])
    return cluster, classes[int(mapping[cluster])]
