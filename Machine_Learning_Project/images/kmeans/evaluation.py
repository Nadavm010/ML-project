"""Evaluate K-Means clustering against the class labels."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, silhouette_score

from evaluation.metrics import evaluate_classifier


def mapped_predict(model, mapping, X, fallback_label):
    cluster_ids = model.predict(X)
    labels = np.array([mapping.get(int(c), fallback_label) for c in cluster_ids])
    return labels, cluster_ids


def mapping_table(mapping, sizes, class_names):
    return pd.DataFrame([
        {
            "cluster": c,
            "mapped_class": class_names[int(mapping[c])],
            "training_images_in_cluster": sizes[c],
        }
        for c in sorted(mapping)
    ])


def evaluate(y_true, y_pred, class_names):
    return evaluate_classifier(y_true, y_pred, class_names)


def silhouette(X, cluster_ids):
    return float(silhouette_score(X, cluster_ids))
