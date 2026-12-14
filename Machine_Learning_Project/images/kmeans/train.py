"""Fit K-Means on image features and map clusters to class names."""

import numpy as np
from sklearn.cluster import KMeans


def build_model(n_clusters, random_state=42, n_init=10):
    return KMeans(n_clusters=n_clusters, random_state=random_state, n_init=n_init)


def map_clusters_to_labels(y_train, train_clusters, n_clusters, fallback_label):
    """Assign each cluster the most frequent training label inside it."""
    mapping, sizes = {}, {}
    for cluster in range(n_clusters):
        mask = train_clusters == cluster
        sizes[cluster] = int(mask.sum())
        if mask.sum() == 0:
            values, counts = np.unique(y_train, return_counts=True)
            mapping[cluster] = values[counts.argmax()]
        else:
            values, counts = np.unique(y_train[mask], return_counts=True)
            mapping[cluster] = values[counts.argmax()]
    return mapping, sizes


def fit_with_mapping(X_train, y_train, n_clusters, random_state=42, n_init=10):
    model = build_model(n_clusters, random_state, n_init)
    train_clusters = model.fit_predict(X_train)
    values, counts = np.unique(y_train, return_counts=True)
    fallback = values[counts.argmax()]
    mapping, sizes = map_clusters_to_labels(y_train, train_clusters, n_clusters, fallback)
    return model, mapping, sizes, fallback
