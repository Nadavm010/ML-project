"""Train the image KNN classifier."""

from sklearn.neighbors import KNeighborsClassifier


def build_model(n_neighbors=5, weights="distance", metric="cosine"):
    return KNeighborsClassifier(
        n_neighbors=n_neighbors, weights=weights, metric=metric, n_jobs=-1
    )


def train_model(X_train, y_train, n_neighbors=5, weights="distance", metric="cosine"):
    return build_model(n_neighbors, weights, metric).fit(X_train, y_train)
