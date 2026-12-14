"""Train the KNN Regressor for Part A."""

from sklearn.neighbors import KNeighborsRegressor


def build_model(n_neighbors=31, weights="distance"):
    return KNeighborsRegressor(n_neighbors=n_neighbors, weights=weights, n_jobs=-1)


def train_model(X_train, y_train, n_neighbors=31, weights="distance"):
    return build_model(n_neighbors, weights).fit(X_train, y_train)
