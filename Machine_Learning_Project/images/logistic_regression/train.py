"""Train the image Logistic Regression classifier."""

from sklearn.linear_model import LogisticRegression


def build_model(C=0.001, max_iter=1000, random_state=42):
    """Same estimator for every image version (basic and enhanced features)."""
    return LogisticRegression(C=C, solver="lbfgs", max_iter=max_iter, random_state=random_state)


def train_model(X_train, y_train, C=0.001, max_iter=1000, random_state=42):
    return build_model(C, max_iter, random_state).fit(X_train, y_train)
