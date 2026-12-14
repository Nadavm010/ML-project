"""Train the Linear Regression model for Part A."""

from sklearn.linear_model import LinearRegression


def build_model():
    """Plain ordinary least squares Linear Regression (no hyperparameters)."""
    return LinearRegression()


def train_model(X_train, y_train):
    return build_model().fit(X_train, y_train)
