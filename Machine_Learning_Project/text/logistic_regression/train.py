"""Train the text Logistic Regression classifier."""

from sklearn.linear_model import LogisticRegression


def build_model(C=10.0, random_state=42):
    return LogisticRegression(C=C, random_state=random_state, max_iter=1000)


def train_model(X_train, y_train, C=10.0, random_state=42):
    return build_model(C, random_state).fit(X_train, y_train)
