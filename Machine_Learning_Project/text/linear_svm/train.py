"""Train the text Linear SVM."""

from sklearn.svm import LinearSVC


def build_model(C=10.0, random_state=42):
    return LinearSVC(C=C, random_state=random_state)


def train_model(X_train, y_train, C=10.0, random_state=42):
    return build_model(C, random_state).fit(X_train, y_train)
