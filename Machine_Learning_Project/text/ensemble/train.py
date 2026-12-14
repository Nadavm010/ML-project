"""Bonus hard-voting ensemble of Logistic Regression and Linear SVM (Part C)."""

from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC


def build_voting(lr_C=10.0, svm_C=10.0, random_state=42):
    return VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(C=lr_C, random_state=random_state, max_iter=1000)),
            ("svm", LinearSVC(C=svm_C, random_state=random_state)),
        ],
        voting="hard",
    )
