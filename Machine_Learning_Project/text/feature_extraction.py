"""TF-IDF feature extraction for Part C."""

from sklearn.feature_extraction.text import TfidfVectorizer


def build_vectorizer():
    """TF-IDF fitted on training messages only (never on validation/test)."""
    return TfidfVectorizer()


def vectorize(vectorizer, train_texts, val_texts, test_texts):
    return (
        vectorizer.fit_transform(train_texts),
        vectorizer.transform(val_texts),
        vectorizer.transform(test_texts),
    )
