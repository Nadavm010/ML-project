"""Part C GUI tab: SMS spam / ham classification (loads saved models only)."""

import json
from pathlib import Path

import joblib
import streamlit as st

from text.preprocessing import clean_text

PROJECT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT / "models" / "text"


@st.cache_resource
def load_assets():
    return {
        "vectorizer": joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl"),
        "lr": joblib.load(MODEL_DIR / "logistic_regression.pkl"),
        "svm": joblib.load(MODEL_DIR / "linear_svm.pkl"),
        "voting": joblib.load(MODEL_DIR / "voting_ensemble.pkl"),
        "info": json.loads((MODEL_DIR / "model_info.json").read_text()),
    }


def render():
    st.header("Part C - SMS spam classification")
    st.caption("Clean text, transform with the saved TF-IDF vectorizer, predict with saved models.")
    assets = load_assets()
    message = st.text_area("Type an SMS message", "Congratulations! You won a $1000 gift card. Claim now!")
    if st.button("Classify", type="primary"):
        cleaned = clean_text(message)
        X = assets["vectorizer"].transform([cleaned])
        labels = {0: "Ham", 1: "Spam"}
        col1, col2, col3 = st.columns(3)
        col1.metric("Logistic Regression", labels[int(assets["lr"].predict(X)[0])])
        col2.metric("Linear SVM", labels[int(assets["svm"].predict(X)[0])])
        col3.metric("Voting ensemble", labels[int(assets["voting"].predict(X)[0])])
        st.caption("Cleaned text: " + (cleaned[:200] if cleaned else "(empty)"))
    else:
        st.info("Type a message and press Classify.")


if __name__ == "__main__":
    render()
