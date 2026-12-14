"""Part B GUI tab: flower classification (loads saved models only)."""

import json
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from PIL import Image

from images.preprocessing import IMG_SIZE, extract_features as basic_extract
from images.feature_extraction import extract_features as enhanced_extract

PROJECT = Path(__file__).resolve().parents[2]
MODEL_DIRS = {
    "5 classes (basic)": PROJECT / "models" / "images" / "basic",
    "3 classes (basic)": PROJECT / "models" / "images" / "three_classes",
    "3 classes ENHANCED": PROJECT / "models" / "images" / "enhanced_three",
    "5 classes ENHANCED": PROJECT / "models" / "images" / "enhanced_five",
}


@st.cache_resource
def load_assets(version):
    model_dir = MODEL_DIRS[version]
    assets = {
        "logreg": joblib.load(model_dir / "logistic_regression.pkl"),
        "scaler": joblib.load(model_dir / "scaler.pkl"),
    }
    with open(model_dir / "model_info.json") as handle:
        assets["info"] = json.load(handle)
    if assets["info"].get("enhanced"):
        assets["svm"] = joblib.load(model_dir / "linear_svm.pkl")
        assets["extract"] = enhanced_extract
    else:
        assets["knn"] = joblib.load(model_dir / "knn_classifier.pkl")
        assets["kmeans"] = joblib.load(model_dir / "kmeans.pkl")
        with open(model_dir / "kmeans_mapping.json") as handle:
            assets["mapping"] = {int(k): int(v) for k, v in json.load(handle).items()}
        assets["extract"] = _basic_extract
    return assets


def _basic_extract(rgb):
    resized = np.asarray(
        Image.fromarray(rgb).resize(IMG_SIZE, Image.Resampling.LANCZOS), dtype=np.float32
    ) / 255.0
    return basic_extract(resized)


def render():
    st.header("Part B - Flower image classification")
    st.caption("All models and preprocessing objects are loaded from models/images/.")
    version = st.selectbox("Model version", list(MODEL_DIRS))
    assets = load_assets(version)
    info = assets["info"]
    classes = info["classes"]

    uploaded = st.file_uploader("Choose a flower image", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("Upload a JPG or PNG image to see the predictions.")
        return
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption=f"Uploaded image (original {image.size})", use_container_width=True)

    if st.button("Predict", type="primary"):
        rgb = np.asarray(image, dtype=np.uint8)
        X = assets["scaler"].transform(assets["extract"](rgb).reshape(1, -1))
        proba = assets["logreg"].predict_proba(X)[0]
        col1, col2, col3 = st.columns(3)
        col1.metric("Logistic Regression", classes[int(np.argmax(proba))], f"{proba.max():.1%}")
        if info.get("enhanced"):
            col2.metric("Linear SVM", classes[int(assets["svm"].predict(X)[0])])
            col3.metric("K-Means", "not in this experiment")
        else:
            col2.metric("KNN", classes[int(assets["knn"].predict(X)[0])])
            cluster = int(assets["kmeans"].predict(X)[0])
            col3.metric(f"K-Means (cluster {cluster})", classes[assets["mapping"][cluster]])
        st.bar_chart(dict(zip(classes, proba)), horizontal=True)


if __name__ == "__main__":
    render()
