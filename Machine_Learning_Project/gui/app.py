"""Application entry point for the project GUI."""

import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

st.set_page_config(page_title="Machine Learning Project", layout="wide")
st.title("Machine Learning Project - Model Demo")

from pages import image_page, numerical_page, text_page  # noqa: E402

tabs = st.tabs([
    "Numerical regression (Part A)",
    "Image classification (Part B)",
    "Text classification (Part C)",
])
with tabs[0]:
    numerical_page.render()
with tabs[1]:
    image_page.render()
with tabs[2]:
    text_page.render()
