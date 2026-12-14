"""Shared data loading and preprocessing for Part A (CarDekho vehicle prices).

The raw CSV is used as released.  All parsing, encoding, imputation and scaling
is performed here / in the notebooks, fitted on the training split only.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_CSV_NAME = "Car details v3.csv"
TARGET = "selling_price"
RANDOM_STATE = 42


def load_raw(path):
    """Read the original CarDekho CSV (no cleaning done by the source)."""
    path = Path(path)
    if path.is_dir():
        path = path / RAW_CSV_NAME
    return pd.read_csv(path)


def parse_number(text):
    """Extract the first number from strings such as '23.4 kmpl' or '1248 CC'."""
    if pd.isna(text):
        return np.nan
    match = re_search(str(text))
    return float(match) if match else np.nan


def re_search(text):
    import re
    found = re.search(r"(\d+\.?\d*)", text)
    return found.group(1) if found else None


def torque_to_features(torque):
    """Return (torque in Nm, rpm) parsed from the free-text torque column."""
    import re
    if pd.isna(torque):
        return np.nan, np.nan
    text = str(torque).lower().replace(",", "").strip()
    match = re.search(r"(\d+\.?\d*)\s*(kgm|nm)", text)
    if match:
        value = float(match.group(1))
        if match.group(2) == "kgm":
            value *= 9.80665
    else:
        implicit = re.search(r"(\d+\.?\d*)\s*@", text)
        value = float(implicit.group(1)) * 9.80665 if implicit and "kgm@rpm" in text else np.nan
    rpm = re.search(r"@\s*(\d+(?:\.\d+)?)", text)
    return value, float(rpm.group(1)) if rpm else np.nan


def prepare_features(frame):
    """Feature engineering shared by the notebooks and the GUI."""
    cars = frame.drop_duplicates().copy()

    cars["mileage_unit"] = cars["mileage"].astype(str).str.extract(
        r"(kmpl|km/kg)", expand=False
    )
    for column in ("mileage", "engine", "max_power"):
        cars[column] = cars[column].map(parse_number)

    cars["brand"] = cars["name"].str.split().str[0]

    torque = cars["torque"].map(torque_to_features)
    cars[["torque_nm", "torque_rpm"]] = pd.DataFrame(
        torque.tolist(), index=cars.index, columns=["torque_nm", "torque_rpm"]
    )
    return cars


def build_preprocessor(X_train):
    """Impute + scale numeric columns; impute + one-hot encode categorical columns."""
    numeric = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    transformer = ColumnTransformer([
        ("num", num_pipe, numeric),
        ("cat", cat_pipe, categorical),
    ])
    return transformer, numeric, categorical
