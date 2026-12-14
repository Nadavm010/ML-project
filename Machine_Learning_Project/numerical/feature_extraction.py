"""Feature engineering for numerical (vehicle price) data.

The preprocessing module owns the parsing logic; this module exposes it as an
explicit feature-extraction entry point for notebooks and the GUI.
"""

from numerical.preprocessing import prepare_features


def extract_features(frame):
    """Return the engineered feature frame for a raw CarDekho dataframe."""
    return prepare_features(frame)
