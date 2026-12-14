"""Shared image preprocessing / feature extraction for Part B (Flowers Recognition).

Every function here is a *fixed* transform (resize, normalize, HOG, colour
histogram).  No statistics are learned from the data, so applying it to the
test images cannot leak information.  The only learned transformation in the
pipeline is the StandardScaler, which is fitted on the training split only
in 02_preprocessing_features.ipynb and saved next to the models.
"""

from pathlib import Path

import numpy as np
from PIL import Image
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog

# Fixed image size chosen after the EDA (see 01_eda.ipynb).
IMG_SIZE = (128, 128)

# HOG settings: 128/16 = 8 cells per axis, 7x7 overlapping blocks, 2x2 cells
# per block and 9 orientations -> 7 * 7 * 4 * 9 = 1764 features.
HOG_ORIENTATIONS = 9
HOG_CELL = (16, 16)
HOG_BLOCK = (2, 2)

HUE_BINS = 16
SATURATION_BINS = 16

VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}

# The guidelines allow 3-5 classes. We use 3: daisy and dandelion are visually
# ambiguous in this dataset (they dominate our confusion matrix), so excluding
# them makes the label definition clearer. This choice is documented in WORK_LOG.md.
SELECTED_CLASSES = ("rose", "sunflower", "tulip")


def list_image_paths(root, classes=None):
    """Return (sorted class names, [(path, label), ...]) for a folder-per-class dataset.

    If ``classes`` is given, only those folders are used; otherwise all folders.
    """
    root = Path(root)
    all_classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    class_names = sorted(all_classes if classes is None else classes)
    samples = [
        (p, p.parent.name)
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and p.suffix.lower() in VALID_SUFFIXES
        and p.parent.name in class_names
    ]
    return class_names, samples


def load_rgb(path, size=IMG_SIZE):
    """Read an image, convert to RGB, resize it to a fixed size and scale to [0, 1].

    Resizing happens before feature extraction so every feature vector has the
    same length.  Dividing by 255 keeps the pixel values small and comparable.
    """
    with Image.open(path) as image:
        image = image.convert("RGB")
        image = image.resize(size, Image.Resampling.LANCZOS)
        return np.asarray(image, dtype=np.float32) / 255.0


def hog_features(rgb_image):
    """HOG descriptor of the grayscale version of a normalized RGB image."""
    gray = rgb2gray(rgb_image)
    return hog(
        gray,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_CELL,
        cells_per_block=HOG_BLOCK,
        block_norm="L2-Hys",
        feature_vector=True,
    )


def color_features(rgb_image):
    """Normalized HSV hue + saturation histograms (shape / colour information)."""
    hsv = rgb2hsv(rgb_image)
    hue_hist = np.histogram(hsv[..., 0], bins=HUE_BINS, range=(0.0, 1.0), density=True)[0]
    sat_hist = np.histogram(hsv[..., 1], bins=SATURATION_BINS, range=(0.0, 1.0), density=True)[0]
    return np.concatenate([hue_hist, sat_hist])


def extract_features(rgb_image):
    """Concatenate HOG (texture/shape) and HSV histograms (colour)."""
    return np.concatenate([hog_features(rgb_image), color_features(rgb_image)]).astype(np.float32)


def extract_features_from_path(path, size=IMG_SIZE):
    """Convenience wrapper used by the GUI: raw image file -> feature vector."""
    return extract_features(load_rgb(path, size))


def feature_dimension(size=IMG_SIZE):
    """Number of features produced by extract_features for a given image size."""
    probe = np.zeros((size[1], size[0], 3), dtype=np.float32)
    return int(extract_features(probe).shape[0])
