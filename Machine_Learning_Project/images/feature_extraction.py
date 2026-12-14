"""Enhanced image features for the Part B 3-class experiment.

This is an independent implementation of standard, documented techniques:
centre crop, two-scale HOG, spatial colour histograms, LBP texture and a
foreground-mask descriptor.  Training-time augmentation (flip / small
rotations) is applied in notebook 02, never to validation or test images.

No code was copied from another team; only the general ideas were discussed.
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.feature import hog, local_binary_pattern

IMG_SIZE = (128, 128)
CROP_FRAC = 0.8
SELECTED_CLASSES = ("dandelion", "sunflower", "tulip")

VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def list_image_paths(root, classes=SELECTED_CLASSES):
    root = Path(root)
    class_names = sorted(classes)
    return class_names, [
        (p, p.parent.name)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in VALID_SUFFIXES and p.parent.name in class_names
    ]


def load_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def centre_crop(rgb, frac=CROP_FRAC):
    """Remove the outer border so that background matters less."""
    h, w = rgb.shape[:2]
    dh, dw = int(h * (1 - frac) / 2), int(w * (1 - frac) / 2)
    return rgb[dh : h - dh, dw : w - dw]


def augment(rgb, variant):
    """Deterministic augmentation variants used only for training images."""
    if variant == "original":
        return rgb
    if variant == "flip":
        return rgb[:, ::-1]
    if variant in ("rot+12", "rot-12"):
        angle = 12 if variant == "rot+12" else -12
        h, w = rgb.shape[:2]
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        flipped = rgb[:, :, ::-1]  # RGB -> BGR for OpenCV
        rotated = cv2.warpAffine(flipped, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)
        return rotated[:, :, ::-1]
    raise ValueError(variant)


def _hog_descriptors(gray_float):
    out = []
    for cell in ((8, 8), (16, 16)):
        out.append(
            hog(
                gray_float,
                orientations=9,
                pixels_per_cell=cell,
                cells_per_block=(2, 2),
                block_norm="L2-Hys",
                transform_sqrt=True,
                feature_vector=True,
            )
        )
    return np.concatenate(out)


def _hsv_histograms(hsv, grid=4):
    """Joint H/S/V histograms in a 4x4 spatial grid plus a global histogram."""
    features = []
    h, w = hsv.shape[:2]
    y_edges = np.linspace(0, h, grid + 1, dtype=int)
    x_edges = np.linspace(0, w, grid + 1, dtype=int)
    for r in range(grid):
        for c in range(grid):
            cell = hsv[y_edges[r] : y_edges[r + 1], x_edges[c] : x_edges[c + 1]]
            hist = cv2.calcHist([cell], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256])
            features.append(hist.ravel() / (hist.sum() + 1e-8))
    for channel, bins, upper in ((0, 36, 180), (1, 16, 256), (2, 16, 256)):
        hist = cv2.calcHist([hsv], [channel], None, [bins], [0, upper])
        features.append(hist.ravel() / (hist.sum() + 1e-8))
    return np.concatenate(features)


def _texture_and_moments(rgb, hsv):
    flat = hsv.reshape(-1, 3).astype(np.float64) / 255.0
    stats = np.concatenate([flat.mean(axis=0), flat.std(axis=0)])
    gray8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lbp = local_binary_pattern(gray8, 8, 1, method="uniform")
    hist, _ = np.histogram(lbp, bins=10, range=(0, 10))
    return np.concatenate([stats, hist / (hist.sum() + 1e-8)])


def _foreground_descriptor(hsv):
    """Colour statistics of the flower region after Otsu thresholding on saturation."""
    threshold, mask = cv2.threshold(hsv[..., 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    parts = [np.array([mask.mean() / 255.0])]
    for channel, bins, upper in ((0, 36, 180), (1, 16, 256), (2, 16, 256)):
        hist = cv2.calcHist([hsv], [channel], mask, [bins], [0, upper])
        parts.append(hist.ravel() / (hist.sum() + 1e-8))
    selected = hsv[mask > 0]
    parts.append(selected.mean(axis=0) / 255.0 if len(selected) else np.zeros(3))
    return np.concatenate(parts)


def extract_features(rgb):
    """Raw RGB patch -> one flat feature vector."""
    cropped = centre_crop(rgb)
    small = cv2.resize(cropped, IMG_SIZE, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    return np.concatenate(
        [
            _hog_descriptors(gray),
            _hsv_histograms(hsv),
            _texture_and_moments(small, hsv),
            _foreground_descriptor(hsv),
        ]
    ).astype(np.float32)


def features_from_path(path, variant="original"):
    return extract_features(augment(load_rgb(path), variant))


def feature_dimension():
    probe = np.zeros((160, 160, 3), dtype=np.uint8)
    return int(extract_features(probe).shape[0])

# Re-exported so the enhanced notebooks can use one import module.
from images.preprocessing import IMG_SIZE, load_rgb  # noqa: E402,F401
