# Part B (Sama & Andrew) - 3-class version: what was implemented, step by step

> **Academic-integrity note.** Section 8 of `ML Project Guidlines.pdf` says that AI tools may
> explain concepts or errors but must **not write the project code**, and that every member must
> be able to explain every line during the discussion. Treat this work as a reference/tutoring
> aid: review it, understand it, and make sure the version your team commits is your own work.

## 1. What this version is, and why it exists

This is a **second, complete version of Part B** using only three flower classes:
**rose, sunflower and tulip**. The original 5-class version remains untouched in
`part_b_images/` and is documented in `WORK_LOG.md`.

Reason for the subset: in the 5-class experiments, nearly all serious errors involved the pair
**daisy / dandelion** (e.g., 35 daisy images predicted as dandelion by Logistic Regression).
Those two classes are visually ambiguous at 128x128 resolution (small white/pale petals on green
backgrounds). Excluding them makes the label definition clearer. The guidelines allow **3-5
classes**, so this is permitted, but the two versions solve *different problems*: chance accuracy
is 20% with 5 classes and 33% with 3 classes, so the accuracies must not be presented as a
like-for-like improvement.

| Member | Work in this version | Files |
| --- | --- | --- |
| Sama | EDA, class selection, preprocessing, feature extraction, split, Logistic Regression | `part_b_images_3classes/notebooks/01_eda.ipynb`, `02_preprocessing_features.ipynb`, `03_modeling_evaluation.ipynb` (section 1), `src/preprocessing.py`, `src/logistic_regression.py` |
| Andrew | KNN (cosine), K-Means, mapping/Silhouette, final test evaluation, GUI version selector | `03_modeling_evaluation.ipynb` (sections 2-6), `src/knn_classifier.py`, `src/kmeans.py`, `src/evaluation.py`, `gui/pages/image_page.py` |

## 2. Dataset and PDF requirements

* Raw source: the same Kaggle Flowers Recognition archive, extracted once to
  `part_b_images/data/raw/flowers/`; `part_b_images_3classes/data/raw/flowers` is a **symlink**
  to that folder, so no images are duplicated or modified.
* Selected folders and counts: **rose 784, sunflower 733, tulip 984 = 2,501 images**.
  Each class has far more than the required 100 images; the classes are roughly balanced.
* Original images vary in size (~180-500 px) and are RGB; no corrupt/unreadable files were found
  (log: `part_b_images_3classes/results/unreadable_images.csv`).

| PDF requirement | How this version meets it |
| --- | --- |
| 3-5 classes, >=100 images per class | 3 classes, 733-984 images each. |
| Raw data, preprocessed by students | Original images; resize, normalize, HOG/HSV, scaling all in our notebooks. |
| Resize + normalize | 128x128 RGB, pixels divided by 255 -> [0, 1]. |
| Feature extraction | HOG (1764) + HSV hue/saturation histograms (32) = **1,796** features. |
| Stratified 70/15/15 split, reproducible | Two `train_test_split` calls with `stratify=y`, `random_state=42`: 1,750 / 375 / 376 images. |
| Tuning on validation only | LR: `C`; KNN: `k`, `weights`, `metric`; K-Means: `n_clusters`. Test scored once at the end. |
| K-Means mapping + Silhouette | K-Means fitted without labels; clusters named by majority training class; test accuracy and Silhouette reported. |
| No test-data fitting | `StandardScaler` fitted on training features only; saved to `models/images_3classes/scaler.pkl`. |
| Save models and predict in GUI | Models + scaler + mapping saved with `joblib`; GUI dropdown loads the 3-class set and never retrains. |

## 3. Detailed steps

### Notebook 01 - EDA
Loaded the three selected folders through `list_image_paths()` (the 3-class `src/preprocessing.py`
defaults to `SELECTED_CLASSES = ("rose", "sunflower", "tulip")`). Printed the class-count table and
confirmed the 3-class requirement. Verified every file with `PIL.Image.verify()` and `load()`.
Collected original sizes/modes (`results/image_size_summary.csv`), displayed four random raw images
per class (`results/plots/sample_images.png`) and plotted class balance plus normalized pixel
statistics from 300 random images (`results/plots/eda_summary.png`). Findings justify resizing to
128x128 and using shape+colour features.

### Notebook 02 - Preprocessing and features
Mapped class names to IDs in alphabetical order: **rose=0, sunflower=1, tulip=2**. Made a
stratified 70/15/15 split (1,750 train / 375 validation / 376 test, zero overlap) and saved it to
`data/processed/splits.csv`. Extracted HOG + HSV features for every image (1,796 values each),
fitted `StandardScaler` **on training only**, and saved scaled arrays to `data/processed/features.npz`,
the scaler to `models/images_3classes/scaler.pkl`, and settings to `data/processed/feature_config.json`.
Sanity-checked shapes and that training features have mean ~0 and std ~1.

### Notebook 03 - Models, tuning and evaluation
1. **Logistic Regression (Sama):** `C` in 0.0001...100, `solver="lbfgs"`, `max_iter=1000`; best
   validation accuracy 0.6560 at both 0.0001 and 0.001 — tie broken toward the smaller value,
   so **C=0.0001**, refit on training only.
2. **KNN (Andrew):** grid over k = 1...21, weights = uniform/distance, metric = cosine/Euclidean.
   **k=21, distance, cosine** gave the best validation accuracy 0.6933 (Euclidean's best was
   0.5467). Larger k up to 51 was checked offline: accuracy falls after 21, so 21 is a real peak.
3. **K-Means (Andrew):** n_clusters in 3, 4, 5, 6, 8; fitted on training features without labels,
   clusters mapped to majority training class; **6 clusters** chosen on validation accuracy 0.5360.
4. **Final test evaluation (once):** accuracy, macro/weighted F1, per-class precision/recall/F1,
   confusion matrices for all three models, and test Silhouette for K-Means.
5. Saved `logistic_regression.pkl`, `knn_classifier.pkl`, `kmeans.pkl`, `scaler.pkl`,
   `kmeans_mapping.json` and `model_info.json` to `models/images_3classes/`, then reloaded them
   and confirmed predictions match.

## 4. Results

### 4.1 Validation tuning

| Model | Values tried | Chosen | Best validation accuracy |
| --- | --- | --- | --- |
| Logistic Regression | C = 0.0001 ... 100 | C = 0.0001 | 0.6560 |
| KNN | k = 1...21 x uniform/distance x cosine/Euclidean | k = 21, distance, cosine | 0.6933 |
| K-Means | n_clusters = 3, 4, 5, 6, 8 | 6 clusters | 0.5360 (validation Silhouette -0.0097) |

### 4.2 Final test metrics (376 unseen images)

| Model | Test accuracy | Macro F1 | Weighted F1 |
| --- | --- | --- | --- |
| **KNN** | **0.6383** | **0.6284** | **0.6331** |
| Logistic Regression | 0.6303 | 0.6263 | 0.6299 |
| K-Means | 0.5346 | 0.5134 | 0.5199 |
* Test Silhouette (K-Means clusters): **-0.0139**.

Per-class precision / recall / F1 / support:

| Class | KNN | LogReg | K-Means |
| --- | --- | --- | --- |
| rose | 0.709 / 0.475 / 0.569 / 118 | 0.654 / 0.576 / 0.613 / 118 | 0.711 / 0.271 / 0.393 / 118 |
| sunflower | 0.598 / 0.664 / 0.629 / 110 | 0.586 / 0.618 / 0.602 / 110 | 0.435 / 0.727 / 0.544 / 110 |
| tulip | 0.634 / 0.750 / 0.687 / 148 | 0.647 / 0.682 / 0.664 / 148 | 0.605 / 0.601 / 0.603 / 148 |

Confusion matrices (rows = true, columns = predicted; rose / sunflower / tulip):

*KNN*

| | rose | sunflower | tulip |
| --- | --- | --- | --- |
| rose | **56** | 27 | 35 |
| sunflower | 8 | **73** | 29 |
| tulip | 15 | 22 | **111** |

*Logistic Regression*

| | rose | sunflower | tulip |
| --- | --- | --- | --- |
| rose | **68** | 24 | 26 |
| sunflower | 13 | **68** | 29 |
| tulip | 23 | 24 | **101** |

*K-Means (6 clusters mapped to classes)*

| | rose | sunflower | tulip |
| --- | --- | --- | --- |
| rose | **32** | 51 | 35 |
| sunflower | 7 | **80** | 23 |
| tulip | 6 | 53 | **89** |

Cluster-to-label mapping (training images per cluster):

| Cluster | Mapped class | Training images |
| --- | --- | --- |
| 0 | rose | 179 |
| 1 | tulip | 252 |
| 2 | sunflower | 475 |
| 3 | sunflower | 164 |
| 4 | sunflower | 187 |
| 5 | tulip | 493 |

All CSVs and PNGs are under `part_b_images_3classes/results/`.

## 5. Comparison and discussion

* **KNN narrowly beats Logistic Regression here** (0.6383 vs 0.6303; macro F1 0.6284 vs 0.6263).
  With only three, visually distinct classes, cosine KNN's local votes are reliable; the larger
  `k=21` with distance weighting smooths over noisy HOG bins. The models are within one point of
  each other, so both are valid — the difference is not large enough to claim one is fundamentally
  better on this dataset.
* **Mistakes:** KNN's largest confusion is rose -> tulip (35 images); Logistic Regression's is
  sunflower -> tulip (29). Tulip is the largest class and has the best recall (0.750 for KNN);
  rose is the hardest (recall 0.475 for KNN). Both supervised models confuse flowers with similar
  petal colour/shape, but there is no longer a daisy/dandelion cluster of errors.
* **K-Means is still clearly weaker** (0.5346) and its Silhouette is ~0 (-0.0139): the clusters
  overlap heavily. Three of its six clusters map to sunflower and two to tulip, showing that it
  groups by lighting/background variation rather than species. Unlike the supervised models, it
  never used labels while fitting.
* **Comparison with the 5-class version is not apples-to-apples.** The 3-class test accuracy is
  about 13-15 points higher for the supervised models, but the task is easier (3 choices instead
  of 5) and 1,816 images were removed. The fair statement is: the 5-class models solve the harder,
  more complete problem; the 3-class models solve a cleaner but narrower problem. Both pipelines,
  splits, tuning tables and metrics are provided so the team can present either with justification.

## 6. Reproduction

```bash
pip install -r requirements.txt
jupyter notebook   # run part_b_images_3classes/notebooks 01 -> 02 -> 03 in order
streamlit run gui/app.py   # choose "3 classes (rose, sunflower, tulip)" in the dropdown
```

`random_state=42` is used in every split and model; re-running reproduces these numbers.
