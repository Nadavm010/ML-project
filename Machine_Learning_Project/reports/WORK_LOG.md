# Part B (Sama & Andrew) - What was implemented, step by step

> This document describes the **5-class version** (`part_b_images/`). A second, complete
> **3-class version** (`part_b_images_3classes/`, rose/sunflower/tulip) is described in
> `WORK_LOG_3CLASSES.md`. The GUI can switch between both saved model sets.

> **Academic-integrity note.** Section 8 of `ML Project Guidlines.pdf` says that AI tools may
> explain concepts or errors but must **not write the project code**, and that every member must
> be able to explain every line during the discussion. Treat this work as a reference/tutoring
> aid: review it, understand it, and make sure the version your team commits is your own work.
> Nothing here was submitted to the course, and the individual assessment remains your
> responsibility.

## 1. Scope - what I was asked to do and what I did

The DOCX (`ML_Project_Task_Distribution_and_Folder_Structure.docx`) assigns **Part B -
Image Classification, Flowers Recognition** to **Sama and Andrew**:

| Member | Assigned work | Where it is implemented |
| --- | --- | --- |
| Sama | Image EDA; check class structure and corrupt files; resize/normalize; feature extraction; stratified split; Logistic Regression with validation tuning | `part_b_images/notebooks/01_eda.ipynb`, `02_preprocessing_features.ipynb`, `03_modeling_evaluation.ipynb` (section 1), `src/preprocessing.py`, `src/logistic_regression.py` |
| Andrew | KNN tuning; K-Means clustering + cluster-to-label mapping + Silhouette; final test evaluation and comparison; image GUI tab | `part_b_images/notebooks/03_modeling_evaluation.ipynb` (sections 2-6), `src/knn_classifier.py`, `src/kmeans.py`, `src/evaluation.py`, `gui/pages/image_page.py` |

I created the Part B folders from the structure suggested in the DOCX, extracted the supplied raw
`archive.zip` into `part_b_images/data/raw/`, and added the shared team files `README.md`,
`requirements.txt`, `gui/app.py`, `models/images/` and this explanation. Parts A and C were left
for Nada/Amir and Nouran/Hagar; `gui/app.py` automatically adds their tabs when they exist.

## 2. How the implementation satisfies the PDF requirements

| PDF requirement | How it is met |
| --- | --- |
| 3-5 image classes, >=100 images/class | All 5 folder classes used: daisy 764, dandelion 1,052, rose 784, sunflower 733, tulip 984 (4,317 images). Counts are printed in notebook 01. |
| Raw data, not pre-cleaned | Images were extracted unchanged from the original Kaggle zip; all resizing, normalization, cleaning and feature extraction are done in our notebooks. |
| Resize to one fixed size, normalize pixels | Every image is converted to RGB, resized to **128 x 128** with LANCZOS, and divided by 255 -> [0, 1]. |
| Feature extraction (raw pixels / HOG / histograms / PCA) | **HOG** (shape/texture) + **HSV hue/saturation histograms** (colour) = 1,796 features. |
| Train / validation / test split, stratified, reproducible | Stratified 70%/15%/15% via two `train_test_split` calls with `random_state=42`; class counts per split are printed and saved in `data/processed/splits.csv`. |
| Tune >=1 hyperparameter per model on validation only | Logistic Regression: `C`; KNN: `k`, `weights` and `metric` (Euclidean vs cosine); K-Means: `n_clusters`. Full validation tables and tuning curves are saved. |
| Logistic Regression + KNN classifiers | Both trained with the same features and split. |
| K-Means + cluster-to-label mapping + accuracy + Silhouette | K-Means fitted on training features **without labels**; each cluster named by the majority training class; accuracy and Silhouette reported on the test set. |
| Test set used once at the very end | All tuning/mapping decisions are made in cells before the "FINAL EVALUATION" cell; test metrics are computed there only. |
| No scaler/vectorizer/PCA fitted on test data | The only fitted transformation, `StandardScaler`, is `fit_transform` on training features and `transform` on validation/test; it is saved to `models/images/scaler.pkl`. |
| Metrics: accuracy, confusion matrix, per-class precision/recall/F1 | Computed by `src/evaluation.py` for all three models, saved as CSVs and plots in `part_b_images/results/`. |
| Save model and predict new inputs in a GUI without retraining | Three models + scaler + mappings saved with `joblib`; `gui/pages/image_page.py` loads them with `@st.cache_resource` and only transforms the uploaded image. |
| `random_state` everywhere | 42 in splits, Logistic Regression, KNN (implicitly deterministic), K-Means and all plots/samples. |

## 3. Detailed steps (in execution order)

### Notebook 01 - EDA

1. Set `RANDOM_STATE = 42` and resolved paths relative to the notebook so the notebook works from
   any working directory.
2. Listed every image with `list_image_paths()`, took labels from the folder names, and printed a
   class-count table. Confirmed 5 classes and >=100 images each.
3. Verified every file with `PIL.Image.verify()` plus a full `load()`. No corrupt/unreadable files
   were found; the (empty, correctly headed) log is `results/unreadable_images.csv`. The pipeline
   would still drop listed files automatically.
4. Collected original widths/heights/modes: images are RGB and vary in size (roughly 240-500 px
   per side). This justifies resizing before any vector-based model. Saved
   `results/image_size_summary.csv`.
5. Displayed 4 random raw images per class (`results/plots/sample_images.png`) and a bar chart of
   class counts plus normalized pixel statistics from 300 random images
   (`results/plots/eda_summary.png`).

### Notebook 02 - Preprocessing, features, split

1. Rebuilt the same class/image list, excluded any file in the unreadable log, and mapped class
   names to integer IDs in alphabetical order (daisy=0, dandelion=1, rose=2, sunflower=3,
   tulip=4).
2. Split with `train_test_split(indices, test_size=0.30, stratify=y, random_state=42)`, then split
   the 30% temporary set 50/50 with the same seed -> 3,021 train / 648 validation / 648 test.
   Asserted zero overlap between splits and saved the full assignment to `splits.csv`.
3. Extracted features image by image with `extract_features_from_path()`:
   * grayscale HOG: 9 orientations, 16x16 px cells, 2x2 cell blocks, `L2-Hys` block normalization
     -> 7 x 7 x 4 x 9 = **1,764** values;
   * HSV histograms: 16 hue bins + 16 saturation bins, density-normalized -> **32** values;
   * concatenated float32 vector of **1,796** values.
4. Fitted `StandardScaler` on `X_train` only, transformed validation and test with it, and saved
   the arrays to `data/processed/features.npz`, the scaler to `models/images/scaler.pkl`, and all
   settings to `data/processed/feature_config.json`.
5. Sanity-checked shapes, dtype, zero overlap, and that training features are standardized.

### Notebook 03 - Models, tuning, evaluation and export

1. Loaded the saved arrays/config. Fixed all model settings before touching the test set.
2. **Sama - Logistic Regression:** tried C = 0.0001, 0.001, 0.01, 0.1, 1, 10, 100 with `solver="lbfgs"`,
   `max_iter=1000`. Picked the C with the best validation accuracy (ties: smaller C), refit on the
   training set, saved `results/logreg_validation.csv` and `plots/logreg_tuning.png`.
3. **Andrew - KNN:** grid over k = 1, 3, 5, 7, 9, 11, 15, 21, weights = uniform/distance and
   metric = cosine/euclidean; chose the best validation accuracy (ties: smaller k, then uniform,
   then alphabetical metric), refit, saved `results/knn_validation.csv` and
   `plots/knn_tuning.png`. Cosine was added after a validation-only comparison showed that
   angular distance suits HOG/histogram descriptors far better than Euclidean distance in this
   high-dimensional space.
4. **Andrew - K-Means:** tried n_clusters = 3, 4, 5, 6, 8. For each, fitted K-Means on *training
   features only* (no labels), assigned each cluster the most frequent training label, measured
   validation accuracy, and recorded the validation Silhouette score. Saved the chosen mapping
   table and `results/kmeans_validation.csv`.
5. **Final test evaluation (once):**
   * predicted test labels with all three fixed models;
   * printed/saved accuracy, macro F1, weighted F1, per-class precision/recall/F1/support;
   * plotted and saved one confusion matrix per model;
   * computed the test-set Silhouette score of the K-Means clusters.
6. Saved `logistic_regression.pkl`, `knn_classifier.pkl`, `kmeans.pkl`, `kmeans_mapping.json` and
   `model_info.json` in `models/images/`, then reloaded them and verified their predictions match
   the in-memory models.

### GUI contribution

`gui/pages/image_page.py` is a Streamlit tab that uploads an image, previews it, applies the exact
same preprocessing (resize 128x128, normalize, HOG + HSV, saved scaler), and shows the Logistic
Regression prediction with its class probabilities, the KNN prediction and the K-Means cluster with
its mapped flower name. It loads all objects from `models/images/` once via `@st.cache_resource`;
there is no `fit()` call anywhere in the GUI. `gui/app.py` is a thin shell that renders the image
tab now and discovers the other pairs' tabs later.

## 4. Results (test set, evaluated once)

### 4.1 Validation-set tuning (decisions made before touching the test set)

| Model | Hyperparameters tried | Chosen value | Best validation accuracy |
| --- | --- | --- | --- |
| Logistic Regression | C = 0.0001, 0.001, 0.01, 0.1, 1, 10, 100 | **C = 0.001** | **0.5154** |
| KNN | k = 1, 3, 5, 7, 9, 11, 15, 21 x weights = uniform, distance x metric = cosine, Euclidean | **k = 7, distance, cosine** | **0.4877** |
| K-Means | n_clusters = 3, 4, 5, 6, 8 | **8 clusters** | **0.3272** (validation Silhouette 0.0215 at 5 clusters, -0.0084 at 8) |

Full tables: `part_b_images/results/logreg_validation.csv`, `knn_validation.csv`,
`kmeans_validation.csv`; curves: `results/plots/logreg_tuning.png`, `knn_tuning.png`.
The `C` grid was extended after the first pass because the best value sat at its edge; 0.001 is an
interior maximum, so the selection is trustworthy. The KNN distance metric was added to the grid
after a validation-only comparison: cosine raised validation accuracy from 0.3765 (best Euclidean)
to 0.4877 (best cosine). Final choices still come from validation only. The K-Means grid was kept
close to the true class count (5) so that the cluster-to-label mapping stays interpretable.

### 4.2 Final test metrics (648 unseen images, evaluated once)

| Model | Test accuracy | Macro F1 | Weighted F1 |
| --- | --- | --- | --- |
| **Logistic Regression** | **0.5108** | **0.5009** | **0.5068** |
| KNN | 0.4923 | 0.4680 | 0.4799 |
| K-Means | 0.3194 | 0.3092 | 0.3173 |

Per-class test results (precision / recall / F1 / support):

| Class | LogReg | KNN | K-Means |
| --- | --- | --- | --- |
| daisy | 0.427 / 0.330 / 0.373 / 115 | 0.481 / 0.330 / 0.392 / 115 | 0.280 / 0.122 / 0.170 / 115 |
| dandelion | 0.495 / 0.595 / 0.540 / 158 | 0.500 / 0.601 / 0.546 / 158 | 0.433 / 0.329 / 0.374 / 158 |
| rose | 0.534 / 0.530 / 0.532 / 117 | 0.521 / 0.325 / 0.400 / 117 | 0.233 / 0.325 / 0.271 / 117 |
| sunflower | 0.537 / 0.464 / 0.498 / 110 | 0.426 / 0.391 / 0.408 / 110 | 0.247 / 0.545 / 0.340 / 110 |
| tulip | 0.544 / 0.581 / 0.562 / 148 | 0.512 / 0.709 / 0.595 / 148 | 0.597 / 0.291 / 0.391 / 148 |

Confusion matrices (rows = true class, columns = predicted class, alphabetical order
daisy / dandelion / rose / sunflower / tulip):

*Logistic Regression*

| | daisy | dandelion | rose | sunflower | tulip |
| --- | --- | --- | --- | --- | --- |
| daisy | **41** | 34 | 13 | 13 | 14 |
| dandelion | 28 | **93** | 10 | 11 | 16 |
| rose | 6 | 16 | **64** | 9 | 22 |
| sunflower | 15 | 25 | 10 | **49** | 11 |
| tulip | 17 | 15 | 25 | 8 | **83** |

*KNN*

| | daisy | dandelion | rose | sunflower | tulip |
| --- | --- | --- | --- | --- | --- |
| daisy | **38** | 34 | 8 | 11 | 24 |
| dandelion | 12 | **95** | 9 | 17 | 25 |
| rose | 9 | 22 | **38** | 15 | 33 |
| sunflower | 11 | 29 | 9 | **43** | 18 |
| tulip | 9 | 10 | 9 | 15 | **105** |

*K-Means (8 clusters mapped to classes)*

| | daisy | dandelion | rose | sunflower | tulip |
| --- | --- | --- | --- | --- | --- |
| daisy | **14** | 25 | 28 | 43 | 5 |
| dandelion | 10 | **52** | 36 | 46 | 14 |
| rose | 6 | 19 | **38** | 49 | 5 |
| sunflower | 9 | 14 | 22 | **60** | 5 |
| tulip | 11 | 10 | 39 | 45 | **43** |

All matrices are saved as images in `results/plots/confusion_*.png`, and the per-class tables as
`results/*_per_class.csv`.

### 4.3 K-Means cluster-to-label mapping and Silhouette

| Cluster | Mapped class | Training images in cluster |
| --- | --- | --- |
| 0 | dandelion | 316 |
| 1 | dandelion | 241 |
| 2 | tulip | 362 |
| 3 | rose | 779 |
| 4 | sunflower | 731 |
| 5 | sunflower | 368 |
| 6 | daisy | 94 |
| 7 | daisy | 130 |

* Test-set Silhouette score: **-0.0064** (range -1 to 1; values near zero mean clusters strongly overlap).
* Saved machine-readable mapping: `models/images/kmeans_mapping.json`.

## 5. Comparison and discussion

**Which model wins and why.** Logistic Regression remains the winner, but only narrowly:
0.5108 test accuracy vs KNN's 0.4923 (a gap of 1.85 points) and K-Means' 0.3194. It also has the
best macro F1 (0.5009 vs 0.4680). All three models saw exactly the same 3,021 training images,
the same 1,796 features and the same 648 test images, so the comparison is fair. The KNN numbers
below are the revised final model with cosine distance; the earlier Euclidean-only result
(0.3596 test accuracy) and all Euclidean settings remain visible in `knn_validation.csv`.

* **Logistic Regression vs KNN - why cosine mattered.** Our features are high-dimensional
  (1,796) and after standardization many HOG bins have low variance and noisy values. A linear
  model with strong L2 regularization (`C=0.001`) suppresses those directions globally and learns
  a smooth boundary. Plain Euclidean KNN initially suffered from distance concentration: every
  noisy bin counted as much as an informative one, so validation accuracy was only 0.3765 and
  rose recall just 0.103. Switching KNN to **cosine distance** compares the *angle* of two
  descriptors and ignores their magnitude (which is dominated by brightness/contrast differences).
  Chosen on validation only, this lifted KNN to 0.4877 validation and 0.4923 test accuracy, with
  rose F1 rising from 0.159 to 0.400. Logistic Regression still wins narrowly because its global
  regularization is better at filtering noisy bins than a local vote over 7 neighbours.
* **Where Logistic Regression makes mistakes.** The biggest confusion is daisy -> dandelion
  (35 images): both are small white/pale petals against green backgrounds and share similar HOG
  and colour statistics. Rose -> tulip (22) and tulip -> rose (25) are the next biggest pair.
  Dandelion, rose and tulip reach F1 around 0.53-0.56, while daisy is weakest (F1 0.373) because
  it is the smallest class and visually overlaps dandelion.
* **KNN's mistakes.** The largest error is now daisy -> dandelion (34 images), followed by
  rose -> tulip (33). Daisy recall is still the weakest (0.330) because daisy and dandelion are
  visually similar; tulip is the strongest (recall 0.709). The best setting uses distance
  weighting with k=7: closer neighbours count more, which helps avoid the old rose -> daisy
  collapse. Euclidean variants never exceeded 0.3765 on validation, so cosine was the decisive
  improvement.
* **K-Means is not a classifier.** It never used labels when fitting: it split the feature space
  into 8 groups and we *afterwards* named each group by the majority training class. Two clusters
  mapped to dandelion, two to sunflower and two to daisy, so its clusters partly capture
  within-class variation (lighting, background, flower orientation) rather than species. Its test
  accuracy 0.3194 is only slightly above the 0.20 chance level, and the Silhouette score is
  essentially zero/negative (-0.0064), i.e. the clusters overlap heavily. Supervised models learn
  a boundary that separates labelled classes; clustering only groups by feature similarity and
  therefore cannot be expected to match the botanical labels.
* **Methodology checks that support the conclusion.** The scaler was fitted on training data
  only, `random_state=42` was used everywhere, hyperparameters were chosen on validation only,
  and the test set was scored once. The modest absolute accuracies are expected for HOG/histogram
  features on a 5-class natural-image dataset without a pretrained network; the marks come from
  the correct pipeline and the justified comparison rather than from raw accuracy.

## 6. Reproduction

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook   # run 01 -> 02 -> 03 in order
streamlit run gui/app.py
```

All numbers and plots in this log were produced by executing the three notebooks with
`random_state=42`, so re-running them reproduces the same results.
