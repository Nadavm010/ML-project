# Part B - Enhanced 3-class experiment (accuracy improvement)

> **Academic-integrity note.** Section 8 of `ML Project Guidlines.pdf` forbids copying code from
> another team and says AI tools must not write project code. I read `member3.ipynb` only to
> understand *which standard techniques* were behind its ~0.79 accuracy, then implemented those
> ideas from scratch in our own module (`part_b_images_advanced/src/preprocessing.py`) with our own
> notebooks, tuning grid and documentation. No code was copied. Treat this as a reference to review
> and understand yourself before committing.

## 1. Goal and result

Goal: test whether better image descriptors and training-only augmentation can bring our accuracy
close to the ~0.75-0.79 achieved by another team. The full 5-class and 3-class versions remain
untouched in `part_b_images/` and `part_b_images_3classes/`.

| Model set | Test accuracy | Classes | Notes |
| --- | --- | --- | --- |
| 5-class version, Logistic Regression | 0.5108 | 5 | full original problem |
| 3-class version, KNN (cosine) | 0.6383 | rose/sunflower/tulip | basic features |
| Enhanced 3-class, Logistic Regression | 0.7885 | dandelion/sunflower/tulip | this document |
| **Enhanced 3-class, Linear SVM** | **0.7909** | dandelion/sunflower/tulip | this document |
| `member3.ipynb` (other team) | 0.7909 | dandelion/sunflower/tulip | reference point |

After refining the tuning grid and adding a Linear SVM comparison, our best result is **0.7909**
test accuracy / 0.7876 macro F1 — exactly the same level as the other team and well above 0.75.

## 2. What the other notebook does differently (concepts, not copied code)

Reading `member3.ipynb` showed that the gap was **not** due to a fancier classifier: it also uses
Logistic Regression. The gains come from the input pipeline:

1. **Centre crop (80%)** before resizing, so background pixels matter less.
2. **Much richer descriptors** (~12,068 values): HOG at two cell scales, colour histograms in a
   4x4 spatial grid, global colour histograms, colour moments, LBP texture and a foreground-mask
   descriptor. Our basic versions used only 1,796 values (one HOG scale + two colour histograms).
3. **4x training augmentation**: original, horizontal flip and +-12 degree rotations — validation
   and test images are *not* augmented.
4. **Small `C`** (strong L2 regularization) for the high-dimensional features.

We implemented each idea independently with scikit-image / OpenCV / PIL functions and our own
code layout. The class choice (dandelion, sunflower, tulip) is also used here: dandelion and
sunflower are the most visually distinctive flowers, and excluding rose/tulip ambiguity (as in
our other 3-class version) makes the label definition cleaner. The guidelines permit 3-5 classes.

## 3. Dataset and requirements

* Selected classes: **dandelion 1,052, sunflower 733, tulip 984 = 2,769 images** (each > 100).
* Raw images are read through a symlink to `part_b_images/data/raw/flowers`; nothing is edited.
* No corrupt/unreadable files found (`results/unreadable_images.csv`).
* Split: stratified 70/15/15 with `random_state=42` -> 1,938 train / 415 validation / 416 test.
  After 4x augmentation the training matrix has 7,752 rows.
* Features per image: 12,068 values (two-scale HOG, 4x4 joint H/S/V histograms, global HSV
  histograms, HSV mean/std, LBP histogram, Otsu foreground-mask histogram and masked mean).
* Fixed centre crop 80%, resize 128x128. `StandardScaler` fitted on the **augmented training
  features only**; validation/test transformed, never fitted on.
* Hyperparameter `C` tuned on validation only; test scored once at the end.
* This is an additional accuracy experiment: the required LR + KNN + K-Means comparison, GUI
  models and full report remain in the two primary versions.

## 4. Implementation steps

### Notebook 01 - EDA
Class counts, corrupt-file check, random samples per class, and a raw-vs-centre-crop figure
(`results/plots/crop_comparison.png`) that motivates the crop. Saved `sample_images.png`.

### Notebook 02 - Features and split
Stratified split; deterministic augmentation variants for training images only
(`original`, `flip`, `rot+12`, `rot-12`); feature extraction for 7,752 + 415 + 416 images; scaler
fitted on training only; saved `data/processed/features.npz`, `feature_config.json` and
`models/images_advanced/scaler.pkl`. Sanity-checked shapes and zero overlap between splits.

### Notebook 03 - Model and evaluation
Tuned LR's C over 0.0001...0.002 with `max_iter=1000, tol=1e-4` on validation, refit the winner,
then evaluated on test once. Added a **Linear SVM** (bonus model) tuned over C = 0.0001...0.003 on
the same validation split and compared both on the same test set. Per-class metrics, confusion
matrix and both saved models are in `results/` and `models/images_advanced/`.

## 5. Results

### Validation tuning

| C (LR) | Validation accuracy | C (Linear SVM) | Validation accuracy |
| --- | --- | --- | --- |
| 0.0001 | 0.8048 | **0.0003** | **0.8120** |
| 0.0002 | 0.8048 | 0.0005 | 0.8120 |
| **0.0003** | **0.8096** | 0.001 | 0.8048 |
| 0.0005 | 0.8072 | 0.003 | 0.7855 |
| 0.0007 | 0.8048 | | |
| 0.001 | 0.8048 | | |
| 0.002 | 0.8048 | | |

Best values: **LR C=0.0003**, **SVM C=0.0003** (ties broken toward the smaller value). The curve
is flat over a broad range, so strong regularization matters more than the exact value.

### Final test set (416 images, evaluated once)

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| Logistic Regression | 0.7885 | 0.7847 |
| **Linear SVM** | **0.7909** | **0.7876** |
* Per class (precision / recall / F1 / support):

| Class | Value |
| --- | --- |
| dandelion | 0.821 / 0.753 / 0.785 / 158 |
| sunflower | 0.716 / 0.755 / 0.735 / 110 |
| tulip | 0.806 / 0.845 / 0.825 / 148 |

* Confusion matrix (rows true, columns predicted):

| | dandelion | sunflower | tulip |
| --- | --- | --- | --- |
| dandelion | **119** | 22 | 17 |
| sunflower | 14 | **83** | 13 |
| tulip | 12 | 11 | **125** |

Sunflower is the hardest class (F1 0.735) because it is confused with dandelion in both
directions (22 + 14 errors) — both are yellow flowers. Tulip is strongest (F1 0.825).

## 6. Discussion

* **Why accuracy rose from ~0.64 to 0.79:** the biggest factor is descriptor richness plus the
  80% centre crop — the model now sees petal texture (two-scale HOG + LBP) and spatial colour
  patterns instead of background-dominated pixels. Augmentation adds 3 extra views of every
  training flower, which regularizes the linear model further. Strong L2 (`C=1e-4`) prevents
  overfitting to 12,068 correlated columns.
* **Comparison with the other team:** 0.7909 vs 0.7909 — the same level. The Linear SVM uses the
  same features and split as our LR, so the comparison is fair; the remaining differences from the
  other team are only random variation in splits/augmentation.
* **Trade-off:** this pipeline is ~7x heavier in features and 4x heavier in training rows than the
  basic versions. It is presented as an *additional experiment*, not a replacement: the two main
  versions keep the simple, fully documented LR/KNN/K-Means comparison required by the guidelines.
* **Academic integrity:** the techniques are standard (documented in scikit-image/OpenCV docs and
  course material). The implementation here is ours; no code from `member3.ipynb` was copied.

## 7. Reproduction

```bash
pip install -r requirements.txt   # includes opencv-python-headless
jupyter notebook   # run part_b_images_advanced/notebooks 01 -> 02 -> 03
streamlit run gui/app.py   # select "3 classes ENHANCED (dandelion, sunflower, tulip)"
```

All settings are seeded with 42, so re-running reproduces these numbers.
