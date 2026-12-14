# Part B - Enhanced 5-class pipeline (all flowers)

> **Academic-integrity note.** The ideas here (centre crop, richer descriptors, training-only
> augmentation) were understood from another team's notebook and implemented independently — no
> code was copied. Section 8 of the PDF forbids copying another team's work and requires that you
> can explain every line yourself. Review this material before committing it.

## 1. Purpose

This version applies the **same enhanced pipeline** used in `part_b_images_advanced/` to the full
5-class Flowers Recognition dataset. It is an additional accuracy experiment; the original
5-class version with the complete Logistic Regression / KNN / K-Means comparison remains in
`part_b_images/`.

## 2. Pipeline (same as the enhanced 3-class version)

* Raw images: all 5 folders from the original archive (symlinked, untouched).
* Centre crop 80%, resize to 128x128 RGB.
* 12,068 features: two-scale HOG, 4x4 joint HSV histograms, global HSV histograms, colour
  moments, LBP texture, Otsu foreground-mask colour features.
* Stratified 70/15/15 split, `random_state=42`.
* Training-only augmentation: original, flip, +12 and -12 degree rotations (4x rows).
* `StandardScaler` fitted on the augmented training features only.
* Logistic Regression and Linear SVM tuned on validation only; test scored once at the end.

## 3. Results

### Validation tuning (decisions made before the test set)

| C (Logistic Regression) | Validation accuracy | alpha (Linear SVM via SGD) | Validation accuracy |
| --- | --- | --- | --- |
| **0.0001** | **0.6466** | 1e-6 | 0.6034 |
| 0.0002 | 0.6451 | **3e-6** | **0.6049** |
| 0.0003 | 0.6451 | 1e-5 | 0.6049 |
| 0.0005 | 0.6343 | 3e-5 | 0.6049 |
| 0.0007 | 0.6358 | 1e-4 | 0.5972 |
| 0.001 | 0.6343 | | |
| 0.002 | 0.6204 | | |

Chosen: **LR C=0.0001**, **SVM alpha=3e-6** (ties broken toward the smaller value). A full
`LinearSVC` grid was tried first but was prohibitively slow on 12,084 x 12,068 dense features, so
the bonus SVM was retrained with hinge-loss SGD, which converged quickly.

### Final test set (648 images, evaluated once)

| Model | Test accuracy | Macro F1 |
| --- | --- | --- |
| **Logistic Regression** | **0.6898** | **0.6833** |
| Linear SVM (SGD) | 0.6219 | 0.6117 |

Per-class precision / recall / F1 / support for the winning LR model:

| Class | Value |
| --- | --- |
| daisy | 0.682 / 0.522 / 0.591 / 115 |
| dandelion | 0.698 / 0.791 / 0.742 / 158 |
| rose | 0.682 / 0.624 / 0.652 / 117 |
| sunflower | 0.741 / 0.755 / 0.748 / 110 |
| tulip | 0.654 / 0.716 / 0.684 / 148 |

Saved: `models/images_advanced5/logistic_regression.pkl`, `linear_svm.pkl`, `scaler.pkl`,
`model_info.json`; all plots and CSVs in `part_b_images_advanced5/results/`.

## 4. Discussion

* **The enhanced pipeline raises 5-class LR accuracy from 0.5108 to 0.6898** (+17.9 points)
  with the exact same dataset, split seed and evaluation protocol. The gain comes from the 80%
  centre crop, 12,068 descriptors (two-scale HOG + spatial colour + LBP + foreground mask) and
  4x training augmentation — exactly the same changes that helped the 3-class version.
* **The hinge-loss SGD SVM is clearly worse (0.6219)** than LR here. Its validation accuracy was
  also lower (~0.605 vs 0.647), so this is not a surprise; the fast SGD optimizer did not converge
  fully on 12k correlated features. It is retained as an honest bonus comparison, not as the
  recommended model.
* **Daisy remains the hardest class** (F1 0.591, recall 0.522) — it is confused with dandelion,
  the same ambiguity that motivated the 3-class versions. Dandelion and sunflower are the
  strongest (F1 0.742 and 0.748). This explains why removing daisy/dandelion gave such a large
  accuracy jump in the 3-class experiments.
* **Accuracy is not directly comparable across versions:** the enhanced 5-class models choose
  among 5 flowers (chance 20%), while the enhanced 3-class models choose among 3 (chance 33%).
  The fair, like-for-like comparison is basic 5-class vs enhanced 5-class: 0.5108 -> 0.6898.
* **Cost:** the denser pipeline needs ~12k features and 4x training rows, so training and feature
  extraction take much longer than the basic version. The basic 5-class version still contains
  the required KNN and K-Means comparison.

## 5. Files and reproduction

* Notebooks: `part_b_images_advanced5/notebooks/01_eda.ipynb` ... `03_modeling_evaluation.ipynb`
* Arrays/config: `part_b_images_advanced5/data/processed/`
* Metrics/plots: `part_b_images_advanced5/results/`
* Saved models/scaler: `models/images_advanced5/`

```bash
pip install -r requirements.txt
jupyter notebook   # run the three notebooks in order
streamlit run gui/app.py   # choose "5 classes ENHANCED (all five, richer features)"
```

All settings use `random_state=42`, so re-running reproduces the numbers.
