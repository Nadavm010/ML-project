# Machine Learning Project - Final Report

**Team:** Sama, Andrew, Nada, Amir, Nouran, Hagar

**Parts:** A - Numerical regression (CarDekho vehicle prices), B - Image classification (Flowers
Recognition), C - Text classification (SMS Spam Collection).

All experiments use `random_state=42`. Data are split 70% train / 15% validation / 15% test.
Every learned transformation (imputation, scaling, one-hot encoding, TF-IDF) is fitted on the
**training split only**. Hyperparameters are chosen on the validation split; the test set is
scored once at the end.

---

# Part A - Numerical Regression (Vehicle prices)

## 1. Dataset information

| Item | Details |
| --- | --- |
| Dataset | Vehicle Dataset from CarDekho, `Car details v3.csv` |
| Source | `https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho` |
| Samples | 8,128 raw rows; 6,926 after removing 1,202 exact duplicates |
| Target | `selling_price` - continuous, 29,999 to 10,000,000 INR (mean ≈ 638,272) |
| Features (raw) | 12 columns: name, year, km_driven, fuel, seller_type, transmission, owner, mileage, engine, max_power, torque, seats |
| Split | 4,848 train / 1,039 validation / 1,039 test |
| Requirement check | ≥1,000 rows and continuous target: satisfied |

## 2. Preprocessing and feature extraction

* `mileage`, `engine`, `max_power`: first numeric value extracted from strings with units
  (`23.4 kmpl`, `1248 CC`, `74 bhp`); `mileage_unit` kept as a categorical feature.
* `brand` extracted from the first word of `name`; the full `name` is also kept because the exact
  model affects price.
* `torque`: original text kept as categorical; numeric torque converted to Nm (`kgm × 9.80665`)
  and RPM extracted as two numeric features.
* Numeric columns: median imputation + `StandardScaler`. Categorical columns: most-frequent
  imputation + `OneHotEncoder(handle_unknown="ignore")`. Fitted on training data only.
* Final feature count: **2,190** columns (8 numeric + one-hot expansions of 8 categorical).

## 3. Models and hyperparameters

| Model | Settings tried | Chosen | Basis |
| --- | --- | --- | --- |
| Linear Regression | Plain OLS (no hyperparameters) | `LinearRegression()` | baseline |
| KNN Regressor | k = 1, 3, 5, 7, 11, 15, 21, 31 × weights = uniform, distance | **k=31, distance** | lowest validation RMSE (192,149) |

Full validation table: `part_a_numerical/results/knn_validation.csv`; tuning curve:
`part_a_numerical/results/plots/knn_tuning.png`.

## 4. Results on the test set

| Model | MAE (INR) | RMSE (INR) | R² |
| --- | --- | --- | --- |
| Linear Regression | **92,867** | 229,372 | 0.8012 |
| **KNN Regressor** | 94,243 | **227,328** | **0.8048** |

Predicted vs Actual plots (one per model):
`part_a_numerical/results/plots/predicted_vs_actual_linear_regression.png` and
`.../predicted_vs_actual_knn_regressor.png`. Both show the expected fan shape for expensive cars.

## 5. Comparison and discussion

The models are effectively tied. KNN is marginally better on RMSE and R² (large errors are
penalized less), while Linear Regression has the lower MAE, i.e. better typical-case error.
KNN needs a large neighbourhood (k=31) because the one-hot space has 2,190 columns; small
neighbourhoods are noisy. Both explain about 80% of price variance but under-predict very
expensive cars. A log transform of the target could be a future improvement, but was not used so
reported prices remain in INR.

---

# Part B - Image Classification (Flowers Recognition)

## 1. Dataset information

| Item | Details |
| --- | --- |
| Dataset | Flowers Recognition (Kaggle), original archive supplied in the workspace |
| Source | `https://www.kaggle.com/datasets/alxmamaev/flowers-recognition` |
| Samples / classes | 4,317 images; daisy 764, dandelion 1,052, rose 784, sunflower 733, tulip 984 |
| Image size | Original ≈180-500 px per side; resized to **128 × 128 RGB** |
| Split | 3,021 train / 648 validation / 648 test (stratified) |
| Variants | Full 5-class version plus three additional experiments (3 classes, enhanced 3 classes, enhanced 5 classes) |

## 2. Preprocessing and feature extraction

* Basic version: resize 128×128, normalize to [0,1], **HOG** (9 orientations, 16×16 cells, 2×2
  blocks = 1,764 values) + **HSV hue/saturation histograms** (16+16 bins) = **1,796 features**;
  `StandardScaler` fitted on training only.
* Enhanced versions: 80% centre crop, two-scale HOG, 4×4 spatial HSV histograms, global HSV
  histograms, colour moments, LBP texture, Otsu foreground-mask descriptors = **12,068 features**;
  training-only augmentation (original, horizontal flip, ±12° rotations, 4× rows).
* Unreadable/corrupt files: none found (log saved in `results/images/*/unreadable_images.csv`).

## 3. Models and hyperparameters

| Model | Hyperparameters tried | Chosen (5-class basic) | Basis |
| --- | --- | --- | --- |
| Logistic Regression | C = 0.0001 - 100 | C = 0.001 | best validation accuracy 0.5154 |
| KNN | k = 1-21 × weights = uniform/distance × metric = cosine/Euclidean | k=3, uniform, **cosine** | best validation accuracy 0.4877 |
| K-Means | n_clusters = 3,4,5,6,8 | 8 clusters | best validation accuracy 0.3272 |

K-Means was fitted on training features **without labels**; afterwards each cluster was named after
the most frequent training class inside it.

## 4. Results on the test set

### Full 5-class version (648 images)

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| **Logistic Regression** | **0.5108** | **0.5009** |
| KNN (cosine) | 0.4923 | 0.4680 |
| K-Means | 0.3194 | 0.3092 |

Per-class F1 (5-class basic):

| Class | LogReg | KNN | K-Means |
| --- | --- | --- | --- |
| daisy | 0.373 | 0.392 | 0.170 |
| dandelion | 0.540 | 0.546 | 0.374 |
| rose | 0.532 | 0.400 | 0.271 |
| sunflower | 0.498 | 0.408 | 0.340 |
| tulip | 0.562 | 0.595 | 0.391 |

K-Means cluster-to-label mapping (8 clusters):
0→dandelion, 1→dandelion, 2→tulip, 3→rose, 4→sunflower, 5→sunflower, 6→daisy, 7→daisy.
**Test Silhouette score: -0.0064** (clusters overlap heavily).

Confusion matrices: `results/images/basic/plots/confusion_*.png`.

### Additional versions

| Version | Best model | Test accuracy |
| --- | --- | --- |
| 3 classes (rose/sunflower/tulip), basic | KNN (cosine, k=21) | 0.6383 |
| 3 classes enhanced (dandelion/sunflower/tulip) | Linear SVM | 0.7909 |
| 5 classes enhanced | Logistic Regression | 0.6898 |

## 5. Comparison and discussion

Logistic Regression beats KNN narrowly on the full problem (0.5108 vs 0.4923): strong L2
regularization suppresses noisy HOG bins, whereas KNN's local votes are affected by the
curse of dimensionality. Switching KNN from Euclidean to **cosine** distance was decisive —
it raised validation accuracy from 0.3765 to 0.4877 because descriptor direction matters more
than magnitude for HOG/histograms. The main confusions are daisy→dandelion (35 images) for LR
and daisy→dandelion (34) for KNN; both flowers are small and pale against green backgrounds.

K-Means is clearly the weakest (0.3194, near the 20% chance level) and its Silhouette is ≈0:
clusters capture lighting/background variation rather than species. Unlike the two classifiers,
it never used labels while fitting; labels were only used afterwards to name the clusters. This
is the essential difference between supervised classification and unsupervised clustering.

The enhanced 3-class pipeline reaches 0.7909 — close to the other team's 0.7909 — by using
richer descriptors, a centre crop and training-only augmentation. Accuracies across versions are
not directly comparable (3 vs 5 choices), but the like-for-like 5-class comparison improved from
0.5108 to 0.6898 with the enhanced pipeline.

---

# Part C - Text Classification (SMS spam / ham)

## 1. Dataset information

| Item | Details |
| --- | --- |
| Dataset | UCI SMS Spam Collection |
| Source | `https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip` |
| Samples | 5,572 labelled texts: ham 4,825 (86.6%), spam 747 (13.4%) |
| Split | 3,900 train / 836 validation / 836 test (stratified) |
| Requirement check | ≥1,000 labelled texts: satisfied |

## 2. Preprocessing and feature extraction

Lowercase; remove HTML tags; remove punctuation and numbers (`[^a-z\s]`); remove English NLTK
stopwords. **TF-IDF** vectorizer fitted on training messages only; **vocabulary size 6,211**
(feature dimension 3,900 × 6,211 on training).

## 3. Models and hyperparameters

| Model | C values tried | Chosen | Validation accuracy |
| --- | --- | --- | --- |
| Logistic Regression | 0.01, 0.1, 1, 5, 10 | **10** | 0.9833 |
| Linear SVM | 0.01, 0.1, 1, 5, 10 | **10** | 0.9868 |
| Voting ensemble (bonus) | hard voting of the two tuned models | — | — |

## 4. Results on the test set (836 messages)

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| **Linear SVM** | **0.9856** | **0.9678** |
| Voting ensemble | 0.9809 | 0.9564 |
| Logistic Regression | 0.9797 | 0.9539 |

Per-class results for the best (SVM): ham precision 0.985 / recall 0.999 / F1 0.992 (724);
spam precision 0.990 / recall 0.902 / F1 0.944 (112).
Confusion matrices for all three models: `results/text/plots/confusion_matrices.png`;
per-class CSVs in `results/text/`.

## 5. Comparison and discussion

All three models perform very well. Linear SVM is slightly best because spam detection is nearly
linearly separable in TF-IDF space and the max-margin boundary handles the class imbalance better
than Logistic Regression's probabilistic fit. The hard-voting ensemble lands between the two base
models, so it does **not** improve on the best single model — the base models make largely
overlapping errors. All models miss about 11-14 spam messages as ham, while ham is almost never
misclassified; this asymmetry matches the real cost profile of spam filtering (false positives
on legitimate mail are worse than a few missed spam messages).

---

# GUI

`gui/app.py` renders three tabs in order: **Part A** (numerical), **Part B** (image, with a
dropdown for four model sets), **Part C** (text). Every tab loads saved objects from `models/`
and never retrains. The GUI runs without the training datasets:

```bash
pip install -r requirements.txt
streamlit run gui/app.py
```

Screenshots of each tab making a prediction should be captured from the running app by the team
before submission (the Streamlit URL is printed in the terminal, usually `http://localhost:8501`).

# Contribution table

| Member | Contribution |
| --- | --- |
| Nada | Part A: EDA, preprocessing, Linear Regression (original allocation) |
| Amir | Part A: KNN Regressor, tuning, evaluation (original allocation) |
| Sama | Part B: image EDA, preprocessing, features, Logistic Regression |
| Andrew | Part B: KNN, K-Means + mapping, evaluation, GUI; integration of Parts A and C into the GUI and report |
| Nouran | Part C: text EDA, cleaning, TF-IDF, Logistic Regression |
| Hagar | Part C: Linear SVM, tuning, evaluation, comparison |
| All | GUI integration, repository structure, final discussion preparation |

**Academic integrity:** all work must be reviewed and understood line by line by the submitting
students; AI tools were used only as a reference, and no code was copied from another team.
