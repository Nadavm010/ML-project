# Part A - Numerical regression (Sama & Andrew completion of `part_a_final.ipynb`)

> **Academic-integrity note.** The PDF forbids AI tools writing project code and requires every
> member to explain every line. Use this as a reference, review it, and make sure the committed
> work is your team's own.

## 1. What was completed

The supplied `part_a_final.ipynb` contained the CarDekho EDA and a Linear Regression model, but
was missing several PDF requirements: a KNN Regressor, hyperparameter tuning on validation, test
metrics for **both** models, Predicted-vs-Actual plots, and saved models for the GUI. I completed
all of these in the structured folder `part_a_numerical/`, keeping the original notebook's
approach (feature parsing, brand/torque engineering, imputation + scaling + one-hot encoding,
70/15/15 split with `random_state=42`).

| PDF requirement | How it is met |
| --- | --- |
| Raw dataset, >=1,000 rows, continuous target | Original Kaggle `Car details v3.csv`, 8,128 rows, `selling_price` (integer INR). |
| Short EDA: summary stats, histograms, correlations | `01_eda.ipynb`: `info()`, `describe()`, 8 saved figures (histograms, target, correlations, scatter matrix, box plots). |
| Preprocessing: missing values, categorical encoding, scaling | `02_preprocessing.ipynb`: median imputation + StandardScaler for numeric; most-frequent imputation + OneHotEncoder for categorical; fitted on training only. |
| Train/validation/test split | 70% / 15% / 15% (4,848 / 1,039 / 1,039), `random_state=42`, no overlap. |
| Linear Regression and KNN Regressor | Both trained on the exact same prepared features and split. |
| Tune at least one hyperparameter on validation | KNN `n_neighbors` (1-31) and `weights` (uniform/distance) selected by validation RMSE. |
| Test metrics MAE, RMSE, R² | Computed once for both models after all decisions; `results/test_comparison.csv`. |
| Predicted vs Actual plot per model | Two PNGs in `part_a_numerical/results/plots/`. |
| Save trained model and predict in GUI | `models/numerical/` holds both models, the preprocessor and config; `gui/pages/numerical_page.py` loads them without retraining. |

## 2. Dataset details

* Source: `https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho`,
  file `Car details v3.csv`. Downloaded with the same URL used in `part_a_final.ipynb` and stored
  unmodified in `part_a_numerical/data/raw/cardekho/`.
* 8,128 rows, 13 columns. Target `selling_price` ranges from 29,999 to 10,000,000 INR (mean
  ~638k), so the task is continuous regression.
* 1,202 exact duplicate rows are removed **before** splitting (a row-level operation that does not
  use the target), leaving 6,926 usable rows.
* Missing values: `mileage` 221, `engine` 221, `max_power` 215, `torque` 222, `seats` 221 — all
  imputed from training statistics only.

## 3. Steps in each notebook

### 01_eda.ipynb
Loaded the raw CSV; checked row count/target type; printed `info()`, `describe()` and missing
values; plotted histograms of all numeric columns, the target distribution, a correlation ranking,
a scatter matrix and box plots for outliers. Parsed `mileage`/`engine`/`max_power` numerically
for the exploratory analysis only.

### 02_preprocessing.ipynb
Applied `prepare_features()`: dropped duplicates, extracted numeric values and units from
`mileage`, `engine`, `max_power`; derived `brand` from `name`; converted torque to Nm (kgm x
9.80665) and extracted RPM; kept the original text columns as categorical features. Split 70/15/15.
Built a `ColumnTransformer` (median + StandardScaler; most-frequent + OneHotEncoder with
`handle_unknown="ignore"`), fitted on training data, transformed all three splits, and saved
`data/processed/data.npz`, `models/numerical/preprocessor.pkl` and `config.json`.
Final feature count: **2,190** columns (8 numeric + categorical one-hot expansions).

### 03_modeling_evaluation.ipynb
1. Fitted Linear Regression and printed validation MAE/RMSE/R².
2. Tuned KNN over k = 1, 3, 5, 7, 11, 15, 21, 31 x uniform/distance on validation RMSE; saved the
   full table and a tuning curve. Best: **k=31, distance**.
3. Refit KNN with the chosen settings; scored **both** models once on the test set and saved the
   comparison CSV.
4. Produced a Predicted-vs-Actual scatter with the y=x reference line for each model.
5. Saved `linear_regression.pkl`, `knn_regressor.pkl` and `model_info.json`; reloaded both and
   confirmed identical predictions.

## 4. Results

### Validation tuning (KNN, lower RMSE is better)

| k | uniform RMSE | distance RMSE |
| --- | --- | --- |
| 3 | 200,362 | 198,167 |
| 15 | 199,413 | 193,146 |
| 31 | 198,734 | **192,149 (best overall)** |

Full 16-row table: `part_a_numerical/results/knn_validation.csv`; curve: `plots/knn_tuning.png`.

### Final test set (1,039 unseen cars)

| Model | MAE | RMSE | R² |
| --- | --- | --- | --- |
| **KNN Regressor** | 94,243 | **227,328** | **0.8048** |
| Linear Regression | **92,867** | 229,372 | 0.8012 |

### Comparison and discussion

* The two models are essentially tied: KNN is marginally better on RMSE and R² (large errors are
  penalized less), while Linear Regression has the lower MAE (better on typical errors). The
  difference is small enough that both are reasonable choices; selecting KNN by validation RMSE
  gave a slightly better test RMSE, which is consistent.
* KNN needs a large k (31) with distance weighting: the dataset has 2,190 one-hot columns, so
  small neighbourhoods are noisy; averaging over more cars stabilizes the prediction.
* Both models explain about 80% of price variance but still miss extreme expensive cars (the
  Predicted-vs-Actual plots show the usual fan shape for high prices). This is expected for a
  linear distance-based model on a skewed price target; log-transforming the target would be a
  possible future improvement, but was not applied so the reported prices stay in INR.
* The test set was scored only once, after tuning and model selection were finished.

## 5. GUI and reproduction

`gui/pages/numerical_page.py` is a Streamlit tab with inputs for all raw car attributes. It
rebuilds one row, applies the saved preprocessor and shows both predicted prices. `gui/app.py`
discovers this tab automatically.

```bash
pip install -r requirements.txt
jupyter notebook   # run part_a_numerical/notebooks 01 -> 02 -> 03
streamlit run gui/app.py   # "Numerical regression (Part A)" tab
```

All notebooks use `random_state=42`; re-running reproduces these numbers.
