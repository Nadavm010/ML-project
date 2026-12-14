# Part C - Text classification (SMS spam / ham)

> **Academic-integrity note.** The supplied `Model Text.zip` is used as the source of the raw
> dataset and as a reference for the approach. Review and understand the code yourself before
> committing it; the PDF requires every member to explain the submission.

## 1. What was integrated

The zip contained `Text_Classification.ipynb`, the UCI `sms+spam+collection.zip`, a fitted
`tfidf_vectorizer.pkl` and `best_text_model.pkl`. I extracted the raw dataset unchanged, rebuilt
the pipeline in our structured folders, re-ran all steps from scratch, and added the missing
requirements: a separate tuned Logistic Regression **and** Linear SVM, a per-class confusion
matrix figure, saved models for **both** models (the zip only saved the SVM), an ensemble bonus,
and a Streamlit tab.

## 2. Dataset and requirements

* Source: UCI SMS Spam Collection (`https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip`),
  supplied as `Model Text.zip` in the project root. Raw file stored at
  `part_c_text/data/raw/sms_spam/SMSSpamCollection`.
* 5,572 labelled texts (>1,000 required): ham 4,825 (86.6%), spam 747 (13.4%).
* Stratified 70/15/15 split with `random_state=42`: 3,900 / 836 / 836 messages.
* Cleaning (applied to every message): lowercase, remove HTML tags, remove punctuation and numbers,
  remove English NLTK stopwords.
* TF-IDF features fitted on training messages only: **vocabulary size 6,211**; final dimension
  (3,900, 6,211) for training.
* Hyperparameters tuned on validation only: `C` in 0.01, 0.1, 1, 5, 10 for both models.
* Test set scored once at the end; accuracy, confusion matrix and per-class precision/recall/F1
  for each model.

## 3. Implementation steps

### 01_eda.ipynb
Loaded the tab-separated file, checked size/labels/missing values/duplicates, plotted class counts
and message-length distributions (`results/plots/eda_text.png`), and printed sample ham/spam texts.

### 02_text_preprocessing.ipynb
Applied `clean_text()` to all messages, made the stratified split, fitted `TfidfVectorizer` on
training messages only, transformed validation/test, and saved the vectorizer, feature matrices,
cleaned texts and configuration (`models/text/tfidf_vectorizer.pkl`, `text_config.json`,
`part_c_text/data/processed/`).

### 03_modeling_evaluation.ipynb
1. Tuned Logistic Regression on validation (best C=10, val accuracy 0.9833).
2. Tuned Linear SVM on validation (best C=10, val accuracy 0.9868).
3. Refit both on training; built a hard-voting ensemble as the PDF bonus.
4. Evaluated all three once on the test set, saved per-class CSVs, the confusion-matrix figure and
   `test_comparison.csv`.
5. Saved `logistic_regression.pkl`, `linear_svm.pkl`, `voting_ensemble.pkl` and `model_info.json`.

## 4. Results (836 test messages)

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| **Linear SVM** | **0.9856** | **0.9678** |
| Voting ensemble (bonus) | 0.9809 | 0.9564 |
| Logistic Regression | 0.9797 | 0.9539 |

Per-class F1 for the winning SVM: ham 0.99 (recall 1.00), spam 0.94 (recall 0.90). All three
models miss about 11-14 spam messages (classified as ham); ham is almost never misclassified.
The SVM's larger margin gives it a small but consistent edge over Logistic Regression; the hard
voting ensemble lands between them, so it does not improve on the best base model.

These numbers reproduce the values saved in the supplied notebook.

## 5. GUI and files

`gui/pages/text_page.py` loads the TF-IDF vectorizer and all three saved models from
`models/text/`, cleans the typed message and displays the three predictions. `gui/app.py`
discovers the tab automatically, so the GUI now covers all three parts (numerical, image, text).

```bash
pip install -r requirements.txt   # includes nltk
jupyter notebook   # run part_c_text/notebooks 01 -> 02 -> 03
streamlit run gui/app.py
```
