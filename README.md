# Bank Loan Response Prediction — Logistic Regression

`Python` `Pandas` `Scikit-learn` `Logistic Regression` `Classification`

Binary classification model predicting whether a bank customer will respond to a personal loan offer, using logistic regression on demographic and relationship data.

---

## Dataset

`bankloan.csv` — 5,000 customer records with attributes including age, income, education, family size, credit card average spend, mortgage, and account holdings. Target variable: `Personal.Loan` (1 = responded, 0 = did not respond).

---

## What the Script Does

| Step | Task |
|---|---|
| 1 | Load dataset and check shape and missing values |
| 2 | Count loan response rate |
| 3 | Remove irrelevant columns (ID, ZIP.Code) |
| 4 | Encode Education as dummy variables (drop_first=True) |
| 5 | Train/test split — 60% train, 40% test, random_state=2 |
| 6 | Train logistic regression (liblinear solver) |
| 7 | Evaluate on training set — confusion matrix + accuracy |
| 8 | Evaluate on test set — confusion matrix + accuracy |
| 9 | Assess overfitting by comparing train vs test accuracy |
| 10 | Predict loan response for a new customer profile |

---

## Key Results

- Training and test accuracy are close — model is **not overfitting**
- New customer (Age=40, Income=84K, Graduate, Online=1) prediction included

---

## Project Structure

```
bank-loan-prediction/
├── bankloan_logistic_regression.py    # Main script
├── bankloan.csv                       # Dataset (not included)
└── README.md
```

---

## Requirements

```bash
pip install pandas scikit-learn matplotlib
```

## Usage

Place `bankloan.csv` in the same directory and run:

```bash
python bankloan_logistic_regression.py
```

---

## Key Concepts

- **Logistic regression** — binary classification for loan response prediction
- **Dummy variable encoding** — converting categorical Education column with `drop_first=True`
- **Train/test split** — evaluating generalization on held-out data
- **Confusion matrix** — visualizing true/false positives and negatives
- **Overfitting assessment** — comparing train vs test accuracy
