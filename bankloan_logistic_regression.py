# Bank Loan Response Prediction
# Tools: Pandas · Scikit-learn · Logistic Regression

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# ── Load the dataset ──────────────────────────────────────────
# Place bankloan.csv in the same directory as this script
df = pd.read_csv('bankloan.csv')

# ── 1. Total Customers ────────────────────────────────────────
print("Total number of customers:", df.shape[0])

# ── 2. Missing Values ─────────────────────────────────────────
print("Any missing values?", df.isnull().values.any())
print("Missing values per column:\n", df.isnull().sum())

# ── 3. Loan Response Count ────────────────────────────────────
print("Customers who responded to loan offer:", (df['Personal.Loan'] == 1).sum())

# ── 4. Column Removal: ID and ZIP.Code ───────────────────────
df = df.drop(columns=['ID', 'ZIP.Code'])
print("Columns after removing ID and ZIP.Code:\n", df.columns.tolist())

# ── 5. Dummy Variables: Education (drop_first=True) ──────────
# drop_first=True drops 'Undergrad' level; retained levels are
# Education_Advanced/Professional and Education_Graduate
df = pd.get_dummies(df, columns=['Education'], prefix='Education', drop_first=True)
print("Columns after encoding Education:\n", df.columns.tolist())

# ── 6. Define Features (X) and Target (y) ────────────────────
X = df.drop(columns=['Personal.Loan'])
y = df['Personal.Loan']

# ── 7. Train-Test Split (60/40, random_state=2) ───────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=2
)

# ── 8. Train Logistic Regression Model ───────────────────────
model = LogisticRegression(solver="liblinear", max_iter=500)
model.fit(X_train, y_train)

# ── Training Set Evaluation ───────────────────────────────────
y_train_pred = model.predict(X_train)

cm_train = confusion_matrix(y_train, y_train_pred)
print("Confusion matrix — Training set:\n", cm_train)

disp = ConfusionMatrixDisplay(confusion_matrix=cm_train, display_labels=model.classes_)
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix — Training Set")
plt.show()

print("Accuracy — Training set:", accuracy_score(y_train, y_train_pred))

# ── 9. Test Set Evaluation ────────────────────────────────────
y_test_pred = model.predict(X_test)

cm_test = confusion_matrix(y_test, y_test_pred)
print("Confusion matrix — Test set:\n", cm_test)

disp = ConfusionMatrixDisplay(confusion_matrix=cm_test, display_labels=model.classes_)
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix — Test Set")
plt.show()

print("Accuracy — Test set:", accuracy_score(y_test, y_test_pred))

# ── 10. Overfitting Assessment ────────────────────────────────
accuracy_train = accuracy_score(y_train, y_train_pred)
accuracy_test  = accuracy_score(y_test,  y_test_pred)

print(f"Train accuracy: {accuracy_train:.4f}  |  Test accuracy: {accuracy_test:.4f}")

if accuracy_train - accuracy_test > 0.05:
    print("Assessment: Likely overfitting — train accuracy much higher than test.")
elif accuracy_test - accuracy_train > 0.05:
    print("Assessment: May be underfitting — test accuracy higher than train.")
else:
    print("Assessment: Not overfitting — train and test accuracies are similar.")

# ── 11. New Customer Prediction ───────────────────────────────
# Education = Graduate → Education_Graduate = 1, Education_Advanced/Professional = 0
# (drop_first removed the Undergrad baseline level)
newcustomer = {
    "Age": 40,
    "Experience": 10,
    "Income": 84,
    "Family": 2,
    "CCAvg": 2,
    "Mortgage": 0,
    "Securities.Account": 0,
    "CD.Account": 0,
    "Online": 1,
    "CreditCard": 1,
    "Education_Graduate": 1,
    "Education_Advanced/Professional": 0
}

newcustomer_df = pd.DataFrame(newcustomer, index=[0])
newcustomer_df = newcustomer_df[X_train.columns]  # align column order with training set

pred_class = model.predict(newcustomer_df)[0]
pred_prob  = model.predict_proba(newcustomer_df)[0, 1]

print("\nNEW CUSTOMER PREDICTION")
print("Predicted class (1 = will respond, 0 = will not respond):", pred_class)
print("Predicted probability of response:", round(pred_prob, 4))
