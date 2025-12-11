# train.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score, accuracy_score
import joblib
import numpy as np
import os

# --- Load dataset ---
df = pd.read_csv("data.csv")

# Drop unwanted index column if present
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

# Ensure correct column names exist
assert "YearsExperience" in df.columns and "Salary" in df.columns, \
    "Expected columns 'YearsExperience' and 'Salary' in data.csv"

# --- Create classification column (HighSalary) ---
# Here we define "high salary" as salary >= median salary. You can change rule later.
median_salary = df["Salary"].median()
df["HighSalary"] = (df["Salary"] >= median_salary).astype(int)
print(f"Median salary = {median_salary}. Created HighSalary column (1 = high).")

# Feature(s) and targets
X = df[["YearsExperience"]].values  # shape (n,1)
y_reg = df["Salary"].values          # regression target
y_clf = df["HighSalary"].values     # classification target (0/1)

# --- Train Linear Regression ---
X_train, X_test, y_train, y_test = train_test_split(X, y_reg, test_size=0.2, random_state=42)
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)
r2 = r2_score(y_test, y_pred)
print(f"Linear Regression trained. Test R^2: {r2:.4f}")

# Save linear model
os.makedirs("model", exist_ok=True)
joblib.dump(lr, "model/linear_model.joblib")
print("Saved linear model to model/linear_model.joblib")

# --- Train Logistic Regression ---
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X, y_clf, test_size=0.2, random_state=42)
clf = LogisticRegression(solver="liblinear")
clf.fit(X_train_c, y_train_c)
y_pred_c = clf.predict(X_test_c)
acc = accuracy_score(y_test_c, y_pred_c)
print(f"Logistic Regression trained. Test Accuracy: {acc:.4f}")

# Save logistic model
joblib.dump(clf, "model/logistic_model.joblib")
print("Saved logistic model to model/logistic_model.joblib")

# --- Save metadata (median threshold) for use in app ---
joblib.dump({"median_salary": float(median_salary)}, "model/metadata.joblib")
print("Saved metadata (median threshold) to model/metadata.joblib")
