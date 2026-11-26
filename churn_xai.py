"""Exercise: churn prediction + feature importance (XGBoost).
Target: customer_left. Adjust PATH to where churn2.csv is stored."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, average_precision_score,
                             RocCurveDisplay, PrecisionRecallDisplay)

PATH = "c:/data/churn2.csv"
TARGET = "customer_left"

# ---------- 1. Load & inspect ----------
data = pd.read_csv(PATH)
print(data.shape)
print(data.dtypes)
print(data.isna().sum()[lambda s: s > 0])
print("Churn rate:", data[TARGET].value_counts(normalize=True), sep="\n")

# ---------- 2. Prepare ----------
y = data[TARGET]
if y.dtype == object:  # e.g. Yes/No
    y = y.str.strip().str.lower().map({"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0})
y = y.astype(int)

# reason_to_leave is only filled in AFTER a customer left (0 = stayed) -> target leakage, must not be used
X = data.drop(columns=[TARGET, "reason_to_leave"])
# drop obvious ID columns (all values unique) -> they only cause overfitting
id_cols = [c for c in X.columns if X[c].nunique() == len(X)]
print("Dropping ID-like columns:", id_cols)
X = X.drop(columns=id_cols)

# one-hot encoding for categorical columns
X = pd.get_dummies(X, drop_first=True)
X.columns = [str(c).replace("[", "(").replace("]", ")").replace("<", "lt") for c in X.columns]

Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.3, random_state=42, shuffle=True, stratify=y)

# ---------- 3. Train ----------
# scale_pos_weight helps if churners are a minority
spw = (ytrain == 0).sum() / max((ytrain == 1).sum(), 1)
xgb = XGBClassifier(objective="binary:logistic", n_estimators=200,
                    max_depth=4, learning_rate=0.1, eval_metric="logloss",
                    scale_pos_weight=spw, random_state=42)
xgb.fit(Xtrain, ytrain)

# ---------- 4. Evaluate: can we trust the model? ----------
proba = xgb.predict_proba(Xtest)[:, 1]
pred = (proba >= 0.5).astype(int)
print(classification_report(ytest, pred, target_names=["stays", "leaves"]))
print("Confusion matrix:\n", confusion_matrix(ytest, pred))
print("ROC AUC:", roc_auc_score(ytest, proba))
print("PR AUC :", average_precision_score(ytest, proba),
      "(baseline = churn rate:", ytest.mean().round(3), ")")
print("Train vs test ROC AUC:",
      roc_auc_score(ytrain, xgb.predict_proba(Xtrain)[:, 1]), "vs",
      roc_auc_score(ytest, proba), "-> big gap = overfitting")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
RocCurveDisplay.from_predictions(ytest, proba, ax=ax[0])
PrecisionRecallDisplay.from_predictions(ytest, proba, ax=ax[1])
plt.tight_layout(); plt.show()

# ---------- 5. Feature importance ----------
booster = xgb.get_booster()
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for a, t in zip(axes, ["weight", "gain", "cover"]):
    imp = pd.Series(booster.get_score(importance_type=t)).sort_values().tail(15)
    a.barh(imp.index, imp.values)
    a.set_title(f"XGBoost {t}")
plt.tight_layout(); plt.show()

# permutation importance on the TEST set (model-agnostic, more trustworthy)
perm = permutation_importance(xgb, Xtest, ytest, n_repeats=10,
                              random_state=42, scoring="roc_auc")
pimp = pd.Series(perm.importances_mean, index=Xtest.columns)
perr = pd.Series(perm.importances_std, index=Xtest.columns)
order = pimp.sort_values().tail(15).index
plt.figure(figsize=(8, 6))
plt.barh(order, pimp[order], xerr=perr[order])
plt.title("Permutation importance (drop in ROC AUC)")
plt.tight_layout(); plt.show()
print(pimp.sort_values(ascending=False).head(15))
