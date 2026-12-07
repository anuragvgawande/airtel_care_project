"""part_d_model.py - churn model, leakage check and outreach threshold.

Every random choice uses 42. The feature file is read in its file order (never sorted
or shuffled), because the reference numbers hold only for this seed, split and order.
"""
import json
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
           "tickets_90d", "avg_resolution_hours", "high_priority_tickets",
           "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]


def save_json(data, path):
    os.makedirs("outputs", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def make_model(model):
    """The pipeline: fill gaps with the median, scale, then the model (fitted on training rows only)."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def make_lr():
    return make_model(LogisticRegression(max_iter=1000, random_state=42))


def prepare():
    """Read the feature table, fill counts, encode text columns, split 80/20."""
    df = pd.read_csv("outputs/subscriber_features.csv")          # file order, no sorting
    df["tickets_90d"] = df["tickets_90d"].fillna(0)               # empty count = no ticket
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

    X = pd.get_dummies(df[NUMERIC + CATEGORICAL], columns=CATEGORICAL,
                       drop_first=True).astype(float)             # 12 numeric columns
    y = df["churned"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    return SimpleNamespace(df=df, X=X, y=y, X_train=X_train, X_test=X_test,
                           y_train=y_train, y_test=y_test)


# ---------- Task 1: split and baseline ----------

def task1_split_and_baseline(d):
    lazy_prediction = np.zeros(len(d.y_test), dtype=int)           # "nobody churns"
    caught = int(((lazy_prediction == 1) & (d.y_test.to_numpy() == 1)).sum())
    result = {
        "train_rows": int(len(d.y_train)),
        "test_rows": int(len(d.y_test)),
        "train_churners": int(d.y_train.sum()),
        "test_churners": int(d.y_test.sum()),
        "lazy_accuracy": round(float((lazy_prediction == d.y_test.to_numpy()).mean()), 4),
        "lazy_recall": caught / int(d.y_test.sum()),
    }
    save_json(result, "outputs/split_and_baseline.json")
    return result


# ---------- Task 2: hunt for leakage ----------

def task2_leakage(d):
    df = d.df
    clues = df[NUMERIC].copy()
    clues["avg_resolution_hours"] = clues["avg_resolution_hours"].fillna(
        clues["avg_resolution_hours"].median())
    clues["retention_offer_declined"] = df["retention_offer_declined"]
    clues["cancellation_reason"] = df["cancellation_reason"].notna().astype(int)  # 1 = not empty

    scan = []
    for name in clues.columns:
        a = roc_auc_score(d.y, clues[name])
        auc = max(a, 1 - a)                                        # direction-free
        scan.append((name, round(float(auc), 4), bool(auc >= 0.90)))
    scan = pd.DataFrame(scan, columns=["feature", "single_feature_auc", "flagged"])
    scan.to_csv("outputs/leakage_scan.csv", index=False)

    # logistic regression twice: clean features, then clean features plus the two leaks
    with_leaks = d.X.copy()
    with_leaks["retention_offer_declined"] = df["retention_offer_declined"].astype(float)
    with_leaks["cancellation_reason_given"] = df["cancellation_reason"].notna().astype(float)

    rows = []
    for variant, X_all in [("clean", d.X), ("with_leaks", with_leaks)]:
        model = make_lr().fit(X_all.loc[d.X_train.index], d.y_train)
        test_auc = roc_auc_score(d.y_test, model.predict_proba(X_all.loc[d.X_test.index])[:, 1])
        coef = pd.Series(model[-1].coef_[0], index=X_all.columns).abs()
        largest = coef.max()
        others = coef.drop(coef.idxmax()).median()
        rows.append((variant, round(float(test_auc), 4), round(float(largest), 4),
                     round(float(others), 4)))
    comparison = pd.DataFrame(rows, columns=["variant", "test_auc", "largest_abs_coefficient",
                                             "median_abs_other_coefficients"])
    comparison.to_csv("outputs/leakage_model_comparison.csv", index=False)
    return scan, comparison


def main():
    d = prepare()
    print("encoded columns:", len(d.X.columns), list(d.X.columns))

    print("\n-- split and baseline --")
    print(task1_split_and_baseline(d))

    scan, comparison = task2_leakage(d)
    print("\n-- leakage scan --")
    print(scan.to_string(index=False))
    print("\n-- leakage model comparison --")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()