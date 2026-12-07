"""part_d_model.py - churn model, leakage check and outreach threshold.

Every random choice uses 42. The feature file is read in its file order (never sorted
or shuffled), because the reference numbers hold only for this seed, split and order.
"""
import json
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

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

# ---------- Task 3: sixteen models with cross-validation ----------

def sixteen_models():
    """The sixteen models, in the order of the brief."""
    models = {"lr": LogisticRegression(max_iter=1000, random_state=42)}
    for k in (3, 5, 7, 9, 11):
        models["knn_k%d" % k] = KNeighborsClassifier(n_neighbors=k)            # Euclidean
    models["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)
    models["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=42)
    models["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=42)
    models["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4,
                                                     random_state=42)
    for trees in (10, 20, 50, 100):
        models["rf_%d" % trees] = RandomForestClassifier(n_estimators=trees, random_state=42)
    for rate in (0.1, 0.5):
        models["gb_lr%s" % rate] = GradientBoostingClassifier(
            learning_rate=rate, max_depth=3, n_estimators=100, random_state=42)
    return models


def task3_model_comparison(d):
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    rows = []
    for name, model in sixteen_models().items():
        scores = cross_validate(
            make_model(model), d.X_train, d.y_train, cv=cv,
            scoring={"f1": "f1", "auc": "roc_auc", "acc": "accuracy"},
            return_train_score=True)
        auc_mean = scores["test_auc"].mean()
        auc_std = scores["test_auc"].std(ddof=1)                  # sample standard deviation
        rows.append({
            "model": name,
            "cv_f1_mean": scores["test_f1"].mean(),
            "cv_f1_std": scores["test_f1"].std(ddof=1),
            "cv_auc_mean": auc_mean,
            "cv_auc_std": auc_std,
            "cv_auc_low": auc_mean - 2 * auc_std,
            "cv_auc_high": auc_mean + 2 * auc_std,
            "cv_accuracy_mean": scores["test_acc"].mean(),
            "train_accuracy_mean": scores["train_acc"].mean(),
            "fit_seconds_mean": scores["fit_time"].mean(),
        })
    result = pd.DataFrame(rows).round(4)
    result.to_csv("outputs/model_comparison.csv", index=False)
    return result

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
    models = task3_model_comparison(d)
    print("\n-- model comparison --")
    print(models[["model", "cv_f1_mean", "cv_auc_mean", "cv_accuracy_mean", "train_accuracy_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()