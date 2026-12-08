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
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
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

# ---------- Task 4: handle the imbalance three ways ----------

def task4_imbalance(d):
    # fit the gap-filler and the scaler on training rows only
    imputer = SimpleImputer(strategy="median").fit(d.X_train)
    scaler = StandardScaler().fit(imputer.transform(d.X_train))
    train = scaler.transform(imputer.transform(d.X_train))
    test = scaler.transform(imputer.transform(d.X_test))

    smote_x, smote_y = SMOTE(random_state=42).fit_resample(train, d.y_train)   # training rows only

    plans = [
        ("none", LogisticRegression(max_iter=1000, random_state=42), train, d.y_train),
        ("class_weight_balanced",
         LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced"),
         train, d.y_train),
        ("smote", LogisticRegression(max_iter=1000, random_state=42), smote_x, smote_y),
    ]
    rows = []
    for name, model, X_fit, y_fit in plans:
        model.fit(X_fit, y_fit)
        predicted = model.predict(test)                         # default 0.5 cut-off
        probability = model.predict_proba(test)[:, 1]
        rows.append({
            "strategy": name,
            "accuracy": accuracy_score(d.y_test, predicted),
            "precision": precision_score(d.y_test, predicted),
            "recall": recall_score(d.y_test, predicted),
            "f1": f1_score(d.y_test, predicted),
            "roc_auc": roc_auc_score(d.y_test, probability),
        })
    table = pd.DataFrame(rows).round(4)
    table.to_csv("outputs/imbalance_comparison.csv", index=False)

    baseline = load_json("outputs/split_and_baseline.json")
    baseline["smote_train_rows"] = int(len(smote_y))
    baseline["smote_train_churners"] = int(smote_y.sum())
    save_json(baseline, "outputs/split_and_baseline.json")
    return table, baseline


# ---------- Task 5: choose the threshold by money ----------

CONTACT_COST = 500          # INR per contacted subscriber
RETAIN_RATE = 0.35          # share of contacted churners we keep
RETAIN_VALUE = 4800         # INR per retained subscriber
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(13)]     # 0.10, 0.15, ..., 0.70


def net_value(tp, fp, contact_cost=CONTACT_COST):
    return tp * RETAIN_RATE * RETAIN_VALUE - (tp + fp) * contact_cost


def task5_threshold(d):
    model = make_lr().fit(d.X_train, d.y_train)                 # the plain logistic regression
    probability = model.predict_proba(d.X_test)[:, 1]
    actual = d.y_test.to_numpy()

    rows = []
    for t in THRESHOLDS:
        contacted = probability >= t                            # contacted when probability >= threshold
        tp = int((contacted & (actual == 1)).sum())
        fp = int((contacted & (actual == 0)).sum())
        fn = int((~contacted & (actual == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"threshold": t, "tp": tp, "fp": fp, "fn": fn,
                     "precision": precision, "recall": recall, "f1": f1,
                     "net_value_inr": round(net_value(tp, fp), 2)})
    table = pd.DataFrame(rows)

    best = table["net_value_inr"].idxmax()                      # best money
    f1_best = table["f1"].round(6).idxmax()                     # best F1 (a tie takes the lower threshold)
    chosen = {
        "threshold": float(table.loc[best, "threshold"]),
        "net_value_inr": float(table.loc[best, "net_value_inr"]),
        "f1_optimal_threshold": float(table.loc[f1_best, "threshold"]),
        "net_value_at_f1_optimal_inr": float(table.loc[f1_best, "net_value_inr"]),
    }
    save_json(chosen, "outputs/chosen_threshold.json")
    table.round({"precision": 4, "recall": 4, "f1": 4}).to_csv(
        "outputs/threshold_table.csv", index=False)

    # what if a contact cost INR 1,000 (printed only, used in README answer D-4)
    doubled = [net_value(tp, fp, 1000) for tp, fp in zip(table["tp"], table["fp"])]
    top = int(np.argmax(doubled))
    doubled_best = {"threshold": THRESHOLDS[top], "net_value_inr": round(doubled[top], 2)}
    return table, chosen, doubled_best

# ---------- Task 6: read the model and score everyone ----------

def task6_score_everyone(d, threshold):
    # coefficients of the logistic regression fitted on the training rows
    model = make_lr().fit(d.X_train, d.y_train)
    coefficients = pd.DataFrame({
        "feature": d.X.columns,
        "coefficient": model[-1].coef_[0],
    }).round(4)
    coefficients.to_csv("outputs/lr_coefficients.csv", index=False)

    # out-of-fold probabilities for all 2,388 subscribers
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    oof = cross_val_predict(make_lr(), d.X, d.y, cv=cv, method="predict_proba")[:, 1]
    probability = np.round(oof, 4)
    band = np.where(probability >= threshold, "High",
                    np.where(probability >= threshold / 2, "Medium", "Low"))
    scores = pd.DataFrame({
        "subscriber_id": d.df["subscriber_id"],
        "churn_probability": probability,
        "risk_band": band,
    })
    scores.to_csv("outputs/churn_scores.csv", index=False)

    bands = ["High", "Medium", "Low"]
    actual = d.y.to_numpy()
    summary = {
        "oof_roc_auc": round(float(roc_auc_score(d.y, probability)), 4),
        "threshold": threshold,
        "rows_per_band": {b: int((band == b).sum()) for b in bands},
        "churn_rate_per_band": {b: round(float(actual[band == b].mean()), 4) for b in bands},
    }
    save_json(summary, "outputs/churn_scores_summary.json")
    return coefficients, summary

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
    imbalance, baseline = task4_imbalance(d)
    print("\n-- imbalance comparison --")
    print(imbalance.to_string(index=False))
    print("smote rows:", baseline["smote_train_rows"], "| smote churners:", baseline["smote_train_churners"])

    table, chosen, doubled_best = task5_threshold(d)
    print("\n-- threshold table --")
    print(table.round(4).to_string(index=False))
    print("chosen:", chosen)
    print("contact cost doubled:", doubled_best)
    coefficients, summary = task6_score_everyone(d, chosen["threshold"])
    print("\n-- lr coefficients --")
    print(coefficients.to_string(index=False))
    print("\n-- churn scores summary --")
    print(summary)

if __name__ == "__main__":
    main()