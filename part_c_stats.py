"""part_c_stats.py - descriptive statistics, sampling, hypothesis tests and intervals.

Closed tickets = rows of data/clean/tickets.csv with a non-empty resolution_hours.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

METRO = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
ALPHA = 0.05


def load_closed(path="data/clean/tickets.csv"):
    tickets = pd.read_csv(path)
    return tickets[tickets["resolution_hours"].notna()].reset_index(drop=True)


def write_csv(rows, columns, path):
    os.makedirs("outputs", exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


# ---------- Task 1: describe and flag outliers ----------

def task1(df):
    hours = df["resolution_hours"]
    descriptives = [
        ("n", len(hours)),
        ("mean", hours.mean()),
        ("median", hours.median()),
        ("std_sample", hours.std(ddof=1)),
        ("std_population", hours.std(ddof=0)),
        ("skew", hours.skew()),
        ("q1", hours.quantile(0.25)),
        ("q3", hours.quantile(0.75)),
    ]
    write_csv(descriptives, ["metric", "value"], "outputs/descriptives.csv")

    q1, q3 = hours.quantile(0.25), hours.quantile(0.75)
    iqr = q3 - q1
    rows = [("IQR", k, int((hours > q3 + k * iqr).sum())) for k in (1.0, 1.5, 3.0)]
    z = (hours - hours.mean()) / hours.std(ddof=0)       # population standard deviation
    rows.append(("z-score", 3, int((z.abs() > 3).sum())))
    write_csv(rows, ["method", "parameter", "count"], "outputs/outliers.csv")
    return descriptives, rows


# ---------- Task 2: sampling and the central limit theorem ----------

def task2(df):
    pop_mean = df["resolution_hours"].mean()
    pop_share = df["city"].value_counts(normalize=True)

    samples = [
        ("srs", df.sample(400, random_state=7)),
        ("stratified", df.groupby("city", group_keys=False).sample(frac=400 / len(df), random_state=7)),
        ("convenience", df.sort_values(["city", "ticket_id"]).head(400)),
    ]
    rows = []
    for name, sample in samples:
        share = sample["city"].value_counts(normalize=True).reindex(pop_share.index, fill_value=0)
        rows.append({
            "method": name,
            "n": len(sample),
            "mean_error": abs(sample["resolution_hours"].mean() - pop_mean),
            "city_tvd": 0.5 * (share - pop_share).abs().sum(),
        })
    write_csv([list(r.values()) for r in rows], ["method", "n", "mean_error", "city_tvd"],
              "outputs/sampling.csv")

    values = df["resolution_hours"].to_numpy()
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    theoretical = values.std(ddof=0) / np.sqrt(50)
    clt = {
        "empirical_sd_of_means": float(means.std(ddof=1)),
        "theoretical_se": float(theoretical),
        "ratio": float(means.std(ddof=1) / theoretical),
        "skew_of_means": float(pd.Series(means).skew()),
        "skew_of_population": float(pd.Series(values).skew()),
    }
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt, f, indent=2)
    return rows, clt


# ---------- Task 3: five hypothesis tests ----------

def decision(p):
    return "reject_H0" if p < ALPHA else "fail_to_reject_H0"


def task3(df):
    hours = df["resolution_hours"]
    rows = []

    # T1: one-sample t-test, H0: mean = 24 hours
    n = len(hours)
    t1 = (hours.mean() - 24) / (hours.std(ddof=1) / np.sqrt(n))
    p1 = 2 * stats.t.sf(abs(t1), n - 1)
    rows.append(("T1", "one-sample t: mean resolution time = 24 hours", t1, n - 1, p1))

    # T2: weekday vs weekend, Welch standard error with n1 + n2 - 2 degrees of freedom
    day = pd.to_datetime(df["created_at"]).dt.day_of_week
    weekday = hours[day < 5]
    weekend = hours[day >= 5]
    n1, n2 = len(weekday), len(weekend)
    t2 = (weekday.mean() - weekend.mean()) / np.sqrt(
        weekday.var(ddof=1) / n1 + weekend.var(ddof=1) / n2)
    df2 = n1 + n2 - 2
    p2 = 2 * stats.t.sf(abs(t2), df2)
    rows.append(("T2", "two-sample t: weekday vs weekend mean resolution time", t2, df2, p2))

    # T3: paired t-test on the 30 agents, H0: mean difference = 0
    agents = pd.read_csv("data/agents.csv")
    d = agents["hours_before"] - agents["hours_after"]
    t3 = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    p3 = 2 * stats.t.sf(abs(t3), len(d) - 1)
    rows.append(("T3", "paired t: hours_before - hours_after for the agents", t3, len(d) - 1, p3))

    # T4: one-way ANOVA across the four metro cities
    groups = [hours[df["city"] == c] for c in METRO]
    f_stat, p4 = stats.f_oneway(*groups)
    rows.append(("T4", "one-way ANOVA: equal mean resolution time in the four metro cities",
                 f_stat, len(METRO) - 1, p4))

    # T5: chi-square test of independence, city against channel
    metro = df[df["city"].isin(METRO)]
    table = pd.crosstab(metro["city"], metro["channel"])
    chi2, p5, dof, _ = stats.chi2_contingency(table)
    rows.append(("T5", "chi-square: channel mix does not depend on city", chi2, dof, p5))

    out = [(tid, desc, round(float(stat), 4), int(dof_), float(p), decision(p))
           for tid, desc, stat, dof_, p in rows]
    write_csv(out, ["test_id", "description", "statistic", "df", "p_value", "decision"],
              "outputs/hypothesis_tests.csv")
    return out


# ---------- Task 4: intervals and error rates ----------

def task4(df):
    rows = []
    for city in METRO:
        x = df.loc[df["city"] == city, "resolution_hours"]
        n = len(x)
        se = x.std(ddof=1) / np.sqrt(n)
        t_crit = stats.t.ppf(0.975, n - 1)
        rows.append((city, n, x.mean(), x.mean() - t_crit * se, x.mean() + t_crit * se))
    write_csv(rows, ["city", "n", "mean", "ci_low", "ci_high"], "outputs/confidence_intervals.csv")

    values = df["resolution_hours"].to_numpy()
    rates = []
    for true_mean, size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        shifted = values - values.mean() + true_mean          # population with the chosen mean
        rng = np.random.default_rng(42)                       # fresh for each scenario
        draws = rng.choice(shifted, size=(2000, size), replace=True)
        t = (draws.mean(axis=1) - 24) / (draws.std(axis=1, ddof=1) / np.sqrt(size))
        t_crit = stats.t.ppf(0.975, size - 1)
        rates.append((true_mean, size, float((np.abs(t) > t_crit).mean())))
    write_csv(rates, ["true_mean", "sample_size", "rejection_rate"], "outputs/error_rates.csv")
    return rows, rates


def main():
    df = load_closed()
    print("closed tickets:", len(df))

    descriptives, outliers = task1(df)
    print("\n-- descriptives --")
    for metric, value in descriptives:
        print(metric, round(float(value), 4))
    print("\n-- outliers --")
    for method, parameter, count in outliers:
        print(method, parameter, count)

    sampling, clt = task2(df)
    print("\n-- sampling --")
    for r in sampling:
        print(r["method"], r["n"], round(r["mean_error"], 3), round(r["city_tvd"], 3))
    print("\n-- clt --")
    for key, value in clt.items():
        print(key, round(value, 4))

    print("\n-- hypothesis tests --")
    for tid, desc, stat, dof, p, dec in task3(df):
        print(tid, stat, dof, "%.3g" % p, dec)

    intervals, rates = task4(df)
    print("\n-- confidence intervals --")
    for city, n, mean, low, high in intervals:
        print(city, n, round(mean, 2), round(low, 2), round(high, 2))
    print("\n-- error rates --")
    for true_mean, size, rate in rates:
        print(true_mean, size, round(rate, 4))


if __name__ == "__main__":
    main()