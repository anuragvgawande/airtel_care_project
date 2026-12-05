"""part_b_reconcile.py - prove that SQLite, pandas and DuckDB give the same answers.

Rounding note: SQL rounds a half away from zero, while pandas rounds it to the even
digit, so the two engines can differ by exactly 0.01 on an exact half (for example the
q08 row of S1861: SQLite -15.63 against pandas -15.62). Numbers are therefore compared
with abs(a - b) <= 0.01 + 1e-9, so that floating-point error cannot turn a difference
of exactly 0.01 into a failure.
"""
import os
import re
import shutil
import time

import duckdb
import numpy as np
import pandas as pd

from build_db import connect

TOLERANCE = 0.01 + 1e-9

DUCK_Q07 = """
WITH ranked AS (
    SELECT city, subscriber_id, monthly_charges_inr,
           ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id) AS row_num,
           RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
           DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
           AVG(monthly_charges_inr) OVER (PARTITION BY city) AS city_avg
    FROM subs
)
SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk,
       ROUND(city_avg, 2) AS city_avg_charges_inr
FROM ranked
WHERE row_num <= 3
ORDER BY city, row_num
"""

DUCK_Q08 = """
WITH trend AS (
    SELECT subscriber_id, month, data_gb,
           LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month) AS prev_gb,
           AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month
                              ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS avg3_gb
    FROM usage_df
)
SELECT subscriber_id,
       data_gb AS usage_oct_gb,
       prev_gb AS usage_sep_gb,
       ROUND(100.0 * (data_gb - prev_gb) / prev_gb, 2) AS usage_change_pct,
       ROUND(avg3_gb, 2) AS usage_3m_avg_gb
FROM trend
WHERE month = '2026-10'
ORDER BY subscriber_id
"""


def read_queries(path="queries.sql"):
    """Split queries.sql the same way run_queries.py does."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}


# ---------- the same questions, answered with pandas ----------

def pandas_q02(subs, plans):
    merged = plans.merge(subs, on="plan_id", how="inner")
    g = merged.groupby("plan_id").agg(
        subscribers=("subscriber_id", "count"),
        avg_charges_inr=("monthly_charges_inr", "mean"),
        churned=("churned", "sum"),
    ).reset_index()
    g["avg_charges_inr"] = g["avg_charges_inr"].round(2)
    g["churn_rate_pct"] = (100.0 * g["churned"] / g["subscribers"]).round(2)
    return g[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]]


def pandas_q03(subs, plans):
    merged = plans.merge(subs[["subscriber_id", "plan_id"]], on="plan_id", how="left")
    g = merged.groupby(["plan_id", "plan_name"])["subscriber_id"].count()
    return g.reset_index(name="subscribers").sort_values("plan_id").reset_index(drop=True)


def pandas_q05(tickets):
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])


def pandas_q07(subs):
    d = subs[["city", "subscriber_id", "monthly_charges_inr"]].copy()
    d = d.sort_values(["city", "monthly_charges_inr", "subscriber_id"],
                      ascending=[True, False, True])
    by_city = d.groupby("city")["monthly_charges_inr"]
    d["row_num"] = d.groupby("city").cumcount() + 1
    d["rnk"] = by_city.rank(method="min", ascending=False).astype(int)
    d["dense_rnk"] = by_city.rank(method="dense", ascending=False).astype(int)
    d["city_avg_charges_inr"] = by_city.transform("mean").round(2)
    d = d[d["row_num"] <= 3]
    return d.reset_index(drop=True)


def pandas_q08(usage):
    u = usage.sort_values(["subscriber_id", "month"]).copy()
    by_sub = u.groupby("subscriber_id")["data_gb"]
    u["prev"] = by_sub.shift(1)
    u["avg3"] = by_sub.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    last = u[u["month"] == "2026-10"]
    return pd.DataFrame({
        "subscriber_id": last["subscriber_id"],
        "usage_oct_gb": last["data_gb"],
        "usage_sep_gb": last["prev"],
        "usage_change_pct": (100.0 * (last["data_gb"] - last["prev"]) / last["prev"]).round(2),
        "usage_3m_avg_gb": last["avg3"].round(2),
    }).sort_values("subscriber_id").reset_index(drop=True)


# ---------- DuckDB ----------

def duckdb_q07(subs):
    duckdb.register("subs", subs)
    return duckdb.sql(DUCK_Q07).df()


def duckdb_q08(usage):
    duckdb.register("usage_df", usage)
    return duckdb.sql(DUCK_Q08).df()


# ---------- comparing two result tables ----------

def frames_match(a, b):
    if len(a) != len(b) or list(a.columns) != list(b.columns):
        return False
    for col in a.columns:
        if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
            x = a[col].to_numpy(dtype=float)
            y = b[col].to_numpy(dtype=float)
            if not np.allclose(x, y, atol=TOLERANCE, rtol=0, equal_nan=True):
                return False
        elif a[col].astype(str).tolist() != b[col].astype(str).tolist():
            return False
    return True


def timed(function):
    start = time.perf_counter()
    result = function()
    return result, round(time.perf_counter() - start, 4)


def main():
    conn = connect()                      # foreign keys ON, as everywhere
    subs = pd.read_sql_query("SELECT * FROM subscribers", conn)
    plans = pd.read_sql_query("SELECT * FROM plans", conn)
    tickets = pd.read_sql_query("SELECT * FROM tickets", conn)
    usage = pd.read_sql_query("SELECT * FROM monthly_usage", conn)
    queries = read_queries()
    sql = {key: pd.read_csv("outputs/sql_%s.csv" % name) for key, name in [
        ("q02", "q02_plan_summary"), ("q03", "q03_plan_leftjoin"),
        ("q05", "q05_set_operations"), ("q07", "q07_top_per_city"),
        ("q08", "q08_usage_trend")]}

    checks = [
        ("q02", "pandas", pandas_q02(subs, plans)),
        ("q03", "pandas", pandas_q03(subs, plans)),
        ("q05", "pandas", pandas_q05(tickets)),
        ("q07", "pandas", pandas_q07(subs)),
        ("q08", "pandas", pandas_q08(usage)),
        ("q07", "duckdb", duckdb_q07(subs)),
    ]
    rows = []
    for query, engine, other in checks:
        rows.append({
            "query": query, "engine": engine,
            "rows_sql": len(sql[query]), "rows_other": len(other),
            "match": frames_match(sql[query], other),
        })
    os.makedirs("outputs", exist_ok=True)
    result = pd.DataFrame(rows, columns=["query", "engine", "rows_sql", "rows_other", "match"])
    result.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)
    print(result.to_string(index=False))

    # the q01 filter without LIMIT / OFFSET
    unpaged_sql = re.sub(r"\s*LIMIT\s+\d+\s+OFFSET\s+\d+\s*$", "", queries["q01_filter"],
                         flags=re.I)
    n_unpaged = len(pd.read_sql_query(unpaged_sql, conn))
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write("%d\n" % n_unpaged)
    print("q01 without LIMIT/OFFSET:", n_unpaged, "rows")

    # how long each engine takes (informational only)
    timing = []
    jobs = [
        ("sqlite", "q07", lambda: pd.read_sql_query(queries["q07_top_per_city"], conn)),
        ("pandas", "q07", lambda: pandas_q07(subs)),
        ("duckdb", "q07", lambda: duckdb_q07(subs)),
        ("sqlite", "q08", lambda: pd.read_sql_query(queries["q08_usage_trend"], conn)),
        ("pandas", "q08", lambda: pandas_q08(usage)),
        ("duckdb", "q08", lambda: duckdb_q08(usage)),
    ]
    for engine, query, job in jobs:
        _, seconds = timed(job)
        timing.append({"engine": engine, "query": query, "seconds": seconds})
    speed = pd.DataFrame(timing, columns=["engine", "query", "seconds"])
    speed.to_csv("outputs/engine_comparison.csv", index=False)
    print(speed.to_string(index=False))

    # the feature table that Part D will read
    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")
    conn.close()


if __name__ == "__main__":
    main()