"""part_a_clean.py - audit and clean the raw subscriber export."""
import os

import pandas as pd

MISSING_WORDS = ["", "NA", "null", "None"]


def read_raw(path="data/raw_subscribers.csv"):
    # dtype=str and keep_default_na=False keep placeholders like "NA" visible
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def read_plans(path="data/plans.csv"):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def is_missing(series):
    """True where a value is empty (after trimming) or NA / null / None."""
    return series.str.strip().isin(MISSING_WORDS)


def audit(raw, plans):
    """Return the 14 checks as a list of (check, value), in the required order."""
    exact_dups = int(raw.duplicated().sum())
    no_exact = raw.drop_duplicates()
    key_dups = int(no_exact.duplicated(subset="subscriber_id").sum())

    tenure = pd.to_numeric(raw["tenure_months"].str.strip(), errors="coerce")
    charges = pd.to_numeric(raw["monthly_charges_inr"].str.strip(), errors="coerce")
    total = pd.to_numeric(raw["total_billed_inr"].str.strip(), errors="coerce")

    tenure_bad = (tenure < 1) | (tenure > 72)
    charges_bad = charges <= 0

    # billing mismatch only counts rows whose tenure is in range and charges positive
    eligible = tenure.between(1, 72) & (charges > 0)
    mismatch = eligible & (total != tenure * charges)

    dates = pd.to_datetime(raw["signup_date"].str.strip(), errors="coerce")

    plan_id = raw["plan_id"].str.strip()
    unknown_plan = (plan_id != "") & ~plan_id.isin(set(plans["plan_id"]))

    return [
        ("rows", len(raw)),
        ("exact_duplicate_rows", exact_dups),
        ("key_duplicate_rows_after_exact", key_dups),
        ("missing_tenure_months", int(is_missing(raw["tenure_months"]).sum())),
        ("missing_monthly_charges_inr", int(is_missing(raw["monthly_charges_inr"]).sum())),
        ("missing_support_calls_30d", int(is_missing(raw["support_calls_30d"]).sum())),
        ("missing_plan_id", int(is_missing(raw["plan_id"]).sum())),
        ("contract_distinct_raw", int(raw["contract"].nunique())),
        ("city_distinct_raw", int(raw["city"].nunique())),
        ("tenure_out_of_range", int(tenure_bad.sum())),
        ("monthly_charges_not_positive", int(charges_bad.sum())),
        ("billing_total_mismatch", int(mismatch.sum())),
        ("unparseable_signup_date", int(dates.isna().sum())),
        ("unknown_plan_id", int(unknown_plan.sum())),
    ]


def write_audit(checks, path="outputs/audit_report.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(checks, columns=["check", "value"]).to_csv(path, index=False)


def main():
    raw = read_raw()
    plans = read_plans()
    checks = audit(raw, plans)
    write_audit(checks)
    for name, value in checks:
        print(name, value)


if __name__ == "__main__":
    main()