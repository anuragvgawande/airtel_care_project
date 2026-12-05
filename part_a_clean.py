"""part_a_clean.py - audit and clean the raw subscriber export."""
import hashlib
import json
import os

import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import SCHEMA, summarise, write_validation_report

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


CLEAN_COLUMNS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract",
    "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
    "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
    "tenure_months_imputed", "monthly_charges_inr_imputed",
    "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid",
]


def trim_all(df):
    """Step i: trim every column and collapse repeated inner spaces."""
    out = df.copy()
    for col in out.columns:
        out[col] = out[col].str.strip().str.replace(r"\s+", " ", regex=True)
    return out


def mark_missing(df):
    """Step ii: '', NA, null, None become missing (except cancellation_reason)."""
    out = df.copy()
    for col in out.columns:
        if col != "cancellation_reason":
            out[col] = out[col].mask(out[col].isin(MISSING_WORDS))
    return out


def normalise_text(df):
    """Step iii: tidy name, phone, contract and city."""
    out = df.copy()
    out["name"] = out["name"].str.title()
    out["phone"] = out["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    out["contract"] = (
        out["contract"].str.lower()
        .str.replace(" ", "-", regex=False)
        .str.replace("mnth-to-month", "month-to-month", regex=False)
    )
    out["city"] = out["city"].str.title()
    return out


def remove_duplicates(df):
    """Step iv: drop exact copies, then keep the latest row per subscriber_id."""
    out = df.copy()
    n0 = len(out)
    out = out.drop_duplicates()                       # keeps the first copy
    exact = n0 - len(out)

    out = out.reset_index(drop=True)
    out["_pos"] = range(len(out))                     # position in the file
    out["_updated"] = pd.to_datetime(out["last_updated"], errors="coerce")
    out = out.sort_values(["subscriber_id", "_updated", "_pos"], na_position="first")
    n1 = len(out)
    out = out.drop_duplicates(subset="subscriber_id", keep="last")  # latest, then later in file
    stale = n1 - len(out)
    out = out.sort_values("_pos").drop(columns=["_pos", "_updated"]).reset_index(drop=True)
    return out, exact, stale


def reject_bad_plans(df, plans):
    """Step v: reject rows whose plan_id is missing or not in plans.csv."""
    valid = set(plans["plan_id"])
    missing = df["plan_id"].isna()
    unknown = ~missing & ~df["plan_id"].isin(valid)
    rejected = [
        {"entity": "subscriber", "record_id": sid, "reason": "missing_plan_id"}
        for sid in df.loc[missing, "subscriber_id"]
    ]
    rejected += [
        {"entity": "subscriber", "record_id": sid, "reason": "unknown_plan_id"}
        for sid in df.loc[unknown, "subscriber_id"]
    ]
    return df[~(missing | unknown)].copy(), rejected


def convert_and_impute(df):
    """Steps vi and vii: make numbers, blank out impossible ones, fill with medians."""
    out = df.copy()
    tenure = pd.to_numeric(out["tenure_months"], errors="coerce")
    tenure = tenure.where(tenure.between(1, 72))
    charges = pd.to_numeric(out["monthly_charges_inr"], errors="coerce")
    charges = charges.where(charges > 0)
    calls = pd.to_numeric(out["support_calls_30d"], errors="coerce")

    out["tenure_months_imputed"] = tenure.isna()
    out["monthly_charges_inr_imputed"] = charges.isna()
    out["support_calls_30d_imputed"] = calls.isna()

    plan_median = charges.groupby(out["plan_id"]).transform("median")
    out["tenure_months"] = tenure.fillna(tenure.median())
    out["monthly_charges_inr"] = charges.fillna(plan_median)
    out["support_calls_30d"] = calls.fillna(calls.median())
    return out


def fix_signup_date(df):
    """Step viii: write YYYY-MM-DD; unreadable dates become '' and are flagged."""
    out = df.copy()
    parsed = pd.to_datetime(out["signup_date"], errors="coerce")
    out["signup_date_invalid"] = parsed.isna()
    out["signup_date"] = parsed.dt.strftime("%Y-%m-%d").fillna("")
    return out


def flag_billing_mismatch(df):
    """Step ix: flag total_billed_inr != tenure x charges (never change the total)."""
    out = df.copy()
    total = pd.to_numeric(out["total_billed_inr"], errors="coerce")
    eligible = ~(out["tenure_months_imputed"] | out["monthly_charges_inr_imputed"])
    expected = out["tenure_months"] * out["monthly_charges_inr"]
    out["billing_mismatch"] = eligible & (total != expected)
    return out


def finish_subscribers(df):
    """Step x: whole numbers, sort, and keep the 19 columns in order."""
    out = df.copy()
    for col in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        out[col] = pd.to_numeric(out[col]).astype(int)
    out = out.sort_values("subscriber_id").reset_index(drop=True)
    return out[CLEAN_COLUMNS]


def clean_subscribers(raw, plans):
    """Run steps i to x in order. Returns (clean table, log numbers, rejected rows)."""
    df = trim_all(raw)
    df = mark_missing(df)
    df = normalise_text(df)
    df, exact, stale = remove_duplicates(df)
    df, rejected = reject_bad_plans(df, plans)
    df = convert_and_impute(df)
    df = fix_signup_date(df)
    df = flag_billing_mismatch(df)
    df = finish_subscribers(df)
    info = {
        "exact_duplicates_dropped": exact,
        "stale_key_duplicates_dropped": stale,
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum()),
        "subscribers_out": len(df),
    }
    return df, info, rejected


def write_subscribers(df, path="data/clean/subscribers.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")

TICKET_COLUMNS = [
    "ticket_id", "subscriber_id", "created_at", "category", "channel",
    "priority", "city", "agent_id", "resolution_hours", "text",
]

LOG_KEYS = [
    "exact_duplicates_dropped", "stale_key_duplicates_dropped",
    "rejected_subscribers", "imputed_tenure_months",
    "imputed_monthly_charges_inr", "imputed_support_calls_30d",
    "billing_mismatch_flagged", "signup_date_invalid_flagged",
    "subscribers_out", "tickets_out", "usage_rows_out",
    "rejected_tickets", "rejected_usage_rows",
]


def clean_tickets(clean_subs):
    """Fetch the tickets, drop orphans, parse created_at, order by ticket_id."""
    rows, _ = fetch_all(MockTicketAPI(), sleep=lambda s: None)  # nothing really sleeps
    df = pd.DataFrame(rows)[TICKET_COLUMNS]
    known = set(clean_subs["subscriber_id"])
    orphan = ~df["subscriber_id"].isin(known)
    rejected = [
        {"entity": "ticket", "record_id": tid, "reason": "orphan_subscriber"}
        for tid in df.loc[orphan, "ticket_id"]
    ]
    df = df[~orphan].copy()
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    df = df.sort_values("ticket_id").reset_index(drop=True)
    return df, rejected


def clean_usage(clean_subs, path="data/monthly_usage.csv"):
    """Drop the usage rows of subscribers that are not in the clean table."""
    usage = pd.read_csv(path, dtype=str, keep_default_na=False)
    known = set(clean_subs["subscriber_id"])
    orphan = ~usage["subscriber_id"].isin(known)
    rejected = [
        {"entity": "monthly_usage", "record_id": "%s|%s" % (sid, month),
         "reason": "orphan_subscriber"}
        for sid, month in zip(usage.loc[orphan, "subscriber_id"], usage.loc[orphan, "month"])
    ]
    return usage[~orphan].copy(), rejected


def sha256_of(path):
    """A fingerprint of a file."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def full_run():
    """One complete cleaning run: writes the three clean files."""
    raw = read_raw()
    plans = read_plans()
    subs, info, rejected_subs = clean_subscribers(raw, plans)
    write_subscribers(subs)

    tickets, rejected_tickets = clean_tickets(subs)
    tickets.to_csv("data/clean/tickets.csv", index=False, lineterminator="\n")

    usage, rejected_usage = clean_usage(subs)
    usage.to_csv("data/clean/monthly_usage.csv", index=False, lineterminator="\n")

    info = dict(info)
    info["tickets_out"] = len(tickets)
    info["usage_rows_out"] = len(usage)
    info["rejected_tickets"] = len(rejected_tickets)
    info["rejected_usage_rows"] = len(rejected_usage)
    rejected = rejected_subs + rejected_tickets + rejected_usage
    return info, rejected, tickets, sha256_of("data/clean/subscribers.csv")

def imputation_experiment(subs, path="outputs/imputation_experiment.csv"):
    """Hide 200 known charges, guess them 3 ways, measure the average error in rupees."""
    import random

    # only subscribers whose charge was really there in the raw file
    known = subs[~subs["monthly_charges_inr_imputed"]]
    known = known.sort_values("subscriber_id").reset_index(drop=True)

    rng = random.Random(7)
    hidden_pos = rng.sample(range(len(known)), 200)

    hidden = known.loc[hidden_pos]
    rest = known.drop(index=hidden_pos)

    truth = hidden["monthly_charges_inr"]
    guess_mean = rest["monthly_charges_inr"].mean()
    guess_median = rest["monthly_charges_inr"].median()
    plan_medians = rest.groupby("plan_id")["monthly_charges_inr"].median()
    guess_plan = hidden["plan_id"].map(plan_medians)

    rows = [
        {"strategy": "global_mean", "mae_inr": round(float((truth - guess_mean).abs().mean()), 2)},
        {"strategy": "global_median", "mae_inr": round(float((truth - guess_median).abs().mean()), 2)},
        {"strategy": "plan_median", "mae_inr": round(float((truth - guess_plan).abs().mean()), 2)},
    ]
    result = pd.DataFrame(rows, columns=["strategy", "mae_inr"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    result.to_csv(path, index=False)
    return result

def main():
    raw = read_raw()
    plans = read_plans()
    write_audit(audit(raw, plans))

    info, rejected, tickets, sha1 = full_run()     # run 1
    info, rejected, tickets, sha2 = full_run()     # run 2 (must give the same fingerprint)

    os.makedirs("outputs", exist_ok=True)
    pd.DataFrame(rejected, columns=["entity", "record_id", "reason"]).to_csv(
        "outputs/rejected_rows.csv", index=False)

    log = {key: info[key] for key in LOG_KEYS}
    log["sha256_run1"] = sha1
    log["sha256_run2"] = sha2
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    clean_subs = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    write_validation_report(raw.to_dict("records"), clean_subs.to_dict("records"))
    experiment = imputation_experiment(pd.read_csv("data/clean/subscribers.csv"))
    print(experiment)

    # quick self-checks against the brief
    print({k: v for k, v in log.items() if not k.startswith("sha256")})
    print("hashes equal:", sha1 == sha2)
    print("tickets rows", len(tickets),
          "| empty resolution_hours", int(tickets["resolution_hours"].isna().sum()),
          "| unreadable created_at", int(tickets["created_at"].isna().sum()))
    rej = pd.DataFrame(rejected)
    print(rej.groupby(["entity", "reason"]).size())
    print("rejected_rows total", len(rej))


if __name__ == "__main__":
    main()

