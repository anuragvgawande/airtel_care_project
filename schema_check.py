"""schema_check.py - check every subscriber record against a schema."""
from collections import Counter

import pandas as pd

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING = {"", "NA", "null", "None"}


def safe_int(value):
    """Turn text into a whole number, or return None if it cannot be done."""
    try:
        return int(str(value).strip())
    except (ValueError, TypeError):
        return None


def safe_float(value):
    """Turn text into a decimal number, or return None if it cannot be done."""
    try:
        return float(str(value).strip())
    except (ValueError, TypeError):
        return None


def validate_record(record, schema):
    """Return a list of (field, rule) pairs for every rule the record breaks."""
    problems = []
    for field, rules in schema.items():
        value = record.get(field)
        text = "" if value is None else str(value)

        if text.strip() in MISSING:            # 1. required
            if rules.get("required"):
                problems.append((field, "required"))
            continue

        if rules["type"] == "int":             # 2. type
            number = safe_int(text)
        elif rules["type"] == "float":
            number = safe_float(text)
        else:
            number = text
        if number is None:
            problems.append((field, "type"))
            continue

        if "min" in rules and number < rules["min"]:        # 3. min, max, allowed
            problems.append((field, "min"))
        if "max" in rules and number > rules["max"]:
            problems.append((field, "max"))
        if "allowed" in rules and text not in rules["allowed"]:  # no trimming here!
            problems.append((field, "allowed"))
    return problems


def summarise(records, schema, stage):
    """Count violations per (field, rule) for one stage ('raw' or 'clean')."""
    counts = Counter()
    rows_with_problem = 0
    for record in records:
        problems = validate_record(record, schema)
        if problems:
            rows_with_problem += 1
        counts.update(problems)
    rows = [
        {"stage": stage, "field": f, "rule": r, "violations": n}
        for (f, r), n in sorted(counts.items())
    ]
    rows.append({"stage": stage, "field": "ALL",
                 "rule": "rows_with_any_violation", "violations": rows_with_problem})
    return rows


def write_validation_report(raw_records, clean_records, schema=SCHEMA,
                            path="outputs/validation_report.csv"):
    """Write the report for both stages. We call this at the end of the cleaning."""
    import os
    rows = summarise(raw_records, schema, "raw") + summarise(clean_records, schema, "clean")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows, columns=["stage", "field", "rule", "violations"]).to_csv(path, index=False)


def main():
    raw = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    for row in summarise(raw.to_dict("records"), SCHEMA, "raw"):
        print(row["field"], row["rule"], row["violations"])


if __name__ == "__main__":
    main()