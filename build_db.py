"""build_db.py - build data/care.db, load the clean files, and prove the rules work."""
import os
import sqlite3

import pandas as pd

DB_PATH = "data/care.db"

# every table: where its file is, which columns go in, and which are numbers
LOAD = {
    "plans": {
        "path": "data/plans.csv",
        "cols": ["plan_id", "plan_name", "line", "monthly_price_inr", "data_cap_gb"],
        "kinds": {"monthly_price_inr": "int", "data_cap_gb": "int"},
    },
    "agents": {
        "path": "data/agents.csv",
        "cols": ["agent_id", "agent_name", "city", "hours_before", "hours_after"],
        "kinds": {"hours_before": "real", "hours_after": "real"},
    },
    "subscribers": {
        "path": "data/clean/subscribers.csv",
        "cols": ["subscriber_id", "name", "phone", "city", "plan_id", "contract",
                 "tenure_months", "monthly_charges_inr", "support_calls_30d",
                 "autopay", "signup_date", "cancellation_reason",
                 "retention_offer_declined", "churned"],
        "kinds": {"tenure_months": "int", "monthly_charges_inr": "real",
                  "support_calls_30d": "int", "retention_offer_declined": "int",
                  "churned": "int"},
    },
    "tickets": {
        "path": "data/clean/tickets.csv",
        "cols": ["ticket_id", "subscriber_id", "created_at", "category", "channel",
                 "priority", "city", "agent_id", "resolution_hours", "text"],
        "kinds": {"resolution_hours": "real"},
    },
    "monthly_usage": {
        "path": "data/clean/monthly_usage.csv",
        "cols": ["subscriber_id", "month", "data_gb"],
        "kinds": {"data_gb": "real"},
    },
}
LOAD_ORDER = ["plans", "agents", "subscribers", "tickets", "monthly_usage"]  # parents first
COUNT_ORDER = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]


def connect(path=DB_PATH):
    """Open the database. Foreign keys only work if this is switched on EVERY time."""
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def convert(value, kind):
    """Turn a text cell from the CSV into the right kind of value. Empty means NULL."""
    if value == "":
        return None
    if kind == "int":
        return int(float(value))
    if kind == "real":
        return float(value)
    return value


def load_table(conn, table):
    spec = LOAD[table]
    cols = spec["cols"]
    df = pd.read_csv(spec["path"], dtype=str, keep_default_na=False)
    rows = []
    for record in df[cols].itertuples(index=False, name=None):
        row = []
        for col, value in zip(cols, record):
            if col == "autopay":
                row.append(1 if value == "Yes" else 0)       # Yes = 1, No = 0
            else:
                row.append(convert(value, spec["kinds"].get(col, "text")))
        rows.append(row)
    marks = ", ".join("?" for _ in cols)
    conn.executemany(
        "INSERT INTO %s (%s) VALUES (%s)" % (table, ", ".join(cols), marks), rows)


def build(db_path=DB_PATH):
    if os.path.exists(db_path):
        os.remove(db_path)                                    # start fresh every time
    conn = connect(db_path)
    with open("schema.sql", encoding="utf-8") as f:
        conn.executescript(f.read())
    for table in LOAD_ORDER:
        load_table(conn, table)
    conn.commit()
    return conn


def table_counts(conn):
    return [(t, conn.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0])
            for t in COUNT_ORDER]


def insert_subscriber(conn, fields):
    cols = ", ".join(fields)
    marks = ", ".join("?" for _ in fields)
    conn.execute("INSERT INTO subscribers (%s) VALUES (%s)" % (cols, marks),
                 list(fields.values()))


def new_subscriber(**changes):
    """A valid test subscriber; each test then breaks exactly one rule."""
    fields = {
        "subscriber_id": "S9000", "name": "Test Person", "phone": "0000000000",
        "city": "Pune", "plan_id": "P01", "contract": "month-to-month",
        "tenure_months": 12, "monthly_charges_inr": 299.0, "support_calls_30d": 1,
        "autopay": 1, "retention_offer_declined": 0, "churned": 0,
    }
    fields.update(changes)
    return fields


def run_constraint_tests(conn):
    """Try 5 bad inserts and 1 default test. Every insert is rolled back."""
    existing_phone = conn.execute(
        "SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'").fetchone()[0]

    bad_inserts = [
        ("fk_unknown_plan", lambda: insert_subscriber(
            conn, new_subscriber(subscriber_id="S9001", phone="0000000001", plan_id="P99"))),
        ("pk_duplicate", lambda: insert_subscriber(
            conn, new_subscriber(subscriber_id="S0001", phone="0000000002"))),
        ("unique_phone", lambda: insert_subscriber(
            conn, new_subscriber(subscriber_id="S9002", phone=existing_phone))),
        ("not_null_name", lambda: insert_subscriber(
            conn, new_subscriber(subscriber_id="S9003", phone="0000000003", name=None))),
        ("fk_unknown_subscriber", lambda: conn.execute(
            "INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, "
            "priority, city, agent_id, resolution_hours, text) "
            "VALUES ('T9999', 'S9999', '2026-06-01 10:00:00', 'billing', 'app', 'Low', "
            "'Pune', 'A01', NULL, 'test')")),
    ]

    results = []
    for name, action in bad_inserts:
        try:
            action()
            results.append({"test": name, "raised": False, "message": "no error"})
        except sqlite3.IntegrityError as err:
            results.append({"test": name, "raised": True, "message": str(err)})
        finally:
            conn.rollback()                                   # undo the test insert

    # sixth test: leave out country and support_calls_30d, read back the defaults
    fields = new_subscriber(subscriber_id="S9004", phone="0000000004")
    fields.pop("support_calls_30d")
    insert_subscriber(conn, fields)
    country, calls = conn.execute(
        "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9004'"
    ).fetchone()
    conn.rollback()
    results.append({"test": "defaults", "raised": False,
                    "message": "country=%s;support_calls_30d=%s" % (country, calls)})
    return results


def main():
    conn = build()
    os.makedirs("outputs", exist_ok=True)

    counts = table_counts(conn)
    pd.DataFrame(counts, columns=["table", "rows"]).to_csv("outputs/db_counts.csv", index=False)
    print(counts)

    results = run_constraint_tests(conn)
    pd.DataFrame(results, columns=["test", "raised", "message"]).to_csv(
        "outputs/constraint_tests.csv", index=False)
    for r in results:
        print(r["test"], r["raised"], r["message"])

    print("counts unchanged after the tests:", table_counts(conn) == counts)
    conn.close()


if __name__ == "__main__":
    main()