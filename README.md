# Airtel Care and Retention Capstone

Python, SQL and statistics project on a synthetic telecom dataset (the data is made by `generate_data.py`).

## How to run

Run these commands in order from the project folder (Windows, Command Prompt).

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python generate_data.py
python part_a_ingest.py
python part_a_clean.py
python build_db.py
python run_queries.py
python part_b_reconcile.py
```

On Mac or Linux, replace the second command with `source .venv/bin/activate`.

What each command does:

- `python generate_data.py` creates the raw data in `data/`.
- `python part_a_ingest.py` fetches all tickets and writes `outputs/ingest_report.json`.
- `python part_a_clean.py` audits and cleans the data, then writes `outputs/audit_report.csv`, `outputs/validation_report.csv`, `outputs/rejected_rows.csv`, `outputs/clean_log.json`, `outputs/imputation_experiment.csv` and the three clean files in `data/clean/`.
- `python build_db.py` builds `data/care.db`, loads the clean files, and writes `outputs/db_counts.csv` and `outputs/constraint_tests.csv`.
- `python run_queries.py` runs the nine queries in `queries.sql` and writes `outputs/sql_<name>.csv`.
- `python part_b_reconcile.py` checks SQLite against pandas and DuckDB, writes the reconciliation and timing files, and copies the q09 result to `outputs/subscriber_features.csv`.

## Part A answers

### A-1

If left unfixed, three main data issues will cause the biggest problems for our churn prediction model. First, duplicates: `exact_duplicate_rows` is 30 and `key_duplicate_rows_after_exact` is 20, so 50 extra rows repeat the same customers. This counts their churn results twice and risks putting the same subscriber in both the training and test sets, making the model look more accurate than it really is. Second, tenure: `missing_tenure_months` is 90 and `tenure_out_of_range` is 6 (such as 999, -4, and 480 months), meaning 96 values for a core feature are blank or impossible. Third, charges: `missing_monthly_charges_inr` is 60 and `monthly_charges_not_positive` is 8, so 68 prices are missing or invalid, and `billing_total_mismatch` is 90, meaning 90 total bills do not match tenure multiplied by monthly charges, which makes the financial data unreliable.

### A-2. Trade-off

I filled `monthly_charges_inr` using the median charge of each matching `plan_id` (`plan_median`, which gave a mean absolute error of INR 50.25 in testing). Using the global mean (INR 194.38) or global median (INR 187.15) would have been off by roughly INR 144 and INR 137 more per customer, because every plan has its own price tier and one overall average ignores that difference. However, the rejected global median choice would be better if a plan only had a few subscribers or if `plan_id` itself had unreliable data, since calculating a median from very few rows is unstable and the overall median would be the safer option.

## Part B answers

### B-1. Trade-off

For a nightly job on 100 million rows I would use **DuckDB** for q07 and q08.

My test was very small (2,388 subscribers and 14,328 usage rows). The measured seconds were:

| Query | SQLite | pandas | DuckDB |
|---|---|---|---|
| q07 | X.XXXX s | X.XXXX s | X.XXXX s |
| q08 | X.XXXX s | X.XXXX s | X.XXXX s |

These times are tiny and change a little every time I run the script, so I do not treat them as proof that one tool is faster. My choice comes mostly from how the tools work:

- **pandas** keeps the whole table in the computer's memory, so 100 million rows may simply not fit on a normal machine.
- **SQLite** is a good small database, but it reads row by row and uses one processor core for a query, so a big ranking or moving-average job would be slow.
- **DuckDB** is made for this kind of analysis. It reads column by column, uses all processor cores, can work on data bigger than memory, and understands the same SQL I already wrote. It gave the same q07 answer as SQLite in my check.

For q05, `UNION ALL` gave 1,501 and `UNION` gave 1,261. The difference is 240, which is the `n_intersect` number: 240 subscribers raised both a billing ticket and a router ticket.

- `UNION ALL` counts those 240 people twice, once from each list.
- `UNION` counts each person once, so 1,501 = 1,261 + 240.
- Use `UNION` when I want to count different people, for example how many subscribers the care team should phone about billing or router problems.
- Use `UNION ALL` when I want to keep every row, for example when stacking two monthly tables or counting all tickets, or when I know the lists do not overlap, because it is faster: it does not have to look for repeats.

### B-2

- **fk_unknown_plan:** someone tried to add a subscriber on plan P99, which does not exist. Without the rule, joins to the plans table would quietly lose that subscriber, so plan totals and churn rates would be wrong.
- **pk_duplicate:** someone tried to add a second subscriber with the ID S0001. Without the rule, one person would be counted twice, and their tickets would be repeated in every join.
- **unique_phone:** someone tried to give a new subscriber a phone number that is already used. Without the rule, one person could have two accounts, and a call or message could reach the wrong customer.
- **not_null_name:** someone tried to add a subscriber with no name. Without the rule, the care team would see blank names, and filters such as names starting with A would skip that row without any warning.
- **fk_unknown_subscriber:** someone tried to add a ticket for subscriber S9999, who does not exist. Without the rule, ticket counts and resolution averages would include tickets that belong to nobody, so they would not match the subscriber totals.