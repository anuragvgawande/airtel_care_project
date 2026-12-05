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
```

On Mac or Linux, replace the second command with `source .venv/bin/activate`.

What each command does:

- `python generate_data.py` creates the raw data in `data/`.
- `python part_a_ingest.py` fetches all tickets and writes `outputs/ingest_report.json`.
- `python part_a_clean.py` audits and cleans the data, then writes `outputs/audit_report.csv`, `outputs/validation_report.csv`, `outputs/rejected_rows.csv`, `outputs/clean_log.json`, `outputs/imputation_experiment.csv` and the three clean files in `data/clean/`.

## Part A answers

### A-1

If left unfixed, three main data issues will cause the biggest problems for our churn prediction model. First, duplicates: `exact_duplicate_rows` is 30 and `key_duplicate_rows_after_exact` is 20, so 50 extra rows repeat the same customers. This counts their churn results twice and risks putting the same subscriber in both the training and test sets, making the model look more accurate than it really is. Second, tenure: `missing_tenure_months` is 90 and `tenure_out_of_range` is 6 (such as 999, -4, and 480 months), meaning 96 values for a core feature are blank or impossible. Third, charges: `missing_monthly_charges_inr` is 60 and `monthly_charges_not_positive` is 8, so 68 prices are missing or invalid, and `billing_total_mismatch` is 90, meaning 90 total bills do not match tenure multiplied by monthly charges, which makes the financial data unreliable.

### A-2. Trade-off

I filled `monthly_charges_inr` using the median charge of each matching `plan_id` (`plan_median`, which gave a mean absolute error of INR 50.25 in testing). Using the global mean (INR 194.38) or global median (INR 187.15) would have been off by roughly INR 144 and INR 137 more per customer, because every plan has its own price tier and one overall average ignores that difference. However, the rejected global median choice would be better if a plan only had a few subscribers or if `plan_id` itself had unreliable data, since calculating a median from very few rows is unstable and the overall median would be the safer option.