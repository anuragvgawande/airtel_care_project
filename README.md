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

Three findings would hurt a churn model most if left alone. First, duplicates: `exact_duplicate_rows` is 30 and `key_duplicate_rows_after_exact` is 20, so 50 extra rows repeat the same subscribers, which counts their churn outcome twice and can put one subscriber in both the training and the test set, making the model look better than it is. Second, tenure: `missing_tenure_months` is 90 and `tenure_out_of_range` is 6 (values such as 999, -4 and 480 months), so 96 values of a core feature are blank or impossible. Third, charges: `missing_monthly_charges_inr` is 60 and `monthly_charges_not_positive` is 8, so 68 prices are blank or impossible, and `billing_total_mismatch` is 90, so 90 billed totals disagree with tenure times charges, which makes the money features unreliable.

### A-2. Trade-off

I filled `monthly_charges_inr` with the median charge of the same `plan_id` (plan_median, mean absolute error INR 50.25 in the experiment). The global mean (INR 194.38) or the global median (INR 187.15) would have been wrong by about INR 144 and INR 137 more per subscriber, because each plan has its own price level and one overall number ignores that. The rejected choice would be better if a plan had only a handful of subscribers or if `plan_id` itself were unreliable, because a median of very few rows is unstable and the global median would then be the safer guess.