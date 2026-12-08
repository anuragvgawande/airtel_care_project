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
python part_c_stats.py
pytest -q tests/test_charts.py > outputs/pytest_charts.txt
python part_d_model.py
```

On Mac or Linux, replace the second command with `source .venv/bin/activate`.

What each command does:

- `python generate_data.py` creates the raw data in `data/`.
- `python part_a_ingest.py` fetches all tickets and writes `outputs/ingest_report.json`.
- `python part_a_clean.py` audits and cleans the data, then writes `outputs/audit_report.csv`, `outputs/validation_report.csv`, `outputs/rejected_rows.csv`, `outputs/clean_log.json`, `outputs/imputation_experiment.csv` and the three clean files in `data/clean/`.
- `python build_db.py` builds `data/care.db`, loads the clean files, and writes `outputs/db_counts.csv` and `outputs/constraint_tests.csv`.
- `python run_queries.py` runs the nine queries in `queries.sql` and writes `outputs/sql_<name>.csv`.
- `python part_b_reconcile.py` checks SQLite against pandas and DuckDB, writes the reconciliation and timing files, and copies the q09 result to `outputs/subscriber_features.csv`.
- `python part_c_stats.py` writes the statistics files in `outputs/`: `descriptives.csv`, `outliers.csv`, `sampling.csv`, `clt.json`, `hypothesis_tests.csv`, `confidence_intervals.csv` and `error_rates.csv`.
- `pytest -q tests/test_charts.py > outputs/pytest_charts.txt` runs the chart tests (`charts.py`) and saves their result.
- `python part_d_model.py` runs the churn analysis and writes `split_and_baseline.json`, `leakage_scan.csv`, `leakage_model_comparison.csv`, `model_comparison.csv`, `imbalance_comparison.csv`, `threshold_table.csv`, `chosen_threshold.json`, `lr_coefficients.csv`, `churn_scores.csv` and `churn_scores_summary.json` in `outputs/`.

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
| q07 | 0.0314 s | 0.0081 s | 0.0124 s |
| q08 | 0.1416 s | 0.1306 s | 0.0204 s |

On q07 pandas was fastest (0.0081 s) and DuckDB came second (0.0124 s). On q08, the heavier query with window functions, DuckDB was clearly fastest: 0.0204 s against 0.1306 s for pandas and 0.1416 s for SQLite, which is about 6 to 7 times faster. SQLite was the slowest on both. All the times are tiny and change a little with every run, so they only hint at the pattern. I picked DuckDB mostly because q08 looks like the nightly job (a calculation over many months per subscriber) and DuckDB won there.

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

## Part C answers

### C-1

- **T1 (one-sample t-test).** H0: the average resolution time is 24 hours. H1: it is not 24 hours (two-sided). I used a one-sample test because there is one group of tickets and one fixed target number to compare it with. Decision: reject H0 (t = 7.30, p far below 0.001); tickets really take longer than the 24-hour promise, about 26.1 hours on average, and luck cannot explain that.
- **T2 (two-sample t-test).** H0: weekday and weekend tickets have the same average resolution time. H1: they differ. I used an independent two-sample test because weekday tickets and weekend tickets are different tickets, with no pairing between them, and there are only two groups, so ANOVA is not needed. Decision: fail to reject H0 (t = -1.34, p = 0.18); there is no clear sign that weekend tickets are handled faster or slower.
- **T3 (paired t-test).** H0: the average difference between an agent's hours before and after the change is 0. H1: it is not 0. I used a paired test because the same 30 agents are measured twice, so each agent is compared with themselves, and an independent test would ignore that link. Decision: reject H0 (t = 4.82, p = 0.00004); agents were faster after the change, and this is very unlikely to be luck.
- **T4 (one-way ANOVA).** H0: the four metro cities have the same average resolution time. H1: at least one city is different. I used ANOVA because there are more than two groups, and running many two-group tests would raise the chance of a false alarm. Decision: reject H0 (F = 12.38, p = 0.00000005); the cities are not equally fast. The test does not say which one, but the intervals point to Hyderabad as the slowest.
- **T5 (chi-square test of independence).** H0: the mix of contact channels does not depend on the city. H1: the channel mix is different in different cities. I used chi-square because both things are categories and the data is a table of counts, not an average. Decision: reject H0 (chi-square = 42.39, p = 0.00000015); customers in different cities use the channels in different proportions.

### C-2. Trade-off

When the true average really is 24 hours (so H0 is true), the test wrongly said "reject" in 6.75% of the 40-ticket studies and in 5.5% of the 160-ticket studies. Both are close to the 5% I allowed, so the false-alarm rate is fine at either size. When the true average is 28 hours (so H0 is false), the test noticed it in only 25.7% of the 40-ticket studies, so it missed it 74.3% of the time. With 160 tickets it noticed in 89.9% of the studies and missed only 10.1%. So the power at 28 hours is 0.257 with 40 tickets and 0.899 with 160 tickets. Going from 40 to 160 tickets means reviewing 120 extra tickets in every study, four times the work, and in return the chance of catching a 4-hour slowdown goes from about 1 in 4 to about 9 in 10.

### C-3

- **City bar chart.** Audience: the regional care managers who decide where to add staff. Message: Hyderabad is the slowest city, with tickets taking 30.1 hours on average against 26.1 hours overall. A bar chart fits because it compares one number across only four named groups, and the bars start at zero, so a longer bar really means a longer wait.
- **Histogram.** Audience: the head of customer care, who owns the promise of quick resolution. Message: half of the tickets close within 21.9 hours, but 1 in 20 takes over 59 hours. A histogram fits because the question is about the shape of one number across thousands of tickets, and it shows the long tail on the right (skew 2.06), which an average alone would hide.
- **Correlation heatmap.** Audience: the data team that will build the churn model. Message: usage_change_pct has the strongest link to churn among the features we can use (r = -0.30), which means subscribers whose data usage dropped are more likely to leave. A heatmap fits because it shows every pair of numeric columns at once, so the team can spot both useful signals and columns that repeat each other.

### C-4. Trade-off

I would send tickets to manual review with the **IQR rule at 1.5**. It flags 160 tickets, which is about 4.6% of the 3,492 closed tickets and is a workload a team can handle. A stricter rule (IQR 3.0) would send only 34 tickets, which is easy to review, but it would miss 126 of the 160 slow tickets. A looser rule (IQR 1.0) would send 254 tickets, 94 more than the 1.5 rule, which is almost 60% more work for tickets that are only moderately slow. The z-score rule at 3 flags 64 tickets, but it assumes the data is bell-shaped and mine is strongly skewed (skew 2.06), and the few very slow tickets also stretch the average and the standard deviation, so it flags fewer slow tickets than it should.