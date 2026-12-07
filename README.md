# Evidently Lab: Data Drift Monitoring

Base lab: Data_Labs/Data_Monitoring/Evidently_AI from [raminmohammadi/MLOps](https://github.com/raminmohammadi/MLOps)

Author: Sathyasai Rajan

This project uses Evidently to monitor the data going into a deployed model. It compares a reference dataset, standing in for the data the model was trained on, against three simulated batches of production data. For each batch it creates a drift report and a data summary report, then gives a simple decision: OK, a warning, or an alert that retraining is recommended.

The data is the scikit-learn diabetes dataset with readable column names, the same inputs used by the diabetes progression API from my FastAPI lab.

## What I changed from the original lab

1. The original compared one split of the Adult census data. This project checks three production batches, each showing a different real world problem, described in the next section.
2. Each batch gets both a data drift report and a data summary report, saved as HTML that opens in any browser, plus the raw results as JSON.
3. Added a decision rule on top of the reports. If 30 percent or more of the columns drift, the status is an alert that retraining is recommended. A smaller number of drifted columns or any missing values gives a warning. Otherwise the status is OK.
4. A summary table for all batches is printed and saved to summary.json.
5. The original sent results to Evidently Cloud with an API token written in the notebook. Everything here runs locally, so no account or token is needed.
6. The original downloaded its data from OpenML at run time. This project uses data that ships with scikit-learn, so it runs without internet access.
7. Moved the notebook code into Python modules, with the data scenarios kept separate from the monitoring code.
8. Added 16 unit tests that check each scenario is built correctly, that the results are parsed and the alert rule works, and that a full run saves every report and catches the drift.
9. Added a Dockerfile and docker-compose.yaml so the job runs the same way everywhere, and a GitHub Actions workflow that runs the tests on every push.

## The three production batches

Each batch copies a situation that commonly breaks models after deployment.

stable is a random 70/30 split of the same patients. Nothing has changed, so this batch checks that the monitor does not raise false alarms.

older_patients puts patients under 55 in the reference and patients 55 and over in production. This copies a change in who uses the model, for example a clinic that starts serving an older population. The model itself is unchanged, but it is now seeing people unlike the ones it learned from.

sensor_fault keeps the same population as the reference but simulates a broken measuring device. It adds 25 to every blood sugar reading, adds random noise to BMI and leaves 10 percent of BMI values missing. This copies a data pipeline problem rather than a real change in patients.

## How drift is detected

For each column, Evidently compares the reference and production values with a statistical test chosen by column type and data size. With fewer than 1000 rows it uses the Kolmogorov Smirnov test for numeric columns and a proportion Z test for sex, which has two values. A column counts as drifted when the test's p value is below 0.05.

I set my own alert level at 30 percent of columns, which is 4 of the 11 columns, rather than Evidently's default of 50 percent, so that a real shift is caught earlier. I did not alert on a single drifted column because with 11 columns each tested at the 5 percent level, roughly two batches in five would show at least one drifted column by chance alone if the columns were independent. One drifted column therefore gives a warning to look at, not an alert to retrain.

## Results

| Batch | Production rows | Drifted columns | Drift share | Missing values | Status |
|---|---|---|---|---|---|
| stable | 133 | 0 of 11 | 0.0 | 0 | OK |
| older_patients | 155 | 11 of 11 | 1.0 | 0 | ALERT: retraining recommended |
| sensor_fault | 133 | 1 of 11 | 0.09 | 13 | WARNING: check the data source |

stable: no column drifted. The column closest to the cut off was HDL with a p value of 0.053, just above 0.05, which shows how a single column can come close to a false alarm and supports treating one drifted column as a warning only.

older_patients: every column drifted, not just age. The average age goes from 41 in the reference to 62 in production, and because age is linked to blood pressure, cholesterol, blood sugar and disease progression, all of those shift too. Average blood pressure rises from 92 to 100 and average progression from 143 to 170. The model's predictions for this group should not be trusted until it is retrained on data that includes older patients.

sensor_fault: the blood sugar shift was detected very strongly, with the average going from 91 to 117. The BMI noise was not detected as drift, even though it made BMI values about 28 percent more spread out, because the average stayed about the same and 133 rows is not enough for the test to pick up a change in spread alone. The 13 missing BMI values were caught by the separate missing value check. This is why the monitor checks data quality as well as drift, since a drift test on its own can miss a broken data source.

## Screenshots

The summary printed at the end of a run:

![Summary table](screenshots/summary_table.png)

The drift report for older_patients, where every column is flagged:

![Older patients drift report](screenshots/older_patients_report.png)

The drift report for sensor_fault, where only blood sugar is flagged:

![Sensor fault drift report](screenshots/sensor_fault_report.png)

## Files

src/data.py builds the reference data and the three production batches.

src/monitor.py runs the Evidently reports, applies the alert rule and saves the results.

tests/ has the unit tests.

reports/ is where the HTML reports, JSON results and summary are saved.

## How to run

With Docker, which needs Docker Desktop running:

```bash
docker compose up --build
docker compose down
```

Then open any of the HTML files in the reports folder, for example reports/older_patients.html.

Or with Python directly:

```bash
pip install -r requirements.txt
python -m src.monitor
```

## Tests

```bash
pytest -v
```
