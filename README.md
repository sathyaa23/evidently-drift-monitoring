# Evidently Lab: Data Drift Monitoring

Base lab: Data_Labs/Data_Monitoring/Evidently_AI from [raminmohammadi/MLOps](https://github.com/raminmohammadi/MLOps)

Author: Sathyasai Rajan

This project uses Evidently to monitor the data going into a deployed model. It compares a reference dataset, standing in for the data the model was trained on, against three simulated batches of production data. For each batch it creates a drift report and a data summary report, then gives a simple decision: OK, a warning, or an alert that retraining is recommended.

The data is the scikit-learn diabetes dataset with readable column names, the same inputs used by the diabetes progression API from my FastAPI lab.

## What I changed from the original lab

1. The original compared one split of the Adult census data. This project checks three production batches, each showing a different real world problem:
   stable is a random split from the same population, so no drift is expected.
   older_patients compares younger patients in the reference with older patients in production, a change in who uses the model.
   sensor_fault uses the same population but simulates a faulty device that adds 25 to every blood sugar reading, adds noise to BMI and leaves 10 percent of BMI values missing.
2. Each batch gets both a data drift report and a data summary report, saved as HTML that opens in any browser, plus the raw results as JSON.
3. Added a decision rule on top of the reports. If 30 percent or more of the columns drift, the status is an alert that retraining is recommended. A smaller number of drifted columns or any missing values gives a warning. Otherwise the status is OK.
4. A summary table for all batches is printed and saved to summary.json.
5. The original sent results to Evidently Cloud with an API token written in the notebook. Everything here runs locally, so no account or token is needed.
6. The original downloaded its data from OpenML at run time. This project uses data that ships with scikit-learn, so it runs without internet access.
7. Moved the notebook code into Python modules, with the data scenarios kept separate from the monitoring code.
8. Added 16 unit tests that check each scenario is built correctly, that the results are parsed and the alert rule works, and that a full run saves every report and catches the drift.
9. Added a Dockerfile and docker-compose.yaml so the job runs the same way everywhere, and a GitHub Actions workflow that runs the tests on every push.

## Results

The stable batch shows no meaningful drift and gets an OK status. The older_patients batch drifts in most columns, since age is linked to many of the health measurements, and raises the retraining alert. The sensor_fault batch is caught through the blood sugar drift and the missing BMI values and gets a warning. The exact numbers for every batch are in reports/summary.json after a run.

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
