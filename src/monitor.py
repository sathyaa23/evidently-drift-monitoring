"""Run Evidently drift and data summary reports on each production batch and
decide whether the model needs attention.

Run with: python -m src.monitor
"""
import json
import os
from pathlib import Path

from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset, DataSummaryPreset

from src.data import CATEGORICAL, NUMERICAL, make_batches

REPORT_DIR = Path(os.environ.get("REPORT_DIR", Path(__file__).resolve().parent.parent / "reports"))
ALERT_SHARE = 0.3  # alert when at least 30 percent of columns have drifted


def to_dataset(df) -> Dataset:
    """Wrap a DataFrame with the column types Evidently should use."""
    schema = DataDefinition(numerical_columns=NUMERICAL, categorical_columns=CATEGORICAL)
    return Dataset.from_pandas(df, data_definition=schema)


def snapshot_to_dict(snapshot) -> dict:
    """Get the report results as a plain dictionary."""
    if hasattr(snapshot, "dict"):
        return snapshot.dict()
    return json.loads(snapshot.json())


def parse_drift(result: dict) -> dict:
    """Pull the number and share of drifted columns, plus each column's drift
    score, out of the Evidently results."""
    metrics = result.get("metrics", [])
    summary, column_scores = None, {}
    for m in metrics:
        metric_id = str(m.get("metric_id", ""))
        value = m.get("value")
        if metric_id.startswith("DriftedColumnsCount") and isinstance(value, dict):
            summary = {"drifted_columns": int(value["count"]),
                       "drift_share": round(float(value["share"]), 3)}
        elif metric_id.startswith("ValueDrift(column="):
            column = metric_id[len("ValueDrift(column="):].split(",")[0].rstrip(")")
            column_scores[column] = round(float(value), 4)
    if summary is None:
        ids = [m.get("metric_id") for m in metrics][:10]
        raise ValueError(f"DriftedColumnsCount not found in report. First metrics: {ids}")
    return {**summary, "column_scores": column_scores}


def alert_status(drift_share: float, drifted_columns: int, missing_values: int) -> str:
    """Turn the results into a simple decision for the team."""
    if drift_share >= ALERT_SHARE:
        return "ALERT: significant drift, retraining recommended"
    issues = []
    if drifted_columns:
        issues.append(f"{drifted_columns} column(s) drifted")
    if missing_values:
        issues.append(f"{missing_values} missing values")
    if issues:
        return "WARNING: " + " and ".join(issues) + ", check the data source"
    return "OK"


def run_batch(name: str, reference, current, out_dir: Path = None) -> dict:
    """Build the report for one batch, save it as HTML and JSON and return a summary."""
    out_dir = Path(out_dir or REPORT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = Report([DataDriftPreset(), DataSummaryPreset()])
    snapshot = report.run(to_dataset(current), to_dataset(reference))
    snapshot.save_html(str(out_dir / f"{name}.html"))
    result = snapshot_to_dict(snapshot)
    with open(out_dir / f"{name}.json", "w") as f:
        json.dump(result, f, indent=2, default=str)

    drift = parse_drift(result)
    missing = int(current.isna().sum().sum())
    return {
        "batch": name,
        "reference_rows": len(reference),
        "current_rows": len(current),
        "drifted_columns": drift["drifted_columns"],
        "drift_share": drift["drift_share"],
        "missing_values": missing,
        "status": alert_status(drift["drift_share"], drift["drifted_columns"], missing),
        "column_scores": drift["column_scores"],
    }


def main(out_dir: Path = None) -> list:
    """Check every batch, print a summary table and save summary.json."""
    out_dir = Path(out_dir or REPORT_DIR)
    summaries = [run_batch(name, ref, cur, out_dir) for name, (ref, cur) in make_batches().items()]

    print(f"{'batch':<16}{'rows':>6}{'drifted':>9}{'share':>8}{'missing':>9}  status")
    for s in summaries:
        print(f"{s['batch']:<16}{s['current_rows']:>6}{s['drifted_columns']:>9}"
              f"{s['drift_share']:>8}{s['missing_values']:>9}  {s['status']}")
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summaries, f, indent=2)
    print(f"Reports saved to {out_dir}")
    return summaries


if __name__ == "__main__":
    main()
