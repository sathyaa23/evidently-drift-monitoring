"""Tests for parsing Evidently results, the alert rule and the full report run."""
import pytest

from src import monitor
from src.data import make_batches

SAMPLE_RESULT = {
    "metrics": [
        {"metric_id": "DriftedColumnsCount(drift_share=0.5)", "value": {"count": 3.0, "share": 0.2727}},
        {"metric_id": "ValueDrift(column=age)", "value": 0.0001},
        {"metric_id": "ValueDrift(column=sex)", "value": 0.61},
        {"metric_id": "RowCount()", "value": 133.0},
    ]
}


def test_parse_drift_reads_summary():
    """The drifted column count and share are read from the results."""
    parsed = monitor.parse_drift(SAMPLE_RESULT)
    assert parsed["drifted_columns"] == 3
    assert parsed["drift_share"] == 0.273


def test_parse_drift_reads_column_scores():
    """Each column's drift score is collected by name."""
    assert monitor.parse_drift(SAMPLE_RESULT)["column_scores"] == {"age": 0.0001, "sex": 0.61}


def test_parse_drift_missing_summary_raises():
    """A clear error is raised if the summary metric is missing."""
    with pytest.raises(ValueError):
        monitor.parse_drift({"metrics": [{"metric_id": "RowCount()", "value": 10}]})


@pytest.mark.parametrize("share,drifted,missing,expected", [
    (0.5, 5, 0, "ALERT"),
    (0.1, 1, 0, "WARNING"),
    (0.0, 0, 5, "WARNING"),
    (0.0, 0, 0, "OK"),
])
def test_alert_status(share, drifted, missing, expected):
    """Heavy drift alerts, a few drifted columns or missing values warn, otherwise OK."""
    assert monitor.alert_status(share, drifted, missing).startswith(expected)


@pytest.fixture(scope="module")
def summaries(tmp_path_factory):
    """Run the full monitoring job once into a temporary folder."""
    out = tmp_path_factory.mktemp("reports")
    return out, {s["batch"]: s for s in monitor.main(out_dir=out)}


def test_reports_written(summaries):
    """An HTML and JSON report is saved for every batch, plus a summary."""
    out, _ = summaries
    for name in make_batches():
        assert (out / f"{name}.html").stat().st_size > 0
        assert (out / f"{name}.json").exists()
    assert (out / "summary.json").exists()


def test_older_patients_drift_more_than_stable(summaries):
    """A shifted population shows more drift than a random split."""
    _, s = summaries
    assert s["older_patients"]["drift_share"] > s["stable"]["drift_share"]


def test_sensor_fault_detected(summaries):
    """The faulty blood sugar readings drift and the missing values are counted."""
    _, s = summaries
    assert s["sensor_fault"]["drifted_columns"] >= 1
    assert s["sensor_fault"]["missing_values"] > 0
    assert s["sensor_fault"]["status"].startswith("WARNING")
