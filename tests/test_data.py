"""Unit tests for the reference data and simulated production batches."""
from src import data


def test_frame_columns():
    """The data has all 11 monitored columns with readable names."""
    df = data.load_frame()
    assert len(df) == 442
    assert set(data.NUMERICAL + data.CATEGORICAL) == set(df.columns)


def test_three_batches():
    """There is one reference and current pair per scenario."""
    assert set(data.make_batches()) == {"stable", "older_patients", "sensor_fault"}


def test_stable_split_has_no_overlap():
    """The stable batch uses rows the reference never saw."""
    ref, cur = data.make_batches()["stable"]
    assert ref.index.intersection(cur.index).empty
    assert len(ref) + len(cur) == 442


def test_older_patients_split_by_age():
    """Every patient in the batch is at or above the age cutoff."""
    ref, cur = data.make_batches()["older_patients"]
    assert ref["age"].max() < data.AGE_CUTOFF <= cur["age"].min()


def test_sensor_fault_shifts_blood_sugar():
    """The faulty device raises blood sugar by 25 compared with the clean data."""
    df = data.load_frame()
    _, cur = data.make_batches()["sensor_fault"]
    clean = df.loc[cur.index, "blood_sugar"]
    assert (cur["blood_sugar"] - clean == 25).all()


def test_sensor_fault_has_missing_bmi():
    """Ten percent of BMI values are missing and nothing else is."""
    _, cur = data.make_batches()["sensor_fault"]
    assert cur["bmi"].isna().sum() == int(0.1 * len(cur))
    assert cur.drop(columns="bmi").isna().sum().sum() == 0
