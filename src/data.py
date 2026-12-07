"""Build the reference data and three simulated production batches.

The reference data stands in for what a model was trained on. Each batch
represents a week of production traffic with a different situation.
"""
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes

SEED = 42
NUMERICAL = ["age", "bmi", "blood_pressure", "total_cholesterol", "ldl", "hdl",
             "cholesterol_hdl_ratio", "log_triglycerides", "blood_sugar", "progression"]
CATEGORICAL = ["sex"]
RENAME = {
    "bp": "blood_pressure", "s1": "total_cholesterol", "s2": "ldl", "s3": "hdl",
    "s4": "cholesterol_hdl_ratio", "s5": "log_triglycerides", "s6": "blood_sugar",
    "target": "progression",
}
AGE_CUTOFF = 55


def load_frame() -> pd.DataFrame:
    """Load the unscaled diabetes data with readable column names."""
    df = load_diabetes(scaled=False, as_frame=True).frame.rename(columns=RENAME)
    df["sex"] = df["sex"].astype(int)
    return df


def stable_batch(df: pd.DataFrame):
    """Random 70/30 split. Both parts come from the same population, so
    little or no drift is expected."""
    reference = df.sample(frac=0.7, random_state=SEED)
    current = df.drop(reference.index)
    return reference, current


def older_patients_batch(df: pd.DataFrame):
    """Reference is younger patients and the batch is older ones, as if the
    app started being used by a different group of people."""
    return df[df["age"] < AGE_CUTOFF], df[df["age"] >= AGE_CUTOFF]


def sensor_fault_batch(df: pd.DataFrame):
    """Same population as the reference, but a faulty device adds 25 to every
    blood sugar reading, BMI gets measurement noise and 10 percent of BMI
    values are missing."""
    reference, current = stable_batch(df)
    current = current.copy()
    rng = np.random.default_rng(SEED)
    current["blood_sugar"] = current["blood_sugar"] + 25
    current["bmi"] = current["bmi"] + rng.normal(0, 4, len(current))
    missing = rng.choice(current.index, size=int(0.1 * len(current)), replace=False)
    current.loc[missing, "bmi"] = np.nan
    return reference, current


def make_batches() -> dict:
    """Return each scenario name mapped to its (reference, current) pair."""
    df = load_frame()
    return {
        "stable": stable_batch(df),
        "older_patients": older_patients_batch(df),
        "sensor_fault": sensor_fault_batch(df),
    }
