"""
Tests for the preprocessing pipeline.

Run with:
    pytest tests/test_pipeline.py -v
"""

import pytest
import pandas as pd
from src.features.pipeline import build_pipeline


SAMPLE_INPUT = [
    {
        "VendorID": 2,
        "tpep_pickup_datetime": "2011-06-15 08:30:00",
        "passenger_count": 2,
        "trip_distance": 3.5,
        "PULocationID": 145,
        "DOLocationID": 100,
    },
    {
        "VendorID": 1,
        "tpep_pickup_datetime": "2012-12-24 23:00:00",
        "passenger_count": 1,
        "trip_distance": 1.2,
        "PULocationID": 50,
        "DOLocationID": 75,
    },
]


def test_pipeline_runs():
    """Pipeline should transform input without errors."""
    pipe = build_pipeline()
    result = pipe.fit_transform(SAMPLE_INPUT)
    assert result is not None


def test_pipeline_output_shape():
    """Output should have same number of rows as input."""
    pipe = build_pipeline()
    result = pipe.fit_transform(SAMPLE_INPUT)
    df = pd.DataFrame(result)
    assert len(df) == len(SAMPLE_INPUT)


def test_datetime_column_removed():
    """Raw datetime column should not appear in output."""
    pipe = build_pipeline()
    result = pipe.fit_transform(SAMPLE_INPUT)
    df = pd.DataFrame(result)
    assert "tpep_pickup_datetime" not in df.columns


def test_temporal_features_created():
    """Temporal features should be present in output."""
    pipe = build_pipeline()
    result = pipe.fit_transform(SAMPLE_INPUT)
    df = pd.DataFrame(result)
    for col in ["pickup_hour", "pickup_weekday", "pickup_month", "is_weekend", "is_rush_hour"]:
        assert col in df.columns, f"Missing column: {col}"


def test_rush_hour_flag():
    """is_rush_hour should be 1 for morning rush hour trips."""
    rush_hour_input = [{
        "VendorID": 1,
        "tpep_pickup_datetime": "2011-01-03 08:00:00",  # Monday 8am — rush hour
        "passenger_count": 1,
        "trip_distance": 2.0,
        "PULocationID": 10,
        "DOLocationID": 20,
    }]
    pipe = build_pipeline()
    result = pipe.fit_transform(rush_hour_input)
    df = pd.DataFrame(result)
    assert df["is_rush_hour"].iloc[0] == 1


def test_weekend_flag():
    """is_weekend should be 1 for Saturday trips."""
    weekend_input = [{
        "VendorID": 1,
        "tpep_pickup_datetime": "2011-01-01 14:00:00",  # Saturday
        "passenger_count": 1,
        "trip_distance": 2.0,
        "PULocationID": 10,
        "DOLocationID": 20,
    }]
    pipe = build_pipeline()
    result = pipe.fit_transform(weekend_input)
    df = pd.DataFrame(result)
    assert df["is_weekend"].iloc[0] == 1
