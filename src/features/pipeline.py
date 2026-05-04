"""
Feature engineering and preprocessing pipeline.

Transforms raw NYC Taxi input into model-ready features.
This pipeline is used identically during training and inference
to avoid data leakage.

Input features (raw, as received from the leaderboard):
    VendorID, tpep_pickup_datetime, passenger_count,
    trip_distance, PULocationID, DOLocationID

Engineered features:
    pickup_hour, pickup_weekday, pickup_month,
    is_weekend, is_rush_hour, trip_distance,
    passenger_count, PULocationID, DOLocationID
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer


class TemporalFeatures(BaseEstimator, TransformerMixin):
    """Extract temporal features from tpep_pickup_datetime."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()

        # parse datetime
        dt = pd.to_datetime(df["tpep_pickup_datetime"])

        df["pickup_hour"]    = dt.dt.hour
        df["pickup_weekday"] = dt.dt.weekday        # 0=Monday, 6=Sunday
        df["pickup_month"]   = dt.dt.month
        df["is_weekend"]     = (dt.dt.weekday >= 5).astype(int)
        df["is_rush_hour"]   = (
            ((dt.dt.hour >= 7) & (dt.dt.hour <= 9)) |
            ((dt.dt.hour >= 17) & (dt.dt.hour <= 19))
        ).astype(int)

        # drop raw datetime — not needed after extraction
        df = df.drop(columns=["tpep_pickup_datetime"])

        return df


class CastNumeric(BaseEstimator, TransformerMixin):
    """Ensure numeric columns are the right type."""

    NUMERIC_COLS = [
        "passenger_count", "trip_distance",
        "PULocationID", "DOLocationID", "VendorID"
    ]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()
        for col in self.NUMERIC_COLS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
        return df


def build_pipeline():
    """
    Build and return the full preprocessing pipeline.

    Usage:
        pipeline = build_pipeline()
        pipeline.fit(X_train)
        X_transformed = pipeline.transform(X_raw)
    """
    pipeline = Pipeline([
        ("temporal",    TemporalFeatures()),
        ("cast_numeric", CastNumeric()),
    ])
    return pipeline


if __name__ == "__main__":
    # quick sanity check
    sample = [{
        "VendorID": 2,
        "tpep_pickup_datetime": "2011-06-15 08:30:00",
        "passenger_count": 2,
        "trip_distance": 3.5,
        "PULocationID": 145,
        "DOLocationID": 100,
    }]

    pipe = build_pipeline()
    result = pipe.fit_transform(sample)
    print("Pipeline output:")
    print(pd.DataFrame(result))
