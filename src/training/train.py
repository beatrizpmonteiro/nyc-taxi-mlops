"""
Model training script with MLflow experiment tracking.

Trains a baseline Linear Regression model on NYC Taxi data (2011-2012)
and validates on 2013 data. All experiments are logged to MLflow.

Usage:
    python src/training/train.py

Environment variables:
    MLFLOW_TRACKING_URI  — URI of the MLflow server (default: http://localhost:5000)
    DATA_PATH            — path to the processed data directory
"""

import os
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib

from src.features.pipeline import build_pipeline

# ── Config ────────────────────────────────────────────────────────────────────

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME     = "nyc-taxi-trip-duration"
MODEL_NAME          = "trip-duration-model"

FEATURES = [
    "VendorID",
    "tpep_pickup_datetime",
    "passenger_count",
    "trip_distance",
    "PULocationID",
    "DOLocationID",
]
TARGET = "trip_duration"


# ── Helpers ───────────────────────────────────────────────────────────────────

def compute_trip_duration(df: pd.DataFrame) -> pd.Series:
    """Calculate trip duration in seconds from pickup and dropoff timestamps."""
    pickup  = pd.to_datetime(df["tpep_pickup_datetime"])
    dropoff = pd.to_datetime(df["tpep_dropoff_datetime"])
    duration = (dropoff - pickup).dt.total_seconds()
    return duration


def load_data(path: str) -> pd.DataFrame:
    """Load a parquet or csv file."""
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove obviously invalid records."""
    df = df.copy()
    df[TARGET] = compute_trip_duration(df)

    # remove negative or unrealistically long trips (> 3h)
    df = df[(df[TARGET] > 60) & (df[TARGET] < 10800)]

    # remove zero or negative distances
    df = df[df["trip_distance"] > 0]

    return df


# ── Training ──────────────────────────────────────────────────────────────────

def train(train_path: str, val_path: str):
    """
    Full training run: load data, preprocess, train, evaluate, log to MLflow.

    Args:
        train_path: path to training data (2011-2012)
        val_path:   path to validation data (2013)
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    print(f"Loading training data from: {train_path}")
    df_train = clean_data(load_data(train_path))
    print(f"Loading validation data from: {val_path}")
    df_val   = clean_data(load_data(val_path))

    X_train = df_train[FEATURES]
    y_train = df_train[TARGET]
    X_val   = df_val[FEATURES]
    y_val   = df_val[TARGET]

    print(f"Train size: {len(X_train):,} | Val size: {len(X_val):,}")

    with mlflow.start_run():

        # ── preprocessing ──
        pipeline = build_pipeline()
        X_train_transformed = pipeline.fit_transform(X_train)
        X_val_transformed   = pipeline.transform(X_val)

        # ── model ──
        model = LinearRegression()
        model.fit(X_train_transformed, y_train)

        # ── evaluation ──
        y_pred = model.predict(X_val_transformed)
        rmse   = np.sqrt(mean_squared_error(y_val, y_pred))
        mae    = mean_absolute_error(y_val, y_pred)

        print(f"\nResults:")
        print(f"  RMSE: {rmse:.2f} seconds")
        print(f"  MAE:  {mae:.2f} seconds")

        # ── MLflow logging ──
        mlflow.log_param("model_type",   "LinearRegression")
        mlflow.log_param("train_years",  "2011-2012")
        mlflow.log_param("val_year",     "2013")
        mlflow.log_param("n_train",      len(X_train))
        mlflow.log_param("n_val",        len(X_val))

        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae",  mae)

        # save pipeline + model together
        os.makedirs("models", exist_ok=True)
        joblib.dump(pipeline, "models/pipeline.pkl")
        joblib.dump(model,    "models/model.pkl")

        mlflow.log_artifact("models/pipeline.pkl")
        mlflow.log_artifact("models/model.pkl")

        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            registered_model_name=MODEL_NAME,
        )

        print(f"\nMLflow run logged successfully.")
        print(f"  RMSE: {rmse:.2f} | MAE: {mae:.2f}")


if __name__ == "__main__":
    # default paths — adjust to your local data location
    train(
        train_path="data/raw/yellow_taxi_2011_2012.parquet",
        val_path="data/raw/yellow_taxi_2013.parquet",
    )
