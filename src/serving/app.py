"""
FastAPI inference service for NYC Taxi Trip Duration prediction.

Implements the API specification required by the leaderboard system.
Receives raw input features, applies the full preprocessing pipeline,
and returns predicted trip durations.

Endpoints:
    POST /predict  — main prediction endpoint
    GET  /health   — health check

Usage:
    uvicorn src.serving.app:app --host 0.0.0.0 --port 9001

Input format (matches professor's leaderboard specification):
    {
        "data": [
            {
                "VendorID": 2,
                "tpep_pickup_datetime": "2011-01-01 00:10:00",
                "passenger_count": 4,
                "trip_distance": 1.0,
                "PULocationID": 145,
                "DOLocationID": 145
            }
        ]
    }

Output format:
    {
        "predictions": [734.5, 652.3]
    }
"""

import os
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Any, Dict

# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="NYC Taxi Trip Duration — Prediction API",
    description="MLOps project · Advanced AI Lab 2025-2026",
    version="1.0.0",
)

# ── Load model and pipeline on startup ───────────────────────────────────────

MODEL_PATH    = os.getenv("MODEL_PATH",    "models/model.pkl")
PIPELINE_PATH = os.getenv("PIPELINE_PATH", "models/pipeline.pkl")

model    = None
pipeline = None

@app.on_event("startup")
def load_artifacts():
    global model, pipeline
    try:
        model    = joblib.load(MODEL_PATH)
        pipeline = joblib.load(PIPELINE_PATH)
        print(f"Model loaded from:    {MODEL_PATH}")
        print(f"Pipeline loaded from: {PIPELINE_PATH}")
    except FileNotFoundError:
        # allow startup without model for testing/development
        print("WARNING: model or pipeline not found. /predict will return dummy values.")


# ── Schemas ───────────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    data: List[Dict[str, Any]]

class PredictResponse(BaseModel):
    predictions: List[float]


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """
    Predict trip duration for a batch of taxi trips.

    Receives raw features, applies preprocessing pipeline,
    and returns predicted trip durations in seconds.
    """
    if not request.data:
        raise HTTPException(status_code=400, detail="No data provided.")

    # fallback: if model not loaded, return dummy predictions (for dev/testing)
    if model is None or pipeline is None:
        predictions = np.full(len(request.data), 600.0).tolist()
        return PredictResponse(predictions=predictions)

    try:
        # apply preprocessing pipeline (same as training)
        X_transformed = pipeline.transform(request.data)

        # predict
        predictions = model.predict(X_transformed).tolist()

        return PredictResponse(predictions=predictions)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.get("/health")
def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "pipeline_loaded": pipeline is not None,
    }


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 9001))

    print("=" * 60)
    print("NYC Taxi — Prediction API")
    print("=" * 60)
    print(f"Starting on http://0.0.0.0:{port}")
    print(f"Docs available at http://0.0.0.0:{port}/docs")
    print("=" * 60)

    uvicorn.run(app, host="0.0.0.0", port=port)
