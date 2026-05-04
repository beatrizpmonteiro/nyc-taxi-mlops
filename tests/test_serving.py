"""
Tests for the FastAPI prediction endpoint.

Run with:
    pytest tests/test_serving.py -v
"""

import pytest
from fastapi.testclient import TestClient
from src.serving.app import app

client = TestClient(app)

SAMPLE_PAYLOAD = {
    "data": [
        {
            "VendorID": 2,
            "tpep_pickup_datetime": "2011-01-01 00:10:00",
            "passenger_count": 4,
            "trip_distance": 1.0,
            "PULocationID": 145,
            "DOLocationID": 145,
        }
    ]
}


def test_health_endpoint():
    """Health check should return 200 and status healthy."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_predict_endpoint_returns_200():
    """Predict endpoint should return 200 for valid input."""
    response = client.post("/predict", json=SAMPLE_PAYLOAD)
    assert response.status_code == 200


def test_predict_returns_predictions_key():
    """Response should contain a predictions key."""
    response = client.post("/predict", json=SAMPLE_PAYLOAD)
    assert "predictions" in response.json()


def test_predict_returns_correct_number_of_predictions():
    """Number of predictions should match number of input records."""
    payload = {
        "data": SAMPLE_PAYLOAD["data"] * 3  # 3 records
    }
    response = client.post("/predict", json=payload)
    assert len(response.json()["predictions"]) == 3


def test_predict_empty_data_returns_400():
    """Empty data list should return 400."""
    response = client.post("/predict", json={"data": []})
    assert response.status_code == 400
