# NYC Taxi Trip Duration — MLOps Pipeline

End-to-end MLOps project for the Advanced Artificial Intelligence Laboratory 2025–2026.

Predicts the duration of NYC taxi trips using real data from the Taxi and Limousine Commission (TLC), with a complete MLOps pipeline covering data preprocessing, model training, experiment tracking, containerised deployment, and monitoring.

---

## Project Structure

```
nyc-taxi-mlops/
├── .github/workflows/    # CI/CD pipeline (GitHub Actions)
├── data/                 # data download scripts
├── src/
│   ├── features/         # preprocessing pipeline
│   ├── training/         # model training + MLflow logging
│   └── serving/          # FastAPI inference endpoint
├── tests/                # unit tests (pytest)
├── monitoring/           # Prometheus + Grafana config
├── docker/               # Dockerfile for inference service
├── examples/             # professor's reference endpoint
├── docs/                 # technical report
├── mlflow/               # MLflow server config
├── requirements.txt
└── run.sh                # build and run the service
```

---

## Architecture

The pipeline is split across two virtual machines:

- **VM1** — MLflow tracking server (experiment logs, model registry)
- **VM2** — inference service (FastAPI + Docker) and monitoring (Prometheus + Grafana)

Local development pushes to GitHub, which triggers the CI/CD pipeline via GitHub Actions: tests → build → deploy to VM2.

---

## Dataset

- Source: [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
- Training: Yellow Taxi 2011–2012
- Validation/Testing: 2013
- Target: `trip_duration` (seconds) — calculated from pickup and dropoff timestamps

---

## Features

| Feature | Description |
|---|---|
| `pickup_hour` | Hour of the pickup (0–23) |
| `pickup_weekday` | Day of week (0=Monday, 6=Sunday) |
| `pickup_month` | Month (1–12) |
| `is_weekend` | 1 if Saturday or Sunday |
| `is_rush_hour` | 1 if 7h–9h or 17h–19h |
| `trip_distance` | Trip distance (miles) |
| `passenger_count` | Number of passengers |
| `PULocationID` | Pickup zone ID |
| `DOLocationID` | Dropoff zone ID |

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model

```bash
python src/training/train.py
```

### 3. Run the API locally

```bash
uvicorn src.serving.app:app --host 0.0.0.0 --port 9001
```

API docs available at: `http://localhost:9001/docs`

### 4. Run with Docker

```bash
bash run.sh
```

### 5. Run tests

```bash
pytest tests/ -v
```

---

## API

### POST `/predict`

Accepts raw trip features and returns predicted duration in seconds.

**Request:**
```json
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
```

**Response:**
```json
{
  "predictions": [734.5]
}
```

### GET `/health`

Returns service status and whether the model is loaded.

---

## CI/CD

GitHub Actions workflow on every push to `main`:

1. **test** — runs `pytest tests/`
2. **build** — builds Docker image
3. **deploy** — SSH deploy to VM2 *(configured once VM2 is available)*

---

## MLOps Components

| Component | Tool |
|---|---|
| Experiment tracking | MLflow |
| Model registry | MLflow Model Registry |
| Code versioning | Git + GitHub |
| CI/CD | GitHub Actions |
| Containerisation | Docker |
| Monitoring | Prometheus + Grafana |
| Drift detection | performance metrics per eval round |

---

## Evaluation

The model is evaluated in rounds by the centralised leaderboard server.
Each round introduces new data (future months/years) to simulate real-world data drift.
After each round, the data is released for drift analysis and optional retraining.

---

## Bonus

- [ ] DVC — data versioning and lineage tracking
- [ ] Continuous Training — automated retraining triggered by drift detection
