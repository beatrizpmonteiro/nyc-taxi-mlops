"""
Example prediction endpoint for testing the leaderboard system.

This is a simple Flask server that implements the required API specification.
Teams can use this as a template for their own implementations.

Default Task: Predict trip_duration from NYC Taxi features
Default Features: VendorID, tpep_pickup_datetime, passenger_count, trip_distance, PULocationID, DOLocationID

Note: trip_duration is calculated from pickup and dropoff timestamps (not included in input features)
"""

from flask import Flask, request, jsonify
import numpy as np

app = Flask(__name__)


@app.route('/predict', methods=['POST'])
def predict():
    """
    Prediction endpoint that follows the challenge API specification.
    
    Expected input format:
    {
        "data": [
            {
                "VendorID": 2,
                "tpep_pickup_datetime": "2011-01-01 00:10:00",
                "passenger_count": 4,
                "trip_distance": 1,
                "PULocationID": 145,
                "DOLocationID": 145
            },
            ...
        ]
    }
    
    Features provided:
    - VendorID: Taxi vendor identifier
    - tpep_pickup_datetime: Pickup timestamp (string)
    - passenger_count: Number of passengers
    - trip_distance: Trip distance (feature, not target)
    - PULocationID: Pickup location ID
    - DOLocationID: Dropoff location ID
    
    Target to predict: trip_duration (calculated from tpep_pickup_datetime and tpep_dropoff_datetime, not included in input data)
    """
    # Parse incoming request
    data = request.json
    data_records = data['data']

    n_samples = len(data_records)
    predictions = np.full(n_samples, 3.0).tolist()

    # Return predictions in the required format
    return jsonify({'predictions': predictions})


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({'status': 'healthy'})


if __name__ == '__main__':
    import os
    port = int(os.getenv('PORT', 9001))  # Default to 9001
    
    print("=" * 70)
    print("NYC Taxi Challenge - Example Prediction Endpoint")
    print("=" * 70)
    print(f"Starting server on http://0.0.0.0:{port}")
    print()
    print("To register this endpoint in the leaderboard:")
    print("1. Find your IP address (not localhost)")
    print(f"2. Register this URL in the leaderboard: http://YOUR_IP:{port}/predict")
    print()
    print("Endpoints:")
    print(f"  POST /predict - Main prediction endpoint")
    print(f"  GET  /health  - Health check")
    print("=" * 70)
    
    app.run(host='0.0.0.0', port=port, debug=True)

