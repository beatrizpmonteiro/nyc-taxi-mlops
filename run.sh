#!/bin/bash
set -e

echo "========================================"
echo "NYC Taxi — Prediction Service"
echo "========================================"

# build Docker image
echo "Building Docker image..."
docker build -f docker/Dockerfile -t nyc-taxi-mlops:latest .

# stop existing container if running
docker stop taxi-api 2>/dev/null || true
docker rm   taxi-api 2>/dev/null || true

# run container
echo "Starting container on port 9001..."
docker run -d \
  --name taxi-api \
  -p 9001:9001 \
  nyc-taxi-mlops:latest

echo ""
echo "Service running at: http://localhost:9001"
echo "Docs available at:  http://localhost:9001/docs"
echo "Health check:       http://localhost:9001/health"
echo "========================================"
