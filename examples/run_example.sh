#!/bin/bash

set -e

echo "🚕 NYC Taxi Challenge - Example Endpoint Docker Setup"
echo "========================================================"

# Build the Docker image
echo "Building Docker image..."
docker build -f Dockerfile.example -t laia-example-endpoint .

echo ""
echo "Build complete!"
echo ""
echo "To run the container:"
echo "  docker run -p 9001:9001 laia-example-endpoint"
echo ""
echo "Or run in detached mode:"
echo "  docker run -d -p 9001:9001 --name example-endpoint laia-example-endpoint"
echo ""
echo "To stop the container:"
echo "  docker stop example-endpoint"
echo "  docker rm example-endpoint"
echo ""
echo "Your endpoint will be available at: http://YOUR_IP:9001/predict"
echo "========================================================"

