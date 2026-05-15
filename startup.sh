#!/bin/bash
echo "================================"
echo " INSURANCE RISK PLATFORM"
echo " Kenexai Hackathon 2k26"
echo " Starting Docker container..."
echo "================================"

export GROQ_API_KEY=YOUR_API_KEY

echo "Checking Docker is running..."
if ! docker info > /dev/null 2>&1; then
    echo "ERROR: Docker is not running!"
    echo "Please start Docker first."
    exit 1
fi

echo "Docker is running. Starting application..."
docker-compose up --build