@echo off
echo ================================
echo  INSURANCE RISK PLATFORM
echo  Kenexai Hackathon 2k26
echo  Starting Docker container...
echo ================================

set GROQ_API_KEY=YOUR_API_KEY

echo Checking Docker is running...
docker info > nul 2>&1
if errorlevel 1 (
    echo ERROR: Docker Desktop is not running!
    echo Please start Docker Desktop first.
    pause
    exit /b 1
)

echo Docker is running. Starting application...
docker-compose up --build

pause