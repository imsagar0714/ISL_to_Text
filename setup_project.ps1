$ErrorActionPreference = "Stop"

Write-Host "Setting up the ISL project environment..." -ForegroundColor Cyan

if (-not (Test-Path ".venv")) {
    Write-Host "Creating Python 3.11 virtual environment..." -ForegroundColor Yellow
    py -3.11 -m venv --without-pip .venv
    try {
        .\.venv\Scripts\python.exe -m ensurepip --upgrade --default-pip
    }
    catch {
        Write-Host "ensurepip reported an issue; verifying whether pip is already usable..." -ForegroundColor DarkYellow
    }
}

.\.venv\Scripts\python.exe -m pip --version | Out-Null

Write-Host "Installing backend dependencies..." -ForegroundColor Yellow
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

Write-Host "Installing frontend dependencies..." -ForegroundColor Yellow
Push-Location frontend
npm install
Pop-Location

if (-not (Test-Path "backend\\model\\holistic_landmarker.task")) {
    Write-Host "Downloading MediaPipe holistic task asset..." -ForegroundColor Yellow
    curl.exe -L "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/1/holistic_landmarker.task" -o "backend\\model\\holistic_landmarker.task"
}

Write-Host "Setup complete." -ForegroundColor Green
