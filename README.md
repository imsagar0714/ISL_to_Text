# Real-Time Indian Sign Language to Text and Speech

This project is a complete local ISL recognition stack with:

- FastAPI backend for REST + WebSocket streaming
- MediaPipe-based landmark extraction
- PyTorch CNN-LSTM gesture classification
- Sentence formation, confidence display, grammar cleanup, and logging
- gTTS-based speech synthesis with a Tacotron2-ready service abstraction
- React frontend for webcam capture and live output
- helper PowerShell scripts for setup, training, and local startup

## Project Structure

```text
backend/
  app.py
  model/
    dataset.py
    network.py
    preprocessing.py
    train.py
    vocabulary.py
  routes/
    http.py
    ws.py
  services/
    grammar_service.py
    inference_service.py
    realtime_pipeline.py
    sentence_builder.py
    tts_service.py
  utils/
    config.py
    feature_extractor.py
    frame_utils.py
    logging.py
frontend/
  src/
    components/
    pages/
requirements.txt
README.md
```

## Pipeline

The runtime follows the requested flow:

`Video Input -> Frame Processing -> MediaPipe Landmark Extraction -> Feature Vector -> CNN-LSTM Model -> Text Output -> Text-to-Speech -> Audio Output`

Implementation notes:

- MediaPipe Holistic is used to read both hands, face, and upper-body pose.
- A 193-dimensional per-frame descriptor is built from normalized hand coordinates plus compact face and pose geometry derived from the extracted landmarks.
- A 16-frame sliding window is smoothed before classification.
- Each frame is padded from 193 to 196 values and reshaped to `14 x 14` so the CNN can act as a spatial encoder before the LSTM models time.

## Feature Design

- Hands: `21 x 3` landmarks per hand, normalized around the wrist
- Face: 140 sampled facial landmarks, compressed into a 45-value summary descriptor
- Pose: 11 upper-body keypoints, normalized around the shoulders
- Final per-frame vector: `193`
- Temporal window: `16` frames

## Model Architecture

- CNN block:
  - `Conv2D(64) + BatchNorm + ReLU + MaxPool`
  - `Conv2D(128) + BatchNorm + ReLU + MaxPool`
  - `Conv2D(256) + BatchNorm + ReLU + MaxPool`
- Sequence model:
  - `LSTM(256)`
  - `Dropout(0.3)`
- Output:
  - `Dense -> Softmax` over `200` classes

## Dataset Strategy

There is no real ISL dataset in this workspace, so the trainer includes a synthetic sequence generator:

- `200` classes
- shared vocabulary of meaningful labels plus filler mock classes
- synthetic temporal patterns with per-class motion signatures

This keeps the full training and inference path runnable locally while preserving the production shape of the pipeline.

## Setup

### 1. Recommended Python environment

For the cleanest dependency installation path, use Python `3.11`.

On Windows:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If you stay on Python `3.13`, some multimedia / ML packages may need newer wheels than your local machine currently has.

### 2. Install frontend dependencies

```powershell
cd frontend
npm install
cd ..
```

### 3. Download the MediaPipe holistic task asset

The current MediaPipe package on this machine exposes the newer Tasks API, so the project expects a local task bundle at `backend/model/holistic_landmarker.task`.

```powershell
curl.exe -L "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/1/holistic_landmarker.task" -o "backend\model\holistic_landmarker.task"
```

### 4. Train the CNN-LSTM model

```powershell
python -m backend.model.train --epochs 6 --batch-size 32 --samples-per-class 12
```

This saves:

- `backend/model/isl_cnn_lstm.pt`
- `backend/model/labels.json`

If the checkpoint is missing, the backend still runs in a deterministic fallback demo mode so the UI remains usable during setup.

### 5. Start the backend

```powershell
uvicorn backend.app:app --reload --host 0.0.0.0 --port 8000
```

### 6. Start the frontend

```powershell
cd frontend
npm run dev
```

Open `http://localhost:5173`.

### PowerShell helper scripts

If you want a shorter setup path on Windows:

```powershell
.\setup_project.ps1
.\train_model.ps1
.\run_backend.ps1
.\run_frontend.ps1
```

## Runtime Commands

Backend health check:

```powershell
curl http://localhost:8000/api/health
```

Replay speech from text:

```powershell
curl -X POST http://localhost:8000/api/tts ^
  -H "Content-Type: application/json" ^
  -d "{\"text\":\"Hello from the ISL system.\"}"
```

## How It Works End-to-End

1. The React client opens the webcam and streams JPEG frames to the backend over WebSockets.
2. The backend decodes each frame and extracts MediaPipe hand, face, and pose landmarks.
3. A normalized 193-value feature vector is generated for each frame.
4. A 16-frame temporal buffer is smoothed and passed into the CNN-LSTM classifier.
5. The predicted gesture, confidence, and top-k classes are returned to the UI.
6. Stable gestures are committed into a sentence buffer.
7. Grammar cleanup formats the sentence for display.
8. gTTS synthesizes audio for committed text and the frontend plays it back.

## API Summary

- `GET /api/health`
- `POST /api/predict`
- `POST /api/tts`
- `WS /ws/stream`

### `POST /api/predict`

Request body:

```json
{
  "frames": ["data:image/jpeg;base64,..."]
}
```

### `WS /ws/stream`

Client message:

```json
{
  "type": "frame",
  "frame": "data:image/jpeg;base64,...",
  "timestamp": 1710000000000
}
```

Server response:

```json
{
  "type": "prediction",
  "prediction": "Hello",
  "raw_label": "HELLO",
  "confidence": 0.82,
  "top_k": [
    { "label": "HELLO", "confidence": 0.82 },
    { "label": "THANK_YOU", "confidence": 0.09 },
    { "label": "PLEASE", "confidence": 0.03 }
  ],
  "sentence": "Hello.",
  "tokens": ["HELLO"],
  "audio_base64": null,
  "latency_ms": 84.2,
  "window_fill": 16,
  "window_target": 16,
  "status": "predicting",
  "mode": "trained-model",
  "detections": {
    "mediapipe_available": true,
    "hands_detected": 2,
    "face_detected": true,
    "pose_detected": true
  }
}
```

## Upgrade Path

- Replace `GTTSService` in `backend/services/tts_service.py` with a Tacotron2 or Coqui-backed implementation
- Swap the synthetic dataset with a real ISL landmark dataset
- Add persistent transcript storage
- Add user-level speaker preferences and multilingual output

## Logging

Application logs are written to:

`backend/logs/app.log`
