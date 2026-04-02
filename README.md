# Flask Face Emotion Detector

Webcam-based facial emotion detection app using Flask. **DeepFace** is used first when installed; if analysis fails, **FER** is used as a fallback.

## Features

- Real-time webcam frame inference
- Emotions (7 labels): `happy`, `sad`, `angry`, `surprised`, `neutral`, `fear`, `disgust`
- Confidence output for current prediction
- Live trend graph for recent frames

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
python app.py
```

Open [http://localhost:5000](http://localhost:5000).

## API

- `POST /predict_frame` with form-data key `frame` (image file)
- `GET /emotion_trends` returns recent trend series

## Notes

- First run may take extra time while model weights initialize.
- Good lighting and front-facing pose improve detection quality.
- **Speed vs model:** default is **DeepFace first** (`EMOTION_ENGINE=deepface_first`), then FER if DeepFace fails. For lower latency, use `$env:EMOTION_ENGINE="fer"`.
- Optional env (PowerShell examples):
  - `$env:EMOTION_ENGINE="deepface_first"` — default; try DeepFace, then FER on failure.
  - `$env:EMOTION_ENGINE="fer"` — FER only, faster.
  - `$env:EMOTION_SMOOTH_FRAMES="1"` — default, almost no temporal lag. Use `3`–`5` only if you want steadier labels (adds delay).
  - `$env:EMOTION_MAX_FRAME_WIDTH="480"` — smaller = faster uploads/inference.
  - `$env:DEEPFACE_DETECTOR_BACKEND="opencv"` (default) or `retinaface`, `mtcnn`, etc.
- If DeepFace is not installed, `deepface_first` falls back to FER.
