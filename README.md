# EmotionSense — Real-Time Facial Emotion Recognition

EmotionSense is a healthcare-analytics-oriented monitoring application that captures real-time webcam video feeds, detects human faces using OpenCV, and classifies facial expressions across 7 core emotion categories (`HAPPY`, `NEUTRAL`, `SAD`, `SURPRISE`, `ANGRY`, `FEAR`, `DISGUST`) using a custom TensorFlow/Keras Convolutional Neural Network (CNN).

The application is built with a **clinical, calm, and precise lab-instrument aesthetic** — avoiding consumer SaaS design cliches (no vibrant gradients, no glassmorphism, no rounded cards with soft shadows, zero marketing emojis).

---

## 🌟 Key Features & Highlights

- **Direct Access Architecture**: Zero authentication walls, login friction, or onboarding popups. The app loads directly into the clinical camera and real-time analytics interface on launch.
- **Hybrid Streaming Pipeline**: Bi-directional low-latency **WebSocket (`/ws/predict`)** streaming (~10 FPS) paired with automatic fallback to **REST HTTP POST (`/predict`)**.
- **Jitter-Free Linear Smoothing**: Client-side Exponential Moving Average (EMA) probability interpolation prevents visual meter jitter across frame transitions.
- **OpenCV Face Detection**: Real-time facial ROI localization using OpenCV Haar Cascades with thin-line 2D canvas bounding box and corner reticle brackets (`┌ ┐ └ ┘`).
- **Low Confidence Alert**: Subtle hint banner triggered when top emotion confidence drops below 30% to guide lighting or framing adjustments.
- **Dynamic Model Telemetry**: About section dynamically fetches actual achieved validation accuracy from trained model metadata (`/model/info`).
- **Privacy Assurance**: All video processing occurs in-memory in real-time. No frames, video data, or facial images are written to disk or transmitted to third parties.

---

## 📐 Design System & Aesthetic Principles

- **Color Palette**: Off-white paper background (`#FAFAF8`), 1px hairline borders (`rgba(0,0,0,0.08)` / `#E2E8F0`), and a single restrained slate ink blue accent (`#1E293B`).
- **Typography**: Dual-font pairing combining **IBM Plex Sans** for clinical section titles and **IBM Plex Mono** for numeric percentages, FPS, inference latencies, and metadata.
- **Tonal Color Scale**: Emotion meter bars utilize a monochromatic tonal scale (`#1E293B`, `#475569`, `#94A3B8`) rather than a rainbow array to maintain a serious instrument UI feel.
- **Understated Footer Credit**: `Made with ❤️ by Lakshya Garg` placed subtly at the bottom of the page.

---

## 📂 Repository File Structure

```
EmotionSense/
├── backend/
│   ├── app.py              # FastAPI Web Service & WebSocket router
│   ├── model.py            # TensorFlow/Keras CNN Architecture & Inference Engine
│   ├── face_detector.py    # OpenCV Haar Cascade Face Detector & Cropper
│   ├── train.py            # CNN Training Pipeline & Validation Evaluator
│   └── dataset_utils.py    # FER2013/FERPlus Data Preprocessing & Class Weighting
├── frontend/
│   ├── index.html          # Clinical Editorial Web Interface
│   ├── app.js              # Client-side Camera, WebSocket, & EMA Interpolator
│   └── styles.css          # Design System CSS (Hairline borders, IBM Plex fonts)
├── models/
│   ├── emotionsense_cnn.keras  # Trained TensorFlow CNN Checkpoint
│   └── model_metadata.json     # Model Validation Accuracy & Training Metadata
├── tests/
│   ├── test_inference.py   # Prediction Probability Vector Sanity Test
│   └── test_system.py      # End-to-End System & API Verification Test
├── requirements.txt        # Python Dependencies
├── README.md               # Documentation
└── .gitignore              # Git Ignore Specifications
```

---

## 🚀 Setup & Installation Instructions

### Prerequisites
- Python 3.9+ (Python 3.13 tested)
- Modern Web Browser with camera permission support (Chrome, Firefox, Edge, Safari)

### 1. Clone & Environment Setup
```bash
git clone https://github.com/your-username/EmotionSense.git
cd EmotionSense

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Linux / macOS:
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Model Training (Optional - Pre-trained weights included in models/)
To train or fine-tune the CNN model:
```bash
python backend/train.py
```
This script will:
- Train the CNN architecture with class-weighted loss and learning rate reduction on plateau.
- Export trained model weights to `models/emotionsense_cnn.keras` and metadata to `models/model_metadata.json`.

### 4. Run Verification Tests
```bash
python tests/test_system.py
python tests/test_inference.py
```

### 5. Run Server
```bash
python backend/app.py
```
or via Uvicorn directly:
```bash
uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```

### 6. Access Application
Open `http://localhost:8000` in your web browser. Grant camera access and click **[START MONITORING]**.

---

## 📡 API Reference

### `GET /health`
Returns system status and model initialization state.

### `GET /model/info`
Returns actual training validation accuracy, dataset metrics, and architecture specs.

### `POST /predict`
Accepts a JSON payload containing base64 image data and returns frame analysis:
```json
{
  "face_detected": true,
  "bounding_box": {
    "x": 140,
    "y": 80,
    "w": 180,
    "h": 180,
    "frame_width": 320,
    "frame_height": 240
  },
  "dominant_emotion": "happy",
  "emotions": {
    "happy": 0.742,
    "neutral": 0.185,
    "surprise": 0.041,
    "sad": 0.012,
    "angry": 0.008,
    "fear": 0.007,
    "disgust": 0.005
  },
  "confidence": 0.742,
  "inference_ms": 12.4,
  "fps": 10.2
}
```

### `WebSocket /ws/predict`
Real-time bi-directional streaming endpoint. Receives stringified JSON with base64 frames and returns JSON prediction events.

---

## 🔒 Privacy Assurance

EmotionSense operates strictly within the local session context. Frame data captured by `getUserMedia` is processed transiently in memory for inference and immediately discarded. No video files, image frames, or biometrics are logged or stored.

---

## 👤 Author & Credits

Made with ❤️ by **Lakshya Garg**
