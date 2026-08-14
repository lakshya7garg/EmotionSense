import time
import os
import json
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from face_detector import FaceDetector
from model import EmotionClassifier

app = FastAPI(
    title="EmotionSense — Real-Time Facial Emotion Recognition API",
    description="Real-time facial expression classification backend.",
    version="2.0.0",
)

# Enable CORS for local client execution
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global lazy singletons
_face_detector = None
_classifier = None


def get_detector():
    global _face_detector
    if _face_detector is None:
        _face_detector = FaceDetector()
    return _face_detector


def get_classifier():
    global _classifier
    if _classifier is None:
        _classifier = EmotionClassifier()
    return _classifier


class FramePayload(BaseModel):
    image: str


@app.get("/health")
def health_check():
    classifier = get_classifier()
    return {
        "status": "online",
        "service": "EmotionSense Analytics Engine",
        "model_status": classifier.metadata.get("status", "Active"),
        "val_accuracy": classifier.metadata.get("val_accuracy"),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


@app.get("/model/info")
def model_info():
    """Returns actual training metrics, validation accuracy, and architecture specs."""
    classifier = get_classifier()
    return classifier.metadata


@app.post("/predict")
def predict_frame(payload: FramePayload):
    start_time = time.time()
    detector = get_detector()
    classifier = get_classifier()

    img = detector.decode_base64_image(payload.image)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid base64 image data")

    detected, bbox, face_crop = detector.detect_and_crop(img)
    inference_ms = round((time.time() - start_time) * 1000, 2)

    if not detected:
        return {
            "face_detected": False,
            "bounding_box": None,
            "dominant_emotion": None,
            "emotions": {k: 0.0 for k in classifier.classes},
            "confidence": 0.0,
            "inference_ms": inference_ms,
            "fps": round(1000 / max(inference_ms, 1), 1),
        }

    emotions_dict, dominant = classifier.predict_emotion(face_crop)
    confidence = round(emotions_dict[dominant], 4) if emotions_dict and dominant else 0.0

    return {
        "face_detected": True,
        "bounding_box": bbox,
        "dominant_emotion": dominant,
        "emotions": emotions_dict,
        "confidence": confidence,
        "inference_ms": inference_ms,
        "fps": round(1000 / max(inference_ms, 1), 1),
    }


@app.websocket("/ws/predict")
async def websocket_predict(websocket: WebSocket):
    await websocket.accept()
    detector = get_detector()
    classifier = get_classifier()
    last_frame_time = time.time()

    try:
        while True:
            data = await websocket.receive_text()
            start_time = time.time()

            try:
                if data.startswith("{"):
                    payload = json.loads(data)
                    image_str = payload.get("image", "")
                else:
                    image_str = data
            except Exception:
                image_str = data

            img = detector.decode_base64_image(image_str)
            if img is None:
                await websocket.send_json({
                    "face_detected": False,
                    "error": "Failed to decode frame",
                })
                continue

            detected, bbox, face_crop = detector.detect_and_crop(img)
            inference_ms = round((time.time() - start_time) * 1000, 2)

            now = time.time()
            fps = round(1.0 / max(now - last_frame_time, 0.001), 1)
            last_frame_time = now

            if not detected:
                await websocket.send_json({
                    "face_detected": False,
                    "bounding_box": None,
                    "dominant_emotion": None,
                    "emotions": {k: 0.0 for k in classifier.classes},
                    "confidence": 0.0,
                    "inference_ms": inference_ms,
                    "fps": fps,
                })
            else:
                emotions_dict, dominant = classifier.predict_emotion(face_crop)
                confidence = round(emotions_dict[dominant], 4) if emotions_dict and dominant else 0.0

                await websocket.send_json({
                    "face_detected": True,
                    "bounding_box": bbox,
                    "dominant_emotion": dominant,
                    "emotions": emotions_dict,
                    "confidence": confidence,
                    "inference_ms": inference_ms,
                    "fps": fps,
                })

    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[WebSocket] Connection closed: {e}")


# Serve frontend directly at root /
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")


@app.get("/")
def read_root():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.get("/styles.css")
def read_styles():
    return FileResponse(os.path.join(FRONTEND_DIR, "styles.css"), media_type="text/css")


@app.get("/app.js")
def read_js():
    return FileResponse(os.path.join(FRONTEND_DIR, "app.js"), media_type="application/javascript")


if __name__ == "__main__":
    import uvicorn
    print("[EmotionSense] Launching FastAPI server on http://127.0.0.1:8000 ...", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=8000)
