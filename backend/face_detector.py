import cv2
import numpy as np
import base64

FACE_CROP_PADDING_RATIO = 0.08
INPUT_SIZE = (48, 48)


def preprocess_face_roi(gray_roi):
    """Resize to 48x48 and normalize to [-1, +1] — matches training preprocessing."""
    if gray_roi is None or gray_roi.size == 0:
        return None
    resized = cv2.resize(gray_roi, INPUT_SIZE, interpolation=cv2.INTER_AREA)
    normalized = (resized.astype(np.float32) - 127.5) / 127.5
    return normalized.reshape(INPUT_SIZE[1], INPUT_SIZE[0], 1)


class FaceDetector:
    def __init__(self):
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            print("[FaceDetector] Warning: Could not load Haar Cascade from default path!")

    def decode_base64_image(self, base64_str):
        """Decodes base64 image string into an OpenCV BGR numpy array."""
        try:
            if "," in base64_str:
                base64_str = base64_str.split(",", 1)[1]
            image_bytes = base64.b64decode(base64_str)
            nparr = np.frombuffer(image_bytes, np.uint8)
            return cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        except Exception as e:
            print(f"[FaceDetector] Error decoding base64 image: {e}")
            return None

    def detect_and_crop(self, image_bgr):
        """
        Detects the largest face in a BGR frame and returns the shared 48x48x1 tensor.
        """
        if image_bgr is None:
            return False, None, None

        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        gray_eq = cv2.equalizeHist(gray)

        faces = self.face_cascade.detectMultiScale(
            gray_eq,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        if len(faces) == 0:
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.15,
                minNeighbors=4,
                minSize=(30, 30)
            )

        if len(faces) == 0:
            return False, None, None

        x, y, w, h = [int(v) for v in max(faces, key=lambda rect: rect[2] * rect[3])]
        img_h, img_w = gray.shape[:2]
        pad_x = int(w * FACE_CROP_PADDING_RATIO)
        pad_y = int(h * FACE_CROP_PADDING_RATIO)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(img_w, x + w + pad_x)
        y2 = min(img_h, y + h + pad_y)
        face_roi = image_bgr[y1:y2, x1:x2]

        if face_roi.size == 0:
            return False, None, None

        bbox = {
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "frame_width": img_w,
            "frame_height": img_h
        }
        return True, bbox, face_roi
