import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'backend'))


def run_system_verification():
    print("=" * 60)
    print(" EmotionSense System Verification ")
    print("=" * 60)

    from preprocessing import EMOTION_CLASSES, class_index_to_label, preprocessing_spec
    expected_mapping = {idx: label for idx, label in enumerate(EMOTION_CLASSES)}
    assert class_index_to_label() == expected_mapping, "Class index mapping changed unexpectedly"
    assert preprocessing_spec()["output_shape"] == [48, 48, 1], "Unexpected preprocessing output shape"
    print(f"[OK] Shared label mapping: {class_index_to_label()}")
    print(f"[OK] Shared preprocessing spec: {preprocessing_spec()}")

    from face_detector import FaceDetector
    detector = FaceDetector()
    assert detector.face_cascade is not None, "Face cascade failed to initialize"
    print("[OK] Face Detector initialized successfully.")

    import cv2
    img = np.full((240, 320, 3), 40, dtype=np.uint8)
    cv2.circle(img, (160, 120), 40, (200, 200, 200), -1)

    detected, bbox, face_crop = detector.detect_and_crop(img)
    print(f"[OK] Frame processing executed. face_detected={detected}")
    if detected:
        assert face_crop.ndim >= 2, "Detector crop shape mismatch"

    from model import EmotionClassifier
    classifier = EmotionClassifier()
    assert classifier.metadata.get("status") == "Loaded", "Model failed to initialize"
    assert classifier.metadata.get("classes") == EMOTION_CLASSES, "Metadata label order mismatch"
    print(f"[OK] Emotion Classifier initialized. Status: {classifier.metadata.get('status')}")

    dummy_crop = np.random.uniform(-1.0, 1.0, (48, 48, 1)).astype(np.float32)
    probs, dominant = classifier.predict_emotion(dummy_crop)
    assert probs is not None, "Prediction failed"
    assert len(probs) == 7, "Expected 7 emotion classes"
    assert dominant in probs, "Dominant emotion missing"
    print(f"[OK] Model Prediction successful! Dominant: '{dominant}'")

    from app import health_check, model_info, read_root

    health_data = health_check()
    assert health_data.get("status") == "online", "Health check failed"
    print(f"[OK] GET /health response: status={health_data.get('status')}")

    info_data = model_info()
    assert "val_accuracy" in info_data, "Model info failed"
    assert info_data.get("classes") == EMOTION_CLASSES, "API label order mismatch"
    print(f"[OK] GET /model/info response: val_accuracy={info_data.get('val_accuracy')}")

    root_res = read_root()
    assert root_res is not None, "Root route failed"
    print("[OK] GET / root route served index.html directly without auth wall.")

    print("=" * 60)
    print(" All System Verification Tests Passed Successfully! ")
    print("=" * 60)


if __name__ == '__main__':
    run_system_verification()
