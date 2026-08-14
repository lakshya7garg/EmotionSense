import cv2
import numpy as np
from labels import EMOTION_CLASSES, class_index_to_label

INPUT_SIZE = (48, 48)
FACE_CROP_PADDING_RATIO = 0.08
RESIZE_INTERPOLATION_NAME = "INTER_AREA"
RESIZE_INTERPOLATION = cv2.INTER_AREA
APPLY_HISTOGRAM_EQUALIZATION = False
NORMALIZATION_NAME = "minus1_plus1_fixed_127_5"


def preprocessing_spec():
    return {
        "input_size": list(INPUT_SIZE),
        "color_space": "grayscale",
        "histogram_equalization": APPLY_HISTOGRAM_EQUALIZATION,
        "resize_interpolation": RESIZE_INTERPOLATION_NAME,
        "normalization": NORMALIZATION_NAME,
        "output_shape": [48, 48, 1],
        "output_dtype": "float32",
        "output_range": [-1.0, 1.0],
        "face_crop_padding_ratio": FACE_CROP_PADDING_RATIO,
        "label_mapping": class_index_to_label(),
    }


def preprocess_gray_image(gray_image):
    """
    Shared training and inference preprocessing after a grayscale face ROI is available.
    """
    if gray_image is None:
        raise ValueError("gray_image cannot be None")

    gray = np.asarray(gray_image)
    if gray.ndim == 3:
        if gray.shape[2] == 1:
            gray = gray[:, :, 0]
        else:
            raise ValueError(f"Expected grayscale image, got shape {gray.shape}")
    if gray.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {gray.shape}")

    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)

    if APPLY_HISTOGRAM_EQUALIZATION:
        gray = cv2.equalizeHist(gray)

    if gray.shape != (INPUT_SIZE[1], INPUT_SIZE[0]):
        gray = cv2.resize(gray, INPUT_SIZE, interpolation=RESIZE_INTERPOLATION)

    normalized = (gray.astype(np.float32) - 127.5) / 127.5
    return normalized.reshape(INPUT_SIZE[1], INPUT_SIZE[0], 1).astype(np.float32)


def preprocess_image_file(image_path):
    img_gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        return None
    return preprocess_gray_image(img_gray)


def preprocess_bgr_face_roi(image_bgr_or_gray):
    if image_bgr_or_gray is None:
        raise ValueError("image_bgr_or_gray cannot be None")
    arr = np.asarray(image_bgr_or_gray)
    if arr.ndim == 3:
        gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    else:
        gray = arr
    return preprocess_gray_image(gray)
