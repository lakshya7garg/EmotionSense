import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LABELS_PATH = os.path.join(BASE_DIR, "models", "labels.json")


def sorted_dataset_labels(dataset_dir):
    train_dir = os.path.join(dataset_dir, "train")
    if not os.path.isdir(train_dir):
        raise FileNotFoundError(f"Training directory not found: {train_dir}")
    labels = [name for name in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, name))]
    labels = sorted(labels)
    if not labels:
        raise ValueError(f"No class folders found in {train_dir}")
    return labels


def write_labels_from_dataset(dataset_dir, labels_path=DEFAULT_LABELS_PATH):
    labels = sorted_dataset_labels(dataset_dir)
    os.makedirs(os.path.dirname(labels_path), exist_ok=True)
    mapping = {str(idx): label for idx, label in enumerate(labels)}
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2)
        f.write("\n")
    return labels


def load_label_mapping(labels_path=DEFAULT_LABELS_PATH):
    if not os.path.exists(labels_path):
        raise FileNotFoundError(
            f"Missing labels file: {labels_path}. Run backend/train.py once to create it from sorted dataset folders."
        )
    with open(labels_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    sorted_keys = sorted(data.keys(), key=lambda key: int(key))
    expected_keys = [str(i) for i in range(len(sorted_keys))]
    if sorted_keys != expected_keys:
        raise ValueError(f"labels.json keys must be contiguous 0..N-1 strings; found {sorted_keys}")
    labels = [data[key] for key in sorted_keys]
    if len(set(labels)) != len(labels):
        raise ValueError(f"labels.json contains duplicate labels: {labels}")
    return labels, {label: idx for idx, label in enumerate(labels)}


def class_index_to_label(labels_path=DEFAULT_LABELS_PATH):
    labels, _ = load_label_mapping(labels_path)
    return {idx: label for idx, label in enumerate(labels)}


EMOTION_CLASSES, EMOTION_NAME_TO_IDX = load_label_mapping()
EMOTION_DISPLAY_NAMES = {label: label.upper() for label in EMOTION_CLASSES}
