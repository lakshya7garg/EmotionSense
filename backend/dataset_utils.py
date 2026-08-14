import os
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from labels import EMOTION_CLASSES, EMOTION_NAME_TO_IDX, EMOTION_DISPLAY_NAMES
from preprocessing import preprocess_image_file


def load_split_from_disk(split_dir):
    """
    Loads a split directory containing one subfolder per class label.
    Folder traversal follows models/labels.json, never os.listdir() runtime order.
    """
    X_list = []
    y_list = []
    class_counts = {label: 0 for label in EMOTION_CLASSES}

    print(f"[Dataset] Loading image split from {split_dir}...", flush=True)

    for category in EMOTION_CLASSES:
        cat_dir = os.path.join(split_dir, category)
        if not os.path.isdir(cat_dir):
            raise FileNotFoundError(f"Category directory missing: {cat_dir}")

        label_idx = EMOTION_NAME_TO_IDX[category]
        files = sorted(
            os.path.join(cat_dir, f)
            for f in os.listdir(cat_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        )

        for file_path in files:
            img_tensor = preprocess_image_file(file_path)
            if img_tensor is not None:
                X_list.append(img_tensor)
                y_list.append(label_idx)
                class_counts[category] += 1

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)
    print(f"[Dataset] Loaded {len(X_list)} samples from {os.path.basename(split_dir)}.", flush=True)
    print(f"[Dataset] Class counts: {class_counts}", flush=True)
    return X, y, class_counts


def load_full_dataset(dataset_dir=r"D:\Projects\EmotionSense\images"):
    train_dir = os.path.join(dataset_dir, "train")
    val_dir = os.path.join(dataset_dir, "validation")

    X_train, y_train, train_counts = load_split_from_disk(train_dir)
    X_val, y_val, val_counts = load_split_from_disk(val_dir)

    classes_array = np.arange(len(EMOTION_CLASSES), dtype=np.int32)
    weights = compute_class_weight(class_weight='balanced', classes=classes_array, y=y_train)
    class_weights_dict = {int(cls): float(weight) for cls, weight in zip(classes_array, weights)}

    print(f"[Dataset] Train samples: {X_train.shape[0]}, Validation samples: {X_val.shape[0]}.", flush=True)
    print(f"[Dataset] Class weights: {class_weights_dict}", flush=True)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "class_weights": class_weights_dict,
        "class_counts": {
            "train": train_counts,
            "validation": val_counts,
        },
    }
