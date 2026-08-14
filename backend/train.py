import argparse
import json
import os
import sys
import time

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (
    CSVLogger,
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "emotionsense_cnn.keras")
METADATA_PATH = os.path.join(BASE_DIR, "models", "model_metadata.json")
TRAINING_LOG_PATH = os.path.join(BASE_DIR, "models", "training_log.csv")
LABELS_PATH = os.path.join(BASE_DIR, "models", "labels.json")

# --- Fixed alphabetical class order (matches sorted folder names) ---
CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMG_SIZE = (48, 48)


def write_labels_json():
    """Write labels.json from the fixed alphabetical class list."""
    mapping = {str(i): label for i, label in enumerate(CLASSES)}
    os.makedirs(os.path.dirname(LABELS_PATH), exist_ok=True)
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2)
        f.write("\n")
    print(f"[Train] labels.json written: {mapping}")


def build_emotion_cnn(input_shape=(48, 48, 1), num_classes=7):
    """Build the EmotionSense CNN architecture."""
    from tensorflow.keras import layers, models

    model = models.Sequential([
        layers.Input(shape=input_shape),

        layers.Conv2D(48, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(48, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.20),

        layers.Conv2D(96, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(96, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(160, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(160, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.30),

        layers.Flatten(),
        layers.Dense(256),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.45),
        layers.Dense(num_classes, activation='softmax')
    ], name="EmotionSense_CNN")
    return model


def compute_class_weights(train_dir):
    """Compute inverse-frequency class weights from folder counts."""
    from sklearn.utils.class_weight import compute_class_weight

    counts = []
    for cls in CLASSES:
        cls_dir = os.path.join(train_dir, cls)
        n = len([f for f in os.listdir(cls_dir) if os.path.isfile(os.path.join(cls_dir, f))])
        counts.append(n)
        print(f"  {cls}: {n} images")

    total = sum(counts)
    print(f"  TOTAL: {total}")

    # Build a flat label array for sklearn
    y_flat = []
    for idx, count in enumerate(counts):
        y_flat.extend([idx] * count)
    y_flat = np.array(y_flat)

    weights = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=y_flat)
    return {i: float(w) for i, w in enumerate(weights)}


def preprocess_for_model(img):
    """Rescale uint8 [0,255] -> float32 [-1, +1]."""
    return (img.astype(np.float32) - 127.5) / 127.5


def train_model(epochs=30, batch_size=64, dataset_dir=None, resume=False):
    if dataset_dir is None:
        dataset_dir = os.path.join(BASE_DIR, "images")

    train_dir = os.path.join(dataset_dir, "train")
    val_dir = os.path.join(dataset_dir, "validation")

    if not os.path.isdir(train_dir):
        print(f"[ERROR] Training directory not found: {train_dir}")
        sys.exit(1)
    if not os.path.isdir(val_dir):
        print(f"[ERROR] Validation directory not found: {val_dir}")
        sys.exit(1)

    print("=" * 60)
    print(" EmotionSense Training Pipeline")
    print("=" * 60)

    # Step 1: Write labels.json (single source of truth)
    write_labels_json()

    # Step 2: Count and compute class weights
    print("\n[Train] Class distribution (train):")
    class_weights = compute_class_weights(train_dir)
    print(f"[Train] Class weights: {class_weights}")

    # Step 3: Data generators using flow_from_directory
    # This enforces alphabetical class ordering automatically
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_for_model,
        rotation_range=10,
        width_shift_range=0.08,
        height_shift_range=0.08,
        zoom_range=0.08,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    val_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_for_model,
    )

    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        color_mode="grayscale",
        classes=CLASSES,  # Explicit class order -- matches labels.json
        class_mode="sparse",
        batch_size=batch_size,
        shuffle=True,
        interpolation="nearest",
    )

    val_gen = val_datagen.flow_from_directory(
        val_dir,
        target_size=IMG_SIZE,
        color_mode="grayscale",
        classes=CLASSES,  # Same explicit class order
        class_mode="sparse",
        batch_size=batch_size,
        shuffle=False,
        interpolation="nearest",
    )

    # Verify class indices match expected order
    print(f"\n[Train] Generator class_indices: {train_gen.class_indices}")
    expected = {cls: i for i, cls in enumerate(CLASSES)}
    assert train_gen.class_indices == expected, (
        f"Class index mismatch! Generator: {train_gen.class_indices}, Expected: {expected}"
    )
    print("[Train] OK - Class indices verified: matches labels.json order")

    # Step 4: Build or resume model
    tf.keras.backend.clear_session()

    if resume and os.path.exists(MODEL_PATH):
        print(f"\n[Train] Resuming from checkpoint: {MODEL_PATH}")
        model = tf.keras.models.load_model(MODEL_PATH)
    else:
        print("\n[Train] Building fresh model...")
        model = build_emotion_cnn(input_shape=(48, 48, 1), num_classes=len(CLASSES))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    # Step 5: Callbacks -- save EVERY epoch + save best
    callbacks = [
        ModelCheckpoint(
            filepath=MODEL_PATH,
            monitor="val_loss",
            save_best_only=False,  # Save every epoch so progress isn't lost
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=MODEL_PATH.replace(".keras", "_best.keras"),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            verbose=1,
            min_lr=1e-6,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
        CSVLogger(TRAINING_LOG_PATH, append=resume),
    ]

    # Step 6: Train
    start_time = time.time()
    print(f"\n[Train] Starting training: {epochs} epochs, batch_size={batch_size}")
    print(f"[Train] Train samples: {train_gen.samples}, Val samples: {val_gen.samples}")

    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )
    training_time = time.time() - start_time

    # Step 7: Evaluate best model
    best_path = MODEL_PATH.replace(".keras", "_best.keras")
    if os.path.exists(best_path):
        best_model = tf.keras.models.load_model(best_path)
    else:
        best_model = model

    val_loss, val_acc = best_model.evaluate(val_gen, verbose=0)

    # Copy best to main model path
    if os.path.exists(best_path):
        best_model.save(MODEL_PATH)
        print(f"[Train] Copied best model -> {MODEL_PATH}")

    # Step 8: Save metadata
    history_dict = {
        "loss": [float(v) for v in history.history["loss"]],
        "accuracy": [float(v) for v in history.history["accuracy"]],
        "val_loss": [float(v) for v in history.history["val_loss"]],
        "val_accuracy": [float(v) for v in history.history["val_accuracy"]],
    }

    metadata = {
        "val_accuracy": round(float(val_acc), 4),
        "val_loss": round(float(val_loss), 4),
        "training_time_seconds": round(training_time, 1),
        "epochs_run": len(history.history["loss"]),
        "training_samples": int(train_gen.samples),
        "validation_samples": int(val_gen.samples),
        "dataset": os.path.abspath(dataset_dir),
        "classes": CLASSES,
        "class_index_to_label": {str(i): label for i, label in enumerate(CLASSES)},
        "labels_path": LABELS_PATH,
        "preprocessing": {
            "input_size": [48, 48],
            "color_space": "grayscale",
            "normalization": "minus1_plus1_fixed_127_5",
            "output_range": [-1.0, 1.0],
        },
        "num_classes": len(CLASSES),
        "model_path": MODEL_PATH,
        "architecture": "EmotionSense_CNN (3-block, BatchNorm, Dropout, class-weighted)",
        "history": history_dict,
        "training_log": TRAINING_LOG_PATH,
        "status": "Trained & Validated Checkpoint",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
        f.write("\n")

    print("\n" + "=" * 60)
    print(f" Training completed in {training_time:.1f}s")
    print(f" Epochs completed: {metadata['epochs_run']}")
    print(f" Best val_loss:     {val_loss:.4f}")
    print(f" Best val_accuracy: {val_acc * 100:.2f}%")
    print(f" Saved model:    {MODEL_PATH}")
    print(f" Saved metadata: {METADATA_PATH}")
    print("=" * 60)

    return best_model, metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train EmotionSense CNN")
    parser.add_argument("--dataset-dir", default=None,
                        help="Path to dataset with train/ and validation/ subfolders")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from existing checkpoint")
    args = parser.parse_args()
    train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        dataset_dir=args.dataset_dir,
        resume=args.resume,
    )
