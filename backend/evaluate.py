import argparse
import json
import os

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from dataset_utils import load_split_from_disk
from labels import EMOTION_CLASSES, class_index_to_label
from model import MODEL_PATH
from preprocessing import preprocessing_spec


def evaluate_model(model_path=MODEL_PATH, dataset_dir=r"D:\Projects\EmotionSense\images", split="validation", json_out=None):
    print("=" * 72)
    print(" EmotionSense Standalone Model Evaluator ")
    print("=" * 72)
    split_dir = os.path.join(dataset_dir, split)
    X, y_true, class_counts = load_split_from_disk(split_dir)

    print(f"[Eval] Model: {os.path.abspath(model_path)}")
    print(f"[Eval] Split: {os.path.abspath(split_dir)}")
    print(f"[Eval] Label mapping: {class_index_to_label()}")
    print(f"[Eval] Preprocessing: {preprocessing_spec()}")

    model = tf.keras.models.load_model(model_path)
    if model.input_shape[1:] != (48, 48, 1):
        raise ValueError(f"Model input shape {model.input_shape} does not match expected (None, 48, 48, 1)")
    if model.output_shape[-1] != len(EMOTION_CLASSES):
        raise ValueError(f"Model output classes {model.output_shape[-1]} != labels count {len(EMOTION_CLASSES)}")

    probs = model.predict(X, batch_size=64, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(EMOTION_CLASSES))))
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(EMOTION_CLASSES))),
        target_names=EMOTION_CLASSES,
        digits=4,
        zero_division=0,
        output_dict=True,
    )

    print(f"Accuracy: {acc:.4f} ({acc * 100:.2f}%)")
    print("Per-class report:")
    print(classification_report(
        y_true,
        y_pred,
        labels=list(range(len(EMOTION_CLASSES))),
        target_names=EMOTION_CLASSES,
        digits=4,
        zero_division=0,
    ))
    print("Confusion matrix rows=true, cols=pred:")
    print("labels:", EMOTION_CLASSES)
    print(cm)

    metrics = {
        "model": os.path.abspath(model_path),
        "split": os.path.abspath(split_dir),
        "accuracy": float(acc),
        "labels": EMOTION_CLASSES,
        "class_index_to_label": class_index_to_label(),
        "preprocessing": preprocessing_spec(),
        "class_counts": class_counts,
        "confusion_matrix": cm.astype(int).tolist(),
        "classification_report": report_dict,
    }
    if json_out:
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
            f.write("\n")
        print(f"[Eval] Wrote metrics JSON to {json_out}")
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate an EmotionSense checkpoint")
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--dataset-dir", default=r"D:\Projects\EmotionSense\images")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()
    evaluate_model(args.model, args.dataset_dir, args.split, args.json_out)
