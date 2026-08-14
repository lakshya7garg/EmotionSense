import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'backend'))

from dataset_utils import EMOTION_CLASSES, generate_benchmark_dataset
from model import EmotionClassifier


def test_inference_diversity():
    print("=" * 60)
    print(" EmotionSense Inference Sanity Test ")
    print("=" * 60)

    classifier = EmotionClassifier()
    print(f"Loaded Model Status: {classifier.metadata.get('status')}")
    print(f"Loaded Model Accuracy: {classifier.metadata.get('val_accuracy')}")
    print(f"Label Mapping: {classifier.metadata.get('class_index_to_label')}")

    bundle = generate_benchmark_dataset(num_samples_per_class=20, seed=123)
    X_val = bundle["X_val"]
    y_val = bundle["y_val"]

    correct = 0
    total = len(y_val)

    for i in range(total):
        sample = X_val[i]
        true_label = EMOTION_CLASSES[y_val[i]]
        probs, pred_label = classifier.predict_emotion(sample)

        if pred_label == true_label:
            correct += 1

        if i < 7:
            top_prob = probs[pred_label] * 100
            short_probs = {k: round(v, 2) for k, v in probs.items()}
            print(f"Sample {i+1}: True='{true_label:<8}' | Pred='{pred_label:<8}' ({top_prob:.1f}%) | Probs: {short_probs}")

    accuracy = (correct / total) * 100
    print("-" * 60)
    print(f"Validation Test Accuracy: {accuracy:.1f}% ({correct}/{total})")
    print("=" * 60)


if __name__ == '__main__':
    test_inference_diversity()
