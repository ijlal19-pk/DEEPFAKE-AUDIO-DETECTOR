"""
Evaluation script for the trained deepfake voice detector model.
Computes accuracy, EER, precision, recall, F1, and confusion matrix.
"""

import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.config import (
    BATCH_SIZE, NUM_WORKERS, CHECKPOINT_PATH, N_MELS, DROPOUT_RATE, CHANNELS
)
from training.model import DeepfakeVoiceDetector
from training.dataset import get_combined_test_dataset


def compute_eer(y_true, y_scores):
    """Compute Equal Error Rate (EER)."""
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1 - tpr
    # Find the threshold where FPR ≈ FNR
    idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[idx] + fnr[idx]) / 2
    eer_threshold = thresholds[idx]
    return eer, eer_threshold


def evaluate():
    """Run evaluation on the test set."""
    print("=" * 70)
    print("  DEEPFAKE VOICE DETECTOR - EVALUATION")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load model
    print("\nLoading model...")
    model = DeepfakeVoiceDetector(
        n_mels=N_MELS, dropout_rate=DROPOUT_RATE, channels=CHANNELS
    ).to(device)

    if not os.path.exists(CHECKPOINT_PATH):
        print(f"Error: Model checkpoint not found at {CHECKPOINT_PATH}")
        print("Please train the model first using train_model.py")
        return

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded model from epoch {checkpoint['epoch']}")
    print(f"  Training Val Acc: {checkpoint.get('val_acc', 'N/A')}")

    # Load test dataset
    print("\nLoading test dataset...")
    test_dataset = get_combined_test_dataset()
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )

    # Run inference
    print(f"\nEvaluating on {len(test_dataset)} samples...")
    model.eval()
    all_labels = []
    all_scores = []
    all_preds = []

    with torch.no_grad():
        for mel, labels in test_loader:
            mel = mel.to(device)
            outputs = model(mel)
            probs = torch.sigmoid(outputs).cpu().numpy().flatten()
            preds = (probs > 0.5).astype(int)

            all_labels.extend(labels.numpy().flatten().astype(int))
            all_scores.extend(probs)
            all_preds.extend(preds)

    all_labels = np.array(all_labels)
    all_scores = np.array(all_scores)
    all_preds = np.array(all_preds)

    # ─── Metrics ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  RESULTS")
    print("=" * 70)

    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    eer, eer_threshold = compute_eer(all_labels, all_scores)

    print(f"\n  Accuracy:  {accuracy * 100:.2f}%")
    print(f"  Precision: {precision * 100:.2f}%")
    print(f"  Recall:    {recall * 100:.2f}%")
    print(f"  F1 Score:  {f1 * 100:.2f}%")
    print(f"  EER:       {eer * 100:.2f}%")
    print(f"  EER Threshold: {eer_threshold:.4f}")

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    print(f"\n  Confusion Matrix:")
    print(f"                Predicted Real  Predicted Fake")
    print(f"  Actual Real   {cm[0][0]:>13}  {cm[0][1]:>14}")
    print(f"  Actual Fake   {cm[1][0]:>13}  {cm[1][1]:>14}")

    # Classification Report
    print(f"\n  Classification Report:")
    print(classification_report(
        all_labels, all_preds,
        target_names=['Real (bonafide)', 'Fake (spoof)']
    ))


if __name__ == "__main__":
    evaluate()
