import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def metrics_from_counts(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    """Compute binary classification metrics directly from TP, FP, FN, TN."""
    total = tp + fp + fn + tn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0.0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall_sensitivity": recall,
        "specificity": specificity,
        "f1_score": f1,
    }


def metrics_from_predictions(
    y_true: list[int],
    y_pred: list[int],
    y_score: list[float] | None = None,
) -> None:
    """Print confusion matrix, core metrics, and optional ROC-AUC from labels."""
    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix (rows=actual, cols=predicted):")
    print(cm)

    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        print(f"\nTN={tn}, FP={fp}, FN={fn}, TP={tp}")
        for name, val in metrics_from_counts(tp, fp, fn, tn).items():
            print(f"{name:20s}: {val:.4f}")
    else:
        print(f"Accuracy            : {accuracy_score(y_true, y_pred):.4f}")
        print(f"Precision (macro)   : {precision_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
        print(f"Recall (macro)      : {recall_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
        print(f"F1-score (macro)    : {f1_score(y_true, y_pred, average='macro', zero_division=0):.4f}")

    if y_score is not None:
        print(f"ROC-AUC             : {roc_auc_score(y_true, y_score):.4f}")

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, digits=4, zero_division=0))


# --- Example 1: Solve directly from given TP, FP, FN, TN counts ---
print("=== Example 1: From Counts ===")
counts = metrics_from_counts(tp=45, fp=10, fn=5, tn=140)
for k, v in counts.items():
    print(f"{k:20s}: {v:.4f}")

# --- Example 2: Solve from actual labels, predicted labels, and probabilities ---
print("\n=== Example 2: From Predictions ===")
y_true = [1, 0, 1, 1, 0, 1, 0, 0, 1, 0]
y_pred = [1, 0, 1, 0, 0, 1, 1, 0, 1, 0]
y_prob = [0.91, 0.12, 0.78, 0.40, 0.25, 0.88, 0.62, 0.08, 0.83, 0.19]
metrics_from_predictions(y_true, y_pred, y_score=y_prob)
