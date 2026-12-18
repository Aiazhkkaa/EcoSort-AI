import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.common import KEYS, PROBS, read_csv


def scores(truth, predictions):
    labels = list(range(len(KEYS)))
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predictions, labels=labels, average=None, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(truth, predictions)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "classes": {key: {"precision": float(p), "recall": float(r),
                          "f1": float(f), "support": int(n)}
                    for key, p, r, f, n in zip(KEYS, precision, recall, f1, support)},
        "confusion_matrix": confusion_matrix(truth, predictions, labels=labels).tolist(),
    }


def from_predictions(path):
    rows = read_csv(path)
    if not rows or len({row["image_id"] for row in rows}) != len(rows):
        raise ValueError("Predictions must contain unique image IDs and at least one row.")
    truth = [KEYS.index(row["true_label"]) for row in rows]
    predictions = [KEYS.index(row["predicted_label"]) for row in rows]
    probabilities = np.array([[float(row[key]) for key in PROBS] for row in rows])
    confidence = np.array([float(row["confidence"]) for row in rows])
    if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)
            or not np.array_equal(probabilities.argmax(axis=1), predictions)
            or not np.allclose(confidence, probabilities.max(axis=1), atol=1e-5)):
        raise ValueError("Inconsistent probabilities, confidence or predicted labels.")
    return scores(truth, predictions)
