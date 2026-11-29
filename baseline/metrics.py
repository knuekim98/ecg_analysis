"""PTB-XL superdiagnostic validation metrics."""
import numpy as np
from sklearn.metrics import roc_auc_score


def evaluate(labels, probabilities):
    """Return macro-AUROC and validation-tuned, sample-centric Fmax."""
    labels = np.asarray(labels, dtype=np.int8)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if np.any(labels.sum(axis=1) == 0):
        raise ValueError("Superdiagnostic evaluation expects records with at least one label")

    macro_auroc = float(roc_auc_score(labels, probabilities, average="macro"))
    thresholds = np.unique(probabilities)
    best_fmax, best_threshold = 0.0, 0.5
    positives = labels.sum(axis=1)[None, :]
    for start in range(0, len(thresholds), 128):
        cutoffs = thresholds[start:start + 128]
        predicted = probabilities[None, :, :] >= cutoffs[:, None, None]
        counts = predicted.sum(axis=2)
        true_positives = (predicted & labels[None, :, :]).sum(axis=2)
        has_predictions = counts > 0
        precision = np.divide(true_positives, counts, out=np.zeros_like(true_positives, dtype=float),
                              where=has_predictions).sum(axis=1)
        precision /= np.maximum(has_predictions.sum(axis=1), 1)
        recall = (true_positives / positives).mean(axis=1)
        fmax = np.divide(2 * precision * recall, precision + recall,
                         out=np.zeros_like(precision), where=(precision + recall) > 0)
        best = int(np.argmax(fmax))
        if fmax[best] > best_fmax:
            best_fmax, best_threshold = float(fmax[best]), float(cutoffs[best])
    return {"macro_auroc": macro_auroc, "fmax": best_fmax, "fmax_threshold": best_threshold}
