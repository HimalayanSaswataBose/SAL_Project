"""Classification metrics from predictions (numpy, no sklearn needed)."""
import numpy as np


def confusion(pred, target, n_classes):
    return np.bincount(target * n_classes + pred, minlength=n_classes ** 2).reshape(n_classes, n_classes)


def report(pred, target, names):
    """Accuracy, macro-F1 over classes present in `target`, per-class P/R/F1, confusion matrix."""
    pred, target = np.asarray(pred), np.asarray(target)
    cm = confusion(pred, target, len(names))
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, cm.sum(0), out=np.zeros_like(tp), where=cm.sum(0) > 0)
    recall = np.divide(tp, cm.sum(1), out=np.zeros_like(tp), where=cm.sum(1) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=precision + recall > 0)
    present = cm.sum(1) > 0
    return {
        "accuracy": float(tp.sum() / max(1, cm.sum())),
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "per_class": {n: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
                      for n, p, r, f, s in zip(names, precision, recall, f1, cm.sum(1))},
        "confusion": cm.tolist(),
    }
