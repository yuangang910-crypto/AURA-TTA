"""Unified evaluation metrics matching AURA-TTA Main Sec. 4.1 (ddof=0)."""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """15-bin Expected Calibration Error (in %)."""
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (conf > b0) & (conf <= b1) if b0 > 0 else (conf >= b0) & (conf <= b1)
        if mask.any():
            ece += (mask.sum() / n) * abs(acc[mask].mean() - conf[mask].mean())
    return float(ece * 100.0)


def compute_brier_nll(probs: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Strictly proper Brier score and Negative Log-Likelihood."""
    n, k = probs.shape
    onehot = np.eye(k)[labels]
    brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    p_true = np.clip(probs[np.arange(n), labels], 1e-12, 1.0)
    nll = float(-np.mean(np.log(p_true)))
    return brier, nll


def compute_open_set_metrics(
    id_probs: np.ndarray,
    id_labels: np.ndarray,
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
) -> dict[str, float]:
    """Compute Acc, ECE, Brier, NLL, AUROC, and Youden-J H-Score."""
    acc_id = float((id_probs.argmax(axis=1) == id_labels).mean())
    ece = compute_ece(id_probs, id_labels)
    brier, nll = compute_brier_nll(id_probs, id_labels)

    y_ood = np.concatenate([np.ones(len(id_scores)), np.zeros(len(ood_scores))])
    s_all = np.concatenate([id_scores, ood_scores])
    auroc = float(roc_auc_score(y_ood, s_all) * 100.0)

    fpr, tpr, _ = roc_curve(y_ood, s_all)
    j_idx = int(np.argmax(tpr - fpr))
    tnr_star = 1.0 - float(fpr[j_idx])
    h_score = float(2.0 * acc_id * tnr_star / max(acc_id + tnr_star, 1e-12) * 100.0)

    return {
        "Acc": acc_id * 100.0,
        "ECE": ece,
        "Brier": brier,
        "NLL": nll,
        "AUROC": auroc,
        "H-Score": h_score,
    }
