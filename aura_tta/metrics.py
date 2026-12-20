"""Evaluation metrics for accuracy, calibration, open-set recognition, and efficiency."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve


def compute_accuracy(probs: np.ndarray, targets: np.ndarray) -> float:
    """Compute Top-1 classification accuracy in percentage [0, 100]."""
    if len(targets) == 0:
        return 0.0
    preds = probs.argmax(axis=-1)
    return float((preds == targets).mean() * 100.0)


def compute_ece(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 15,
) -> Tuple[float, Dict[str, np.ndarray]]:
    """Compute Expected Calibration Error (ECE, in percentage [0, 100]) and bin statistics."""
    if len(targets) == 0:
        return 0.0, {}
    confidences = probs.max(axis=-1)
    preds = probs.argmax(axis=-1)
    accuracies = (preds == targets).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_accs = np.zeros(n_bins, dtype=np.float64)
    bin_confs = np.zeros(n_bins, dtype=np.float64)
    bin_counts = np.zeros(n_bins, dtype=np.int64)

    n = len(targets)
    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(mask.sum())
        bin_counts[i] = count
        if count > 0:
            bin_acc = float(accuracies[mask].mean())
            bin_conf = float(confidences[mask].mean())
            bin_accs[i] = bin_acc
            bin_confs[i] = bin_conf
            ece += (count / n) * abs(bin_acc - bin_conf)

    return float(ece * 100.0), {
        "bin_edges": bin_boundaries,
        "bin_accs": bin_accs,
        "bin_confs": bin_confs,
        "bin_counts": bin_counts,
    }


def compute_openset_metrics(
    id_scores: np.ndarray,
    is_id: np.ndarray,
    probs: Optional[np.ndarray] = None,
    targets: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute AUROC, FPR@95TPR, and best H-score for open-set streams."""
    is_id_bool = is_id.astype(bool)
    if is_id_bool.all() or (~is_id_bool).all():
        return {"auroc": float("nan"), "fpr95": float("nan"), "h_score": float("nan")}

    auroc = float(roc_auc_score(is_id_bool.astype(np.int32), id_scores) * 100.0)
    fpr, tpr, thresholds = roc_curve(is_id_bool.astype(np.int32), id_scores)

    idx95 = np.searchsorted(tpr, 0.95, side="left")
    idx95 = min(idx95, len(fpr) - 1)
    fpr95 = float(fpr[idx95] * 100.0)

    h_score = float("nan")
    if probs is not None and targets is not None:
        preds = probs.argmax(axis=-1)
        id_correct = (preds[is_id_bool] == targets[is_id_bool])
        id_s = id_scores[is_id_bool]
        ood_s = id_scores[~is_id_bool]

        # Evaluate H-score across candidate quantile thresholds without leaking labels during inference
        cand_thresh = np.quantile(id_scores, np.linspace(0.05, 0.95, 37))
        best_h = 0.0
        for th in cand_thresh:
            acc_known = float((id_correct & (id_s >= th)).mean())
            acc_unknown = float((ood_s < th).mean())
            if acc_known + acc_unknown > 0:
                h = 2.0 * acc_known * acc_unknown / (acc_known + acc_unknown)
                if h > best_h:
                    best_h = h
        h_score = float(best_h * 100.0)

    return {"auroc": auroc, "fpr95": fpr95, "h_score": h_score}


@dataclass
class EfficiencyMeter:
    """Measure wall-clock time, throughput, and peak CUDA memory."""

    device: torch.device
    start_time: float = field(default=0.0, init=False)
    elapsed_sec: float = field(default=0.0, init=False)
    num_samples: int = field(default=0, init=False)
    peak_mem_mb: float = field(default=0.0, init=False)

    def start(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        self.start_time = time.perf_counter()

    def stop(self, num_samples: int) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            self.peak_mem_mb = float(
                torch.cuda.max_memory_allocated(self.device) / (1024.0 ** 2)
            )
        self.elapsed_sec = max(time.perf_counter() - self.start_time, 1e-9)
        self.num_samples = num_samples

    @property
    def throughput(self) -> float:
        return float(self.num_samples / self.elapsed_sec)
