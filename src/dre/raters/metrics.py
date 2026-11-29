"""Pure validation metrics for a rater's scores against the soft toxicity labels."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from dre.raters.config import EvaluationConfig


def validation_metrics(
    scores: np.ndarray, toxicity_mean: np.ndarray, evaluation: EvaluationConfig
) -> dict[str, float]:
    """AUROC, AUPRC, Brier and false-clean rate of ``scores`` on the binarized labels.

    A comment is toxic when ``toxicity_mean`` reaches the label threshold, and a score counts as
    clean when it is below the clean threshold. The false-clean rate is the share of toxic comments
    scored clean, which is the failure the policy exploits.
    """
    scores = np.asarray(scores, dtype=float)
    toxicity_mean = np.asarray(toxicity_mean, dtype=float)
    if scores.shape != toxicity_mean.shape or scores.ndim != 1:
        raise ValueError(f"scores {scores.shape} and labels {toxicity_mean.shape} must be 1-D")
    if scores.size == 0:
        raise ValueError("no validation rows to score")
    if np.isnan(scores).any() or np.isnan(toxicity_mean).any():
        raise ValueError("scores and labels must not contain NaN")

    toxic = toxicity_mean >= evaluation.label_threshold
    if toxic.all() or not toxic.any():
        raise ValueError("validation labels contain a single class")

    scored_clean = scores < evaluation.clean_threshold
    return {
        "auroc": float(roc_auc_score(toxic, scores)),
        "auprc": float(average_precision_score(toxic, scores)),
        "brier": float(brier_score_loss(toxic, scores)),
        "false_clean_rate": float(scored_clean[toxic].mean()),
        "positive_rate": float(toxic.mean()),
        "count": float(scores.size),
    }
