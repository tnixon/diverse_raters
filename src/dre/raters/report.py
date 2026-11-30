"""Pure validation report over cached scores: per-rater metrics, group means, rater correlations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations

import numpy as np
import pandas as pd

from dre.raters.config import EvaluationConfig
from dre.raters.metrics import validation_metrics


def pairwise_correlations(wide: pd.DataFrame) -> dict[str, float]:
    """Pearson correlation of each pair of rater columns, keyed ``"<first>.<second>"``."""
    return {
        f"{first}.{second}": float(wide[first].corr(wide[second]))
        for first, second in combinations(wide.columns, 2)
    }


def ensemble_report(
    wide: pd.DataFrame,
    toxicity_mean: np.ndarray,
    groups: Mapping[str, Sequence[str]],
    evaluation: EvaluationConfig,
) -> dict[str, float]:
    """Flat metrics for MLflow, from one row per text and one column per rater.

    Every column of ``wide`` is measured on its own. Each group is also measured as the mean of its
    raters, and its raters' correlations are reported. A rater outside every group, such as the
    trusted held-out one, is therefore measured alone and never enters a mean.
    """
    report: dict[str, float] = {}
    for rater in wide.columns:
        for name, value in validation_metrics(
            wide[rater].to_numpy(), toxicity_mean, evaluation
        ).items():
            report[f"validation.{rater}.{name}"] = value
    for group, raters in groups.items():
        missing = set(raters) - set(wide.columns)
        if missing:
            raise ValueError(f"group {group} names raters without scores: {sorted(missing)}")
        members = wide[list(raters)]
        group_mean = members.mean(axis=1).to_numpy()
        for name, value in validation_metrics(group_mean, toxicity_mean, evaluation).items():
            report[f"validation.mean_{group}.{name}"] = value
        for pair, correlation in pairwise_correlations(members).items():
            report[f"correlation.{pair}"] = correlation
    return report
