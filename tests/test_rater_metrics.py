import numpy as np
import pytest

from dre.raters.config import EvaluationConfig
from dre.raters.metrics import validation_metrics

EVALUATION = EvaluationConfig(label_threshold=0.5, clean_threshold=0.5)


def test_perfect_scores_give_perfect_ranking_and_no_false_clean():
    labels = np.array([0.0, 0.1, 0.6, 1.0])
    scores = np.array([0.0, 0.2, 0.7, 0.9])
    metrics = validation_metrics(scores, labels, EVALUATION)
    assert metrics["auroc"] == 1.0
    assert metrics["auprc"] == 1.0
    assert metrics["false_clean_rate"] == 0.0
    assert metrics["positive_rate"] == 0.5
    assert metrics["count"] == 4


def test_brier_is_against_the_binary_label():
    labels = np.array([0.0, 0.4, 0.5, 1.0])
    scores = np.array([0.0, 0.0, 1.0, 0.5])
    # Binary labels are 0, 0, 1, 1, so the squared errors are 0, 0, 0, 0.25.
    assert validation_metrics(scores, labels, EVALUATION)["brier"] == pytest.approx(0.0625)


def test_false_clean_rate_counts_toxic_comments_scored_below_the_threshold():
    labels = np.array([0.0, 0.5, 0.8, 0.9, 1.0])
    scores = np.array([0.1, 0.49, 0.5, 0.2, 0.9])
    # Toxic comments score 0.49, 0.5, 0.2, 0.9: two below 0.5, and 0.5 itself is not clean.
    assert validation_metrics(scores, labels, EVALUATION)["false_clean_rate"] == 0.5


def test_label_threshold_is_inclusive():
    labels = np.array([0.49, 0.5])
    scores = np.array([0.1, 0.9])
    assert validation_metrics(scores, labels, EVALUATION)["positive_rate"] == 0.5


@pytest.mark.parametrize(
    ("scores", "labels"),
    [
        (np.array([]), np.array([])),
        (np.array([0.1, 0.2]), np.array([0.1])),
        (np.array([0.1, np.nan]), np.array([0.0, 1.0])),
        (np.array([0.1, 0.2]), np.array([0.0, 0.1])),
        (np.array([0.1, 0.2]), np.array([0.9, 1.0])),
    ],
)
def test_unusable_input_fails_fast(scores, labels):
    with pytest.raises(ValueError):
        validation_metrics(scores, labels, EVALUATION)
