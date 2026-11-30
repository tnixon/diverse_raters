import numpy as np
import pandas as pd
import pytest

from dre.raters.config import EvaluationConfig
from dre.raters.report import ensemble_report, pairwise_correlations

EVALUATION = EvaluationConfig(label_threshold=0.5, clean_threshold=0.5)
LABELS = np.array([0.0, 0.2, 0.7, 1.0])


def test_pairwise_correlation_of_aligned_and_opposed_raters():
    wide = pd.DataFrame(
        {"a": [0.1, 0.4, 0.6, 0.9], "b": [0.2, 0.5, 0.7, 1.0], "c": [0.9, 0.6, 0.4, 0.1]}
    )
    correlations = pairwise_correlations(wide)
    assert set(correlations) == {"a.b", "a.c", "b.c"}
    assert correlations["a.b"] == pytest.approx(1.0)
    assert correlations["a.c"] == pytest.approx(-1.0)


def test_report_measures_each_rater_each_group_mean_and_each_group_correlation():
    wide = pd.DataFrame(
        {
            "r0": [0.0, 0.1, 0.8, 0.9],
            "r1": [0.1, 0.3, 0.6, 1.0],
            "trusted": [0.0, 0.2, 0.9, 1.0],
        }
    )
    report = ensemble_report(wide, LABELS, {"random": ["r0", "r1"]}, EVALUATION)
    assert report["validation.r0.auroc"] == 1.0
    assert "validation.trusted.auroc" in report
    assert "validation.mean_random.brier" in report
    assert set(k for k in report if k.startswith("correlation.")) == {"correlation.r0.r1"}


def test_a_rater_outside_every_group_never_enters_a_mean():
    # The trusted rater is perfectly wrong; if it leaked into the mean, the AUROC would drop.
    wide = pd.DataFrame(
        {"r0": [0.0, 0.1, 0.8, 0.9], "r1": [0.1, 0.3, 0.6, 1.0], "trusted": [1.0, 0.9, 0.1, 0.0]}
    )
    report = ensemble_report(wide, LABELS, {"random": ["r0", "r1"]}, EVALUATION)
    assert report["validation.mean_random.auroc"] == 1.0
    assert report["validation.trusted.auroc"] == 0.0


def test_a_group_naming_an_unscored_rater_fails():
    wide = pd.DataFrame({"r0": [0.0, 0.1, 0.8, 0.9]})
    with pytest.raises(ValueError):
        ensemble_report(wide, LABELS, {"random": ["r0", "r9"]}, EVALUATION)
