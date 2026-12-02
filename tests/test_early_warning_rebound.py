"""Study 2, after the result: the long-rebound hypothesis (scripts/early_warning_rebound.py)."""

import numpy as np
import pytest

from scripts import early_warning_rebound as ewr


def test_rebound_negatives_end_within_a_year_after_a_trough():
    end = np.arange(0, 1500)
    y = np.zeros(len(end), dtype=int)
    y[400:500] = -1                                    # left out: never a rebound negative
    y[900:960] = 1
    episodes = [(300, 350), (1000, 1100)]
    reb = ewr.rebound_negatives(end, y, episodes)
    expected = np.zeros(len(end), dtype=bool)
    for _, trough in episodes:
        expected[trough + 1:trough + 1 + ewr.REBOUND_WITHIN] = True
    assert reb.tolist() == (expected & (y == 0)).tolist()
    assert not reb[350] and reb[351] and reb[600] and not reb[601]
    assert not reb[y != 0].any()


def test_describe_counts_medians_and_the_auc_without_a_model():
    vol = np.array([3.0, 4.0, 5.0, 1.0, 2.0, 6.0, 7.0])
    y = np.array([1, 1, 1, 0, 0, 0, 0])
    reb = np.array([False, False, False, False, False, True, True])
    d = ewr.describe(vol, y, reb)
    assert d["n"] == {"positives": 3, "rebound negatives": 2, "other negatives": 2}
    assert d["median volatility"] == {"positives": 4.0, "rebound negatives": 6.5, "other negatives": 1.5}
    a = d["AUC of volatility, no model"]
    assert a["other negatives"] == 1.0 and a["rebound negatives"] == 0.0
    assert a["all negatives"] == pytest.approx(0.5)


def test_the_first_prediction_needs_both_strict_inequalities():
    assert ewr.first_prediction({"rebound negatives": 3, "positives": 2, "other negatives": 1})
    assert not ewr.first_prediction({"rebound negatives": 3, "positives": 3, "other negatives": 1})
    assert not ewr.first_prediction({"rebound negatives": 1, "positives": 2, "other negatives": 3})
    assert ewr.first_prediction({"rebound negatives": None, "positives": 2, "other negatives": 1}) is None


def test_the_reading_of_the_two_predictions():
    assert ewr.reading(True, True).startswith("both predictions hold")
    assert ewr.reading(False, False).startswith("both predictions fail")
    assert ewr.reading(True, False).startswith("only prediction 1")
    assert ewr.reading(False, True).startswith("only prediction 2")
    assert ewr.reading(None, True) == "not computable"


def test_dry_run_on_a_synthetic_market():
    pytest.importorskip("gtda")
    from sklearn.ensemble import RandomForestClassifier

    small = lambda s: RandomForestClassifier(n_estimators=20, min_samples_leaf=5,     # noqa: E731
                                             class_weight="balanced", random_state=s)
    prices, episodes = ewr.synthetic_setting()
    res = ewr.run(prices, episodes, seeds=(0, 1), make_model=small)
    assert len(res["blocks"]) == 3 and all(b["scorable"] for b in res["blocks"])
    n = res["pooled"]["n"]
    assert n["positives"] == 3 * 12 and n["rebound negatives"] > 0 and n["other negatives"] > 0
    assert len(res["rebound negatives"]) == n["rebound negatives"]
    for b in res["blocks"]:
        assert set(b["AUC, plan's training"]) == {"baselines", "volatility", "spectra without volatility",
                                                  "correlation spectrum"}
        r = b["refit without the rebound negatives"]
        assert len(r["per seed"]["AUC"]) == 2 and 0 <= r["AUC"] <= 1
    # every fold trains on the other blocks, which hold rebound negatives
    assert all(b["n_train"] > b["n_train without the rebound negatives"] for b in res["blocks"])
    assert isinstance(res["prediction 1"]["holds"], bool) and isinstance(res["prediction 2"]["holds"], bool)
    assert res["reading"] != "not computable"
