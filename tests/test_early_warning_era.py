"""Study 2, after the result: the era-shift hypothesis (scripts/early_warning_era.py)."""

import numpy as np
import pytest

from scripts import early_warning_era as era


def test_era_level_divides_each_column_by_its_block_median():
    X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 4.0], [8.0, 8.0]])
    block = np.array([0, 0, 0, 1, 1])
    out = era.era_normalise(X, block)
    np.testing.assert_allclose(out[:3], X[:3] / np.array([2.0, 20.0]))
    np.testing.assert_allclose(out[3:], X[3:] / np.array([6.0, 6.0]))
    np.testing.assert_allclose(np.median(out[:3], axis=0), 1.0)
    assert era.era_normalise(X[:, :1], block).shape == (5, 1)


def test_past_year_scales_use_the_rows_before_the_window_only():
    rng = np.random.default_rng(0)
    r = rng.normal(size=(700, 3)) * np.array([1.0, 2.0, 3.0])
    end = np.array([290, 330, 600])                    # windows of 50 rows ending there
    sd, var = era.past_year_scales(r, end, window=50, past=250)
    assert np.isnan(sd[0]) and np.isnan(var[0])        # first row 241: only 241 rows before it
    full = era.past_year_scales(r, np.array([299]), window=50, past=250)[0]
    assert not np.isnan(full[0])                       # first row 250: exactly 250 rows before it
    first = 330 - 50 + 1
    seg = r[first - 250:first]
    assert sd[1] == pytest.approx(seg.std(axis=0, ddof=1).mean())
    assert var[1] == pytest.approx(seg.var(axis=0, ddof=1).mean())
    r2 = r.copy()
    r2[first:] *= 100                                  # the window and everything after it
    sd2, _ = era.past_year_scales(r2, end, window=50, past=250)
    assert sd2[1] == pytest.approx(sd[1])


def test_agreement_counts_pairs_on_the_same_side_of_one_half():
    assert era.agreement([0.8, 0.2, 0.6, 0.4, None], [0.9, 0.1, 0.4, 0.5, 0.7]) == 2


def test_the_reading_of_the_two_predictions():
    assert era.reading(True, True).startswith("both predictions hold")
    assert era.reading(True, False).startswith("only prediction 1 holds: the level of each era")
    assert era.reading(False, True).startswith("only prediction 2 holds: reported")
    assert era.reading(False, False).startswith("both predictions fail")
    assert era.reading(None, True) == "not computable"


def test_dry_run_on_a_synthetic_market():
    pytest.importorskip("gtda")
    from sklearn.ensemble import RandomForestClassifier

    from scripts.early_warning_rebound import synthetic_setting

    small = lambda s: RandomForestClassifier(n_estimators=20, min_samples_leaf=5,     # noqa: E731
                                             class_weight="balanced", random_state=s)
    res = era.run(*synthetic_setting(), seeds=(0, 1), make_model=small)
    assert len(res["blocks"]) == 3 and all(b["scorable"] for b in res["blocks"])
    assert res["windows without a past year"] > 0
    assert set(res["forests"]) == {"raw volatility", "era-level volatility", "past-year volatility",
                                   "era-level baselines", "past-year baselines"}
    for b in res["blocks"]:
        assert all(0 <= v <= 1 for v in b["forests"].values())
        assert len(b["topology, era level"]["per seed dAUC"]) == 2
    for v in res["forests"].values():
        assert 0 <= v["agreement with volatility without a model"] <= 3
    assert isinstance(res["prediction 1"]["holds"], bool) and isinstance(res["prediction 2"]["holds"], bool)
