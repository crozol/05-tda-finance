"""Study 2, after the result: the null built from the market by circular shifts
(scripts/early_warning_circular.py)."""

import numpy as np
import pytest

from scripts import early_warning_circular as ewc
from scripts.early_warning import mc_p


def test_99_shifts_evenly_spaced_and_longer_than_a_window_plus_the_purge():
    k = ewc.shifts(1748)
    assert len(k) == 99 and k.min() == 20 and k.max() == 1728
    assert np.all(k >= 10 + 9 + 1) and np.all(1748 - k >= 10 + 9 + 1)
    d = np.diff(k)
    assert d.max() - d.min() <= 1


def test_the_shift_moves_only_the_topology_rows():
    gk = np.arange(12).reshape(6, 2)
    out = ewc.shifted(gk, 2)
    assert out[2].tolist() == gk[0].tolist() and out[0].tolist() == gk[4].tolist()
    assert ewc.shifted(gk, 0).tolist() == gk.tolist()


def test_p_value_and_reading():
    null = np.arange(99) / 1000                        # 0.000 ... 0.098
    assert mc_p(0.0955, null) == pytest.approx(4 / 100)   # 0.096, 0.097, 0.098 reach it
    assert ewc.reading(0.04).startswith("the gain from topology on market data is unusual")
    assert ewc.reading(0.06).startswith("the gain from topology on market data is not unusual")
    assert ewc.reading(None) == "not computable"


def test_dry_run_reproduces_the_plan_statistic_unshifted():
    pytest.importorskip("gtda")
    from sklearn.ensemble import RandomForestClassifier

    from scripts.early_warning import build, compare
    from scripts.early_warning_rebound import synthetic_setting

    small = lambda s: RandomForestClassifier(n_estimators=20, min_samples_leaf=5,     # noqa: E731
                                             class_weight="balanced", random_state=s)
    prices, episodes = synthetic_setting()
    res = ewc.run(prices, episodes, n_shifts=3, seeds=(0, 1), make_model=small)
    plan = compare(build(prices, episodes), "gk + baselines", "baselines", "leave one episode out",
                   make_model=small, seeds=(0, 1))
    assert res["by shift"][0]["S"] == pytest.approx(plan["S"], abs=1e-12)
    assert res["by shift"][0]["dAUC"] == pytest.approx(plan["dAUC"], abs=1e-12)
    assert len(res["shifts"]) == 3 and all(k >= ewc.MIN_SHIFT for k in res["shifts"])
    s = ewc.summarize(res["by shift"], res["shifts"])
    assert 0 < s["p"] <= 1 and s["reading"] != "not computable"
