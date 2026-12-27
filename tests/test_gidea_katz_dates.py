import pandas as pd

from scripts.gidea_katz import BEFORE, before_event


def test_weekend_uses_all_available_prior_sessions():
    dates = pd.bdate_range(end="2024-08-05", periods=BEFORE + 2)
    values = pd.Series(range(len(dates)), index=dates)
    # Saturday is closer to Friday, but Friday is still part of the history.
    pd.testing.assert_series_equal(before_event(values, "2024-08-03"), values.iloc[1:-1])
    pd.testing.assert_series_equal(before_event(values, "2024-08-05"), values.iloc[1:-1])


def test_short_history_does_not_wrap_or_include_missing_values():
    values = pd.Series([1., float("nan"), 3.], index=pd.date_range("2024-01-01", periods=3))
    assert before_event(values, "2024-01-01").empty
    pd.testing.assert_series_equal(before_event(values, "2024-01-03"), values.iloc[:1])
