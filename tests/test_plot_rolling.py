from synthetic_drift.plot_figures import _effective_rolling_window


def test_effective_rolling_window() -> None:
    assert _effective_rolling_window(2, 250) == 0
    assert _effective_rolling_window(10, 250) == 10
    assert _effective_rolling_window(100, 250) == 100
    assert _effective_rolling_window(1000, 250) == 250
