import sys
from pathlib import Path

import pandas as pd
import pandas.testing as pdt
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.signals import generators


dates = pd.date_range(
    "2026-01-01",
    periods=8,
)

prices = pd.Series(
    [10, 11, 12, 11, 10, 11, 12, 13],
    index=dates,
    name="TEST",
)

def test_moving_average_crossover_condition():
    actual = generators.moving_average_crossover(
        prices,
        fast_window=2,
        slow_window=3,
        output="condition",
    )

    expected = pd.Series(
        [0, 0, 1, 1, -1, -1, 1, 1],
        index=dates,
        name="TEST",
    )

    pdt.assert_series_equal(
        actual,
        expected,
    )


def test_moving_average_crossover_events():
    actual = generators.moving_average_crossover(
        prices,
        fast_window=2,
        slow_window=3,
        output="event",
    )

    expected = pd.Series(
        [0, 0, 0, 0, -1, 0, 1, 0],
        index=dates,
        name="TEST",
    )

    pdt.assert_series_equal(
        actual,
        expected,
    )

def test_moving_average_crossover_position():
    actual = generators.moving_average_crossover(
        prices,
        fast_window=2,
        slow_window=3,
        output="position",
    )

    expected = pd.Series(
        [0, 0, 0, 0, -1, -1, 1, 1],
        index=dates,
        name="TEST",
    )

    pdt.assert_series_equal(
        actual,
        expected,
    )

def test_moving_average_crossover_rejects_invalid_windows():
    with pytest.raises(
        ValueError,
        match="fast_window must be smaller",
    ):
        generators.moving_average_crossover(
            prices,
            fast_window=5,
            slow_window=5,
        )

def test_condition_to_events():
    condition = pd.Series(
        [-1, -1, 1, 1, -1, -1, 1],
        name="TEST",
    )

    expected = pd.Series(
        [0, 0, 1, 0, -1, 0, 1],
        name="TEST",
    )

    actual = generators.condition_to_events(
        condition
    )

    pdt.assert_series_equal(
        actual,
        expected,
    )


def test_condition_to_events_ignores_neutral_transitions():
    condition = pd.Series(
        [-1, 0, 1, 0, -1],
        name="TEST",
    )

    expected = pd.Series(
        [0, 0, 0, 0, 0],
        name="TEST",
    )

    actual = generators.condition_to_events(
        condition
    )

    pdt.assert_series_equal(
        actual,
        expected,
    )


def test_events_to_positions():
    events = pd.Series(
        [0, 0, 1, 0, 0, -1, 0],
        name="TEST",
    )

    expected = pd.Series(
        [0, 0, 1, 1, 1, -1, -1],
        name="TEST",
    )

    actual = generators.events_to_positions(
        events
    )

    pdt.assert_series_equal(
        actual,
        expected,
    )


def test_rsi_signal_condition(monkeypatch):
    fake_rsi = pd.Series(
        [20, 30, 45, 70, 80],
        name="TEST",
    )

    prices = pd.Series(
        [10, 11, 12, 13, 14],
        name="TEST",
    )

    monkeypatch.setattr(
        generators.technical,
        "rsi",
        lambda prices, window: fake_rsi,
    )

    actual = generators.rsi_signal(
        prices,
        window=14,
        oversold=30,
        overbought=70,
        output="condition",
    )

    expected = pd.Series(
        [1, 0, 0, 0, -1],
        name="TEST",
    )

    pdt.assert_series_equal(
        actual,
        expected,
    )

def test_rsi_signal_rejects_invalid_thresholds():
    with pytest.raises(
        ValueError,
        match="oversold must be smaller",
    ):
        generators.rsi_signal(
            prices,
            oversold=70,
            overbought=30,
        )

def test_rsi_signal_rejects_out_of_range_threshold():
    with pytest.raises(
        ValueError,
        match="oversold must be between 0 and 100",
    ):
        generators.rsi_signal(
            prices,
            oversold=-5,
        )

def test_positions_to_events():
    positions = pd.Series(
        [0, 1, 1, 0, -1, -1, 0],
        name="TEST",
    )

    expected = pd.Series(
        [0, 1, 0, -1, -1, 0, 1],
        name="TEST",
    )

    actual = generators.positions_to_events(
        positions
    )

    pdt.assert_series_equal(
        actual,
        expected,
    )

def test_positions_to_events_handles_reversals():
    positions = pd.Series(
        [0, 1, -1, 1, 0],
        name="TEST",
    )

    expected = pd.Series(
        [0, 1, -2, 2, -1],
        name="TEST",
    )

    actual = generators.positions_to_events(
        positions
    )

    pdt.assert_series_equal(
        actual,
        expected,
    )

def test_rsi_signal_events(monkeypatch):
    fake_rsi = pd.Series(
        [50, 20, 25, 45, 80, 75, 50],
        name="TEST",
    )

    test_prices = pd.Series(
        [10, 11, 12, 13, 14, 15, 16],
        name="TEST",
    )

    monkeypatch.setattr(
        generators.technical,
        "rsi",
        lambda prices, window: fake_rsi,
    )

    actual = generators.rsi_signal(
        test_prices,
        window=14,
        oversold=30,
        overbought=70,
        output="event",
    )

    expected = pd.Series(
        [0, 1, 0, -1, -1, 0, 1],
        name="TEST",
    )

    pdt.assert_series_equal(
        actual,
        expected,
    )

def test_rsi_signal_position(monkeypatch):
    fake_rsi = pd.Series(
        [50, 20, 25, 45, 80, 75, 50],
        name="TEST",
    )

    test_prices = pd.Series(
        [10, 11, 12, 13, 14, 15, 16],
        name="TEST",
    )

    monkeypatch.setattr(
        generators.technical,
        "rsi",
        lambda prices, window: fake_rsi,
    )

    actual = generators.rsi_signal(
        test_prices,
        window=14,
        oversold=30,
        overbought=70,
        output="position",
    )

    expected = pd.Series(
        [0, 1, 1, 0, -1, -1, 0],
        name="TEST",
    )

    pdt.assert_series_equal(
        actual,
        expected,
    )