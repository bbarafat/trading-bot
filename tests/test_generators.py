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

    