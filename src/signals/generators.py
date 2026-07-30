from typing import Literal

import numpy as np
import pandas as pd

from src.signals import technical


SignalData = pd.Series | pd.DataFrame
SignalOutput = Literal["condition", "event", "position"]

def condition_to_events(
    condition: SignalData,
) -> SignalData:
    """
    Convert persistent signal conditions into crossover events.

    Parameters
    ----------
    condition:
        Series or DataFrame containing signal states:

        1  = bullish
        0  = neutral or unavailable
        -1 = bearish

    Returns
    -------
    pd.Series or pd.DataFrame
        Event signals where:

        1  = bearish-to-bullish transition
        -1 = bullish-to-bearish transition
        0  = no direct bullish/bearish transition

    Notes
    -----
    Neutral states do not count as crossover events.

    For example:

        condition:
        [-1, -1, 0, 1, 1, -1]

        events:
        [ 0,  0, 0, 0, 0, -1]

    The transition from 0 to 1 is not treated as a crossover because
    the previous state was neutral rather than bearish.
    """
    previous_condition = condition.shift(1)

    events = condition.copy()
    events.loc[:] = 0
    events = events.astype(int)

    events = events.mask(
        (condition == 1)
        & (previous_condition == -1),
        1,
    )

    events = events.mask(
        (condition == -1)
        & (previous_condition == 1),
        -1,
    )

    return events


def events_to_positions(
    events: SignalData,
) -> SignalData:
    """
    Convert discrete trading events into persistent positions.

    Parameters
    ----------
    events:
        Series or DataFrame containing event signals:

        1  = enter or switch bullish
        -1 = enter or switch bearish
        0  = no new event

    Returns
    -------
    pd.Series or pd.DataFrame
        Persistent positions where each non-zero event remains active
        until a later event replaces it.

    Examples
    --------
    Events:

        [0, 0, 1, 0, 0, -1, 0]

    Positions:

        [0, 0, 1, 1, 1, -1, -1]
    """
    positions = (
        events
        .replace(0, np.nan)
        .ffill()
        .fillna(0)
        .astype(int)
    )

    return positions


# Moving Average Crossover Signal Generator
def moving_average_crossover(
    prices: SignalData,
    fast_window: int = 20,
    slow_window: int = 50,
    output: SignalOutput = "condition",
) -> SignalData:
    """
    Generate a moving-average crossover signal.

    Parameters
    ----------
    prices:
        Price Series or DataFrame.

    fast_window:
        Lookback period for the faster moving average.

    slow_window:
        Lookback period for the slower moving average.

    output:
        Form of signal to return:

        - "condition":
          Current bullish, neutral, or bearish state.

        - "event":
          Direct bullish-to-bearish or bearish-to-bullish transitions.

        - "position":
          Persistent position implied by the latest crossover event.

    Returns
    -------
    pd.Series or pd.DataFrame
        Signal values using:

        1  = bullish
        0  = neutral or unavailable
        -1 = bearish
    """
    if fast_window <= 0:
        raise ValueError(
            "fast_window must be greater than zero."
        )

    if slow_window <= 0:
        raise ValueError(
            "slow_window must be greater than zero."
        )

    if fast_window >= slow_window:
        raise ValueError(
            "fast_window must be smaller than slow_window."
        )

    if output not in {
        "condition",
        "event",
        "position",
    }:
        raise ValueError(
            "output must be 'condition', 'event', or 'position'."
        )

    fast_ma = technical.sma(
        prices,
        window=fast_window,
    )

    slow_ma = technical.sma(
        prices,
        window=slow_window,
    )

    valid = (
        fast_ma.notna()
        & slow_ma.notna()
    )

    condition = prices.copy()
    condition.loc[:] = 0
    condition = condition.astype(int)

    condition = condition.mask(
        valid & (fast_ma > slow_ma),
        1,
    )

    condition = condition.mask(
        valid & (fast_ma < slow_ma),
        -1,
    )

    if output == "condition":
        return condition

    events = condition_to_events(
        condition
    )

    if output == "event":
        return events

    return events_to_positions(
        events
    )