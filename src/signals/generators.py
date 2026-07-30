from typing import Literal

import numpy as np
import pandas as pd

from src.signals import technical

# Moving Average Crossover Signal Generator
def moving_average_crossover(
    prices: pd.Series | pd.DataFrame,
    fast_window: int = 20,
    slow_window: int = 50,
    output: Literal["condition", "event", "position"] = "condition",
) -> pd.Series | pd.DataFrame:
    """
    Generate a moving-average crossover signal.

    Parameters
    ----------
    prices:
        Price series or DataFrame of asset prices.

    fast_window:
        Lookback period for the faster moving average.

    slow_window:
        Lookback period for the slower moving average.

    output:
        Determines the type of output returned.

        - "condition":
          Returns 1 while the fast average is above the slow average,
          -1 while it is below, and 0 during the warm-up period.

        - "event":
          Returns 1 only when the signal changes from bearish to bullish,
          -1 only when it changes from bullish to bearish, and 0 otherwise.

        - "position":
          Returns the persistent position implied by the most recent
          crossover event.

    Returns
    -------
    pd.Series or pd.DataFrame
        Signal values using the convention:

        1  = bullish
        0  = neutral or unavailable
        -1 = bearish
    """
    if fast_window <= 0:
        raise ValueError("fast_window must be greater than zero.")

    if slow_window <= 0:
        raise ValueError("slow_window must be greater than zero.")

    if fast_window >= slow_window:
        raise ValueError(
            "fast_window must be smaller than slow_window."
        )

    if output not in {"condition", "event", "position"}:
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

    valid = fast_ma.notna() & slow_ma.notna()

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

    previous_condition = condition.shift(1)

    events = condition.copy()
    events.loc[:] = 0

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

    if output == "event":
        return events

    position = (
        events
        .replace(0, np.nan)
        .ffill()
        .fillna(0)
        .astype(int)
    )

    return position