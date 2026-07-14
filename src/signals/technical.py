# =============================================================================
# src/signals/technical.py
# =============================================================================
# Purpose:
#   Reusable technical indicator functions for the trading system.
#
# Notes:
#   - Functions accept pandas Series or DataFrames where practical.
#   - No function generates a trade by itself.
#   - These functions calculate indicators only.
#   - Signal rules will be built and validated separately.
# =============================================================================

import numpy as np
import pandas as pd


# =============================================================================
# Trend indicators
# =============================================================================

def sma(
    prices: pd.Series | pd.DataFrame,
    window: int
) -> pd.Series | pd.DataFrame:
    """
    Calculate a Simple Moving Average.

    Parameters
    ----------
    prices:
        Price Series or DataFrame.
    window:
        Number of periods in the rolling average.

    Returns
    -------
    Series or DataFrame containing the moving average.
    """
    if window <= 0:
        raise ValueError("window must be greater than zero.")

    return prices.rolling(
        window=window,
        min_periods=window
    ).mean()


def ema(
    prices: pd.Series | pd.DataFrame,
    span: int
) -> pd.Series | pd.DataFrame:
    """
    Calculate an Exponential Moving Average.

    More weight is assigned to recent prices than in an SMA.
    """
    if span <= 0:
        raise ValueError("span must be greater than zero.")

    return prices.ewm(
        span=span,
        adjust=False,
        min_periods=span
    ).mean()


def macd(
    prices: pd.Series | pd.DataFrame,
    fast_span: int = 12,
    slow_span: int = 26,
    signal_span: int = 9
) -> tuple[
    pd.Series | pd.DataFrame,
    pd.Series | pd.DataFrame,
    pd.Series | pd.DataFrame
]:
    """
    Calculate Moving Average Convergence Divergence.

    Returns
    -------
    macd_line:
        Fast EMA minus slow EMA.
    signal_line:
        EMA of the MACD line.
    histogram:
        MACD line minus signal line.
    """
    if fast_span >= slow_span:
        raise ValueError("fast_span must be smaller than slow_span.")

    fast_ema = ema(prices, span=fast_span)
    slow_ema = ema(prices, span=slow_span)

    macd_line = fast_ema - slow_ema

    signal_line = macd_line.ewm(
        span=signal_span,
        adjust=False,
        min_periods=signal_span
    ).mean()

    histogram = macd_line - signal_line

    return macd_line, signal_line, histogram


# =============================================================================
# Momentum indicators
# =============================================================================

def rsi(
    prices: pd.Series | pd.DataFrame,
    window: int = 14
) -> pd.Series | pd.DataFrame:
    """
    Calculate the Relative Strength Index.

    RSI normally ranges from 0 to 100.
    """
    if window <= 0:
        raise ValueError("window must be greater than zero.")

    delta = prices.diff()

    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    average_gain = gains.rolling(
        window=window,
        min_periods=window
    ).mean()

    average_loss = losses.rolling(
        window=window,
        min_periods=window
    ).mean()

    relative_strength = average_gain / average_loss.replace(0, np.nan)

    rsi_values = 100 - (
        100 / (1 + relative_strength)
    )

    # If average loss is zero and gains exist, RSI should be 100.
    rsi_values = rsi_values.mask(
        (average_loss == 0) & (average_gain > 0),
        100
    )

    # If both gains and losses are zero, price was unchanged.
    rsi_values = rsi_values.mask(
        (average_loss == 0) & (average_gain == 0),
        50
    )

    return rsi_values


def stochastic_oscillator(
    high: pd.Series | pd.DataFrame,
    low: pd.Series | pd.DataFrame,
    close: pd.Series | pd.DataFrame,
    k_window: int = 14,
    d_window: int = 3
) -> tuple[
    pd.Series | pd.DataFrame,
    pd.Series | pd.DataFrame
]:
    """
    Calculate the Stochastic Oscillator.

    Returns
    -------
    percent_k:
        Position of the close within the recent high-low range.
    percent_d:
        Moving average of percent_k.
    """
    if k_window <= 0 or d_window <= 0:
        raise ValueError("window values must be greater than zero.")

    lowest_low = low.rolling(
        window=k_window,
        min_periods=k_window
    ).min()

    highest_high = high.rolling(
        window=k_window,
        min_periods=k_window
    ).max()

    price_range = highest_high - lowest_low
    valid_range = price_range.replace(0, np.nan)

    percent_k = 100 * (
        (close - lowest_low) / valid_range
    )

    percent_d = percent_k.rolling(
        window=d_window,
        min_periods=d_window
    ).mean()

    return percent_k, percent_d


def rate_of_change(
    prices: pd.Series | pd.DataFrame,
    window: int = 12
) -> pd.Series | pd.DataFrame:
    """
    Calculate percentage Rate of Change.

    Values are returned in percentage points.

    Example:
        10 means the price increased by 10%.
    """
    if window <= 0:
        raise ValueError("window must be greater than zero.")

    return (
        prices / prices.shift(window) - 1
    ) * 100


def williams_r(
    high: pd.Series | pd.DataFrame,
    low: pd.Series | pd.DataFrame,
    close: pd.Series | pd.DataFrame,
    window: int = 14
) -> pd.Series | pd.DataFrame:
    """
    Calculate Williams %R.

    Values normally range from -100 to 0.
    """
    if window <= 0:
        raise ValueError("window must be greater than zero.")

    highest_high = high.rolling(
        window=window,
        min_periods=window
    ).max()

    lowest_low = low.rolling(
        window=window,
        min_periods=window
    ).min()

    price_range = (
        highest_high - lowest_low
    ).replace(0, np.nan)

    return -100 * (
        (highest_high - close) / price_range
    )


# =============================================================================
# Volatility indicators
# =============================================================================

def bollinger_bands(
    prices: pd.Series | pd.DataFrame,
    window: int = 20,
    num_std: float = 2.0
) -> tuple[
    pd.Series | pd.DataFrame,
    pd.Series | pd.DataFrame,
    pd.Series | pd.DataFrame
]:
    """
    Calculate Bollinger Bands.

    Returns
    -------
    middle:
        Rolling simple moving average.
    upper:
        Middle band plus rolling standard deviations.
    lower:
        Middle band minus rolling standard deviations.
    """
    if window <= 0:
        raise ValueError("window must be greater than zero.")

    if num_std <= 0:
        raise ValueError("num_std must be greater than zero.")

    middle = sma(prices, window=window)

    rolling_std = prices.rolling(
        window=window,
        min_periods=window
    ).std()

    upper = middle + num_std * rolling_std
    lower = middle - num_std * rolling_std

    return middle, upper, lower


def true_range(
    high: pd.Series | pd.DataFrame,
    low: pd.Series | pd.DataFrame,
    close: pd.Series | pd.DataFrame
) -> pd.Series | pd.DataFrame:
    """
    Calculate True Range.

    True Range is the largest of:

    1. Current high minus current low
    2. Absolute current high minus previous close
    3. Absolute current low minus previous close
    """
    previous_close = close.shift(1)

    high_low = high - low
    high_previous_close = (high - previous_close).abs()
    low_previous_close = (low - previous_close).abs()

    if isinstance(high, pd.Series):
        ranges = pd.concat(
            [
                high_low,
                high_previous_close,
                low_previous_close
            ],
            axis=1
        )

        return ranges.max(axis=1)

    return pd.DataFrame(
        np.maximum.reduce(
            [
                high_low.to_numpy(),
                high_previous_close.to_numpy(),
                low_previous_close.to_numpy()
            ]
        ),
        index=high.index,
        columns=high.columns
    )


def atr(
    high: pd.Series | pd.DataFrame,
    low: pd.Series | pd.DataFrame,
    close: pd.Series | pd.DataFrame,
    window: int = 14
) -> pd.Series | pd.DataFrame:
    """
    Calculate Average True Range.

    ATR measures volatility, not price direction.
    """
    if window <= 0:
        raise ValueError("window must be greater than zero.")

    ranges = true_range(
        high=high,
        low=low,
        close=close
    )

    return ranges.rolling(
        window=window,
        min_periods=window
    ).mean()


# =============================================================================
# Volume indicators
# =============================================================================

def obv(
    close: pd.Series | pd.DataFrame,
    volume: pd.Series | pd.DataFrame
) -> pd.Series | pd.DataFrame:
    """
    Calculate On-Balance Volume.

    Volume is:
    - added when price rises,
    - subtracted when price falls,
    - unchanged when price is flat.
    """
    price_change = close.diff()

    direction = np.sign(price_change).fillna(0)

    signed_volume = volume * direction

    return signed_volume.cumsum()


def vwap(
    high: pd.Series | pd.DataFrame,
    low: pd.Series | pd.DataFrame,
    close: pd.Series | pd.DataFrame,
    volume: pd.Series | pd.DataFrame
) -> pd.Series | pd.DataFrame:
    """
    Calculate cumulative Volume-Weighted Average Price.

    Important
    ---------
    This implementation is cumulative across the supplied dataset.

    Institutional intraday VWAP usually resets at the start of every
    trading session. Session-reset logic will be added when intraday
    data is introduced.
    """
    typical_price = (
        high + low + close
    ) / 3

    cumulative_price_volume = (
        typical_price * volume
    ).cumsum()

    cumulative_volume = volume.cumsum().replace(0, np.nan)

    return cumulative_price_volume / cumulative_volume


# =============================================================================
# Trend-strength indicators
# =============================================================================

def adx(
    high: pd.Series | pd.DataFrame,
    low: pd.Series | pd.DataFrame,
    close: pd.Series | pd.DataFrame,
    window: int = 14
) -> tuple[
    pd.Series | pd.DataFrame,
    pd.Series | pd.DataFrame,
    pd.Series | pd.DataFrame
]:
    """
    Calculate Average Directional Index.

    Returns
    -------
    adx_values:
        Strength of the trend, regardless of direction.
    positive_di:
        Positive directional indicator.
    negative_di:
        Negative directional indicator.
    """
    if window <= 0:
        raise ValueError("window must be greater than zero.")

    ranges = true_range(
        high=high,
        low=low,
        close=close
    )

    upward_move = high.diff()
    downward_move = -low.diff()

    positive_dm = upward_move.where(
        (upward_move > downward_move)
        & (upward_move > 0),
        0.0
    )

    negative_dm = downward_move.where(
        (downward_move > upward_move)
        & (downward_move > 0),
        0.0
    )

    smoothed_true_range = ranges.ewm(
        alpha=1 / window,
        adjust=False,
        min_periods=window
    ).mean()

    smoothed_positive_dm = positive_dm.ewm(
        alpha=1 / window,
        adjust=False,
        min_periods=window
    ).mean()

    smoothed_negative_dm = negative_dm.ewm(
        alpha=1 / window,
        adjust=False,
        min_periods=window
    ).mean()

    valid_true_range = smoothed_true_range.replace(0, np.nan)

    positive_di = 100 * (
        smoothed_positive_dm / valid_true_range
    )

    negative_di = 100 * (
        smoothed_negative_dm / valid_true_range
    )

    di_sum = (
        positive_di + negative_di
    ).replace(0, np.nan)

    dx = 100 * (
        (positive_di - negative_di).abs()
        / di_sum
    )

    adx_values = dx.ewm(
        alpha=1 / window,
        adjust=False,
        min_periods=window
    ).mean()

    return adx_values, positive_di, negative_di