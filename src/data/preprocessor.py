# =============================================================================
# src/data/preprocessor.py
# =============================================================================
# Purpose:
#   Convert raw Yahoo Finance OHLCV data into clean research datasets:
#   prices, returns, and volume.
# =============================================================================

import pandas as pd


def extract_prices(raw_data: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """
    Extract adjusted close prices from raw Yahoo Finance data.
    """

    prices = raw_data.xs("Close", axis=1, level="Price")

    prices = prices[tickers]

    prices = prices.dropna(how="all")

    return prices


def extract_volume(raw_data: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """
    Extract trading volume from raw Yahoo Finance data.
    """

    volume = raw_data.xs("Volume", axis=1, level="Price")

    volume = volume[tickers]

    volume = volume.dropna(how="all")

    return volume


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily percentage returns from adjusted close prices.
    """

    returns = prices.pct_change()

    returns = returns.dropna(how="all")

    return returns


def build_market_dataset(
    raw_data: pd.DataFrame,
    tickers: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Build prices, returns, and volume DataFrames from raw market data.
    """

    prices = extract_prices(raw_data, tickers)

    returns = compute_returns(prices)

    volume = extract_volume(raw_data, tickers)

    return prices, returns, volume