# =============================================================================

# src/data/fetcher.py

# =============================================================================

# Purpose:

#   Fetch historical market data with cache-first loading.

#

# Flow:

#   1. Check if cached data exists

#   2. If yes, load from cache

#   3. If no, download from Yahoo Finance

#   4. Save downloaded data to cache

# =============================================================================

from pathlib import Path

from datetime import datetime

import pandas as pd

import yfinance as yf

from src.utils.config import load_config, PROJECT_ROOT

from src.data.universe import get_tradable_universe


def load_market_data(

    tickers: list[str] | None = None,

    start_date: str | None = None,

    end_date: str | None = None,

    cache_path: str = "data/cache/market_data.pkl",

    force_download: bool = False,

) -> pd.DataFrame:

    """

    Load historical OHLCV market data.

    If cached data exists, load from cache.

    Otherwise download from Yahoo Finance and save to cache.

    """

    config = load_config()

    if tickers is None:

        tickers = get_tradable_universe(include_crypto=False)

    if start_date is None:

        start_date = config["data"]["historical_start"]

    if end_date is None:

        end_date = datetime.today().strftime("%Y-%m-%d")

    cache_path = PROJECT_ROOT / cache_path
    
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists() and not force_download:

        print(f"Loading market data from cache: {cache_path}")

        return pd.read_pickle(cache_path)

    print("Downloading market data from Yahoo Finance...")

    print(f"Tickers: {tickers}")

    print(f"Date range: {start_date} to {end_date}")

    data = yf.download(

        tickers=tickers,

        start=start_date,

        end=end_date,

        auto_adjust=True,

        group_by="ticker",

        threads=False,

        progress=True,

    )

    if data.empty:

        raise ValueError("Yahoo Finance returned no data.")

    data.to_pickle(cache_path)

    print(f"Saved market data to cache: {cache_path}")

    return data