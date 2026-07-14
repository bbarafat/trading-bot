# =============================================================================

# src/data/universe.py

# =============================================================================

# Purpose:

#   Manage the asset universe for the trading bot.

#

# This module reads the watchlist from config/settings.yaml so notebooks and

# production modules do not hard-code ticker lists.

# =============================================================================

from src.utils.config import load_config

def get_equities() -> list[str]:
    """Return the configured equity tickers."""
    config = load_config()
    return config['watchlist']['equities']


def get_etfs() -> list[str]:

    """Return the configured ETF tickers."""

    config = load_config()

    return config["watchlist"]["etfs"]


def get_crypto() -> list[str]:

    """Return the configured crypto tickers."""

    config = load_config()

    return config["watchlist"].get("crypto", [])


def get_tradable_universe(include_crypto: bool = False) -> list[str]:

    """

    Return the full tradable universe.

    By default, crypto is excluded because BTC uses a separate exchange API

    later in Phase 9.

    """

    equities = get_equities()

    etfs = get_etfs()

    tickers = equities + etfs

    if include_crypto:

        tickers += get_crypto()

    return tickers