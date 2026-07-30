import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pandas.testing as pdt

import src.signals.technical as technical

# Dataset
dates = pd.date_range(
    "2026-01-01",
    periods=10,
)

prices = pd.Series(
    [10,11,12,13,14,13,12,14,15,16],
    index=dates,
    name="TEST",
)

high = prices + 1
low = prices - 1
volume = pd.Series(
    [100,120,150,140,160,180,170,165,190,200],
    index=dates,
)


# Test functions
def test_sma_matches_manual():
    expected = pd.Series(
        [
            np.nan,
            np.nan,
            11,
            12,
            13,
            13.3333333333,
            13,
            13,
            13.6666666667,
            15,
        ],
        index=prices.index,
        name="TEST",
    )

    actual = technical.sma(
        prices,
        window=3,
    )

    pdt.assert_series_equal(
        actual,
        expected,
    )


def test_ema_matches_pandas():

    expected = prices.ewm(
        span=3,
        adjust=False,
    ).mean()

    actual = technical.ema(
        prices,
        span=3,
    )

    pdt.assert_series_equal(
        actual,
        expected,
    )


def test_rsi_range():

    rsi = technical.rsi(
        prices,
        window=5,
    )

    valid = rsi.dropna()

    assert (valid >= 0).all()

    assert (valid <= 100).all()


def test_bollinger_band_order():

    middle, upper, lower = technical.bollinger_bands(
        prices,
        window=3,
    )

    mask = middle.notna()

    assert (upper[mask] >= middle[mask]).all()

    assert (middle[mask] >= lower[mask]).all()


def test_obv_first_value_zero():

    obv = technical.obv(
        prices,
        volume,
    )

    assert obv.iloc[0] == 0


def test_atr_non_negative():

    atr = technical.atr(
        high,
        low,
        prices,
        window=3,
    )

    valid = atr.dropna()

    assert (valid >= 0).all()