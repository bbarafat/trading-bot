# Trading Bot — Quantitative Portfolio System

A systematic, multi-asset trading bot built in Python using the Moomoo OpenAPI.
Covers US equities, ETFs, options, and crypto (BTC).

Built phase-by-phase — from notebooks to production scripts — so every decision
is understood and documented, not a black box.

---

## Project Philosophy

- **Understand before automate** — every signal and trade is explainable
- **Notebooks first** — explore and validate in Jupyter, then abstract to scripts
- **No black boxes** — if you can't explain why a trade fired, the strategy isn't ready
- **Incremental complexity** — each phase builds on the last
- **Comments everywhere** — the code explains *why*, not just *what*

---

## Asset Universe

**Equities:** NVDA, AVGO, MSFT, AMZN, META, GOOGL, AAPL, GS, WFC, BN, PLD, MELI

**ETFs:** SPY, QQQ, VTI, VOO, VUG, VTV, SCHD, XLK, XLF, XLE, XLV, XLI, GLD, TLT, IEF

**Crypto:** BTC-USD (Phase 9)

---

## Signal Stack

| Layer | Signals |
|---|---|
| Technical | RSI, MACD, Bollinger Bands, ATR, VWAP, ADX, SMA/EMA |
| Quantitative | Momentum factors, mean reversion (OU process), regime detection (HMM), GARCH volatility |
| Sentiment | Options flow, news NLP (FinBERT), social sentiment (Reddit) |
| Macro | Fed rates, yield curve, CPI regime, dollar index, credit spreads |
| Portfolio | Black-Litterman, HRP, Kelly sizing, CVaR constraints |

---

## Build Phases

| Phase | Description | Status |
|---|---|---|
| 0 | Environment, data infrastructure, exploration | 🟡 In Progress |
| 1 | Market data pipeline & exploratory analysis | ⬜ Planned |
| 2 | Technical signal library | ⬜ Planned |
| 3 | Quantitative signal library | ⬜ Planned |
| 4 | Sentiment & macro layer | ⬜ Planned |
| 5 | Portfolio construction & risk engine | ⬜ Planned |
| 6 | Backtesting framework | ⬜ Planned |
| 7 | Paper trading (Moomoo connected) | ⬜ Planned |
| 8 | Options layer | ⬜ Planned |
| 9 | Crypto layer | ⬜ Planned |
| 10 | Live deployment & monitoring | ⬜ Planned |

---

## Project Structure

```
trading-bot/
├── notebooks/          # Exploration — start here
│   └── 01_data_exploration.ipynb
├── src/                # Production code (abstracted from notebooks)
│   ├── data/           # Data fetching and processing
│   ├── signals/        # Technical, quant, sentiment, macro signals
│   ├── portfolio/      # Portfolio construction and optimization
│   ├── risk/           # Risk management and position sizing
│   ├── execution/      # Order placement via Moomoo API
│   └── utils/          # Config, logging, helpers
├── tests/              # Sanity checks for each module
├── config/
│   ├── settings.yaml   # All parameters (safe to commit)
│   └── .env.example    # API key template (copy to .env, never commit)
├── data/
│   ├── cache/          # Raw downloaded data (gitignored)
│   └── processed/      # Cleaned DataFrames (gitignored)
├── logs/               # Runtime logs (gitignored)
├── results/            # Backtest outputs and charts
├── requirements.txt    # Pinned dependencies
└── README.md           # This file
```

---

## Quick Start

```bash
# 1. Create and activate virtual environment
python -m venv venv
source venv/bin/activate          # Mac/Linux
# venv\Scripts\activate           # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set up API keys
cp config/.env.example config/.env
# Edit config/.env and add your keys

# 4. Open the first notebook
jupyter lab notebooks/01_data_exploration.ipynb
```

---

## Key Dependencies

| Library | Purpose |
|---|---|
| `moomoo-openapi` | Broker connectivity and order execution |
| `yfinance` | Historical market data |
| `pandas-ta` | 130+ technical indicators |
| `PyPortfolioOpt` | Mean-variance and Black-Litterman optimization |
| `riskfolio-lib` | Advanced portfolio construction (HRP, CVaR) |
| `vectorbt` | Fast vectorized backtesting |
| `hmmlearn` | Regime detection (Hidden Markov Models) |
| `arch` | GARCH volatility forecasting |
| `fredapi` | Federal Reserve macro data |
| `loguru` | Structured logging |

---

## Broker Setup (Moomoo)

1. Download and install the Moomoo desktop app
2. Open Settings → API → Enable OpenAPI
3. Note the port (default: 11111)
4. The app must be running whenever the bot runs
5. Start with `trade_env: SIMULATE` in settings.yaml (paper trading)
6. Only change to `REAL` after extensive paper trading validation

---

## Safety Rules

- **ALWAYS start in paper trading mode** (`mode: paper` in settings.yaml)
- Never commit `config/.env` — it contains real API keys
- The `max_drawdown_pct` circuit breaker will halt trading if portfolio drops >15%
- Review logs daily during early live trading
- The bot is a tool — you are still the decision maker on strategy parameters

---

*Built with Claude — Phase by phase, fully understood, never a black box.*
