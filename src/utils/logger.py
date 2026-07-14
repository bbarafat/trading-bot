# =============================================================================
# src/utils/logger.py
# =============================================================================
# PURPOSE:
#   Centralized logger setup using loguru. Every module imports the logger
#   from here — never configure loguru in individual modules.
#
# USAGE:
#   from src.utils.logger import get_logger
#   logger = get_logger(__name__)
#   logger.info("Strategy signal fired: BUY NVDA")
#   logger.warning("VIX threshold breached — reducing position size")
#   logger.error("Moomoo API connection failed")
# =============================================================================

import sys
from pathlib import Path
from loguru import logger
from src.utils.config import load_config

# Resolve logs directory relative to project root
PROJECT_ROOT = Path(__file__).parent.parent.parent
LOGS_DIR = PROJECT_ROOT / "logs"
LOGS_DIR.mkdir(exist_ok=True)  # Create logs/ if it doesn't exist


def setup_logger() -> None:
    """
    Configure the global loguru logger.

    Called ONCE at application startup (in main.py or notebook setup cells).
    Sets up two sinks:
      1. Console (stdout) — colored, human-readable
      2. File — rotating daily, retained 30 days, structured for parsing
    """
    config = load_config()
    log_level = config["environment"]["log_level"]
    log_dir = config["logging"]["directory"]
    rotation = config["logging"]["rotation"]
    retention = config["logging"]["retention"]
    fmt = config["logging"]["format"]

    # Remove the default loguru handler (prints to stderr)
    logger.remove()

    # Sink 1: Console — colorized, easy to read while developing
    logger.add(
        sys.stdout,
        level=log_level,
        colorize=True,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{line}</cyan> | "
            "<level>{message}</level>"
        ),
    )

    # Sink 2: File — rotates daily, keeps 30 days of history
    logger.add(
        LOGS_DIR / "trading_bot_{time:YYYY-MM-DD}.log",
        level=log_level,
        rotation=rotation,
        retention=retention,
        format=fmt,
        encoding="utf-8",
    )

    # Separate file just for trades — easy to audit
    logger.add(
        LOGS_DIR / "trades_{time:YYYY-MM-DD}.log",
        level="INFO",
        rotation=rotation,
        retention=retention,
        filter=lambda record: "TRADE" in record["message"],
        format=fmt,
        encoding="utf-8",
    )

    logger.info("Logger initialized")
    logger.info(f"Log level: {log_level} | Log dir: {LOGS_DIR}")


def get_logger(name: str):
    """
    Return a named loguru logger.

    In loguru, the global logger is the same instance — this just
    binds a name so log output shows which module generated each line.

    Args:
        name: Typically pass __name__ from the calling module

    Returns:
        loguru logger instance

    Example:
        logger = get_logger(__name__)
    """
    return logger.bind(name=name)