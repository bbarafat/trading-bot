# =============================================================================
# src/utils/config.py
# =============================================================================
# PURPOSE:
#   Central config loader. Every module imports from here — no module should
#   open settings.yaml directly. This gives us one place to change loading
#   logic and ensures .env is always loaded first.
#
# USAGE:
#   from src.utils.config import load_config, get_env
#   config = load_config()
#   fred_key = get_env("FRED_API_KEY")
# =============================================================================

import os
import yaml
from pathlib import Path
from dotenv import load_dotenv
from loguru import logger


# Resolve project root (two levels up from this file: src/utils/config.py)
PROJECT_ROOT = Path(__file__).parent.parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"
ENV_PATH = PROJECT_ROOT / "config" / ".env"


def load_env() -> None:
    """
    Load environment variables from config/.env into os.environ.
    Safe to call multiple times — dotenv won't overwrite existing vars.
    """
    if ENV_PATH.exists():
        load_dotenv(dotenv_path=ENV_PATH)
        logger.debug(f"Loaded environment from {ENV_PATH}")
    else:
        logger.warning(
            f".env file not found at {ENV_PATH}. "
            f"Copy config/.env.example to config/.env and fill in your keys."
        )


def load_config() -> dict:
    """
    Load and return the full settings.yaml as a Python dictionary.

    Returns:
        dict: All configuration settings

    Raises:
        FileNotFoundError: If settings.yaml doesn't exist
    """
    # Always load .env before returning config
    load_env()
 
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"settings.yaml not found at {CONFIG_PATH}. "
            f"Make sure you're running from the project root."
        )

    with open(CONFIG_PATH, "r") as f:
        config = yaml.safe_load(f)

    logger.debug(f"Config loaded from {CONFIG_PATH}")
    logger.debug(f"Mode: {config['environment']['mode']}")
    return config


def get_env(key: str, default: str = None) -> str:
    """
    Get a single environment variable by name.

    Args:
        key: The variable name (e.g. "FRED_API_KEY")
        default: Value to return if the key isn't set

    Returns:
        The value as a string, or default if not found

    Example:
        fred_key = get_env("FRED_API_KEY")
    """
    load_env()  # Ensure .env is loaded
    value = os.getenv(key, default)

    if value is None:
        logger.warning(
            f"Environment variable '{key}' is not set. "
            f"Add it to config/.env."
        )
    return value


def is_paper_trading(config: dict) -> bool:
    """
    Safety check — returns True if we are in paper trading mode.
    Used throughout the codebase to gate real order placement.
    """
    return config["environment"]["mode"] == "paper"