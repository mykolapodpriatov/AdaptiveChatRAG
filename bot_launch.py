"""Decide whether the Telegram bot should start.

The FastAPI panel does not import this decision. A missing token skips the
bot with one log line instead of a traceback.
"""

from __future__ import annotations

import logging
import os

SKIP_LOG = (
    "TELEGRAM_BOT_TOKEN is not set. Skipping the Telegram bot. "
    "The FastAPI panel does not need it."
)


def configured_bot_token() -> str | None:
    """Return a usable token, or None when the bot should not start.

    ``TELEGRAM_BOT_TOKEN`` is the name the panel and the bot share.
    ``TELEGRAM_TOKEN`` is accepted as the same setting. ``mock_token`` is
    treated as unset.
    """
    for name in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_TOKEN"):
        token = (os.getenv(name) or "").strip()
        if token and token != "mock_token":
            return token
    return None


def bot_should_skip() -> bool:
    """Log once and return True when no usable token is configured."""
    if configured_bot_token() is None:
        logging.warning(SKIP_LOG)
        return True
    return False
