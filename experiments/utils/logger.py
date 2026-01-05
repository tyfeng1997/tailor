from __future__ import annotations

import logging
import os
import sys
from typing import Optional


def init_logger(
    name: str,
    suffix: str = "",
    *,
    level: Optional[str] = None,
    use_color: Optional[bool] = None,
):
    """Small, dependency-free logger with optional ANSI colors.

    This project is intended to be independent; avoid importing from minisglang.

    Env vars:
      - LOG_LEVEL: DEBUG/INFO/WARNING/ERROR/CRITICAL
      - LOG_COLOR: 1/0 (force enable/disable colors)
    """

    level_name = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    log_level = getattr(logging, level_name, logging.INFO)

    if use_color is None:
        env = os.getenv("LOG_COLOR")
        if env is not None:
            use_color = env.strip().lower() in ("1", "true", "yes", "on")
        else:
            use_color = sys.stdout.isatty()

    if suffix:
        suffix = f"|{suffix}"

    class _Formatter(logging.Formatter):
        COLORS = {
            "DEBUG": "\033[36m",
            "INFO": "\033[32m",
            "WARNING": "\033[33m",
            "ERROR": "\033[31m",
            "CRITICAL": "\033[35m",
        }
        RESET = "\033[0m"
        BOLD = "\033[1m"

        def format(self, record: logging.LogRecord) -> str:
            ts = self.formatTime(record, "[%Y-%m-%d|%H:%M:%S{suffix}]").format(
                suffix=suffix
            )
            level_text = f"{record.levelname:<8}"
            msg = record.getMessage()

            if use_color:
                level_color = self.COLORS.get(record.levelname, "")
                return f"{self.BOLD}{ts}{self.RESET} {level_color}{level_text}{self.RESET} {msg}"

            return f"{ts} {level_text} {msg}"

    logger = logging.getLogger(name)
    logger.setLevel(log_level)
    logger.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_Formatter())
    logger.addHandler(handler)
    logger.propagate = False

    return logger
