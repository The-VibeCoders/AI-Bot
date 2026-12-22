import json
import logging
import os
import sys
from datetime import datetime, timezone


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def setup_logging(level: str | None = None, fmt: str | None = None) -> logging.Logger:
    """Configure application logging (text by default, JSON when DOREMON_LOG_FORMAT=json)."""
    log_level = (level or os.getenv("DOREMON_LOG_LEVEL", "INFO")).upper()
    log_fmt = (fmt or os.getenv("DOREMON_LOG_FORMAT", "text")).lower()

    root = logging.getLogger("doremon")
    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        if log_fmt == "json":
            handler.setFormatter(_JsonFormatter())
        else:
            handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        root.addHandler(handler)
    root.setLevel(getattr(logging, log_level, logging.INFO))
    root.propagate = False
    return root


def get_logger(name: str = "doremon") -> logging.Logger:
    if not logging.getLogger("doremon").handlers:
        setup_logging()
    return logging.getLogger(name if name.startswith("doremon") else f"doremon.{name}")
