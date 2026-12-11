from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in ("event", "pid", "status", "duration_seconds", "component"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_platform_logging(log_path: Path, *, level: int = logging.INFO) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("local_inference_platform")
    logger.setLevel(level)
    logger.propagate = False

    destination = str(log_path.resolve())
    for handler in logger.handlers:
        if getattr(handler, "_lip_destination", None) == destination:
            return logger

    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(JsonLogFormatter())
    handler._lip_destination = destination  # type: ignore[attr-defined]
    logger.addHandler(handler)
    return logger
