"""Structured JSON logging with request correlation and secret redaction."""

from __future__ import annotations

import json
import logging
import re
import socket
import sys
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")
_SERVICE = "ragops"
_INSTANCE = socket.gethostname()

_RESERVED = {
    "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
    "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
    "created", "msecs", "relativeCreated", "thread", "threadName",
    "processName", "process", "taskName", "message", "asctime",
}
_SECRET_KEY_RE = re.compile(r"(api[_-]?key|authorization|password|secret|bearer)", re.I)
_SECRET_VALUE_RE = re.compile(r"\b(gsk_[A-Za-z0-9]{10,}|sk-[A-Za-z0-9]{10,}|AIza[A-Za-z0-9_\-]{20,})\b")


def new_request_id() -> str:
    return uuid.uuid4().hex[:16]


def _scrub(value: Any, key: str = "") -> Any:
    if key and _SECRET_KEY_RE.search(key) and not key.lower().endswith(("_count", "_tokens")):
        return "[redacted]"
    if isinstance(value, str):
        return _SECRET_VALUE_RE.sub("[redacted]", value)
    if isinstance(value, dict):
        return {k: _scrub(v, k) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_scrub(v) for v in value]
    return value


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "service": _SERVICE,
            "instance": _INSTANCE,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": request_id_ctx.get(),
        }
        for key, value in record.__dict__.items():
            if key in _RESERVED or key.startswith("_"):
                continue
            payload[key] = _scrub(value, key)
        if record.exc_info:
            payload["error"] = self.formatException(record.exc_info)
            payload["error_type"] = getattr(record.exc_info[0], "__name__", "Exception")
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(
    service_name: str,
    level: str = "INFO",
    log_dir: str | None = None,
    instance: str | None = None,
) -> None:
    global _SERVICE, _INSTANCE
    _SERVICE = service_name
    if instance:
        _INSTANCE = instance

    formatter = JsonFormatter()
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    root.setLevel(level.upper())

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    root.addHandler(stream)

    if log_dir:
        path = Path(log_dir)
        path.mkdir(parents=True, exist_ok=True)
        # One file per container instance so scaled replicas never interleave
        # partial lines; Promtail labels the stream by service + instance.
        file_handler = logging.FileHandler(
            path / f"{_INSTANCE}-{service_name}.jsonl", encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    for noisy in ("httpx", "httpcore", "urllib3", "qdrant_client", "uvicorn.access", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
