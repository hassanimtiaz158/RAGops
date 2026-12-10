"""FastAPI app instrumentation: request IDs, access logs, metrics, health."""

from __future__ import annotations

import time
from typing import Awaitable, Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import get_settings
from .logging import configure_logging, get_logger, new_request_id, request_id_ctx
from .metrics import mount_metrics, metrics_middleware

log = get_logger("ragops.http")

EXEMPT_PATHS = {"/metrics", "/health", "/ready", "/favicon.ico"}


class RequestContextMiddleware:
    """Assign/propagate a request id and emit one structured access log line."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {k.decode().lower(): v.decode() for k, v in scope.get("headers", [])}
        request_id = headers.get("x-request-id") or new_request_id()
        token = request_id_ctx.set(request_id)
        start = time.perf_counter()
        status = {"code": 500}

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
                message.setdefault("headers", [])
                message["headers"].append((b"x-request-id", request_id.encode()))
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            path = scope.get("path", "")
            if path not in EXEMPT_PATHS:
                route = scope.get("route")
                log.info(
                    "request_completed",
                    extra={
                        "method": scope.get("method"),
                        "route": getattr(route, "path", path),
                        "status": status["code"],
                        "duration_ms": round((time.perf_counter() - start) * 1000, 2),
                        "client": (headers.get("x-forwarded-for") or "").split(",")[0].strip() or None,
                    },
                )
            request_id_ctx.reset(token)


def instrument_app(
    app: FastAPI,
    service: str,
    *,
    ready_check: Callable[[], Awaitable[dict]] | None = None,
    description: str = "",
) -> FastAPI:
    configure_logging(service, level=get_settings().log_level, log_dir=get_settings().log_dir)
    _started = time.time()

    app.add_middleware(metrics_middleware, service=service)
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    mount_metrics(app)

    @app.get("/health", tags=["ops"])
    async def health() -> dict:
        return {"status": "ok", "service": service, "uptime_s": round(time.time() - _started, 1)}

    @app.get("/ready", tags=["ops"])
    async def ready() -> JSONResponse:
        payload: dict = {"service": service}
        if ready_check is None:
            payload["status"] = "ready"
            return JSONResponse(payload)
        try:
            result = await ready_check()
            ok = bool(result.pop("ready", True))
            payload.update(result)
            payload["status"] = "ready" if ok else "degraded"
            return JSONResponse(payload, status_code=200 if ok else 503)
        except Exception as exc:  # noqa: BLE001
            payload.update({"status": "degraded", "error": str(exc)[:200]})
            return JSONResponse(payload, status_code=503)

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.status_code,
                    "message": str(exc.detail),
                    "request_id": request_id_ctx.get(),
                }
            },
        )

    @app.exception_handler(RequestValidationError)
    async def validation_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": 422,
                    "message": "Invalid request payload",
                    "details": exc.errors()[:5],
                    "request_id": request_id_ctx.get(),
                }
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_handler(_: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled_exception", extra={"error_type": type(exc).__name__})
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": 500,
                    "message": "Internal server error",
                    "request_id": request_id_ctx.get(),
                }
            },
        )

    if description:
        app.description = description
    return app


def docs_redirect(app: FastAPI) -> None:
    @app.get("/", include_in_schema=False)
    async def _root() -> RedirectResponse:
        return RedirectResponse("/docs")
