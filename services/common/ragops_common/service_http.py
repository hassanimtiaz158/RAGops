"""HTTP client for service-to-service calls.

Two production concerns are handled here rather than in each service:

* **Client-side load balancing.** Docker's embedded DNS returns one A record
  per replica for a Compose service name.  We resolve the name ourselves,
  cache the address list briefly, and rotate over it round-robin, which keeps
  working when replicas are scaled up or down.
* **Bounded retries with failover.** A failed attempt (connect error, 5xx,
  429) is retried on the *next* replica, with exponential backoff and a hard
  wall-clock deadline.  4xx responses are never retried.
"""

from __future__ import annotations

import asyncio
import random
import socket
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

from .config import get_settings
from .logging import get_logger, request_id_ctx
from .metrics import UPSTREAM_ERRORS

log = get_logger("ragops.http")

_RETRY_STATUS = {429, 500, 502, 503, 504}
_dns_cache: dict[tuple[str, int], tuple[float, list[str]]] = {}
_rr_counter: dict[tuple[str, int], int] = {}


class UpstreamError(RuntimeError):
    """Raised after all bounded retries are exhausted."""

    def __init__(self, target: str, reason: str, status: int | None = None, detail: str = "") -> None:
        self.target = target
        self.reason = reason
        self.status = status
        self.detail = detail
        super().__init__(f"{target}: {reason} (status={status}) {detail}"[:400])


@dataclass(frozen=True)
class Endpoint:
    scheme: str
    host: str
    port: int

    def url_for(self, path: str) -> str:
        return f"{self.scheme}://{self.host}:{self.port}{path}"


def resolve_endpoints(scheme: str, host: str, port: int, ttl: float | None = None) -> list[Endpoint]:
    key = (host, port)
    now = time.monotonic()
    ttl = get_settings().dns_cache_ttl_s if ttl is None else ttl
    cached = _dns_cache.get(key)
    if cached and cached[0] > now:
        return [Endpoint(scheme, ip, port) for ip in cached[1]]

    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        ips = sorted({info[4][0] for info in infos})
    except socket.gaierror:
        ips = []
    if not ips:  # dev fallback (host not in DNS yet)
        ips = [host]
    _dns_cache[key] = (now + ttl, ips)
    return [Endpoint(scheme, ip, port) for ip in ips]


def _next_order(endpoints: list[Endpoint], host: str, port: int) -> list[Endpoint]:
    key = (host, port)
    start = _rr_counter.get(key, 0)
    _rr_counter[key] = start + 1
    if not endpoints:
        return endpoints
    offset = start % len(endpoints)
    return endpoints[offset:] + endpoints[:offset]


class ServiceClient:
    """Async JSON client with DNS round-robin and bounded retries."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float | None = None,
        connect_timeout: float | None = None,
        retries: int | None = None,
        service: str | None = None,
        keep_total_under: float | None = None,
    ) -> None:
        settings = get_settings()
        parts = urlsplit(base_url)
        self.scheme = parts.scheme or "http"
        self.host = parts.hostname or "localhost"
        self.port = parts.port or (443 if self.scheme == "https" else 80)
        self.base_path = parts.path.rstrip("/")
        self.timeout = settings.http_read_timeout_s if timeout is None else timeout
        self.connect_timeout = settings.http_connect_timeout_s if connect_timeout is None else connect_timeout
        self.retries = settings.http_max_retries if retries is None else retries
        self.service = service or settings.service_name
        self.keep_total_under = keep_total_under
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(self.timeout, connect=self.connect_timeout),
            follow_redirects=False,
            trust_env=False,
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    def endpoints(self) -> list[Endpoint]:
        return resolve_endpoints(self.scheme, self.host, self.port)

    async def get_json(self, path: str, params: dict | None = None, timeout: float | None = None) -> dict:
        return await self.request("GET", path, params=params, timeout=timeout)

    async def post_json(self, path: str, payload: dict, timeout: float | None = None) -> dict:
        return await self.request("POST", path, json=payload, timeout=timeout)

    async def request(
        self,
        method: str,
        path: str,
        *,
        json: dict | None = None,
        params: dict | None = None,
        timeout: float | None = None,
    ) -> dict:
        deadline = None
        if self.keep_total_under:
            deadline = time.monotonic() + self.keep_total_under

        endpoints = _next_order(self.endpoints(), self.host, self.port)
        attempts = max(1, self.retries + 1)
        last: UpstreamError | None = None
        target = f"{self.host}:{self.port}{path}"

        for attempt in range(attempts):
            endpoint = endpoints[attempt % len(endpoints)]
            remaining = None
            if deadline:
                remaining = deadline - time.monotonic()
                if remaining <= 0.05:
                    break
            per_attempt = self.timeout if not remaining else min(self.timeout, remaining)
            headers = {"X-Request-ID": request_id_ctx.get(), "Accept": "application/json"}
            try:
                response = await self._http.request(
                    method,
                    endpoint.url_for(self.base_path + path),
                    json=json,
                    params=params,
                    headers={**headers, "Host": self.host},
                    timeout=httpx.Timeout(per_attempt, connect=min(self.connect_timeout, per_attempt)),
                )
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout, httpx.PoolTimeout, httpx.RemoteProtocolError) as exc:
                last = UpstreamError(target, type(exc).__name__, detail=str(exc))
                UPSTREAM_ERRORS.labels(self.service, self.host, type(exc).__name__).inc()
                log.warning(
                    "upstream_attempt_failed",
                    extra={"target": target, "endpoint": endpoint.host, "attempt": attempt + 1,
                           "reason": type(exc).__name__},
                )
            else:
                if response.status_code < 400:
                    try:
                        return response.json()
                    except ValueError as exc:
                        raise UpstreamError(target, "invalid_json", response.status_code, str(exc)) from exc

                detail = response.text[:500]
                last = UpstreamError(target, "http_error", response.status_code, detail)
                UPSTREAM_ERRORS.labels(self.service, self.host, f"http_{response.status_code}").inc()
                if response.status_code not in _RETRY_STATUS:
                    raise last
                log.warning(
                    "upstream_status_retry",
                    extra={"target": target, "status": response.status_code, "attempt": attempt + 1},
                )
                retry_after = response.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    pause = min(float(retry_after), 2.0)
                    await asyncio.sleep(pause)

            if attempt < attempts - 1:
                await asyncio.sleep(min(0.05 * (2**attempt) + random.random() * 0.05, 1.0))

        if last is None:
            raise UpstreamError(target, "deadline_exceeded")
        log.error("upstream_exhausted", extra={"target": target, "attempts": attempts, "reason": last.reason})
        raise last

    async def health(self, path: str = "/health") -> tuple[bool, dict | None]:
        try:
            payload = await self.get_json(path, timeout=min(self.timeout, 3.0))
            return True, payload
        except UpstreamError as exc:
            return False, {"error": exc.reason, "status": exc.status}
