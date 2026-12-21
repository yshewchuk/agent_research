"""Massive HTTP client. The transport is a small interface so tests run offline."""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Protocol


class MassiveError(Exception):
    pass


class MassiveAuthError(MassiveError):
    pass


class TransportError(Exception):
    """Network-level failure (retryable)."""


@dataclass
class HttpResponse:
    status: int
    body: bytes
    headers: dict[str, str] = field(default_factory=dict)


class HttpTransport(Protocol):
    def get(self, url: str, headers: dict[str, str]) -> HttpResponse: ...


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow redirects: the Authorization header would travel with them."""

    def redirect_request(self, *a, **k):
        return None


class UrllibTransport:
    """Standard-library transport (keeps the dependency list short). Redirects are not followed."""

    def __init__(self, timeout: float = 60.0):
        self.timeout = timeout
        self._opener = urllib.request.build_opener(_NoRedirect)

    def get(self, url: str, headers: dict[str, str]) -> HttpResponse:
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with self._opener.open(req, timeout=self.timeout) as r:
                return HttpResponse(r.status, r.read(), dict(r.headers))
        except urllib.error.HTTPError as e:
            return HttpResponse(e.code, e.read() or b"", dict(e.headers or {}))
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise TransportError(type(e).__name__) from None


class MassiveClient:
    def __init__(
        self,
        api_key: str,
        transport: HttpTransport | None = None,
        base_url: str = "https://api.massive.com",
        max_concurrent: int = 5,
        max_attempts: int = 6,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if not api_key:
            raise MassiveError("MASSIVE_API_KEY is not set")
        if max_concurrent < 1:
            raise MassiveError("max_concurrent_requests must be at least 1")
        self._key = api_key
        self.transport = transport or UrllibTransport()
        self.base_url = base_url.rstrip("/")
        self._host = urllib.parse.urlparse(self.base_url).netloc
        self._sem = threading.BoundedSemaphore(max_concurrent)
        self.max_attempts = max_attempts
        self._sleep = sleep

    def url(self, path: str, **params) -> str:
        q = urllib.parse.urlencode(params)
        return f"{self.base_url}{path}" + (f"?{q}" if q else "")

    def _check_url(self, url: str) -> None:
        p = urllib.parse.urlparse(url)
        if p.netloc != self._host or p.scheme != self.base_url.split(":", 1)[0]:
            raise MassiveError("refusing to send credentials to a different host")

    def get(self, url: str) -> bytes:
        """GET with the bearer header; retry 429/5xx/network errors with backoff."""
        self._check_url(url)
        headers = {"Authorization": f"Bearer {self._key}", "Accept": "application/json"}
        delay = 1.0
        last = "no attempt made"
        for attempt in range(self.max_attempts):
            try:
                with self._sem:
                    resp = self.transport.get(url, headers)
            except TransportError as e:
                last = f"network error ({e})"
                resp = None
            if resp is not None:
                if resp.status == 200:
                    return resp.body
                if resp.status in (401, 403):
                    raise MassiveAuthError(
                        f"Massive refused the request (HTTP {resp.status}): check MASSIVE_API_KEY and that "
                        "your plan includes this data"
                    )
                if resp.status == 429 or resp.status >= 500:
                    last = f"HTTP {resp.status}"
                    ra = resp.headers.get("Retry-After") or resp.headers.get("retry-after")
                    if ra and ra.isdigit():
                        delay = max(delay, min(float(ra), 60.0))
                else:
                    raise MassiveError(f"unexpected HTTP {resp.status} from Massive")
            if attempt < self.max_attempts - 1:
                self._sleep(delay)
                delay = min(delay * 2, 60.0)
        raise MassiveError(f"giving up after {self.max_attempts} attempts: {last}")

    def get_json(self, url: str) -> tuple[bytes, dict]:
        body = self.get(url)
        try:
            obj = json.loads(body)
        except ValueError as e:
            raise MassiveError("response was not valid JSON") from e
        if isinstance(obj, dict) and str(obj.get("status", "OK")).upper() == "ERROR":
            raise MassiveError(f"Massive reported an error: {str(obj.get('error') or obj.get('message'))[:200]}")
        return body, obj

    def pages(self, url: str) -> list[dict]:
        """Follow top-level next_url until exhausted; returns the parsed pages."""
        out: list[dict] = []
        seen = set()
        while url:
            if url in seen:
                raise MassiveError("pagination loop detected")
            seen.add(url)
            _, obj = self.get_json(url)
            out.append(obj)
            url = obj.get("next_url") or ""
        return out
