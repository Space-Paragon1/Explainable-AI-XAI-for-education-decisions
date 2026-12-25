"""
web.py — What every request to the API goes through: identity, limits, a trace and a count.

Needs the ``api`` extra (FastAPI). ``app.py`` holds the endpoints; ``serve_screens`` puts the
built web app next to them.
"""

from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from collections import OrderedDict, defaultdict
from collections.abc import Awaitable, Callable
from concurrent.futures import Executor
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .access import Caller, RateLimiter, Role
from .casework import Casework
from .intake import MAX_BYTES

logger = logging.getLogger("xai_ed.api")
REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
SCREENS = "/app"
# The page may load nothing from, and send nothing to, any other address
PAGE_POLICY = (
    "default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; "
    "form-action 'none'; frame-ancestors 'none'"
)
QUIET = ("/healthz", "/readyz", "/metrics")  # probes: neither audited nor limited
# In a demonstration visitors only look, but may try a plan, which saves nothing. The page may be
# shown inside another one, because there is nothing to press by mistake
LOOK = ("GET", "HEAD", "OPTIONS")
TRY = re.compile(r"/v1/students/[^/]+/what-if")
DEMO_NOTE = (
    "This is a demonstration: nothing is saved, and no class list can be sent. "
    "Please never enter anything about a real student."
)
DEMO_POLICY = PAGE_POLICY.replace("frame-ancestors 'none'", "frame-ancestors *")


class Metrics:
    """Requests by route and status, and how long they took, in Prometheus' text format."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._count: dict[tuple[str, str, int], int] = defaultdict(int)
        self._time: dict[str, list[float]] = defaultdict(lambda: [0.0] * (len(BUCKETS) + 2))

    def add(self, method: str, route: str, status: int, seconds: float) -> None:
        with self._lock:
            self._count[method, route, status] += 1
            row = self._time[route]
            for i, limit in enumerate(BUCKETS):
                row[i] += seconds <= limit
            row[-2] += 1
            row[-1] += seconds

    def render(self, gauges: dict[str, float]) -> str:
        out = ["# TYPE xai_ed_requests_total counter"]
        with self._lock:
            for (method, route, status), n in sorted(self._count.items()):
                labels = f'method="{method}",route="{route}",status="{status}"'
                out.append(f"xai_ed_requests_total{{{labels}}} {n}")
            out.append("# TYPE xai_ed_request_seconds histogram")
            for route, row in sorted(self._time.items()):
                for limit, seen in zip((*BUCKETS, "+Inf"), row[:-1], strict=True):
                    labels = f'route="{route}",le="{limit}"'
                    out.append(f"xai_ed_request_seconds_bucket{{{labels}}} {seen:.0f}")
                out.append(f'xai_ed_request_seconds_count{{route="{route}"}} {row[-2]:.0f}')
                out.append(f'xai_ed_request_seconds_sum{{route="{route}"}} {row[-1]:.6f}')
        for name, value in gauges.items():
            out += [f"# TYPE xai_ed_{name} gauge", f"xai_ed_{name} {value:g}"]
        return "\n".join(out) + "\n"


class JobStore:
    """Slow work in the background, kept in memory: the caller asks again until it is done."""

    def __init__(self, keep: int = 500) -> None:
        self.keep = keep
        self.pool: Executor | None = None
        self._jobs: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            self._jobs.clear()

    def start(self, owner: str, work: Callable[[], Any]) -> dict[str, Any]:
        """Queue ``work``; 503 when ``keep`` jobs are still waiting."""
        if self.pool is None:
            raise HTTPException(status_code=503, detail="Service not started.")
        job: dict[str, Any] = {"id": uuid.uuid4().hex, "status": "waiting", "owner": owner}
        with self._lock:
            done = [k for k, j in self._jobs.items() if j["status"] in ("done", "failed")]
            while len(self._jobs) >= self.keep and done:
                del self._jobs[done.pop(0)]
            if len(self._jobs) >= self.keep:
                raise HTTPException(status_code=503, detail="Too many jobs are waiting.")
            self._jobs[job["id"]] = job
        self.pool.submit(self._run, job, work)
        return job

    @staticmethod
    def _run(job: dict[str, Any], work: Callable[[], Any]) -> None:
        job["status"] = "running"
        try:
            job["result"] = work()
            job["status"] = "done"
        except HTTPException as e:
            job |= {"status": "failed", "error": str(e.detail)}
        except Exception:
            logger.exception("job_failed", extra={"job": job["id"]})
            job |= {"status": "failed", "error": "The job failed; see the server's log."}

    def get(self, job_id: str, owner: str) -> dict[str, Any]:
        """A job of ``owner``'s; anyone else's does not exist as far as they are told."""
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None or job["owner"] != owner:
            raise HTTPException(status_code=404, detail=f"There is no job {job_id!r}.")
        return job


def _key(request: Request) -> str | None:
    """The key from ``Authorization: Bearer …`` or ``X-API-Key``; never from the address."""
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    return token.strip() if scheme.lower() == "bearer" else request.headers.get("x-api-key")


def allow(
    desk: Callable[[], Casework], limiter: Callable[[], RateLimiter], *roles: Role
) -> Callable[[Request], Caller]:
    """
    A dependency that lets callers with one of ``roles`` (or an administrator) through:
    401 without a valid key, 403 for another role, 429 over the limit.
    """

    def check(request: Request) -> Caller:
        host = request.client.host if request.client else "unknown"
        caller = desk().caller(_key(request))
        wait = limiter().wait(caller.name if caller and desk().keys.required else f"ip:{host}")
        if wait:
            raise HTTPException(
                status_code=429,
                detail="Too many requests; please slow down.",
                headers={"Retry-After": str(int(wait) + 1)},
            )
        if caller is None:
            raise HTTPException(
                status_code=401,
                detail="A valid access key is needed (Authorization: Bearer …).",
                headers={"WWW-Authenticate": "Bearer"},
            )
        request.state.caller = caller
        if caller.role != "admin" and caller.role not in roles:
            raise HTTPException(status_code=403, detail="Your key does not allow this.")
        return caller

    return check


def install(app: FastAPI, metrics: Metrics, desk: Callable[[], Casework | None]) -> None:
    """Give every request an ID, a size limit, a count and a line in the audit log."""

    @app.middleware("http")
    async def trace(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        given = request.headers.get("x-request-id", "")
        request_id = given if REQUEST_ID.fullmatch(given) else uuid.uuid4().hex
        start = time.perf_counter()
        length = request.headers.get("content-length", "0")
        ready = desk()
        demo = ready is not None and ready.service.settings.demo
        if not length.isdigit() or int(length) > MAX_BYTES:
            response: Response = JSONResponse({"detail": "The request is too large."}, 413)
        elif demo and request.method not in LOOK and not TRY.fullmatch(request.url.path):
            response = JSONResponse({"detail": DEMO_NOTE}, 403)
        else:
            try:
                response = await call_next(request)
            except Exception:
                logger.exception("request_failed", extra={"request_id": request_id})
                detail = f"Something went wrong; please quote request {request_id}."
                response = JSONResponse({"detail": detail}, 500)
        seconds = time.perf_counter() - start
        route = getattr(request.scope.get("route"), "path", "unmatched")
        metrics.add(request.method, route, response.status_code, seconds)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        if request.url.path.startswith(f"{SCREENS}/"):
            response.headers["Content-Security-Policy"] = DEMO_POLICY if demo else PAGE_POLICY
            response.headers["Referrer-Policy"] = "no-referrer"
        # Built files carry a hash of what they contain in their name; everything else is fresh
        built = request.url.path.startswith(f"{SCREENS}/assets/") and response.status_code < 400
        response.headers["Cache-Control"] = (
            "public, max-age=31536000, immutable" if built else "no-store"
        )
        now, caller = desk(), getattr(request.state, "caller", None)
        listed = request.url.path not in QUIET and route != "unmatched"
        if now is not None and listed and not demo:  # visitors of a demo are not written down
            await run_in_threadpool(
                now.audit,
                request_id=request_id,
                caller=caller.name if caller else None,
                role=caller.role if caller else None,
                method=request.method,
                path=request.url.path,
                status=response.status_code,
                ms=round(1000 * seconds, 1),
            )
        return response


def serve_screens(app: FastAPI, folder: Path) -> bool:
    """Serve the built web app under ``/app/``; False when it has not been built."""
    if not (folder / "index.html").exists():
        logger.info("no_screens", extra={"expected": str(folder), "build": "make web"})
        return False
    app.mount(SCREENS, StaticFiles(directory=folder, html=True), name="screens")
    return True
