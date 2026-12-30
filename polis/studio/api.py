"""The Polis Studio HTTP API (FastAPI), as documented in docs/STUDIO_API.md.

``create_app(studio=None, config=None)`` returns the app. Without a
``studio`` one is built from ``config`` (default
:meth:`StudioConfig.from_env`). The app starts the studio (its shared
harness) on startup and closes it (cancels runs, stops the harness, closes
memory) on shutdown, whether it built it or was given it.

* Every route is under ``/api``. ``GET /api/health`` is open; every other
  route needs ``Authorization: Bearer <token>`` (compared in constant time).
  The run stream also takes ``?token=``, because a browser's EventSource
  cannot send headers.
* CORS allows ``config.origins``.
* Errors are ``{"error": "<message>", "detail": ...}``: 400 bad input, 401,
  404 unknown thing, 409 conflict, 422 invalid flow (``detail.issues``),
  500. Request validation errors are 400, without the values that were sent
  (they may hold keys).
* Nothing returned contains a secret: connections carry only a masked
  ``key_hint``.
* OpenAPI: ``/api/docs`` and ``/api/openapi.json``.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
from typing import Any, AsyncIterator, Iterator, Optional

from fastapi import Body, Depends, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from .app import Studio
from .config import StudioConfig
from .flows import InvalidFlow, InvalidInputs

log = logging.getLogger("polis.studio.api")

__all__ = ["create_app", "ApiError", "HEARTBEAT_SECONDS"]

HEARTBEAT_SECONDS = 15.0


class ApiError(Exception):
    def __init__(self, status: int, message: str, detail: Any = None):
        super().__init__(message)
        self.status, self.message, self.detail = status, message, detail


def _key_message(e: KeyError, what: str) -> str:
    return f"{what[:1].upper() + what[1:]} not found." if what else "Not found."


@contextlib.contextmanager
def errors(what: str = "") -> Iterator[None]:
    """Map service errors to API errors (see the module docstring)."""
    try:
        yield
    except ApiError:
        raise
    except InvalidFlow as e:
        raise ApiError(422, "This flow has problems to fix before it can run.", {"issues": e.issues}) from None
    except InvalidInputs as e:
        raise ApiError(400, "Check the run inputs.", {"issues": getattr(e, "issues", [])}) from None
    except KeyError as e:
        raise ApiError(404, _key_message(e, what)) from None
    except PermissionError as e:
        raise ApiError(409, str(e) or "Not allowed now.") from None
    except ValueError as e:
        raise ApiError(400, str(e) or "Invalid input.") from None


# -- request bodies ---------------------------------------------------------------------

class ConnectionIn(BaseModel):
    provider: str
    name: str = ""
    secrets: dict[str, str] = Field(default_factory=dict)
    base_url: str = ""
    extra: dict[str, Any] = Field(default_factory=dict)


class ConnectionPatch(BaseModel):
    name: Optional[str] = None
    secrets: Optional[dict[str, str]] = None
    base_url: Optional[str] = None
    extra: Optional[dict[str, Any]] = None


class RunIn(BaseModel):
    inputs: dict[str, Any] = Field(default_factory=dict)


class DecisionIn(BaseModel):
    decision: str
    note: str = ""


class RecallIn(BaseModel):
    query: str = ""
    scopes: Optional[list[str]] = None
    kinds: Optional[list[str]] = None
    budget_tokens: int = 1500


class InstantiateIn(BaseModel):
    name: Optional[str] = None


# -- the app -------------------------------------------------------------------------------

def create_app(studio: Optional[Studio] = None, config: Optional[StudioConfig] = None) -> FastAPI:
    """The Studio API over ``studio`` (built from ``config`` when not given)."""
    if studio is None:
        studio = Studio(config or StudioConfig.from_env())
    cfg = studio.config
    token = cfg.token or ""

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await studio.start()
        try:
            yield
        finally:
            await studio.close()

    from polis import __version__
    app = FastAPI(title="Polis Studio API", version=__version__, docs_url="/api/docs",
                  openapi_url="/api/openapi.json", redoc_url=None, lifespan=lifespan,
                  description="No-code agent flows over the Polis harness. See docs/STUDIO_API.md.")
    app.state.studio = studio
    app.state.heartbeat = HEARTBEAT_SECONDS
    app.add_middleware(CORSMiddleware, allow_origins=list(cfg.origins), allow_credentials=False,
                       allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
                       allow_headers=["Authorization", "Content-Type"], max_age=600)

    # -- errors ------------------------------------------------------------------------------
    def body(status: int, message: str, detail: Any = None, headers: Optional[dict] = None) -> JSONResponse:
        return JSONResponse({"error": message, "detail": detail}, status_code=status, headers=headers)

    @app.exception_handler(ApiError)
    async def _api_error(request: Request, e: ApiError) -> JSONResponse:
        headers = {"WWW-Authenticate": "Bearer"} if e.status == 401 else None
        return body(e.status, e.message, e.detail, headers)

    @app.exception_handler(RequestValidationError)
    async def _invalid(request: Request, e: RequestValidationError) -> JSONResponse:
        problems = [{"loc": list(x.get("loc", ())), "msg": x.get("msg", ""), "type": x.get("type", "")}
                    for x in e.errors()]           # no "input": it may hold a key
        msg = "; ".join(f"{'.'.join(str(p) for p in x['loc'][1:]) or 'body'}: {x['msg']}" for x in problems)
        return body(400, f"Invalid request: {msg}" if msg else "Invalid request.", {"problems": problems})

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, e: StarletteHTTPException) -> JSONResponse:
        msg = e.detail if isinstance(e.detail, str) else "Request failed."
        if e.status_code == 404 and msg == "Not Found":
            msg = "There is no such API route."
        return body(e.status_code, msg)

    @app.exception_handler(Exception)
    async def _crash(request: Request, e: Exception) -> JSONResponse:
        log.exception("unhandled error on %s %s", request.method, request.url.path)
        return body(500, "Something went wrong on the server. The details are in its log.")

    # -- auth -----------------------------------------------------------------------------------
    def _ok(given: Optional[str]) -> bool:
        return bool(token) and given is not None and hmac.compare_digest(given.encode(), token.encode())

    def _bearer(request: Request) -> Optional[str]:
        h = request.headers.get("authorization") or ""
        scheme, _, value = h.partition(" ")
        return value.strip() if scheme.lower() == "bearer" and value.strip() else None

    def auth(request: Request) -> None:
        if not _ok(_bearer(request)):
            raise ApiError(401, "Sign-in needed: send the access token as 'Authorization: Bearer <token>'.")

    def auth_stream(request: Request, token_q: Optional[str] = Query(None, alias="token")) -> None:
        if not (_ok(_bearer(request)) or _ok(token_q)):
            raise ApiError(401, "Sign-in needed: send the access token as a Bearer header or ?token=.")

    A = [Depends(auth)]

    # -- system ------------------------------------------------------------------------------------
    @app.get("/api/health", tags=["system"])
    def health() -> dict:
        return {"ok": True, "version": __version__}

    @app.get("/api/info", tags=["system"], dependencies=A)
    def info() -> dict:
        return {"version": __version__,
                "deployment": {"mode": cfg.deploy_mode, "target": cfg.deploy_target, "storage": cfg.storage},
                "engram": studio.memory.stats(), "providers": len(studio.providers()),
                "connections": len(studio.connections.list_connections()), "flows": len(studio.flows.list()),
                "runs": len(studio.runs.list(limit=None)), "demo": cfg.demo, "max_agents": cfg.max_agents}

    # -- providers and connections -----------------------------------------------------------------
    @app.get("/api/providers", tags=["connections"], dependencies=A)
    def providers() -> list:
        return [p.to_dict() for p in studio.providers()]

    @app.get("/api/connections", tags=["connections"], dependencies=A)
    def connections() -> list:
        return [c.to_dict() for c in studio.connections.list_connections()]

    @app.post("/api/connections", tags=["connections"], dependencies=A)
    def create_connection(data: ConnectionIn) -> dict:
        with errors("connection"):
            c = studio.connections.create_connection(data.provider, data.name, dict(data.secrets),
                                                     base_url=data.base_url or "", extra=dict(data.extra or {}))
        return c.to_dict()

    @app.patch("/api/connections/{conn_id}", tags=["connections"], dependencies=A)
    def update_connection(conn_id: str, data: ConnectionPatch) -> dict:
        with errors("connection"):
            c = studio.connections.update_connection(conn_id, name=data.name, secrets=data.secrets,
                                                     base_url=data.base_url, extra=data.extra)
        return c.to_dict()

    @app.delete("/api/connections/{conn_id}", tags=["connections"], dependencies=A)
    def delete_connection(conn_id: str) -> dict:
        with errors("connection"):
            studio.connections.get_connection(conn_id)
            studio.connections.delete_connection(conn_id)
        return {"ok": True}

    @app.post("/api/connections/{conn_id}/test", tags=["connections"], dependencies=A)
    async def test_connection(conn_id: str) -> dict:
        with errors("connection"):
            r = await studio.connections.test_connection(conn_id)
        return r.to_dict()

    @app.get("/api/models", tags=["connections"], dependencies=A)
    def models() -> list:
        return studio.models()

    # -- flows and templates --------------------------------------------------------------------------
    @app.get("/api/flows", tags=["flows"], dependencies=A)
    def list_flows() -> list:
        return [f.to_dict() for f in studio.flows.list()]

    @app.post("/api/flows/validate", tags=["flows"], dependencies=A)
    def validate_flow(data: dict = Body(...)) -> dict:
        with errors("flow"):
            return studio.flows.validate(data).to_dict()

    @app.post("/api/flows", tags=["flows"], dependencies=A)
    def create_flow(data: dict = Body(...)) -> dict:
        with errors("flow"):
            return studio.flows.create(data).to_dict()

    @app.get("/api/flows/{flow_id}", tags=["flows"], dependencies=A)
    def get_flow(flow_id: str) -> dict:
        with errors("flow"):
            return studio.flows.get(flow_id).to_dict()

    @app.put("/api/flows/{flow_id}", tags=["flows"], dependencies=A)
    def update_flow(flow_id: str, data: dict = Body(...)) -> dict:
        data = {k: v for k, v in data.items() if k not in ("id", "version", "created_at", "updated_at")}
        with errors("flow"):
            return studio.flows.update(flow_id, data).to_dict()

    @app.delete("/api/flows/{flow_id}", tags=["flows"], dependencies=A)
    def delete_flow(flow_id: str) -> dict:
        with errors("flow"):
            studio.flows.delete(flow_id)
        return {"ok": True}

    @app.get("/api/templates", tags=["flows"], dependencies=A)
    def templates() -> list:
        return [t.to_dict() for t in studio.flows.templates()]

    @app.post("/api/templates/{template_id}/instantiate", tags=["flows"], dependencies=A)
    def instantiate(template_id: str, data: Optional[InstantiateIn] = None) -> dict:
        with errors("template"):
            return studio.instantiate(template_id, data.name if data else None).to_dict()

    # -- runs -------------------------------------------------------------------------------------------
    @app.post("/api/flows/{flow_id}/runs", tags=["runs"], dependencies=A)
    async def start_run(flow_id: str, data: Optional[RunIn] = None) -> dict:
        with errors("flow"):
            run = await studio.runs.start(flow_id, dict(data.inputs) if data else {})
        return run.to_dict()

    @app.get("/api/runs", tags=["runs"], dependencies=A)
    def list_runs(flow_id: Optional[str] = None, limit: int = Query(50, ge=1, le=1000)) -> list:
        return [r.to_dict() for r in studio.runs.list(flow_id or None, limit)]

    @app.get("/api/runs/{run_id}", tags=["runs"], dependencies=A)
    def get_run(run_id: str) -> dict:
        with errors("run"):
            return studio.runs.get(run_id).to_dict()

    @app.post("/api/runs/{run_id}/cancel", tags=["runs"], dependencies=A)
    async def cancel_run(run_id: str) -> dict:
        with errors("run"):
            return (await studio.runs.cancel(run_id)).to_dict()

    @app.get("/api/runs/{run_id}/events", tags=["runs"], dependencies=A)
    def run_events(run_id: str, since: int = Query(0, ge=0)) -> list:
        with errors("run"):
            return [e.to_dict() for e in studio.runs.events(run_id, since)]

    @app.get("/api/runs/{run_id}/stream", tags=["runs"], dependencies=[Depends(auth_stream)])
    async def run_stream(request: Request, run_id: str, since: int = Query(0, ge=0)) -> StreamingResponse:
        with errors("run"):
            events = studio.runs.subscribe(run_id, since)   # KeyError now, before streaming starts
        beat = float(request.app.state.heartbeat)

        async def sse() -> AsyncIterator[str]:
            it = events.__aiter__()
            nxt: Optional[asyncio.Future] = None
            try:
                yield ": connected\n\n"
                while True:
                    if nxt is None:
                        nxt = asyncio.ensure_future(it.__anext__())
                    done, _ = await asyncio.wait({nxt}, timeout=beat)
                    if not done:
                        yield ": keep-alive\n\n"
                        continue
                    fut, nxt = nxt, None
                    try:
                        ev = fut.result()
                    except StopAsyncIteration:
                        break
                    data = json.dumps(ev.to_dict(), default=str, separators=(",", ":"))
                    yield f"id: {ev.seq}\ndata: {data}\n\n"
                yield "event: end\ndata: {}\n\n"
            finally:
                if nxt is not None and not nxt.done():
                    nxt.cancel()
                with contextlib.suppress(Exception):
                    await it.aclose()

        return StreamingResponse(sse(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/runs/{run_id}/approvals/{approval_id}", tags=["runs"], dependencies=A)
    async def decide(run_id: str, approval_id: str, data: DecisionIn) -> dict:
        if data.decision not in ("approve", "reject"):
            raise ApiError(400, "decision must be 'approve' or 'reject'.")
        try:
            run = await studio.runs.resolve_approval(run_id, approval_id, data.decision, "studio", data.note or "")
        except KeyError as e:
            raise ApiError(404, "Run or approval not found.") from None
        except ValueError as e:
            raise ApiError(409, str(e)) from None
        return run.to_dict()

    # -- memory --------------------------------------------------------------------------------------------
    @app.get("/api/memory/stats", tags=["memory"], dependencies=A)
    def memory_stats() -> dict:
        return studio.memory.stats()

    @app.get("/api/memory/scopes", tags=["memory"], dependencies=A)
    def memory_scopes() -> list:
        return studio.memory.scopes()

    @app.post("/api/memory/recall", tags=["memory"], dependencies=A)
    def memory_recall(data: RecallIn) -> dict:
        with errors():
            return studio.memory.recall(data.query, data.scopes, data.kinds, data.budget_tokens)

    @app.get("/api/memory/records/{record_id}", tags=["memory"], dependencies=A)
    def memory_record(record_id: str) -> dict:
        with errors("memory record"):
            return studio.memory.record(record_id)

    @app.get("/api/memory/scan", tags=["memory"], dependencies=A)
    def memory_scan(scope: str = "", kind: Optional[str] = None, limit: int = Query(100, ge=1, le=1000)) -> list:
        with errors():
            return studio.memory.scan(scope, kind or None, limit)

    return app
