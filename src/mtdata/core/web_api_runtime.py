"""FastAPI runtime assembly helpers for the Web API."""

from __future__ import annotations

import asyncio
import html
import inspect
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import wraps
from http import HTTPStatus
from pathlib import Path
from typing import Any, AsyncIterator, Callable

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.routing import APIRoute
from mcp.server.transport_security import DEFAULT_MAX_REQUEST_BODY_SIZE
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import JSONResponse, Response
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from mtdata.shared.error_envelope import (
    build_error_payload,
    new_request_id,
    normalize_error_payload,
)
from mtdata.shared.request_context import (
    begin_client_call,
    current_request_id,
    normalize_request_id,
    request_id_scope,
)

from ..bootstrap.runtime import (
    WebApiRuntimeSettings,
    _validate_cors_origins,
    came_through_a_proxy,
    crowd_warning,
    easy_to_guess,
    is_loopback_host,
    load_web_api_runtime_settings,
    server_loop,
    server_loop_warning,
)
from ..shared.version import package_version, webui_commit
from .output_serialization import dumps_json
from .web_api_errors import error_for_exception, http_error, invalid_request

logger = logging.getLogger(__name__)

WEBUI_MOUNT_PATH = "/app"
_MISSING_UI_STATUS = 503


class SafeJSONResponse(JSONResponse):
    """JSON response that preserves strict JSON by converting NaN/inf to null."""

    def render(self, content: Any) -> bytes:
        return dumps_json(
            content,
            indent=None,
            separators=(",", ":"),
        ).encode("utf-8")


class ApiRoute(APIRoute):
    """Renders each answer as SafeJSONResponse, in the worker thread that computed it.

    FastAPI would do it on the event loop, which holds up all other requests, and fails for numpy values.
    """

    def __init__(self, path: str, endpoint: Callable[..., Any], **settings: Any) -> None:
        @wraps(endpoint)
        def rendered(*args: Any, **kwargs: Any) -> Response:
            answer = endpoint(*args, **kwargs)
            return answer if isinstance(answer, Response) else SafeJSONResponse(answer)

        settings["response_model"] = None
        super().__init__(path, endpoint if inspect.iscoroutinefunction(endpoint) else rendered, **settings)


class _BodyLimit:
    """Stops reading a request that is longer than the MCP server allows.

    FastAPI reads the whole body before it asks for the token, so strangers could fill the memory of the computer. Its
    newer versions have ``max_body_size`` for that, but pyproject.toml allows older ones.
    """

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        declared, read = Headers(scope=scope).get("content-length", "") if scope["type"] == "http" else "", 0
        length = int(declared) if declared.isdecimal() else 0

        async def receive_some() -> Message:
            nonlocal read
            message = await receive()
            read += len(message.get("body", b""))
            if max(length, read) > DEFAULT_MAX_REQUEST_BODY_SIZE:
                limit = DEFAULT_MAX_REQUEST_BODY_SIZE // 2**20
                raise http_error(
                    f"The request is longer than {limit} MB.", code="request_too_large", status=413, operation="web_api_request",
                )
            return message

        await self._app(scope, receive_some, send)


@dataclass(frozen=True)
class WebUiMountResult:
    """Outcome of attempting to mount the production SPA."""

    mounted: bool
    directory: str
    reason: str | None = None


def _request_id_for(request: Request) -> str:
    state_value = getattr(getattr(request, "state", None), "request_id", None)
    state_request_id = normalize_request_id(
        state_value if isinstance(state_value, str) else None
    )
    return state_request_id or current_request_id() or new_request_id()


def _request_operation(request: Request) -> str:
    path = request.url.path.rstrip("/")
    if "/tools/" in path and path.endswith("/invoke"):
        return path.rsplit("/", 2)[-2]
    if path.endswith("/tools"):
        return "tools_list"
    if "/tools/" in path:
        return "tools_get"
    route_name = str(getattr(request.scope.get("route"), "name", "") or "").strip()
    return route_name or "web_api_request"


def _body_names(request: Request) -> str:
    """The keys that the body of the route may have."""
    return ", ".join(sorted(request.scope["route"].body_field.field_info.annotation.model_fields))


def _http_error_code(status_code: int) -> str:
    codes = {
        400: "web_api_bad_request",
        401: "web_api_auth_required",
        403: "web_api_forbidden",
        404: "web_api_not_found",
        405: "web_api_method_not_allowed",
        409: "web_api_conflict",
        415: "web_api_unsupported_media_type",
        422: "invalid_input",
        429: "web_api_rate_limited",
    }
    if status_code >= 500:
        return "internal_error"
    return codes.get(status_code, "web_api_http_error")


def _http_error_message(status_code: int, detail: Any) -> str:
    if status_code < 500 and isinstance(detail, str) and detail.strip():
        return detail.strip()
    if status_code >= 500:
        return "The Web API request failed due to an internal error."
    try:
        return HTTPStatus(status_code).phrase
    except ValueError:
        return "The Web API request failed."


def _error_response(
    *,
    request: Request,
    payload: dict[str, Any],
    status_code: int,
    headers: Any = None,
) -> SafeJSONResponse:
    request_id = _request_id_for(request)
    content = dict(payload)
    content["success"] = False
    content["request_id"] = request_id
    response_headers = dict(headers or {})
    response_headers["X-Request-ID"] = request_id
    return SafeJSONResponse(
        status_code=status_code,
        content=content,
        headers=response_headers,
    )


@asynccontextmanager
async def _get_ready(_app: FastAPI) -> AsyncIterator[None]:
    from .web_api_tools import ensure_tools_bootstrapped

    if warning := server_loop_warning(asyncio.get_running_loop()):
        logger.warning(warning)
    # Errors of all routes give advice on arguments, and only the tools know their names.
    await run_in_threadpool(ensure_tools_bootstrapped)
    # Now, because an update of the files does not reach a server that is already running.
    await run_in_threadpool(webui_commit)
    yield


def create_web_api_app(settings: WebApiRuntimeSettings | None = None) -> FastAPI:
    """Create the FastAPI app with request IDs, error answers and CORS."""
    runtime = settings or load_web_api_runtime_settings()
    app = FastAPI(
        title="mtdata-webui",
        version=package_version(),
        default_response_class=SafeJSONResponse,
        lifespan=_get_ready,
    )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_error(
        request: Request, exc: StarletteHTTPException
    ) -> SafeJSONResponse:
        request_id = _request_id_for(request)
        operation = _request_operation(request)
        detail = exc.detail
        if isinstance(detail, dict) and isinstance(detail.get("error"), str):
            payload = normalize_error_payload(
                detail,
                default_code=_http_error_code(exc.status_code),
                request_id=request_id,
                operation=operation,
            )
        else:
            payload = build_error_payload(
                _http_error_message(exc.status_code, detail),
                code=_http_error_code(exc.status_code),
                request_id=request_id,
                operation=operation,
            )
        return _error_response(
            request=request,
            payload=payload,
            status_code=exc.status_code,
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def request_validation_error(request: Request, exc: RequestValidationError) -> SafeJSONResponse:
        errors = [
            {**error, "msg": f"Unknown name. Valid names are: {_body_names(request)}."}
            if error["type"] == "extra_forbidden" and len(error["loc"]) == 2
            else error
            for error in exc.errors()
        ]
        error = invalid_request(errors, operation=_request_operation(request))
        return await http_exception_error(request, error)

    app.add_middleware(_BodyLimit)  # Before the next one, which would wrap its error.

    @app.middleware("http")
    async def attach_request_id(request: Request, call_next: Any) -> Response:
        request_id = normalize_request_id(request.headers.get("x-request-id"))
        if request_id is None:
            request_id = new_request_id()
        request.state.request_id = request_id
        begin_client_call(over_mcp=False)  # Here, so that the time counts in which an order waits for a free thread.
        with request_id_scope(request_id):
            try:
                response = await call_next(request)
            except Exception as exc:
                # Writing a traceback to the log can take a second, which other requests need not wait for.
                error = await run_in_threadpool(error_for_exception, exc, operation=_request_operation(request))
                response = await http_exception_error(request, error)
        response.headers["X-Request-ID"] = request_id
        if request.url.path.startswith(WEBUI_MOUNT_PATH):
            # Another website could show the page in a frame that nobody sees, and lead clicks to its buttons.
            response.headers["Content-Security-Policy"] = "frame-ancestors 'self'"
        return response

    origins = list(runtime.cors_origins)
    if not origins:
        origins = ["http://127.0.0.1:5173", "http://localhost:5173"]
    _validate_cors_origins(tuple(str(origin) for origin in origins))
    # Added last, so that it is the outermost layer and a page on another origin can read the errors, too.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    return app


_WEBUI_DIST_PARENT_WALK_LIMIT = 8


def _webui_dist_if_built(path: Path) -> Path | None:
    try:
        if path.is_dir() and (path / "index.html").is_file():
            return path.resolve()
    except OSError:
        return None
    return None


def resolve_webui_dist(directory: str | Path) -> Path | None:
    """Return the dist path when it contains a production `index.html`, else None."""
    path = Path(directory)
    built = _webui_dist_if_built(path)
    if built is not None:
        return built
    if path.is_absolute():
        return None
    try:
        cwd = Path.cwd()
    except OSError:
        return None
    seen: set[Path] = set()
    for index, parent in enumerate([cwd, *cwd.parents]):
        if index > _WEBUI_DIST_PARENT_WALK_LIMIT:
            break
        candidate = parent / path
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        built = _webui_dist_if_built(candidate)
        if built is not None:
            return built
    return None


def is_local_client(request: Request) -> bool:
    """Tell whether the request comes from this computer and not through a proxy."""
    if came_through_a_proxy(request.headers):
        return False
    return request.client is not None and is_loopback_host(request.client.host)


def missing_webui_payload(request: Request, directory: str) -> dict[str, Any]:
    """Describe how to enable the bundled Web UI. Only this computer learns where the server looked for it."""
    return {
        "service": "mtdata-webui",
        "status": "ui_not_built",
        "error_code": "webui_dist_missing",
        "message": (
            "The Web UI production build was not found. "
            "Build it once from the repository root, then restart mtdata-webapi "
            "and open /app/. If you launched the server from another directory, "
            "run it from the repo root or set WEBUI_DIST_DIR to an absolute path."
        ),
        **({"attempted_path": str(Path(directory).absolute())} if is_local_client(request) else {}),
        "enable": {
            "commands": [
                "cd webui",
                "npm install",
                "npm run build",
            ],
            "open": f"{request.base_url}app/",
            "override_env": "WEBUI_DIST_DIR",
            "docs": "docs/WEB_API.md",
        },
    }


def missing_webui_html(payload: dict[str, Any]) -> str:
    """Professional HTML guidance page when the SPA dist is missing."""
    commands = "\n".join(payload["enable"]["commands"])
    folder = html.escape(payload.get("attempted_path", ""), quote=True)
    looked_in = f' at\n        <span class="path"><code>{folder}</code></span>' if folder else ""
    return f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>MTData — Web UI not built</title>
    <style>
      :root {{ color-scheme: dark; }}
      * {{ box-sizing: border-box; }}
      body {{
        margin: 0;
        min-height: 100vh;
        font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
        background: #020617;
        color: #e2e8f0;
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 2rem 1rem;
      }}
      main {{
        width: min(40rem, 100%);
        background: rgba(15, 23, 42, 0.92);
        border: 1px solid #1e293b;
        border-radius: 1rem;
        padding: 1.75rem 1.5rem;
        box-shadow: 0 20px 50px rgba(0, 0, 0, 0.45);
      }}
      .brand {{
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        font-size: 0.75rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #38bdf8;
        font-weight: 600;
        margin-bottom: 0.75rem;
      }}
      h1 {{
        margin: 0 0 0.75rem;
        font-size: 1.35rem;
        font-weight: 650;
        color: #f8fafc;
      }}
      p {{
        margin: 0 0 1rem;
        line-height: 1.55;
        color: #94a3b8;
      }}
      pre {{
        margin: 0 0 1rem;
        padding: 0.9rem 1rem;
        overflow-x: auto;
        border-radius: 0.65rem;
        background: #0f172a;
        border: 1px solid #1e293b;
        color: #bae6fd;
        font-size: 0.85rem;
        line-height: 1.5;
      }}
      code {{
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 0.85em;
        color: #7dd3fc;
      }}
      ul {{
        margin: 0;
        padding-left: 1.15rem;
        color: #94a3b8;
        line-height: 1.6;
      }}
      li + li {{ margin-top: 0.35rem; }}
      .path {{
        word-break: break-all;
        color: #cbd5e1;
      }}
    </style>
  </head>
  <body>
    <main>
      <div class="brand">MTData · Chart Workspace</div>
      <h1>Web UI is not built yet</h1>
      <p>
        The API is running, but the production SPA was not found{looked_in}.
        Build the frontend once from the repository root, restart the server, then open
        <code>{html.escape(payload["enable"]["open"], quote=True)}</code>.
      </p>
      <pre>{html.escape(commands, quote=True)}</pre>
      <ul>
        <li>Run <code>mtdata-webapi</code> from the repository root, or set <code>WEBUI_DIST_DIR</code> to an absolute path.</li>
        <li>For live frontend development: <code>cd webui && npm run dev</code> (proxies API on :8000).</li>
        <li>Full details: <code>docs/WEB_API.md</code> and <code>docs/SETUP.md</code>.</li>
      </ul>
    </main>
  </body>
</html>
"""


def build_missing_webui_response(request: Request, directory: str) -> Response:
    """Return HTML or JSON guidance when the production UI is not available."""
    payload = missing_webui_payload(request, directory)
    accept = (request.headers.get("accept") or "").lower()
    prefers_json = "application/json" in accept and "text/html" not in accept
    if prefers_json:
        return JSONResponse(payload, status_code=_MISSING_UI_STATUS)
    return HTMLResponse(missing_webui_html(payload), status_code=_MISSING_UI_STATUS)


def mount_webui(
    app: FastAPI,
    *,
    directory: str | None = None,
    settings: WebApiRuntimeSettings | None = None,
) -> WebUiMountResult:
    """Mount the built SPA when present; otherwise expose a clear missing-UI path."""
    runtime = settings or load_web_api_runtime_settings()
    target = directory if directory is not None else runtime.webui_directory
    resolved = resolve_webui_dist(target)
    if resolved is not None:
        try:
            app.mount(
                WEBUI_MOUNT_PATH,
                StaticFiles(directory=str(resolved), html=True),
                name="webui",
            )
        except Exception as exc:
            logger.warning("Failed to mount Web UI from %s: %s", resolved, exc)
            _register_missing_webui_routes(app, str(target))
            return WebUiMountResult(mounted=False, directory=str(target), reason=str(exc))
        logger.info("Mounted Web UI from %s at %s/", resolved, WEBUI_MOUNT_PATH)
        return WebUiMountResult(mounted=True, directory=str(resolved), reason=None)

    reason = "dist_missing"
    logger.warning(
        "Web UI dist not found at %s; serving enablement guidance at %s",
        target,
        WEBUI_MOUNT_PATH,
    )
    _register_missing_webui_routes(app, str(target))
    return WebUiMountResult(mounted=False, directory=str(target), reason=reason)


def _register_missing_webui_routes(app: FastAPI, directory: str) -> None:
    async def missing_webui(request: Request) -> Response:
        return build_missing_webui_response(request, directory)

    # Explicit paths so /app and /app/ both work without a silent framework 404.
    app.add_api_route(
        WEBUI_MOUNT_PATH,
        missing_webui,
        methods=["GET", "HEAD"],
        include_in_schema=False,
        name="webui_missing",
    )
    app.add_api_route(
        f"{WEBUI_MOUNT_PATH}/",
        missing_webui,
        methods=["GET", "HEAD"],
        include_in_schema=False,
        name="webui_missing_slash",
    )
    app.add_api_route(
        f"{WEBUI_MOUNT_PATH}/{{rest:path}}",
        missing_webui,
        methods=["GET", "HEAD"],
        include_in_schema=False,
        name="webui_missing_rest",
    )


def run_webapi(app: FastAPI, settings: WebApiRuntimeSettings | None = None) -> None:
    """Run the FastAPI app with the configured host and port."""
    import uvicorn

    runtime = settings or load_web_api_runtime_settings()
    if easy_to_guess(runtime.auth_token):
        logger.warning(
            "WEBAPI_AUTH_TOKEN is missing or easy to guess. Every program on this computer, and everybody whom a proxy "
            "lets in, can %s.",
            "use all tools, also for live orders" if runtime.auth_token else "read what the API shows, also your account",
        )
    if warning := crowd_warning(runtime.host):
        logger.warning(warning)
    uvicorn.run(app, host=runtime.host, port=runtime.port, loop=server_loop())
