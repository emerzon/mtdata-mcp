"""FastAPI app exposing WebUI-ready endpoints that wrap existing mtdata tools."""

from __future__ import annotations

import logging
from functools import lru_cache, partial
from typing import Annotated, Any, Dict, Literal, Mapping, Optional, Sequence
from urllib.parse import urlsplit

from anyio import CapacityLimiter, to_thread
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from mtdata.shared.error_envelope import build_error_payload

from ..bootstrap.env import find_env_file
from ..bootstrap.runtime import (
    came_through_a_proxy,
    easy_to_guess,
    is_loopback_host,
    load_web_api_runtime_settings,
    start_log,
    token_matches,
)
from ..bootstrap.settings import load_environment, mt5_config
from ..forecast.forecast_registry import get_forecast_methods_data as _get_methods_impl
from ..forecast.requests import (
    ForecastBacktestRequest,
    ForecastGenerateRequest,
    ForecastVolatilityEstimateRequest,
)
from ..forecast.volatility import (
    get_volatility_methods_data as _get_vol_methods,
)
from ..services.data_service import fetch_candles as _fetch_candles_impl
from ..shared.constants import MAX_HISTORY_BARS, TIMEFRAME_MAP, TIMEFRAME_SECONDS
from ..shared.schema import DetailLiteral
from ..shared.tool_policy import ACCOUNT_THREADS, ACCOUNT_TOOLS
from ..shared.version import webui_commit
from ..utils.coercion import parse_bool_like
from ..utils.denoise import get_denoise_methods_data as _get_denoise_methods
from ..utils.denoise import normalize_denoise_spec as _norm_dn
from ..utils.dimred import list_dimred_methods as _list_dimred_methods
from ..utils.mt5 import (
    ensure_mt5_connection_or_raise,
    mt5,
)
from ..utils.volume_profile import (
    VolumeProfilePriceSourceLiteral,
    VolumeProfileVolumeSourceLiteral,
)
from .forecast import (
    forecast_backtest_run as _forecast_backtest_tool,
)
from .forecast import (
    forecast_generate as _forecast_generate_tool,
)
from .forecast import (
    forecast_volatility_estimate as _forecast_volatility_tool,
)
from .forecast_tasks import forecast_models_list as _forecast_models_list_tool
from .market_depth import market_ticker as _market_ticker_tool
from .mt5_gateway import create_mt5_gateway, mt5_connection_error
from .pivot import confluence_levels, pivot_compute_points, support_resistance_levels
from .symbols.catalog import symbols_list
from .tool_calling import call_tool_sync_structured, unwrap_tool_callable
from .trading.ideas_requests import TradeIdeaComposeRequest
from .trading.positions import trade_get_open, trade_get_pending
from .volume_profile import (
    VolumeProfileSourceLiteral,
    volume_profile_levels,
)
from .web_api_errors import http_error, refuse_unknown, require_success
from .web_api_geometry import (
    get_exposure_response as _get_exposure_response,
)
from .web_api_geometry import (
    get_levels_response as _get_levels_response,
)
from .web_api_handlers import (
    get_denoise_methods_response as _get_denoise_methods_response,
)
from .web_api_handlers import (
    get_dimred_methods_response as _get_dimred_methods_response,
)
from .web_api_handlers import (
    get_history_response as _get_history_response,
)
from .web_api_handlers import (
    get_instruments_response as _get_instruments_response,
)
from .web_api_handlers import (
    get_methods_response as _get_methods_response,
)
from .web_api_handlers import (
    get_models_response as _get_models_response,
)
from .web_api_handlers import (
    get_pivots_response as _get_pivots_response,
)
from .web_api_handlers import (
    get_tick_response as _get_tick_response,
)
from .web_api_handlers import (
    get_vol_methods_response as _get_vol_methods_response,
)
from .web_api_handlers import (
    get_wavelets_response as _get_wavelets_response,
)
from .web_api_models import (
    ToolInvokeBody,
)
from .web_api_radar import (
    get_news_response as _get_news_response,
)
from .web_api_radar import (
    get_radar_response as _get_radar_response,
)
from .web_api_radar import (
    get_session_strip_response as _get_session_strip_response,
)
from .web_api_runtime import (
    ApiRoute,
    SafeJSONResponse,
    create_web_api_app,
    is_local_client,
    mount_webui,
    run_webapi,
)
from .web_api_tools import (
    MUTATING_TOOLS,
    TOOLS_CATALOG_DEFAULT_LIMIT,
    TOOLS_CATALOG_MAX_LIMIT,
    ToolCatalogCategory,
    ToolCatalogDetail,
)
from .web_api_tools import (
    get_tool_for_webapi as _get_tool_for_webapi,
)
from .web_api_tools import (
    invoke_tool_for_webapi as _invoke_tool_for_webapi,
)
from .web_api_tools import (
    list_tools_for_webapi as _list_tools_for_webapi,
)

API_PREFIXES = ("/api", "/api/v1")
_ACCOUNT_THREADS = CapacityLimiter(ACCOUNT_THREADS)

logger = logging.getLogger(__name__)
_bearer_auth = HTTPBearer(auto_error=False)
BearerCredentials = Annotated[Optional[HTTPAuthorizationCredentials], Depends(_bearer_auth)]


def _raise_auth_error(
    status_code: int,
    message: str,
    *,
    code: str,
    operation: str = "web_api_auth",
    headers: Optional[Dict[str, str]] = None,
    details: Optional[Dict[str, Any]] = None,
    remediation: Optional[str] = None,
) -> None:
    payload = build_error_payload(
        message,
        code=code,
        operation=operation,
        details=details,
        remediation=remediation,
        documentation="docs/WEB_API.md#authentication",
    )
    logger.warning(
        "transport=web_api operation=%s request_id=%s status=%s error=%s",
        operation,
        payload["request_id"],
        status_code,
        payload["error"],
    )
    raise HTTPException(status_code=status_code, detail=payload, headers=headers)


def _foreign_site(request: Request, own_origins: Sequence[str]) -> Optional[str]:
    """Return the address of a website that is behind a request from this computer.

    A website can point its own name at 127.0.0.1. The browser then takes the API for a part of that site and lets it
    read every answer. Only the address in the request tells.
    """
    origin = request.headers.get("origin")
    # For an image or a link, browsers send no origin. The site cannot read the answer then, but the work would be done.
    if origin is None and request.headers.get("sec-fetch-site") == "cross-site":
        origin = request.headers.get("referer") or "another website"
    for address in (f"http://{request.headers.get('host', '')}", origin):
        if address is None or address in own_origins:
            continue
        try:
            local = is_loopback_host(urlsplit(address).hostname)
        except ValueError:
            local = False
        if not local:
            return address
    return None


@lru_cache(maxsize=1)
def _get_api_access_runtime_settings():
    return load_web_api_runtime_settings()


def _clear_api_access_runtime_settings_cache() -> None:
    _get_api_access_runtime_settings.cache_clear()


def _supplied_bearer_token(
    credentials: Optional[HTTPAuthorizationCredentials],
) -> Optional[str]:
    if not isinstance(credentials, HTTPAuthorizationCredentials):
        return None
    scheme = str(credentials.scheme or "").strip().lower()
    token = str(credentials.credentials or "").strip()
    if scheme != "bearer" or not token:
        return None
    return token


# The checks of access and health do not wait for anything. As coroutines they answer even while waiting calls
# occupy all worker threads. Only while MetaTrader is busy nothing answers, see utils.mt5.
async def _require_api_access(
    request: Request,
    credentials: BearerCredentials = None,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> None:
    runtime = _get_api_access_runtime_settings()
    configured_token = str(runtime.auth_token or "").strip()
    supplied_token = _supplied_bearer_token(credentials)
    if not supplied_token and isinstance(x_api_key, str) and x_api_key.strip():
        supplied_token = x_api_key.strip()

    if configured_token:
        problem = "Missing or invalid API token."
        if supplied_token and token_matches(supplied_token, configured_token):
            if not (easy_to_guess(configured_token) and came_through_a_proxy(request.headers)):
                return
            problem = "Through a proxy, the API only answers if WEBAPI_AUTH_TOKEN is a secret of at least 24 characters."
        _raise_auth_error(401, problem, code="web_api_auth_required", headers={"WWW-Authenticate": "Bearer"})

    if not is_local_client(request):
        _raise_auth_error(
            403,
            "Remote API access requires WEBAPI_AUTH_TOKEN.",
            code="web_api_remote_forbidden",
        )
    if site := _foreign_site(request, runtime.cors_origins):
        _raise_auth_error(
            403,
            f"Without a token, the API answers this computer only. This request names another address: {site[:200]}",
            code="web_api_foreign_site",
            remediation=(
                "Call the API as http://127.0.0.1 or http://localhost, and list the address of your own web page in "
                "CORS_ORIGINS. To use another name for the API, set WEBAPI_AUTH_TOKEN and send it."
            ),
        )


async def _refuse_unknown_query(request: Request) -> None:
    """Refuse names in the address that the route does not read."""
    route = request.scope["route"]
    if request.method == "POST" and request.query_params:
        raise http_error(
            "This route reads its parameters from the JSON body, not from the address.",
            code="invalid_input",
            operation=route.name,
        )
    # A route without parameters has no default that a misspelt name could leave in force.
    if known := [field.alias for field in route.dependant.query_params]:
        refuse_unknown(request.query_params, known, operation=route.name)


def _require_bearer_token(
    action: str, credentials: Optional[HTTPAuthorizationCredentials], *, operation: str
) -> None:
    """Refuse an action that changes something, unless the caller sends the token as a Bearer header."""
    runtime = _get_api_access_runtime_settings()
    configured_token = str(runtime.auth_token or "").strip()
    if not configured_token:
        _raise_auth_error(
            503,
            f"{action} changes orders or stored data. The Web API refuses it until WEBAPI_AUTH_TOKEN is configured.",
            code="web_api_mutation_auth_not_configured",
            operation=operation,
            details={
                "environment_variable": "WEBAPI_AUTH_TOKEN",
                "requires_bearer_auth": True,
            },
            remediation=(
                "Set WEBAPI_AUTH_TOKEN to a strong value, restart mtdata-webapi, "
                "then send Authorization: Bearer <token>. Use the Web UI Auth "
                "control to configure the token for the current tab."
            ),
        )
    supplied_token = _supplied_bearer_token(credentials)
    if supplied_token and token_matches(supplied_token, configured_token):
        return
    _raise_auth_error(
        401,
        f"{action} changes orders or stored data. It needs the token as a Bearer header.",
        code="web_api_mutation_auth_required",
        operation=operation,
        headers={"WWW-Authenticate": "Bearer"},
        details={"requires_bearer_auth": True},
        remediation=(
            "Send Authorization: Bearer <WEBAPI_AUTH_TOKEN>. X-API-Key and "
            "loopback access are not enough for this."
        ),
    )


def _require_token_to_store(
    arguments: Mapping[str, Any], credentials: Optional[HTTPAuthorizationCredentials], *, operation: str
) -> None:
    """A forecast that trains its model in the background, or keeps it, does the same as forecast_train."""
    if parse_bool_like(arguments.get("async_mode") or False) is not False:
        _require_bearer_token("async_mode=true", credentials, operation=operation)
    if str(arguments.get("model_cache") or "").strip().lower() == "reuse":
        _require_bearer_token("model_cache=reuse", credentials, operation=operation)


try:
    load_environment()
    app = create_web_api_app()
except ValueError as exc:
    raise SystemExit(f"mtdata-webapi cannot start. {exc}") from None
api_router = APIRouter(
    dependencies=[Depends(_require_api_access), Depends(_refuse_unknown_query)], route_class=ApiRoute
)


def _call_tool_raw(func: Any) -> Any:
    return unwrap_tool_callable(func)


def _get_models_impl(**query: Any) -> Any:
    return _call_tool_raw(_forecast_models_list_tool)(**query)


def _run_forecast_generate_impl(request: Any) -> Dict[str, Any]:
    return call_tool_sync_structured(_forecast_generate_tool, request=request)


def _run_forecast_backtest_impl(request: Any) -> Dict[str, Any]:
    return call_tool_sync_structured(_forecast_backtest_tool, request=request)


def _forecast_vol_impl(request: Any) -> Dict[str, Any]:
    return call_tool_sync_structured(_forecast_volatility_tool, request=request)


def _web_api_gateway():
    return create_mt5_gateway(
        adapter=mt5,
        ensure_connection_impl=ensure_mt5_connection_or_raise,
    )


def _readiness_payload() -> tuple[Dict[str, Any], int]:
    connection_error = mt5_connection_error(_web_api_gateway(), needs_broker=True, may_start_terminal=False)
    if connection_error is None:
        return (
            {
                "service": "mtdata-webui",
                "status": "ok",
                "ready": True,
                "components": {
                    "mt5_connection": {
                        "status": "ok",
                    }
                },
            },
            200,
        )
    return (
        {
            "service": "mtdata-webui",
            "status": "degraded",
            "ready": False,
            "components": {
                "mt5_connection": {
                    "status": "error",
                    "error_code": connection_error.get("error_code")
                    or "mt5_connection_error",
                }
            },
        },
        503,
    )


@api_router.get("/timeframes")
def get_timeframes() -> Dict[str, Any]:
    return {
        "timeframes": list(TIMEFRAME_MAP),
        "seconds": dict(TIMEFRAME_SECONDS),
    }


@api_router.get("/instruments")
def get_instruments(search: Optional[str] = Query(None), limit: Optional[int] = Query(None, ge=1)) -> Dict[str, Any]:
    return _get_instruments_response(
        search=search,
        limit=limit,
        symbols_list_tool=symbols_list,
        call_tool_raw=_call_tool_raw,
    )


@api_router.get("/methods")
def get_methods(
    detail: DetailLiteral = "compact",
) -> Dict[str, Any]:
    return _get_methods_response(get_methods_impl=_get_methods_impl, detail=detail)


@api_router.get("/models")
def get_models(
    method: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    detail: DetailLiteral = "compact",
) -> Dict[str, Any]:
    return _get_models_response(
        get_models_impl=_get_models_impl,
        method=method,
        limit=limit,
        offset=offset,
        detail=detail,
    )


@api_router.get("/volatility/methods")
def get_vol_methods() -> Dict[str, Any]:
    return _get_vol_methods_response(get_vol_methods=_get_vol_methods)


@api_router.get("/denoise/methods")
def get_denoise_methods() -> Dict[str, Any]:
    return _get_denoise_methods_response(get_denoise_methods=_get_denoise_methods)


@api_router.get("/dimred/methods")
def get_dimred_methods() -> Dict[str, Any]:
    return _get_dimred_methods_response(list_dimred_methods=_list_dimred_methods)


@api_router.get("/denoise/wavelets")
def get_wavelets() -> Dict[str, Any]:
    return _get_wavelets_response()


@api_router.get("/history")
def get_history(
    symbol: Annotated[str, Query()],
    timeframe: Annotated[str, Query()] = "H1",
    limit: Annotated[
        Optional[int],
        Query(
            ge=1,
            le=MAX_HISTORY_BARS,
            description=(
                "Maximum bars to return. By default the latest 20, or with a start the first 300 of the period."
            ),
        ),
    ] = None,
    start: Annotated[Optional[str], Query()] = None,
    end: Annotated[Optional[str], Query()] = None,
    cursor: Annotated[
        Optional[str],
        Query(description="pagination.next_cursor of the last answer, to get the next page of the same range."),
    ] = None,
    ohlcv: Annotated[Optional[str], Query()] = "ohlc",
    include_spread: Annotated[
        bool,
        Query(description="Append the lowest spread inside each bar."),
    ] = False,
    include_incomplete: Annotated[
        bool,
        Query(description="Include the latest forming candle."),
    ] = False,
    allow_stale: Annotated[
        bool,
        Query(description="Return the newest bars that MT5 has, even if later ones are missing."),
    ] = False,
    indicators: Annotated[
        Optional[str],
        Query(description="Indicator specification forwarded to data_fetch_candles."),
    ] = None,
    timestamp_format: Literal["epoch", "iso", "iso_utc"] = "iso_utc",
    detail: DetailLiteral = "compact",
    denoise_method: Annotated[
        Optional[str],
        Query(description="Denoise method name; if set, returns extra *_dn columns."),
    ] = None,
    denoise_params: Annotated[
        Optional[str],
        Query(description="JSON or k=v list of denoise params."),
    ] = None,
) -> Dict[str, Any]:
    return _get_history_response(
        symbol=symbol,
        timeframe=timeframe,
        limit=limit,
        start=start,
        end=end,
        cursor=cursor,
        ohlcv=ohlcv,
        include_spread=include_spread,
        include_incomplete=include_incomplete,
        allow_stale=allow_stale,
        indicators=indicators,
        timestamp_format=timestamp_format,
        detail=detail,
        denoise_method=denoise_method,
        denoise_params=denoise_params,
        fetch_candles_impl=_fetch_candles_impl,
        get_denoise_methods=_get_denoise_methods,
        normalize_denoise_spec=_norm_dn,
        gateway=_web_api_gateway(),
        mt5_config=mt5_config,
    )


@api_router.get("/pivots")
def get_pivots(
    symbol: str = Query(...),
    timeframe: str = Query("D1"),
    method: str = Query("classic"),
    detail: DetailLiteral = "compact",
) -> Dict[str, Any]:
    return _get_pivots_response(
        symbol=symbol,
        timeframe=timeframe,
        method=method,
        detail=detail,
        pivot_tool=pivot_compute_points,
        call_tool_raw=_call_tool_raw,
    )


@api_router.get("/support-resistance")
def get_support_resistance(
    symbol: str = Query(...),
    timeframe: str = Query("H1"),
    lookback: int = Query(500, ge=100, le=20000),
    tolerance_pct: Optional[float] = Query(None, ge=0.0, le=5.0),
    min_touches: int = Query(2, ge=1),
    max_levels: int = Query(4, ge=1, le=20),
    max_distance_pct: Optional[float] = Query(None, ge=0.0, le=100.0),
    detail: DetailLiteral = "compact",
) -> Dict[str, Any]:
    return _get_levels_response(
        support_resistance_levels,
        tool_name="support_resistance_levels",
        found_in=("supports", "resistances", "ranges"),
        symbol=symbol,
        timeframe=timeframe,
        lookback=lookback,
        tolerance_pct=tolerance_pct,
        min_touches=min_touches,
        max_levels=max_levels,
        max_distance_pct=max_distance_pct,
        detail=detail,
    )


@api_router.get("/confluence")
def get_confluence(
    symbol: str = Query(...),
    pivot_timeframe: str = Query("D1"),
    sr_timeframe: str = Query("auto"),
) -> Dict[str, Any]:
    return _get_levels_response(
        confluence_levels,
        tool_name="confluence_levels",
        found_in=("levels",),
        symbol=symbol,
        pivot_timeframe=pivot_timeframe,
        sr_timeframe=sr_timeframe,
    )


@api_router.get("/volume-profile")
def get_volume_profile(
    symbol: str = Query(...),
    timeframe: Optional[str] = Query(None, description="Defaults to H1 if there is no start."),
    start: Optional[str] = Query(None),
    end: Optional[str] = Query(None),
    lookback: Optional[int] = Query(None, ge=1, le=20_000),
    source: VolumeProfileSourceLiteral = Query("auto"),
    price_source: VolumeProfilePriceSourceLiteral = Query("mid"),
    volume_source: VolumeProfileVolumeSourceLiteral = Query("auto"),
    bucket_size: Optional[float] = Query(None),
    bucket_points: Optional[float] = Query(None),
    bucket_count: Optional[int] = Query(None),
    max_buckets: int = Query(120, ge=1, le=2_000),
    value_area_pct: float = Query(70.0, gt=0.0, le=100.0),
    max_tick_window_days: int = Query(1, ge=1, le=90),
    max_ticks: int = Query(50_000, ge=1, le=200_000),
    max_m1_bars: int = Query(20_000, ge=1, le=100_000),
    detail: DetailLiteral = "compact",
) -> Dict[str, Any]:
    return _get_levels_response(
        volume_profile_levels,
        tool_name="volume_profile_levels",
        found_in=("poc",),
        symbol=symbol,
        timeframe=timeframe or ("H1" if start is None else None),
        start=start,
        end=end,
        lookback=lookback,
        source=source,
        price_source=price_source,
        volume_source=volume_source,
        bucket_size=bucket_size,
        bucket_points=bucket_points,
        bucket_count=bucket_count,
        max_buckets=max_buckets,
        value_area_pct=value_area_pct,
        max_tick_window_days=max_tick_window_days,
        max_ticks=max_ticks,
        max_m1_bars=max_m1_bars,
        detail=detail,
    )


@api_router.get("/exposure")
def get_exposure(symbol: str = Query(...)) -> Dict[str, Any]:
    return _get_exposure_response(
        symbol=symbol,
        open_tool=trade_get_open,
        pending_tool=trade_get_pending,
    )


@api_router.get("/radar")
def get_radar(
    symbols: Optional[str] = Query(None),
    timeframe: str = Query("H1"),
    rank_by: str = Query("watchlist"),
    limit: int = Query(20, ge=1, le=20),
) -> Dict[str, Any]:
    return _get_radar_response(
        symbols=symbols,
        timeframe=timeframe,
        rank_by=rank_by,
        limit=limit,
    )


@api_router.get("/session-strip")
def get_session_strip(symbol: Optional[str] = Query(None)) -> Dict[str, Any]:
    return _get_session_strip_response(symbol=symbol)


@api_router.get("/news")
def get_news(symbol: Optional[str] = Query(None)) -> Dict[str, Any]:
    return _get_news_response(symbol=symbol)


@api_router.get("/tick")
def get_tick(
    symbol: str = Query(...),
    detail: DetailLiteral = "compact",
) -> Dict[str, Any]:
    return _get_tick_response(
        symbol=symbol,
        detail=detail,
        market_ticker_tool=_market_ticker_tool,
        call_tool_raw=_call_tool_raw,
    )


@api_router.post("/forecast/price")
def post_forecast_price(
    body: ForecastGenerateRequest, credentials: BearerCredentials = None
) -> Dict[str, Any] | SafeJSONResponse:
    _require_token_to_store(vars(body), credentials, operation="post_forecast_price")
    result = require_success(_run_forecast_generate_impl(body), operation="post_forecast_price")
    if body.async_mode and result.get("task_id") and result.get("status") in {"pending", "running"}:
        return SafeJSONResponse(status_code=202, content=result)
    return result


@api_router.post("/forecast/volatility")
def post_forecast_volatility(body: ForecastVolatilityEstimateRequest) -> Dict[str, Any]:
    return require_success(_forecast_vol_impl(body), operation="post_forecast_volatility")


@api_router.post("/backtest")
def post_backtest(body: ForecastBacktestRequest) -> Dict[str, Any]:
    return require_success(_run_forecast_backtest_impl(body), operation="post_backtest")


@api_router.post("/trade-ideas")
def post_trade_idea(body: TradeIdeaComposeRequest) -> Dict[str, Any]:
    from .trading.ideas import run_trade_idea_compose

    return require_success(run_trade_idea_compose(body), operation="post_trade_idea")


@app.get("/")
@app.get("/health")
@api_router.get("/health")
async def health() -> Dict[str, Any]:
    commit = webui_commit()
    return {
        "service": "mtdata-webui", "status": "ok", "version": app.version, **({"webui_commit": commit} if commit else {}),
    }


@app.get("/ready")
@api_router.get("/ready")
def ready() -> SafeJSONResponse:
    payload, status_code = _readiness_payload()
    return SafeJSONResponse(status_code=status_code, content=payload)


@api_router.get("/tools")
def list_tools(
    category: Annotated[Optional[ToolCatalogCategory], Query()] = None,
    search: Annotated[Optional[str], Query()] = None,
    detail: ToolCatalogDetail = Query("compact"),
    include_fields: bool = Query(False),
    limit: Annotated[int, Query(ge=1, le=TOOLS_CATALOG_MAX_LIMIT)] = TOOLS_CATALOG_DEFAULT_LIMIT,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Dict[str, Any]:
    """List MCP tools with surface classification for the Web UI runner."""
    return _list_tools_for_webapi(
        category=category,
        search=search,
        detail=detail,
        include_fields=include_fields,
        limit=limit,
        offset=offset,
    )


@api_router.get("/tools/{tool_name}")
def get_tool(
    tool_name: str,
    detail: ToolCatalogDetail = Query("compact"),
    include_fields: bool = Query(True),
) -> Dict[str, Any]:
    """Return one tool with parameter field descriptors for the form runner."""
    return _get_tool_for_webapi(
        tool_name,
        detail=detail,
        include_fields=include_fields,
    )


@api_router.post("/tools/{tool_name}/invoke")
async def invoke_tool(
    tool_name: str,
    body: ToolInvokeBody,
    credentials: BearerCredentials = None,
    idempotency_key: Annotated[Optional[str], Header(
        description="A repeated live order with the same key is not sent again. The answer says what became of the first one.",
    )] = None,
) -> SafeJSONResponse:
    """Invoke a registered MCP tool.

    Bearer authentication protects every mutation-capable tool invocation.
    Confirm is required only when the prepared call can mutate state
    (`dry_run=false` for live trade and destructive store tools; always for
    mutating tools that have no dry-run preview). Domain failures return
    HTTP 4xx/5xx with `success=false`. Once the broker has accepted an order,
    the answer is always HTTP 200, so read `success` there.
    """
    name = tool_name.strip()
    if name in MUTATING_TOOLS:
        _require_bearer_token(name, credentials, operation=name)
    _require_token_to_store(body.arguments, credentials, operation=name)
    call = partial(
        _invoke_tool_for_webapi, name, arguments=body.arguments, confirm=bool(body.confirm), idempotency_key=idempotency_key,
    )
    return await to_thread.run_sync(
        lambda: SafeJSONResponse(call()), limiter=_ACCOUNT_THREADS if name in ACCOUNT_TOOLS else None,
    )


for _prefix in API_PREFIXES:
    app.include_router(api_router, prefix=_prefix)


mount_webui(app)


def main_webapi() -> None:
    """Entry point to run the FastAPI web server."""
    start_log()
    load_environment()
    logger.info("Settings file: %s", find_env_file() or "none found, only process variables count")
    _clear_api_access_runtime_settings_cache()
    run_webapi(app)
