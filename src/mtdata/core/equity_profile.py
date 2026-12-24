"""Provider-agnostic US-issuer research dossier."""

from __future__ import annotations

import logging
from typing import Annotated, Any, Callable, Dict, Optional

from pydantic import Field

from mtdata.shared.error_envelope import build_error_payload
from mtdata.shared.execution_logging import run_logged_operation

from ..services.research.capabilities import EQUITY_PROFILE, FinvizResearchSourcePin
from ..services.research.errors import finviz_only_source_error
from ..services.research.payload import stamp_provider
from ..shared.schema import DetailLiteral
from ._mcp_instance import mcp

logger = logging.getLogger(__name__)

_FUNDAMENTAL_SECTIONS = frozenset(
    {
        "summary",
        "valuation",
        "performance",
        "technical",
        "dividends",
        "ownership",
        "profile",
        "all",
    }
)
_EXTRA_SECTIONS = frozenset({"description", "ratings", "peers", "insider"})
_VALID_SECTIONS = _FUNDAMENTAL_SECTIONS | _EXTRA_SECTIONS
_DEFAULT_SECTIONS = ("summary",)


def _fetch_finviz_profile(
    *,
    symbol: str,
    sections: tuple[str, ...],
    detail: str,
    fields: Optional[str],
    limit: int,
    offset: int,
    page: int,
) -> Dict[str, Any]:
    from . import finviz as finviz_impl

    error = finviz_impl.finviz_company_error(symbol)
    if error is not None:
        return {"company": error}
    payloads: Dict[str, Any] = {}

    def fetch(section: str, operation: Callable[..., Any], **options: Any) -> None:
        try:
            payloads[section] = operation(symbol, **options)
        except Exception as exc:
            logger.exception("Finviz %s section failed", section)
            payloads[section] = build_error_payload(
                str(exc) or f"Unable to fetch {section}.",
                code="provider_unavailable", operation=f"finviz_{section}",
            )

    fund_sections = [item for item in sections if item in _FUNDAMENTAL_SECTIONS]
    if fund_sections:
        category = "all" if "all" in fund_sections else ",".join(fund_sections)
        fetch("fundamentals", finviz_impl.finviz_fundamentals, detail=detail, category=category, fields=fields)
    if "description" in sections:
        fetch("description", finviz_impl.finviz_description, detail=detail)
    if "ratings" in sections:
        fetch(
            "ratings", finviz_impl.finviz_ratings,
            detail="full" if detail == "full" else "compact",
            limit=limit,
            offset=offset,
        )
    if "peers" in sections:
        fetch("peers", finviz_impl.finviz_peers, detail=detail, limit=limit, offset=offset)
    if "insider" in sections:
        fetch("insider", finviz_impl.finviz_insider, limit=limit, page=page, detail=detail)
    return payloads


def _parse_sections(value: Optional[str]) -> tuple[str, ...] | Dict[str, Any]:
    if value is None or str(value).strip() == "":
        return _DEFAULT_SECTIONS
    parts = []
    for raw in str(value).replace(";", ",").split(","):
        item = raw.strip().lower()
        if not item:
            continue
        if item not in _VALID_SECTIONS:
            return {
                "success": False,
                "error": (
                    "sections must contain only: "
                    + ", ".join(sorted(_VALID_SECTIONS))
                ),
                "error_code": "equity_profile_invalid_sections",
                "operation": "equity_profile",
                "valid_values": {"sections": sorted(_VALID_SECTIONS)},
            }
        if item not in parts:
            parts.append(item)
    return tuple(parts or _DEFAULT_SECTIONS)


def _stamp_equity_profile_observation(
    payload: Dict[str, Any],
    *,
    provider: str,
) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        return payload
    if payload.get("success") is False or payload.get("error"):
        return payload
    if str(provider or "").strip().lower() != "finviz":
        return payload
    from .finviz.common import (
        _FINVIZ_DELAY_MINUTES_MAX,
        _FINVIZ_DELAY_MINUTES_MIN,
        _FINVIZ_DELAYED_FRESHNESS,
        _attach_finviz_fetch_timestamp,
    )

    out = dict(payload)
    out.setdefault("freshness", _FINVIZ_DELAYED_FRESHNESS)
    out.setdefault("data_delayed", True)
    out.setdefault(
        "nominal_provider_delay_minutes",
        {
            "minimum": _FINVIZ_DELAY_MINUTES_MIN,
            "maximum": _FINVIZ_DELAY_MINUTES_MAX,
        },
    )
    return _attach_finviz_fetch_timestamp(out, include_equity_session=True)


def _profile_section_error(key: str, payload: Any) -> Optional[Dict[str, Any]]:
    if isinstance(payload, dict) and payload:
        if payload.get("error") or payload.get("success", True) is not True or payload.get("status") in ("error", "failed"):
            return {**payload, "success": False, "error": payload.get("error") or f"{key} section failed."}
        if key == "fundamentals":
            if isinstance(payload.get(key), dict) or ("category" in payload and key not in payload):
                return None
        elif key == "description":
            text = payload.get("text", payload.get(key))
            if isinstance(text, str) and text.strip():
                return None
        elif isinstance(payload.get("items", payload.get(key)), list):
            return None
    return build_error_payload(
        f"Invalid {key} section from the equity profile provider.",
        code="equity_profile_invalid_section", operation=f"finviz_{key}",
    )


def _compose_profile(
    payloads: Dict[str, Any],
    *,
    sections: tuple[str, ...],
    provider: str,
) -> Dict[str, Any]:
    if not payloads:
        return build_error_payload(
            "No equity profile sections were returned.",
            code="equity_profile_invalid_section", operation="equity_profile",
        )
    failed = {key: error for key, payload in payloads.items()
              if (error := _profile_section_error(key, payload)) is not None}
    successful = {key: payload for key, payload in payloads.items() if key not in failed}
    if not successful:
        out = stamp_provider(next(iter(failed.values())), provider=provider)
        provider_operation = out.get("operation")
        if provider_operation not in (None, "", "equity_profile"):
            out["provider_operation"] = provider_operation
        out["operation"] = "equity_profile"
        return out
    out: Dict[str, Any] = {
        "success": True,
        "sections": list(sections),
        "provider": provider,
        "providers_used": [provider],
    }
    if failed:
        out.update(
            {
                "status": "partial",
                "partial_failure": True,
                "failed_sections": list(failed),
                "sections_completed": list(successful),
                "section_errors": {
                    key: {
                        field: payload.get(field)
                        for field in ("error", "error_code", "operation", "remediation")
                        if payload.get(field) not in (None, "")
                    }
                    for key, payload in failed.items()
                },
            }
        )
    for key, payload in successful.items():
        if isinstance(payload, dict):
            if key == "fundamentals":
                # Fundamentals and their units/projection metadata always occupy
                # the same root paths, including when another section fails.
                out.update({field: value for field, value in payload.items() if field not in out})
            else:
                section = {
                    field: value
                    for field, value in payload.items()
                    if field not in {"success", "symbol", "requested_symbol", key}
                }
                content_key = "text" if key == "description" else "items"
                section[content_key] = payload.get(content_key, payload.get(key))
                if "row_key" in section:
                    section["row_key"] = content_key
                out[key] = section
            if out.get("symbol") in (None, "") and payload.get("symbol"):
                out["symbol"] = payload["symbol"]
            if (
                out.get("requested_symbol") in (None, "")
                and payload.get("requested_symbol")
            ):
                out["requested_symbol"] = payload["requested_symbol"]
            if out.get("data_fetched_at") in (None, "") and payload.get(
                "data_fetched_at"
            ):
                out["data_fetched_at"] = payload["data_fetched_at"]
    return _stamp_equity_profile_observation(out, provider=provider)


@mcp.tool()
def equity_profile(
    symbol: str,
    sections: Annotated[
        str,
        Field(
            description=(
                "Comma-separated dossier slices: summary, valuation, "
                "performance, technical, dividends, ownership, profile, all, "
                "description, ratings, peers, insider."
            )
        ),
    ] = "summary",
    fields: Annotated[
        Optional[str],
        Field(description="Optional fundamentals field projection."),
    ] = None,
    limit: Annotated[
        int,
        Field(ge=1, description="Row cap for ratings, peers, and insider."),
    ] = 5,
    offset: Annotated[
        int,
        Field(ge=0, description="Row offset for ratings and peers."),
    ] = 0,
    page: Annotated[
        int,
        Field(ge=1, description="One-based page for insider rows."),
    ] = 1,
    detail: DetailLiteral = "compact",
    source: Annotated[
        FinvizResearchSourcePin,
        Field(
            description="Adapter pin. auto uses every source that can serve this query."
        ),
    ] = "auto",
) -> Dict[str, Any]:
    """Fetch a US-issuer research dossier from available sources.

    Default compact output is a fundamentals summary. Add ``sections`` for
    description, analyst ratings, peers, or insider trades. Finviz is the
    current adapter; ``source="mt5"`` returns a capability error.
    """

    def _run() -> Dict[str, Any]:
        parsed = _parse_sections(sections)
        if isinstance(parsed, dict):
            return parsed
        pin_error = finviz_only_source_error(
            source,
            capability=EQUITY_PROFILE,
            operation="equity_profile",
        )
        if pin_error is not None:
            return pin_error
        payloads = _fetch_finviz_profile(
            symbol=symbol,
            sections=parsed,
            detail=str(detail or "compact"),
            fields=fields,
            limit=int(limit),
            offset=int(offset),
            page=int(page),
        )
        return _compose_profile(
            payloads,
            sections=parsed,
            provider="finviz",
        )

    return run_logged_operation(
        logger,
        operation="equity_profile",
        symbol=symbol,
        sections=sections,
        source=source,
        func=_run,
    )
