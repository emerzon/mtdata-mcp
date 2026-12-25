import argparse
import json
import logging
import types
from typing import (
    Annotated,
    Any,
    Callable,
    Dict,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Union,
    get_args,
    get_origin,
)

from pydantic import BaseModel, TypeAdapter, ValidationError

from ....shared.schema import (
    PARAM_HINTS,
    _is_typed_dict_type,
    enrich_schema_with_shared_defs,
    spell_timeframe,
)
from ....shared.schema import get_function_info as schema_get_function_info
from ....utils.coercion import UNPARSED_BOOL, parse_bool_like, parse_strict_bool
from ...output_serialization import sanitize_json
from ...param_help import COMMAND_LINE_FORMS
from ...param_help import COMMAND_PARAM_HELP_OVERRIDES as _COMMAND_PARAM_HELP_OVERRIDES
from ..catalog import MULTI_VALUE_SYMBOL_POSITIONAL_COMMANDS

ToolInfo = Dict[str, Any]
logger = logging.getLogger(__name__)


_OPTIONAL_POSITIONAL_PARAMS: set[tuple[str, str]] = {
    ("asset_performance", "symbol"),
    ("news", "symbol"),
    ("equity_profile", "symbol"),
    ("correlation_matrix", "symbols"),
    ("cointegration_test", "symbols"),
    ("market_relative_strength", "symbols"),
    ("market_radar", "symbols"),
    ("market_scan", "symbols"),
    ("causal_discover_signals", "symbols"),
    ("market_status", "symbol"),
    ("trade_close", "symbol"),
    ("trade_execution_quality", "symbol"),
    ("trade_get_open", "symbol"),
    ("trade_get_pending", "symbol"),
    ("trade_place", "symbol"),
    ("trade_risk_analyze", "symbol"),
    ("trade_var_cvar_calculate", "symbol"),
    ("forecast_list_library_models", "library"),
    ("wait_event", "symbol"),
}

# Choice discovery comes from the same Literal/Pydantic annotations used to
# build public MCP schemas. Keep this map only for exceptional transport-only
# compatibility cases.
_COMMAND_PARAM_CHOICE_OVERRIDES: Dict[tuple[str, str], list[str]] = {
    ("temporal_analyze", "group_by"): [
        "dow",
        "day_of_week",
        "hour",
        "month",
        "session",
        "all",
    ],
    ("trade_close", "side"): ["BUY", "SELL", "LONG", "SHORT"],
    ("trade_get_open", "side"): ["BUY", "SELL", "LONG", "SHORT"],
    ("trade_get_pending", "side"): ["BUY", "SELL", "LONG", "SHORT"],
}

# Second names of options.
_OTHER_NAMES: Dict[tuple[str, str], tuple[str, ...]] = {
    ("confluence_levels", "pivot_timeframe"): ("timeframe",),
    ("forecast_optimize_hints", "timeframes"): ("timeframe",),
    ("temporal_analyze", "group_by"): ("by",),
    ("trade_history", "history_kind"): ("kind",),
    ("trade_history", "position_ticket"): ("ticket",),
    ("trade_place", "order_type"): ("side",),
    **{
        (command, "methods"): ("method",)
        for command in (
            "forecast_backtest_run", "forecast_optimize_hints", "forecast_tune_genetic", "forecast_tune_optuna",
        )
    },
    **{
        (command, "window_bars"): ("lookback",)
        for command in ("causal_discover_signals", "cointegration_test", "correlation_matrix", "cross_correlation")
    },
    **{
        (command, name): (other,)
        for command in ("screener", "forecast_list_methods", "indicators_list", "symbols_list", "tools_list")
        for name, other in (("search", "search_term"), ("search_term", "search"))
    },
}

_OPTION_ALIAS_DEST_PREFIX = "_cli_option_"

# On a help page, required options come first, then these, then all others as the tool declares them.
_FIRST_ON_PAGE = (
    "symbol", "symbols", "group", "timeframe", "timeframes", "method", "methods", "horizon", "lookback", "start", "end",
    "as_of",
)
_LAST_ON_PAGE = ("detail", "params")

_NAMED_ONLY_REQUIRED_PARAMS: set[tuple[str, str]] = {
    ("trade_modify", "ticket"),
}

_TRADING_MUTATION_COMMANDS = frozenset({"trade_place", "trade_modify", "trade_close"})
_NULL_CLI_TOKENS = frozenset({"none", "null"})


def _is_pydantic_model_type(value: Any) -> bool:
    return isinstance(value, type) and issubclass(value, BaseModel)


def _iter_request_model_params(model_type: type[BaseModel]) -> list[Dict[str, Any]]:
    fields = getattr(model_type, "model_fields", None)
    if not isinstance(fields, dict):
        return []
    params: list[Dict[str, Any]] = []
    for name, field in fields.items():
        required = (
            bool(field.is_required())
            if callable(getattr(field, "is_required", None))
            else False
        )
        default = None if required else getattr(field, "default", None)
        default_class = getattr(default, "__class__", None)
        if (
            default_class is not None
            and getattr(default_class, "__name__", "") == "PydanticUndefinedType"
        ):
            default = None
        params.append(
            {
                "name": name,
                "required": required,
                "default": default,
                "type": getattr(field, "annotation", Any) or Any,
            }
        )
    return params


def _flatten_request_model_param(info: Dict[str, Any]) -> Dict[str, Any]:
    params = info.get("params") or []
    if len(params) != 1:
        return info
    request_param = params[0]
    request_model = request_param.get("type")
    if not _is_pydantic_model_type(request_model):
        return info
    info["request_model"] = request_model
    info["request_param_name"] = request_param["name"]
    info["params"] = _iter_request_model_params(request_model)
    return info


def _is_union_origin(origin: Any) -> bool:
    return origin in (Union, types.UnionType) or str(origin) in {
        "typing.Union",
        "<class 'typing.Union'>",
    }


def _is_literal_origin(origin: Any) -> bool:
    return origin is Literal or str(origin) in {
        "typing.Literal",
        "<class 'typing.Literal'>",
    }


def _unwrap_optional_type(ptype: Any) -> Tuple[Any, Any]:
    """Unwrap Annotated/Optional wrappers to ``(base, origin(base))``."""
    while True:
        origin = get_origin(ptype)
        if origin is Annotated:
            args_t = get_args(ptype)
            if not args_t:
                break
            ptype = args_t[0]
            continue
        if _is_union_origin(origin):
            args_t = [arg for arg in get_args(ptype) if arg is not type(None)]
            if len(args_t) == 1:
                ptype = args_t[0]
                continue
        break
    return ptype, get_origin(ptype)


def _annotation_is_mapping_type(ptype: Any) -> bool:
    """Return whether an annotation accepts an object-shaped CLI value."""
    base_type, origin = _unwrap_optional_type(ptype)
    if (
        base_type in (dict, Dict)
        or origin in (dict, Dict)
        or _is_typed_dict_type(base_type)
        or _is_pydantic_model_type(base_type)
    ):
        return True
    if _is_union_origin(origin):
        members = [member for member in get_args(base_type) if member is not type(None)]
        return bool(members) and all(_annotation_is_mapping_type(member) for member in members)
    return False


def _annotation_has_metadata(ptype: Any) -> bool:
    origin = get_origin(ptype)
    if origin is Annotated:
        return True
    if _is_union_origin(origin):
        return any(_annotation_has_metadata(member) for member in get_args(ptype))
    return False


def _annotation_allows_none(ptype: Any) -> bool:
    origin = get_origin(ptype)
    if origin is Annotated:
        args_t = get_args(ptype)
        return bool(args_t) and _annotation_allows_none(args_t[0])
    if _is_union_origin(origin):
        return any(member is type(None) for member in get_args(ptype))
    return False


def _nullable_cli_scalar(inner: Any):
    """Wrap a scalar argparse converter so documented none/null tokens become None."""

    def _parse(value: Any) -> Any:
        if isinstance(value, str) and value.strip().casefold() in _NULL_CLI_TOKENS:
            return None
        if inner in (int, float, str):
            return inner(value)
        return inner(value)

    _parse.__name__ = getattr(inner, "__name__", "value")
    return _parse


def _validated_cli_scalar(ptype: Any, base_type: type):
    """Build an argparse scalar converter that preserves Annotated bounds."""
    adapter = TypeAdapter(ptype)

    def _parse(value: str) -> Any:
        if isinstance(value, str) and value.strip().casefold() in _NULL_CLI_TOKENS:
            try:
                return adapter.validate_python(None)
            except ValidationError as exc:
                errors = exc.errors()
                message = str(errors[0].get("msg") or exc) if errors else str(exc)
                raise argparse.ArgumentTypeError(message) from exc
        try:
            return adapter.validate_python(value)
        except ValidationError as exc:
            errors = exc.errors()
            message = str(errors[0].get("msg") or exc) if errors else str(exc)
            raise argparse.ArgumentTypeError(message) from exc

    _parse.__name__ = getattr(base_type, "__name__", "value")
    return _parse


class _GivenOnce:
    """An option that stands twice in a command contradicts itself. argparse would keep the last value silently."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: Optional[str] = None,
    ) -> None:
        if option_string:
            given = vars(namespace).setdefault("_given_options", {})
            if self.dest in given:
                first = given[self.dest]
                problem = "is given twice" if first == option_string else f"repeats {first}"
                raise argparse.ArgumentError(None, f"{option_string} {problem}. Give it once.")
            given[self.dest] = option_string
        super().__call__(parser, namespace, values, option_string)


def refuse_repeated_options(parser: argparse.ArgumentParser) -> None:
    """Let the options that are added to this parser from now on be given once. Only --set can be repeated."""
    for name, action in {
        None: argparse._StoreAction,
        "store_const": argparse._StoreConstAction,
        "store_true": argparse._StoreTrueAction,
    }.items():
        parser.register("action", name, type(action.__name__, (_GivenOnce, action), {}))


def _parse_cli_bool_value(value: Any) -> str:
    """Accept the shared bool vocabulary and return argparse's canonical token."""
    parsed = parse_bool_like(value)
    if parsed is UNPARSED_BOOL:
        raise argparse.ArgumentTypeError(
            "expected true/false, 1/0, yes/no, or on/off"
        )
    return "true" if bool(parsed) else "false"


def _parse_cli_strict_bool_value(value: Any) -> str:
    """Accept only canonical true/false for trading mutation flags."""
    parsed = parse_strict_bool(value)
    if parsed is UNPARSED_BOOL:
        raise argparse.ArgumentTypeError("expected true or false")
    return "true" if bool(parsed) else "false"


def _minutes_of_days(value: str) -> int:
    return round(float(value) * 1440)


_minutes_of_days.__name__ = "number"  # argparse names it in its error.


def format_cli_literal(value: Any) -> Optional[str]:
    """Write a value as it is typed in a command."""
    plain = sanitize_json(value)
    return plain if plain is None or isinstance(plain, str) else json.dumps(plain)


def _case_insensitive_choice_parser(choices: Sequence[str]) -> Callable[[Any], str]:
    canonical = [str(choice) for choice in choices]
    folded: Dict[str, Optional[str]] = {}
    for choice in canonical:
        key = choice.casefold()
        folded[key] = choice if key not in folded else None

    def _parse(value: Any) -> str:
        text = str(value or "").strip()
        if text in canonical:
            return text
        if "MN1" in canonical:
            try:
                text = spell_timeframe(text)
            except ValueError as exc:
                raise argparse.ArgumentTypeError(str(exc)) from None
        return folded.get(text.casefold()) or text

    return _parse


def _comma_aware_choice_parser(choices: Sequence[str]) -> Callable[[Any], str]:
    """Validate and canonicalize one CLI token containing one or more choices."""
    parse_choice = _case_insensitive_choice_parser(choices)
    canonical = {str(choice) for choice in choices}

    def _parse(value: Any) -> str:
        parts = [part.strip() for part in str(value or "").split(",")]
        if not parts or any(not part for part in parts):
            raise argparse.ArgumentTypeError("expected one or more non-empty values")
        parsed = [parse_choice(part) for part in parts]
        invalid = [part for part in parsed if part not in canonical]
        if invalid:
            raise argparse.ArgumentTypeError(
                f"invalid choice: {invalid[0]!r} (choose from {', '.join(choices)})"
            )
        return ",".join(parsed)

    return _parse


def _collect_literal_choices(value: Any) -> list[str]:
    """The words that an annotation allows, also those of each member of a union."""
    if _is_literal_origin(get_origin(value)):
        return [str(item) for item in get_args(value)]
    members = [member for member in get_args(value) if member is not type(None)]
    return list(dict.fromkeys(choice for member in members for choice in _collect_literal_choices(member)))


def _place_on_page(param: Dict[str, Any]) -> tuple[bool, int]:
    name = param["name"]
    if name in _FIRST_ON_PAGE:
        return not param["required"], _FIRST_ON_PAGE.index(name) - len(_FIRST_ON_PAGE)
    return not param["required"], _LAST_ON_PAGE.index(name) + 1 if name in _LAST_ON_PAGE else 0


def _spellings(*names: str) -> tuple[str, ...]:
    """Options work with hyphens and with underscores. Help pages show the former only."""
    hyphened = [f"--{name.replace('_', '-')}" for name in names]
    return tuple(dict.fromkeys((*hyphened, *(f"--{name}" for name in names))))


def should_expose_cli_param(*, cmd_name: Optional[str], param_name: str) -> bool:
    """Return whether a function parameter should surface as a user CLI argument."""
    if str(cmd_name or "") == "calendar" and str(param_name or "") in {"date_from", "date_to"}:
        return False
    if str(cmd_name or "") == "wait_event" and str(param_name or "") == "instrument":
        return False
    return True


def get_function_info(
    func: Any,
) -> Dict[str, Any]:
    """Attach the underlying callable to schema introspection data."""
    info = schema_get_function_info(func)
    info["func"] = func
    info = _flatten_request_model_param(info)
    if not info.get("doc"):
        info["doc"] = f"Execute {info.get('name') or getattr(func, '__name__', 'function')}"
    for param in info.get("params", []):
        if param.get("type") is None:
            param["type"] = str
        if "required" not in param:
            param["required"] = param.get("default") is None
    return info


def apply_schema_overrides(
    tool: ToolInfo,
    func_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Apply JSON schema defaults and required flags to CLI parameter metadata."""
    meta = tool.setdefault("meta", {})
    meta["schema"] = schema = enrich_schema_with_shared_defs(meta.get("schema") or {})
    params_obj = schema.get("parameters") if isinstance(schema.get("parameters"), dict) else schema
    schema_props = params_obj.get("properties") if isinstance(params_obj, dict) else {}
    schema_required = set(params_obj.get("required", [])) if isinstance(params_obj, dict) else set()
    for param in func_info.get("params", []):
        prop = schema_props.get(param["name"]) if isinstance(schema_props, dict) else None
        if isinstance(prop, dict) and "default" in prop and param.get("default") is None:
            param["default"] = prop["default"]
        if param["name"] in schema_required:
            param["required"] = True
    return schema


def published_texts(func: Any) -> Dict[str, Any]:
    """The description, the input schema and the texts of the parameters that clients get to see."""
    schema = getattr(func, "schema", None) or {}
    properties = (schema.get("parameters") or schema).get("properties") or {}
    return {
        "description": getattr(func, "description", None),
        "schema": schema,
        "param_docs": {name: spec["description"] for name, spec in properties.items() if spec.get("description")},
    }


def resolve_param_kwargs(  # noqa: C901
    param: Dict[str, Any],
    param_docs: Optional[Dict[str, str]],
    *,
    cmd_name: Optional[str] = None,
    param_hints: Optional[Dict[str, str]] = None,
    debug: Optional[Callable[[str], None]] = None,
) -> Tuple[Dict[str, Any], bool]:
    """Resolve argparse kwargs for a single CLI parameter."""
    effective_param_hints = PARAM_HINTS if param_hints is None else param_hints
    debug_log = logger.debug if debug is None else debug

    def _escape_argparse_help(text: Optional[str]) -> Optional[str]:
        return text.replace("%", "%%") if isinstance(text, str) else text

    desc = None
    if param_docs and param["name"] in param_docs:
        desc = param_docs[param["name"]]
    hint = desc or effective_param_hints.get(param["name"])
    override_help = _COMMAND_PARAM_HELP_OVERRIDES.get((str(cmd_name or ""), str(param["name"])))
    if override_help:
        hint = override_help
    is_common_text = hint == effective_param_hints.get(param["name"])
    command_line_form = COMMAND_LINE_FORMS.get((str(cmd_name or ""), str(param["name"]))) or (
        COMMAND_LINE_FORMS.get(("", str(param["name"]))) if is_common_text else None
    )
    if command_line_form:
        hint = f"{hint} {command_line_form}"
    fallback_help = (
        f"Input parameter --{str(param['name']).replace('_', '-')} for this command."
    )
    kwargs = {"help": _escape_argparse_help(hint) or fallback_help, "dest": param["name"]}
    is_mapping_type = False

    try:
        ptype = param.get("type")
        base_type, origin = _unwrap_optional_type(ptype)

        is_mapping_type = _annotation_is_mapping_type(ptype)

        kwargs["type"] = str
        if is_mapping_type:
            kwargs["metavar"] = "JSON|k=v"

        if base_type in (int, float, str):
            kwargs["type"] = base_type
        elif base_type is bool:
            kwargs["type"] = (
                _parse_cli_strict_bool_value
                if str(cmd_name or "") in _TRADING_MUTATION_COMMANDS
                else _parse_cli_bool_value
            )
            kwargs["choices"] = ["true", "false"]

        if origin in (list, tuple):
            inner = get_args(ptype)[0] if get_args(ptype) else None
            inner_origin = get_origin(inner)
            if _is_literal_origin(inner_origin):
                choices = [str(v) for v in get_args(inner)]
                if choices:
                    kwargs["type"] = _comma_aware_choice_parser(choices)
                    kwargs["metavar"] = "{" + ",".join(choices) + "}"
                else:
                    kwargs["type"] = str
                kwargs["nargs"] = "+"
            else:
                kwargs["type"] = str
                kwargs["nargs"] = "+"
        else:
            choices = _collect_literal_choices(base_type)
            if choices:
                kwargs["choices"] = choices
                kwargs["type"] = _case_insensitive_choice_parser(choices)
            elif _is_literal_origin(origin):
                kwargs["type"] = str
    except Exception as exc:
        debug_log(f"Type resolution failed for param '{param['name']}': {exc}")
        kwargs["type"] = str

    # Only what was typed reaches the tool, which knows its own defaults and may ask what was given.
    kwargs["default"] = argparse.SUPPRESS
    if not param["required"]:
        if param["default"] not in (None, {}, []) and "default" not in kwargs["help"].lower():
            kwargs["help"] += _escape_argparse_help(f" (default: {format_cli_literal(param['default'])})")

    choice_override_key = (str(cmd_name or ""), str(param["name"]))
    choice_override = _COMMAND_PARAM_CHOICE_OVERRIDES.get(choice_override_key)
    if choice_override:
        choices = list(choice_override)
        kwargs["choices"] = choices
        kwargs["type"] = _case_insensitive_choice_parser(choices)

    if choice_override_key == ("calendar", "impact"):
        impact_choices = ["low", "medium", "high"]
        kwargs["type"] = _comma_aware_choice_parser(impact_choices)
        kwargs["metavar"] = "{low,medium,high}"
        kwargs.pop("choices", None)
        return kwargs, False

    if choice_override_key == ("temporal_analyze", "group_by"):
        parse_group_by = kwargs["type"]

        def _parse_temporal_group(value: Any) -> str:
            parsed = parse_group_by(value)
            return "dow" if parsed == "day_of_week" else parsed

        kwargs["type"] = _parse_temporal_group

    if choice_override_key == ("trade_place", "order_type") and kwargs.get("choices"):
        parse_choice = _case_insensitive_choice_parser(kwargs["choices"])

        def _parse_order_type(value: Any) -> str:
            normalized = str(value or "").strip().replace("-", "_").replace(" ", "_")
            return parse_choice(normalized)

        kwargs["type"] = _parse_order_type

    if (str(cmd_name or ""), str(param["name"])) == ("indicators_list", "category"):
        kwargs["type"] = lambda value: str(value or "").strip().lower()

    ptype = param.get("type")
    try:
        base_type, _origin = _unwrap_optional_type(ptype)
        if (
            not is_mapping_type
            and base_type in (int, float, str)
            and _annotation_has_metadata(ptype)
        ):
            kwargs["type"] = _validated_cli_scalar(ptype, base_type)
        elif (
            not is_mapping_type
            and base_type in (int, float, str)
            and _annotation_allows_none(ptype)
        ):
            kwargs["type"] = _nullable_cli_scalar(kwargs.get("type") or base_type)
    except Exception:
        pass
    return kwargs, is_mapping_type


def add_dynamic_arguments(
    parser: argparse.ArgumentParser,
    param_info: Dict[str, Any],
    *,
    param_docs: Optional[Dict[str, str]] = None,
    cmd_name: Optional[str] = None,
    param_hints: Optional[Dict[str, str]] = None,
    debug: Optional[Callable[[str], None]] = None,
) -> None:
    """Add the options of a command, in the order of its help page."""
    command = str(cmd_name or "")
    needed: list[str] = []
    mappings: list[str] = []
    for param in sorted(param_info["params"], key=_place_on_page):
        name, key = param["name"], (command, param["name"])
        if not should_expose_cli_param(cmd_name=cmd_name, param_name=name):
            continue
        kwargs, is_mapping = resolve_param_kwargs(
            param, param_docs, cmd_name=cmd_name, param_hints=param_hints, debug=debug,
        )
        param["help"] = text = kwargs["help"].replace("%%", "%")
        options = _spellings(name, *_OTHER_NAMES.get(key, ()))
        if key == ("wait_event", "max_wait_seconds"):
            options = options[:1]
        required = param["required"]
        required_text = kwargs["help"] if "(required)" in text.lower() else f"{kwargs['help']} (required)"
        is_first_scalar = param == param_info["params"][0] and not is_mapping and kwargs.get("nargs") != "+"
        is_bool = _unwrap_optional_type(param.get("type"))[0] is bool

        if key not in _NAMED_ONLY_REQUIRED_PARAMS and (
            key in _OPTIONAL_POSITIONAL_PARAMS or required and (name in {"symbol", "symbols"} or is_first_scalar)
        ):
            several = name == "symbols" and command in MULTI_VALUE_SYMBOL_POSITIONAL_COMMANDS
            word = "SYMBOL [SYMBOL ...]" if several and required else "SYMBOL ..." if several else name.upper()
            needed.append(f"({word} | {options[0]} {name.upper()})" if required else f"[{word}]")
            parser.add_argument(
                name,
                **{setting: kwargs[setting] for setting in ("type", "choices", "metavar") if setting in kwargs},
                nargs="*" if several else "?",
                default=argparse.SUPPRESS,
                help=required_text if required else kwargs["help"],
            )
            kwargs["dest"] = f"{_OPTION_ALIAS_DEST_PREFIX}{name}"
            kwargs.setdefault("metavar", name.upper())
            if several:
                kwargs["nargs"] = "+"
        elif required:
            needed.append(f"{options[0]} {name.upper()}")
            # An object can also be put together with --set or --*-params.
            kwargs.update(required=not is_mapping, help=required_text)
        elif is_bool:
            kwargs.update(nargs="?", const="true")
        elif is_mapping:
            kwargs.update(nargs="?", const="__PRESENT__")
        parser.add_argument(*options, **kwargs)

        if is_bool and not required and name not in {"dry_run", "require_stop_loss"}:
            parser.add_argument(
                *_spellings(f"no_{name}"),
                dest=name, action="store_const", const="false", default=argparse.SUPPRESS, help=argparse.SUPPRESS,
            )
        if name == "minutes_back" and command.startswith("trade_"):
            parser.add_argument(
                "--days",
                dest=name, type=_minutes_of_days, default=argparse.SUPPRESS, metavar="DAYS",
                help="The same as --minutes-back, in days.",
            )
        if is_mapping:
            mappings.append(options[0])
            if name != "params":
                parser.add_argument(
                    *_spellings(f"{name}_params"),
                    dest=f"{name}_params", type=str, default=None,
                    help=f"More settings for {options[0]}, as key=value[,key=value].",
                )
    if mappings:
        parser.add_argument(
            "--set",
            dest="set_overrides", action="append", default=None, metavar="PARAM.KEY=VALUE",
            help=(
                f"Change one setting of {' or '.join(mappings)}"
                f"{', such as --denoise ema --set denoise.params.span=10' if '--denoise' in mappings else ''}."
            ),
        )
    parser.usage = " ".join(("%(prog)s", *needed, "[options]"))
