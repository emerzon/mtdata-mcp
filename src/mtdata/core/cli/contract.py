"""How the command line spells the parameters of each tool, for scripts that drive it."""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional

from .._mcp_tools import get_tool_functions
from ..param_help import COMMAND_PARAM_HELP_OVERRIDES
from .parsing.discovery import (
    _NAMED_ONLY_REQUIRED_PARAMS,
    _OPTIONAL_POSITIONAL_PARAMS,
    get_function_info,
    should_expose_cli_param,
)


def add_command_line_forms(catalog: Dict[str, Any]) -> Dict[str, Any]:
    """Add the flags of the command line to each tool of a catalog that has its whole input schema."""
    tools = get_tool_functions()
    for row in (*catalog.get("tools", ()), *catalog.get("gated_tools", ())):
        if "input_schema" in row:
            row["cli"] = _parser_contract(row["name"], tools[row["name"]], row["input_schema"])
            row["parameters"] = _parameters(row["name"], row["input_schema"], cli_contract=row["cli"])
    return catalog


def _value_format(
    property_schema: Dict[str, Any],
    *,
    definitions: Dict[str, Any],
) -> str:
    ref = property_schema.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/$defs/"):
        resolved = definitions.get(ref.rsplit("/", 1)[-1])
        if isinstance(resolved, dict):
            return _value_format(
                resolved,
                definitions=definitions,
            )
    for branch_key in ("anyOf", "oneOf"):
        branches = property_schema.get(branch_key)
        if isinstance(branches, list):
            formats = {
                _value_format(branch, definitions=definitions)
                for branch in branches
                if isinstance(branch, dict) and branch.get("type") != "null"
            }
            if len(formats) == 1:
                return formats.pop()
    schema_type = property_schema.get("type")
    if schema_type == "object" or isinstance(property_schema.get("properties"), dict):
        return "json_object"
    if schema_type == "array":
        return "list"
    if schema_type == "boolean":
        return "boolean"
    return "scalar"


def _binding(
    tool_name: str,
    parameter_name: str,
    *,
    index: int,
    required: bool,
    property_schema: Dict[str, Any],
    definitions: Dict[str, Any],
) -> Dict[str, Any]:
    key = (tool_name, parameter_name)
    exposed = should_expose_cli_param(
        cmd_name=tool_name,
        param_name=parameter_name,
    )
    first_required = required and index == 0 and key not in _NAMED_ONLY_REQUIRED_PARAMS
    symbol_alias = first_required and parameter_name in {"symbol", "symbols"}
    positional = first_required or key in _OPTIONAL_POSITIONAL_PARAMS
    option = exposed and (not first_required or symbol_alias)
    forms: List[Dict[str, str]] = []
    if positional:
        forms.append(
            {
                "kind": "positional",
                "token": parameter_name.upper(),
            }
        )
    if option:
        forms.append(
            {
                "kind": "option",
                "token": f"--{parameter_name.replace('_', '-')}",
            }
        )
    binding: Dict[str, Any] = {
        "available": exposed,
        "forms": forms,
        "value_format": _value_format(
            property_schema,
            definitions=definitions,
        ),
    }
    if (
        binding["value_format"] == "boolean"
        and option
        and parameter_name not in {"json", "dry_run", "require_stop_loss"}
    ):
        binding["negated_option"] = f"--no-{parameter_name.replace('_', '-')}"
    return binding


def _parser_contract(  # noqa: C901
    tool_name: str,
    func: Any,
    input_schema: Dict[str, Any],
) -> Dict[str, Any]:
    from .api import _add_tool_command_arguments

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    func_info = get_function_info(func)
    properties = input_schema.get("properties") if isinstance(input_schema, dict) else None
    param_docs = {}
    if isinstance(properties, dict):
        for name, spec in properties.items():
            if not isinstance(spec, dict):
                continue
            description = str(spec.get("description") or "").strip()
            if description:
                param_docs[str(name)] = description
    _add_tool_command_arguments(
        parser,
        cmd_name=tool_name,
        func_info=func_info,
        param_docs=param_docs or None,
    )
    parameter_names = {
        str(name)
        for name in (input_schema.get("properties") or {})
    }
    bindings: List[Dict[str, Any]] = []
    accepted_tokens: List[str] = []
    public_tokens: List[str] = []
    parser_only_controls: List[str] = []

    for action in parser._actions:
        destination = str(action.dest)
        mapped_parameter: Optional[str]
        if destination.startswith("_cli_option_"):
            mapped_parameter = destination.removeprefix("_cli_option_")
        elif destination == "_trade_days":
            mapped_parameter = "minutes_back"
        elif destination == "target_spec" and "target" in parameter_names:
            mapped_parameter = "target"
        elif destination in parameter_names:
            mapped_parameter = destination
        elif destination.endswith("_params") and destination[:-7] in parameter_names:
            mapped_parameter = destination[:-7]
        else:
            mapped_parameter = None

        is_public = action.help != argparse.SUPPRESS
        option_strings = [str(token) for token in action.option_strings]
        forms: List[Dict[str, Any]] = []
        if option_strings:
            expected = (
                f"--{mapped_parameter.replace('_', '-')}"
                if mapped_parameter
                else option_strings[0]
            )
            for token in option_strings:
                if token.startswith("--no-") or token.startswith("--no_"):
                    role = "negated_option"
                elif destination == "_trade_days":
                    role = "alias"
                elif token == expected:
                    role = "canonical"
                elif "_" in token.removeprefix("--"):
                    role = "compatibility_alias"
                else:
                    role = "alias"
                form = {
                    "kind": "option",
                    "token": token,
                    "role": role,
                    "visibility": "public" if is_public else "hidden",
                }
                if destination == "_trade_days":
                    form["value_transform"] = "days_to_minutes"
                forms.append(form)
                if token not in accepted_tokens:
                    accepted_tokens.append(token)
                if is_public and token not in public_tokens:
                    public_tokens.append(token)
        else:
            metavar = action.metavar or destination.upper()
            forms.append(
                {
                    "kind": "positional",
                    "token": str(metavar),
                    "role": "canonical",
                    "visibility": "public" if is_public else "hidden",
                }
            )

        if action.nargs == 0:
            value_format = "boolean"
        elif action.nargs in {"*", "+"}:
            value_format = "list"
        elif isinstance(action, argparse._AppendAction):
            value_format = "repeatable_option"
        else:
            value_format = "scalar"
        binding: Dict[str, Any] = {
            "destination": destination,
            "maps_to_parameter": mapped_parameter,
            "parser_only": mapped_parameter is None,
            "forms": forms,
            "value_format": value_format,
            "required": bool(action.required),
        }
        if action.nargs is not None:
            binding["nargs"] = action.nargs
        if action.choices is not None:
            binding["choices"] = [str(choice) for choice in action.choices]
        if is_public and isinstance(action.help, str) and action.help.strip():
            binding["description"] = action.help.strip()
        if destination == "_trade_days":
            binding["value_transform"] = {
                "operation": "multiply",
                "factor": 1440,
                "target": "minutes_back",
            }
        bindings.append(binding)
        if mapped_parameter is None and is_public and destination not in parser_only_controls:
            parser_only_controls.append(destination)

    return {
        "source": "argparse_command_parser",
        "accepted_tokens": accepted_tokens,
        "public_tokens": public_tokens,
        "parser_only_controls": parser_only_controls,
        "bindings": bindings,
    }


def _parameters(
    tool_name: str,
    input_schema: Dict[str, Any],
    *,
    cli_contract: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    properties = input_schema.get("properties")
    if not isinstance(properties, dict):
        return {}
    definitions = input_schema.get("$defs")
    if not isinstance(definitions, dict):
        definitions = {}
    required_names = {
        str(item) for item in input_schema.get("required", []) if item is not None
    }
    parameters: Dict[str, Dict[str, Any]] = {}
    for index, (name, raw_schema) in enumerate(properties.items()):
        property_schema = dict(raw_schema) if isinstance(raw_schema, dict) else {}
        is_required = str(name) in required_names
        property_schema["required"] = is_required
        if not is_required and "default" not in property_schema:
            property_schema["default"] = None
        description = str(property_schema.get("description") or "").strip()
        if not description or description.startswith("Value for "):
            description = COMMAND_PARAM_HELP_OVERRIDES.get(
                (str(tool_name), str(name)),
                f"Input parameter '{name}' for {tool_name}.",
            )
            property_schema["description"] = description
        property_schema["cli"] = _binding(
            tool_name,
            str(name),
            index=index,
            required=is_required,
            property_schema=property_schema,
            definitions=definitions,
        )
        parameters[str(name)] = property_schema
    bindings = cli_contract.get("bindings") if isinstance(cli_contract, dict) else None
    if isinstance(bindings, list):
        for binding in bindings:
            if not isinstance(binding, dict):
                continue
            mapped_parameter = binding.get("maps_to_parameter")
            if mapped_parameter not in parameters:
                continue
            cli = parameters[str(mapped_parameter)].get("cli")
            if not isinstance(cli, dict):
                continue
            forms = cli.get("forms")
            if not isinstance(forms, list):
                forms = []
                cli["forms"] = forms
            existing_tokens = {
                str(form.get("token"))
                for form in forms
                if isinstance(form, dict)
            }
            for form in binding.get("forms") or []:
                if not isinstance(form, dict) or form.get("visibility") != "public":
                    continue
                token = str(form.get("token"))
                if token in existing_tokens:
                    continue
                cli_form = {
                    key: form[key]
                    for key in ("kind", "token", "role", "value_transform")
                    if key in form
                }
                forms.append(cli_form)
                existing_tokens.add(token)
    return parameters
