"""Options that every command has: how to write the answer."""

import argparse
from typing import Collection


def _output_paths(value: str) -> str:
    if any(not part.strip() for path in value.replace(";", ",").split(",") for part in path.split(".")):
        raise argparse.ArgumentTypeError("Supply nonempty dotted field names separated by commas.")
    return value


def add_global_args_to_parser(
    parser: argparse.ArgumentParser,
    exclude_params: Collection[str] = (),
    *,
    suppress_defaults: bool = False,
) -> None:
    """Add these options to a parser, apart from those that a command has itself."""

    def default(value: object) -> object:
        return argparse.SUPPRESS if suppress_defaults else value

    if "json" not in exclude_params:
        parser.add_argument(
            "--json",
            action="store_true",
            default=default(False),
            help="Output structured JSON. Default is TOON text unless MTDATA_OUTPUT_FORMAT=json is set.",
        )
    if "output_fields" not in exclude_params:
        parser.add_argument(
            "--output-fields",
            type=_output_paths,
            default=default(None),
            metavar="FIELD[,FIELD...]",
            help=(
                "Return only the selected output fields, plus success/error, "
                "symbol/timeframe, pagination, warnings, and quote trust fields "
                "(time/quote_as_of, data_stale, usable_for_live_trading, source, "
                "freshness) when present."
            ),
        )
    if "precision" not in exclude_params:
        parser.add_argument(
            "--precision",
            choices=("auto", "full"),
            type=str.lower,
            default=default("auto"),
            help=(
                "Numbers in text: auto writes seven significant digits, full writes "
                "every digit. JSON always has every digit."
            ),
        )
