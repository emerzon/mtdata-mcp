"""Missing cells and client pages of Finviz rows."""

import math
from typing import Any, Dict, List, Tuple

from .client import FINVIZ_PAGE_LIMIT_MAX


def _sanitize_finviz_cell(value: Any) -> Any:
    """Return None for a missing cell: Finviz prints nothing, "-" or, for two numbers, "- -", and pandas has NaN."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, list):  # what the library leaves of a cell in which it does not find two numbers
        value = " ".join(value)
    if isinstance(value, str) and (value.strip().lower() == "nan" or not any(map(str.isalnum, value))):
        return None
    return value


def _sanitize_row(row: Dict[str, Any]) -> Dict[str, Any]:
    return {key: _sanitize_finviz_cell(value) for key, value in row.items()}


def sanitize_pagination(limit: int, page: int) -> Tuple[int, int]:
    """Keep the page size between 1 and FINVIZ_PAGE_LIMIT_MAX, and the page number at 1 or above."""
    return max(1, min(FINVIZ_PAGE_LIMIT_MAX, int(limit))), max(1, int(page))


def paginate_finviz_records(
    rows: List[Dict[str, Any]], *, limit: int, page: int
) -> Tuple[List[Dict[str, Any]], int, int, int, int]:
    """Return the rows of one client page, then the total, the limit in use, the page and the number of pages."""
    limit, page = sanitize_pagination(limit, page)
    return rows[(page - 1) * limit : page * limit], len(rows), limit, page, -(-len(rows) // limit)


__all__ = ["paginate_finviz_records", "sanitize_pagination"]
