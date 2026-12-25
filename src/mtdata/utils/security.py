"""Keeps credentials out of public output, and hidden messages of others out of what an assistant reads."""

from __future__ import annotations

import re
from typing import Any

_CREDENTIAL_URL_PATTERN = re.compile(
    r"(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*://)(?P<userinfo>[^/@\s]+@)"
)


# Nobody sees these characters, but a language model reads them: Unicode's tag letters, marks that turn the direction of
# writing, blanks without a width, and private characters. The joiners in emoji and in Persian words stay.
_INVISIBLE = re.compile(
    "[\u200b\u202a-\u202e\u2060-\u2064\u2066-\u2069\ue000-\uf8ff\U000e0000-\U000e007f\U000f0000-\U0010ffff]"
)


def without_hidden_text(value: Any) -> Any:
    """Drop invisible characters from the texts of others, such as headlines, also inside lists and objects."""
    if isinstance(value, str):
        return _INVISIBLE.sub("", value)
    if isinstance(value, dict):
        return {key: without_hidden_text(item) for key, item in value.items()}
    if isinstance(value, list):
        return [without_hidden_text(item) for item in value]
    return value


def redact_url_credentials(value: object) -> str:
    """Replace URL userinfo in arbitrary text while preserving storage identity."""
    return _CREDENTIAL_URL_PATTERN.sub(r"\g<scheme>***@", str(value))
