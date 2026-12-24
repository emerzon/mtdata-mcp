"""Every page and heading of the guides that the program names exists."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _links():
    for path in (ROOT / "src/mtdata").rglob("*.py"):
        yield from re.findall(r"(docs/[\w/-]+\.md)(?:#([\w-]+))?", path.read_text(encoding="utf-8"))


def _headings(page: str) -> set[str]:
    """The headings of a page as GitHub writes them in links."""
    found = re.findall(r"^#+ (.+)$", (ROOT / page).read_text(encoding="utf-8"), re.MULTILINE)
    return {re.sub(r"[^\w -]", "", heading.strip().lower()).replace(" ", "-") for heading in found}


def test_every_linked_page_and_heading_exists():
    links = set(_links())

    assert len(links) > 8
    assert [link for link in links if not (ROOT / link[0]).is_file()] == []
    assert [(page, heading) for page, heading in links if heading and heading not in _headings(page)] == []
