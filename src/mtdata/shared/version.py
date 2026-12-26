"""The version of mtdata, for the command line, the MCP server and the Web API, and what its extras need."""

import subprocess
from contextlib import suppress
from functools import cache
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).resolve().parents[3]


def _read_local_project_version() -> Optional[str]:
    try:
        for line in (_ROOT / "pyproject.toml").read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("version"):
                _, raw_value = line.split("=", 1)
                return raw_value.strip().strip('"').strip("'") or None
    except Exception:
        return None
    return None


def install_command(extra: str) -> str:
    """The command that installs the packages of an extra, such as forecast-classical.

    It does not name mtdata itself. People and assistants run what a hint says, and a stranger may own that name on PyPI.
    """
    from packaging.requirements import Requirement

    needed = []
    with suppress(importlib_metadata.PackageNotFoundError):
        for text in importlib_metadata.requires("mtdata-mcp") or ():
            package = Requirement(text)
            marker, package.marker = package.marker, None
            if marker and marker.evaluate({"extra": extra}) and not marker.evaluate({"extra": ""}):
                needed.append(f'"{package}"')
    return f"pip install {' '.join(needed)}" if needed else f'pip install -e ".[{extra}]"'


def package_version() -> str:
    """Return installed package version, falling back to a source checkout."""
    try:
        return importlib_metadata.version("mtdata-mcp")
    except importlib_metadata.PackageNotFoundError:
        return _read_local_project_version() or "unknown"


@cache
def webui_commit() -> Optional[str]:
    """Return the last commit that changed webui/, if this is a checkout.

    The build writes the same into the page. The folder also holds the answers of the API that the page is tested with,
    so a change of the API that the page has to follow changes the commit, too.
    """
    command = ["git", "log", "-1", "--format=%H", "--", "webui"]
    try:
        done = subprocess.run(
            command, cwd=_ROOT, capture_output=True, text=True, timeout=10, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() or None
