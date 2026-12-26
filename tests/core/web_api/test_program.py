"""The program mtdata-webapi in a process of its own: its log, and what it knows from the first request on."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

SERVER = """
import tests.conftest
import uvicorn
from fastapi.testclient import TestClient
from mtdata.core import web_api
from mtdata.shared.version import webui_commit

def run(app, **_settings):
    web_api.confluence_levels = lambda **_: {"error": "Too few bars.", "remediation": "Pass --detail full or --minutes-back 5."}
    with TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50_000)) as client:
        client.get("/api/v1/history", params={"nonsense": 1}, headers={"X-Request-ID": "request-0123456789-of-a-refused-call"})
        print(client.get("/api/v1/confluence", params={"symbol": "EURUSD"}).json()["remediation"])
        print("commit known:", webui_commit.cache_info().currsize)

uvicorn.run = run
web_api.main_webapi()
"""


@pytest.fixture(scope="module")
def server():
    ended = subprocess.run(
        [sys.executable, "-c", SERVER], cwd=Path(__file__).resolve().parents[3], capture_output=True, text=True, timeout=60,
    )
    assert ended.returncode == 0, ended.stderr
    return ended


def test_a_call_is_one_line_of_the_log_with_its_whole_identifier(server):
    """Lines were cut after 80 characters, through identifiers and paths, so a search for a call did not find it."""
    (line,) = [line for line in server.stderr.splitlines() if "request_id=request-0123456789-of-a-refused-call" in line]
    assert re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} WARNING mtdata\.core\.web_api_errors: ", line)
    assert "status=422 error=Unknown argument: nonsense" in line


def test_the_first_error_names_arguments_already(server):
    """Only the tools know which options there are, and they were loaded with the first request for a tool."""
    assert server.stdout.splitlines()[0] == "Pass detail=full or minutes_back=5."


def test_the_commit_of_the_page_is_read_at_the_start(server):
    """An update of the files does not reach a server that is running, so it must not name their commit later."""
    assert server.stdout.splitlines()[1] == "commit known: 1"
