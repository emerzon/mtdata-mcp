"""The log of the program mtdata-webapi, by which a failed call can be traced."""

import re
import subprocess
import sys
from pathlib import Path

SERVER = """
import tests.conftest
import uvicorn
from fastapi.testclient import TestClient
from mtdata.core import web_api

def run(app, **_settings):
    client = TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50_000))
    client.get("/api/v1/history", params={"nonsense": 1}, headers={"X-Request-ID": "request-0123456789-of-a-refused-call"})

uvicorn.run = run
web_api.main_webapi()
"""


def test_a_call_is_one_line_with_its_whole_identifier():
    """Lines were cut after 80 characters, through identifiers and paths, so a search for a call did not find it."""
    server = subprocess.run(
        [sys.executable, "-c", SERVER], cwd=Path(__file__).resolve().parents[3], capture_output=True, text=True, timeout=60,
    )
    assert server.returncode == 0, server.stderr
    (line,) = [line for line in server.stderr.splitlines() if "request_id=request-0123456789-of-a-refused-call" in line]
    assert re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} WARNING mtdata\.core\.web_api_errors: ", line)
    assert "status=422 error=Unknown argument: nonsense" in line
