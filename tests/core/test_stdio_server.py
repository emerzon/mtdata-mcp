"""The stdio server as a client sees it: a process whose output is nothing but messages."""

import json
import subprocess
import sys
import threading
from pathlib import Path

SERVER = """
import multiprocessing, os
import tests.conftest
from mcp.server.fastmcp import FastMCP
from mtdata.core import server

server.mcp = FastMCP("test")
server.bootstrap_tools = server._warm_windows_joblib_cpu_cache = lambda: None
server.apply_mcp_runtime_settings = lambda *_: None

@server.mcp.tool()
def noisy() -> str:
    print("printed by Python")
    os.write(1, b"printed by a C library\\n")
    worker = multiprocessing.get_context("spawn").Process(target=print, args=("printed by a worker",))
    worker.start()
    worker.join(30)
    return f"The worker ended with {worker.exitcode}."

server.main_stdio()
"""


def test_prints_stay_out_of_the_protocol_and_workers_start_while_the_client_is_silent():
    process = subprocess.Popen(
        [sys.executable, "-c", SERVER], cwd=Path(__file__).resolve().parents[2],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
    )
    watchdog = threading.Timer(60, process.kill)
    watchdog.start()
    hello = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}
    for message in (
        {"id": 1, "method": "initialize", "params": hello},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/call", "params": {"name": "noisy", "arguments": {}}},
    ):
        process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        process.stdin.flush()
    # The client keeps the input open and says nothing more until it has the answer.
    answers = []
    for line in process.stdout:
        answers.append(json.loads(line))
        if answers[-1].get("id") == 2:
            break
    _, log = process.communicate()
    watchdog.cancel()
    assert answers[-1]["result"]["content"][0]["text"] == "The worker ended with 0."
    for source in ("Python", "a C library", "a worker"):
        assert f"printed by {source}" in log
