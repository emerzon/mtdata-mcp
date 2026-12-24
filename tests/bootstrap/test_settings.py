"""Settings that cannot be read are named, and mtdata never works with something else instead."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from mtdata.bootstrap import settings


def test_an_installed_program_finds_the_settings_file(tmp_path):
    """It searched from its own folder only, so an installed package ran without its trade limits."""
    program, project = tmp_path / "program", tmp_path / "project"
    project.mkdir()
    for name in ("__init__", "bootstrap/__init__", "bootstrap/env", "bootstrap/settings", "utils/__init__", "utils/coercion"):
        copy = program / "mtdata" / f"{name}.py"
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(Path(settings.__file__).parents[1] / f"{name}.py", copy)

    def limit(**variables):
        code = "from mtdata.bootstrap import settings as s; s.load_environment(); print(s.trade_guardrails_config.max_volume)"
        environment = {**os.environ, "PYTHONPATH": str(program), "MTDATA_ENV_FILE": "", **variables}
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=project, env=environment, capture_output=True, text=True, timeout=60,
        )
        return result.stdout.strip() or result.stderr

    assert limit() == "None"
    (project / ".env").write_text("MTDATA_TRADE_MAX_VOLUME=0.3")
    assert limit() == "0.3"
    # An editor can start the server in the folder of another project, whose file must not replace the limits.
    (program / ".env").write_text("MTDATA_TRADE_MAX_VOLUME=0.2")
    assert limit() == "0.2"
    (tmp_path / "named").write_text("MTDATA_TRADE_MAX_VOLUME=0.1")
    assert limit(MTDATA_ENV_FILE=str(tmp_path / "named")) == "0.1"
