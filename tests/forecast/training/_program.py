"""A program of its own that trains made-up models with one worker, for tests with several programs.

Usage: _program.py <file> <seconds of a training> ... It prints the IDs of its jobs when the first one
is being fitted, and closes normally as soon as the file exists.
"""

import json
import sys
import time
from pathlib import Path


def main() -> None:
    from mtdata.forecast import task_manager
    from tests.forecast.training._made_up import (
        METHODS,
        ForecastRegistry,
        Workers,
        training,
    )

    for method in METHODS:
        ForecastRegistry.register(method.name)(method)
    manager = task_manager.get_task_manager()
    manager._mp_context = Workers()
    tasks = [manager.submit(training(seconds=float(seconds)))[0] for seconds in sys.argv[2:]]
    while manager.get_status(tasks[0]).stage != "fitting":
        time.sleep(0.05)
    print(json.dumps(tasks), flush=True)
    while not Path(sys.argv[1]).exists():
        time.sleep(0.05)


if __name__ == "__main__":
    main()
