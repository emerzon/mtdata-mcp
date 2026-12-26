"""Shared fixtures to prevent sys.modules pollution between test files.

Several test files inject mock modules (MetaTrader5, torch, etc.) into
sys.modules at import time.  Without cleanup the mocks leak into later
test modules and cause spurious failures.
"""

import atexit
import copy
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from requests.adapters import HTTPAdapter

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
# Tests that start a new Python must find this checkout there, too, and not an installed one.
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(_SRC), os.environ.get("PYTHONPATH"))))

# Tests must not touch the files of a real installation: its settings with the login of an account, the keys that
# prevent double orders, stored models and jobs, cached help texts, and the lock that other running programs wait for.
_PRIVATE = Path(tempfile.mkdtemp(prefix="mtdata-tests-"))
atexit.register(shutil.rmtree, _PRIVATE, ignore_errors=True)
(_PRIVATE / "settings.env").touch()
for _name, _file in {
    "MTDATA_ENV_FILE": "settings.env",
    "MTDATA_TRADE_IDEMPOTENCY_DB": "trade_idempotency.sqlite3",
    "MTDATA_FORECAST_JOBS_DB": "jobs.sqlite",
    "MTDATA_MODEL_STORE": "models",
    "MTDATA_SYMBOL_VISIBILITY_LOCK": "symbol-visibility.lock",
    "LOCALAPPDATA": "cache",
    "XDG_CACHE_HOME": "cache",
}.items():
    os.environ[_name] = str(_PRIVATE / _file)
# Nor do tests depend on the servers that the user of this computer has set up.
for _name in [name for name in os.environ if name.startswith(("FASTMCP_", "MCP_", "WEBAPI_"))]:
    del os.environ[_name]


_send_request = HTTPAdapter.send


def _send_unless_to_a_provider(self, request, **options):
    """Tests use the stand-ins of tests/services/finviz and tests/options, never the real sites."""
    if any(site in request.url for site in ("finviz.com", "yahoo.com", "tradier.com")):
        raise AssertionError(f"A test wanted to load {request.url}")
    return _send_request(self, request, **options)


HTTPAdapter.send = _send_unless_to_a_provider


def _make_mt5_stub() -> MagicMock:
    stub = MagicMock(name="MetaTrader5")
    # Model a disconnected terminal by default. Tests that exercise a live MT5
    # path must configure the methods they rely on instead of inheriting truthy
    # MagicMock return values that cannot occur at the adapter boundary.
    stub.initialize.return_value = False
    stub.login.return_value = False
    stub.shutdown.return_value = None
    stub.last_error.return_value = (1, "MetaTrader5 test stub is not configured")
    stub.account_info.return_value = None
    stub.terminal_info.return_value = None
    stub.version.return_value = None
    stub.symbol_info.return_value = None
    stub.symbol_info_tick.return_value = None
    stub.symbols_get.return_value = ()
    stub.symbol_select.return_value = False
    stub.positions_get.return_value = ()
    stub.orders_get.return_value = ()
    stub.history_orders_get.return_value = ()
    stub.history_deals_get.return_value = ()
    stub.copy_rates_from.return_value = None
    stub.copy_rates_from_pos.return_value = None
    stub.copy_rates_range.return_value = None
    stub.copy_ticks_from.return_value = None
    stub.copy_ticks_range.return_value = None
    stub.market_book_add.return_value = False
    stub.market_book_get.return_value = None
    stub.market_book_release.return_value = False
    stub.order_check.return_value = None
    stub.order_send.return_value = None
    return stub


_DEFAULT_MT5_STUB = sys.modules.setdefault("MetaTrader5", _make_mt5_stub())


def _clear_scipy_lru_cache():
    """Clear scipy's _issubclass_fast LRU cache.

    test_pretrained_models.py injects a fake ``torch`` module.  scipy's
    ``_issubclass_fast`` is decorated with ``@lru_cache`` and caches lookups
    against ``sys.modules["torch"]``.  If the cache entry is created while
    the fake module is installed, later tests that pass real numpy arrays
    through scipy will get ``AttributeError: module 'torch' has no attribute
    'Tensor'``.
    """
    try:
        from scipy._lib.array_api_compat.common._helpers import _issubclass_fast
        _issubclass_fast.cache_clear()
    except Exception:
        pass


@pytest.fixture(autouse=True)
def _restore_mtdata_logging_state():
    """Keep mutations of the root logger and those of mtdata from leaking across tests."""
    logger_names = ("", "mtdata", "mtdata.bootstrap", "mtdata.bootstrap.settings")
    snapshots = {}
    for name in logger_names:
        logger = logging.getLogger(name)
        snapshots[name] = {
            "level": logger.level,
            "propagate": logger.propagate,
            "disabled": logger.disabled,
            "handlers": list(logger.handlers),
            "filters": list(logger.filters),
        }

    yield

    for name, snapshot in snapshots.items():
        logger = logging.getLogger(name)
        logger.setLevel(snapshot["level"])
        logger.propagate = snapshot["propagate"]
        logger.disabled = snapshot["disabled"]
        logger.handlers[:] = snapshot["handlers"]
        logger.filters[:] = snapshot["filters"]


def _snapshot_mt5_config_state():
    settings_mod = sys.modules.get("mtdata.bootstrap.settings")
    if settings_mod is None:
        return None

    config_obj = getattr(settings_mod, "mt5_config", None)
    if config_obj is None:
        return None

    return {
        "module": settings_mod,
        "config": config_obj,
        "news_embeddings_config": getattr(settings_mod, "news_embeddings_config", None),
        "trade_guardrails_config": settings_mod.trade_guardrails_config,
        "env_loaded": getattr(settings_mod, "_ENV_LOADED", None),
        "warned_static_offset": settings_mod._WARNED_STATIC_OFFSET_OVERRIDE,
        "state": copy.deepcopy(vars(config_obj)),
        "news_embeddings_state": copy.deepcopy(vars(settings_mod.news_embeddings_config)),
        "options_data_config": settings_mod.options_data_config,
        "options_data_state": copy.deepcopy(vars(settings_mod.options_data_config)),
        "trade_limits": settings_mod.trade_guardrails_config.snapshot(),
        "settings_file": settings_mod.trade_guardrails_config._file,
    }


def _restore_mt5_config_state(snapshot) -> None:
    if snapshot is None:
        return

    module = snapshot["module"]
    config_obj = snapshot["config"]
    module.mt5_config = config_obj
    if snapshot.get("news_embeddings_config") is not None:
        module.news_embeddings_config = snapshot["news_embeddings_config"]
    module.trade_guardrails_config = snapshot["trade_guardrails_config"]
    config_obj.__dict__.clear()
    config_obj.__dict__.update(snapshot["state"])
    for name in ("news_embeddings", "options_data"):
        config = snapshot[f"{name}_config"]
        setattr(module, f"{name}_config", config)
        config.__dict__.clear()
        config.__dict__.update(snapshot[f"{name}_state"])
    module.trade_guardrails_config._limits = snapshot["trade_limits"]
    module.trade_guardrails_config._file = snapshot["settings_file"]
    module._ENV_LOADED = snapshot["env_loaded"]
    module._WARNED_STATIC_OFFSET_OVERRIDE = snapshot["warned_static_offset"]


# Local developer .env often configures broker timezone and live trade
# guardrails. Entrypoints such as web_api call load_environment() at import
# time; without neutralizing those values, pure unit tests become order- and
# machine-dependent after the first such import.
_TEST_NEUTRAL_ENV_KEYS = (
    "MT5_SERVER_TZ",
    "MT5_TIME_OFFSET_MINUTES",
    "CLIENT_TZ",
    "MT5_CLIENT_TZ",
    "MTDATA_TRADE_GUARDRAILS_ENABLED",
    "MTDATA_TRADING_ENABLED",
    "MTDATA_TRADE_ALLOWED_SYMBOLS",
    "MTDATA_TRADE_BLOCKED_SYMBOLS",
    "MTDATA_TRADE_MAX_VOLUME",
    "MTDATA_TRADE_MAX_VOLUME_BY_SYMBOL",
    "MTDATA_TRADE_SAFETY_MAX_VOLUME",
    "MTDATA_TRADE_SAFETY_REQUIRE_STOP_LOSS",
    "MTDATA_TRADE_SAFETY_MAX_DEVIATION",
    "MTDATA_TRADE_SAFETY_REDUCE_ONLY",
    "MTDATA_TRADE_MIN_MARGIN_LEVEL_PCT",
    "MTDATA_TRADE_MAX_FLOATING_LOSS",
    "MTDATA_TRADE_MAX_TOTAL_EXPOSURE_LOTS",
    "MTDATA_TRADE_MAX_RISK_PCT_OF_EQUITY",
    "MTDATA_TRADE_MAX_RISK_PCT_OF_BALANCE",
    "MTDATA_TRADE_MAX_RISK_PCT_OF_FREE_MARGIN",
    "MTDATA_TRADE_GUARDRAILS_IGNORE_ON_DEMO",
    "MTDATA_ORDER_MAGIC",
)


def _neutralize_local_runtime_config(mt5_snapshot) -> None:
    for key in _TEST_NEUTRAL_ENV_KEYS:
        os.environ.pop(key, None)

    if mt5_snapshot is None:
        return

    config_obj = mt5_snapshot.get("config")
    if config_obj is not None:
        config_obj.server_tz_name = None
        config_obj.client_tz_name = None
        config_obj.time_offset_minutes = 0

    mt5_snapshot["trade_guardrails_config"].reload_from_env()


@pytest.fixture(autouse=True)
def _restore_mtdata_process_state():
    """Keep env and MT5 bootstrap mutations from leaking across tests."""
    env_snapshot = dict(os.environ)
    mt5_snapshot = _snapshot_mt5_config_state()
    _neutralize_local_runtime_config(mt5_snapshot)

    yield

    os.environ.clear()
    os.environ.update(env_snapshot)
    _restore_mt5_config_state(mt5_snapshot)


@pytest.fixture
def mt5_module():
    """Install a temporary MetaTrader5 stub for the duration of a test."""
    prev = sys.modules.get("MetaTrader5")
    stub = _make_mt5_stub()
    sys.modules["MetaTrader5"] = stub
    try:
        yield stub
    finally:
        if prev is None:
            sys.modules["MetaTrader5"] = _DEFAULT_MT5_STUB
        else:
            sys.modules["MetaTrader5"] = prev


def pytest_runtest_setup(item):
    """Start every test with the ``_mt5_stub`` of its own file, or else with one that is not connected."""
    sys.modules["MetaTrader5"] = getattr(getattr(item, "module", None), "_mt5_stub", _DEFAULT_MT5_STUB)
    if "mtdata.utils.mt5" in sys.modules:
        # monkeypatch puts back what it has read from the adapter: functions of the terminal of an earlier test.
        vars(sys.modules["mtdata.utils.mt5"].mt5_adapter).clear()
        # Nor does the connection remember their accounts: live orders would be refused on another one.
        connection = sys.modules["mtdata.utils.mt5"].mt5_connection
        connection.account = connection._shown = None
        sys.modules["mtdata.utils.mt5"].clear_mt5_timestamp_mode_cache()
        # The symbols of its terminal are remembered for some seconds, too.
        sys.modules["mtdata.utils.mt5"].clear_symbol_info_cache()
        # Waiting for a quote takes real time. Only the made-up terminal, which has its own time, sends new ones.
        sys.modules["mtdata.utils.mt5"]._QUOTE_WATCH_SECONDS = 0.0
    if "mtdata.services.data_service.candles" in sys.modules:
        sys.modules["mtdata.services.data_service.candles"]._WAITED_IN_VAIN.clear()
    if "mtdata.analytics.trade_costs" in sys.modules:
        sys.modules["mtdata.analytics.trade_costs"]._learned_commissions.clear()
    _clear_scipy_lru_cache()


def pytest_runtest_teardown(item, nextitem):
    """Clear the cache after every test as well."""
    sys.modules.setdefault("MetaTrader5", _DEFAULT_MT5_STUB)
    _clear_scipy_lru_cache()
