import pytest

import mtdata.core.trading  # noqa: F401  # Registers the tools that tests call by name.
from tests.trading._broker import Broker


@pytest.fixture
def broker(monkeypatch):
    """A made-up broker with EURUSD at 1.10000 / 1.10010, a hedging account of 10,000 USD, and no keys in use."""
    from mtdata.core.trading.use_cases import keys

    keys.shared_store().clear()
    return Broker().add().install(monkeypatch)


@pytest.fixture
def limits():
    """Sets guardrails for one test, for example limits(MAX_VOLUME="0.05")."""
    from mtdata.bootstrap.settings import trade_guardrails_config

    with pytest.MonkeyPatch.context() as environment:
        def _set(**settings):
            environment.setenv("MTDATA_TRADE_GUARDRAILS_ENABLED", "1")
            for name, value in settings.items():
                environment.setenv(f"MTDATA_TRADE_{name}", value)
            trade_guardrails_config.reload_from_env()

        yield _set
    trade_guardrails_config.reload_from_env()
