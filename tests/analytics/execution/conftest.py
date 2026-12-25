import pytest

import mtdata.core.analytics  # noqa: F401  # Registers the tool that tests call by name.

from ._desk import Desk


@pytest.fixture
def desk(monkeypatch):
    """A terminal at 14:00 that has no quotes and no fills yet. Tests put them after 10:00."""
    return Desk().add().install(monkeypatch)
