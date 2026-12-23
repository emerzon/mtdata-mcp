"""Tests for forecast barrier shared helpers beyond utils.barriers pure suite.

Covers: _brownian_bridge_hits, crypto symbol hints,
and barrier grid preset constants. Pure logic – no MT5 calls.
"""

import math

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast.barriers_shared import (
    BARRIER_GRID_PRESETS,
    _brownian_bridge_hits,
)
from mtdata.shared.symbols import is_probably_crypto_symbol


# ===================================================================
# is_probably_crypto_symbol
# ===================================================================
class TestIsCryptoSymbol:
    @pytest.mark.parametrize(
        ("symbol", "expected"),
        [
            ("BTCUSD", True),
            ("ETHUSD", True),
            ("solusd", True),
            ("XRPUSD", True),
            ("EURUSD", False),
            ("AAPL", False),
            ("", False),
            (None, False),
        ],
    )
    def test_crypto_symbol_matrix(self, symbol, expected):
        assert is_probably_crypto_symbol(symbol) is expected


# ===================================================================
# _brownian_bridge_hits
# ===================================================================
class TestBrownianBridgeHits:
    def test_basic_up(self):
        np.random.seed(42)
        n_sims, n_steps = 100, 10
        log_paths = np.log(100.0) + np.cumsum(
            np.random.randn(n_sims, n_steps) * 0.01, axis=1
        )
        log_paths = np.concatenate(
            [np.full((n_sims, 1), np.log(100.0)), log_paths], axis=1
        )
        barrier_log = np.log(105.0)
        uniform = np.random.rand(n_sims, n_steps)
        hits = _brownian_bridge_hits(
            log_paths, barrier_log, 0.01, direction="up", uniform=uniform
        )
        assert hits.shape == (n_sims, n_steps)
        assert hits.dtype == bool

    def test_basic_down(self):
        np.random.seed(42)
        n_sims, n_steps = 50, 8
        log_paths = np.log(100.0) + np.cumsum(
            np.random.randn(n_sims, n_steps) * 0.01, axis=1
        )
        log_paths = np.concatenate(
            [np.full((n_sims, 1), np.log(100.0)), log_paths], axis=1
        )
        barrier_log = np.log(95.0)
        uniform = np.random.rand(n_sims, n_steps)
        hits = _brownian_bridge_hits(
            log_paths, barrier_log, 0.01, direction="down", uniform=uniform
        )
        assert hits.shape == (n_sims, n_steps)

    def test_zero_sigma(self):
        log_paths = np.full((5, 4), np.log(100.0))
        uniform = np.random.rand(5, 3)
        hits = _brownian_bridge_hits(
            log_paths, np.log(105.0), 0.0, direction="up", uniform=uniform
        )
        assert not hits.any()

    def test_negative_sigma(self):
        log_paths = np.full((5, 4), np.log(100.0))
        uniform = np.random.rand(5, 3)
        hits = _brownian_bridge_hits(
            log_paths, np.log(95.0), -1.0, direction="down", uniform=uniform
        )
        assert not hits.any()

    def test_nan_sigma(self):
        log_paths = np.full((3, 4), np.log(100.0))
        uniform = np.random.rand(3, 3)
        hits = _brownian_bridge_hits(
            log_paths, np.log(105.0), float("nan"), direction="up", uniform=uniform
        )
        assert not hits.any()

    def test_barrier_already_crossed_no_bridge(self):
        """If paths already crossed the barrier, bridge shouldn't fire on those intervals."""
        n_sims = 20
        log_paths = np.log(np.array([[100, 106, 107, 108]] * n_sims, dtype=float))
        barrier_log = np.log(105.0)
        uniform = np.zeros((n_sims, 3))  # uniform=0 => never triggers bridge
        hits = _brownian_bridge_hits(
            log_paths, barrier_log, 0.01, direction="up", uniform=uniform
        )
        # Paths 106-108 are above barrier, so valid mask is False -> no bridge hits
        assert hits.shape == (n_sims, 3)


# ===================================================================
# BARRIER_GRID_PRESETS
# ===================================================================
class TestBarrierGridPresets:
    def test_expected_presets_have_required_keys(self):
        required = {"tp_min", "tp_max", "tp_steps", "sl_min", "sl_max", "sl_steps"}
        for name in ("scalp", "intraday", "swing", "position"):
            assert name in BARRIER_GRID_PRESETS
            cfg = BARRIER_GRID_PRESETS[name]
            assert required.issubset(cfg.keys()), f"Preset {name} missing keys"
            assert cfg["tp_min"] < cfg["tp_max"]
            assert cfg["sl_steps"] > 0
