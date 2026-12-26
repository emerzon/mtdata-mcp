"""What regime_detect answers. The measures are in ``analytics``; here they get names, dates and an order."""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np

from ...analytics import volatility_changes as changes
from ...analytics import volatility_phases as phases
from ...analytics.market_state import (
    EARLIER_BARS,
    FEWEST_GARCH_RETURNS,
    FEWEST_RETURNS,
    LEVELS,
    RECENT_BARS,
    Level,
    compare,
    garch_state,
    stretches,
    trend,
    volatility_now,
)
from ...utils.coercion import round_significant
from ...utils.time import _format_time_minimal
from .settings import Refused

logger = logging.getLogger(__name__)

Answer = dict[str, Any]
Settings = Mapping[str, Any]

_NOTE_ON_PHASES = "Earlier labels were found with all bars of the window. Set end to a past time to see what was said then."
_NOTE_ON_MIXED_BARS = (
    "Calm and volatile bars take turns here, but they form no phases that last. The next bar can be of the other kind."
)
_RETURNS_PER_STATE = 10
# With 200 daily bars, phases that last were found in 10% of the windows, with 300 bars of H4 in 13%, and with 1,000 daily
# bars in 88%.
_FEW_RETURNS = 300
# It compares every bar with every other one. 5,000 take ten seconds, and 100,000 would need more memory than a PC has.
_MOST_RETURNS_FOR_SPECTRAL = 5_000
# On simulated markets, a change to twice or half the volatility was found that many bars later.
_BARS_UNTIL_SEEN = {"bocpd": "15 to 35", "pelt": "25 to 45"}
_SUMMARY = ("current_regime", "trend", "votes", "states_last")
_COMPACT = ("current_regime", "trend", "votes", "methods", "states_last", "total_regimes", "previous_regimes", "note")


class Window(NamedTuple):
    """Returns, and when their bars opened. Those before ``first`` only show what is usual."""

    returns: np.ndarray
    times: np.ndarray  # one more than returns, because the first bar has none
    first: int
    seconds: int

    @property
    def analysed(self) -> np.ndarray:
        return self.returns[self.first:]

    def opened(self, place: int) -> str:
        """When the bar of an analysed return opened."""
        return _format_time_minimal(self.times[self.first + 1 + place])


def _need(window: Window, fewest: int, method: str) -> None:
    count = len(window.analysed)
    if count < fewest:
        raise Refused(f"{method} needs at least {fewest + 1} bars; there are {count + 1}.")


def _percent(value: float) -> float:
    return round_significant(100 * float(value), 3)


def _size(returns: np.ndarray) -> float:
    """How far the price typically moves in one of these bars."""
    return math.sqrt(float(np.mean(returns**2)))


def _measures(level: Level) -> Answer:
    return {"volatility_pct": _percent(level.per_bar), "percentile": round(level.percentile)}


def _rule_based(window: Window, settings: Settings) -> Answer:
    """The last 20 bars against the 500 before them, and the trend of the analysed ones."""
    if len(window.returns) < FEWEST_RETURNS:
        raise Refused(f"rule_based needs at least {FEWEST_RETURNS + 1} bars; there are {len(window.returns) + 1}.")
    now = volatility_now(window.returns)
    before = f"the {min(EARLIER_BARS, len(window.returns) - RECENT_BARS)} bars before"
    if window.seconds < 86_400:
        before += ", at any time of day"
    moves = window.analysed[-(settings["window_bars"] or len(window.analysed)):]
    found = trend(moves)
    return {
        "current_regime": {"label": now.name, **_measures(now), "compared_with": before},
        "trend": {
            "direction": found.direction,
            "move_pct": _percent(math.expm1(float(np.sum(moves)))),
            "score": round(found.score, 2),
            "by_chance_pct": round_significant(100 * found.by_chance, 2),
            "bars": len(moves),
        },
    }


def _garch(window: Window, settings: Settings) -> Answer:
    _need(window, FEWEST_GARCH_RETURNS, "garch")
    try:
        state = garch_state(window.analysed, settings["p_order"], settings["q_order"])
    except ImportError as exc:
        raise Refused(
            "garch needs the package arch. Install it with pip install arch.", code="missing_dependency",
        ) from exc
    answer: Answer = {"current_regime": {"label": state.level.name, **_measures(state.level)}}
    if not state.converged:
        answer["warnings"] = [
            "The GARCH fit stopped before it had settled, so this volatility is rough. More bars may help."
        ]
    answer["series"] = {"volatility_pct": [_percent(value) for value in state.path]}
    return answer


def _find_phases(method: str, returns: np.ndarray, own: Settings, wait: int) -> phases.Phases:
    count = own["n_states"]
    if method == "hmm":
        return phases.hidden_markov(returns, count, own["inference"], own["maxiter"])
    if method == "gmm":
        return phases.mixture(returns, count, wait)
    if method == "ms_ar":
        return phases.switching_autoregression(returns, count, own["order"], own["inference"], own["maxiter"])
    if own["algorithm"] == "spectral" and len(returns) > _MOST_RETURNS_FOR_SPECTRAL:
        raise Refused(
            f"algorithm=spectral takes at most {_MOST_RETURNS_FOR_SPECTRAL:,} bars; there are {len(returns):,}.",
            code="invalid_input", remediation="Set a smaller lookback, or leave algorithm out.",
        )
    components = own["n_components"] if own["use_pca"] else None
    return phases.clusters(returns, count, own["window_size"], own["algorithm"], own["affinity"], components)


def _phases(method: str, window: Window, settings: Settings, wait: int) -> Answer:
    _need(window, _RETURNS_PER_STATE * settings["n_states"] + settings.get("window_size", 1) - 1, method)
    returns, warnings = window.analysed, []
    found = _find_phases(method, returns, settings, wait)
    if len(returns) <= _FEW_RETURNS:
        warnings.append(f"{len(returns)} bars are few to find phases that last. With more bars, they are found more often.")
    if not found.settled:
        warnings.append("The fit stopped before it had settled, so these states are rough. A higher maxiter may help.")
    if len(found.sizes) == 1:
        return {
            "current_regime": {"label": "no_regimes_found", "volatility_pct": _percent(found.sizes[0])},
            "note": f"One state describes these {len(returns)} bars as well as several, so the volatility has no phases here.",
            "warnings": warnings,
        }
    if found.typical_bars is not None:
        # A phase that the window does not end is at least as long as the window.
        found = replace(found, typical_bars=np.minimum(found.typical_bars, len(returns)))
    labels = phases.names(len(found.sizes))
    # gmm has judged so many bars together already.
    path, waiting_for, waited = phases.confirmed(found.state, 1 if method == "gmm" else wait)
    if waiting_for is not None:
        warnings.append(
            f"The newest bar looks {labels[waiting_for]}. The label changes after {wait} bars in a row that do not look "
            f"{labels[path[-1]]}, so far {waited}."
        )
    rows = [_stretch(window, first, last, labels[state]) for state, first, last in phases.spells(path)]
    present, total = int(path[-1]), len(rows)
    if present >= 0:
        current = _present_phase(found, present, rows.pop(), _size(returns))
    else:
        current = {"label": "unknown"}
        warnings.append("The newest bars have no features, because the price hardly moved. So their state is unknown.")
    series: Answer = {"state": [labels[rank] if rank >= 0 else None for rank in path.tolist()]}
    if found.likely is not None:
        series["probabilities"] = [
            None if np.isnan(row).any() else [round(value, 4) for value in row.tolist()] for row in found.likely
        ]
    return {
        "current_regime": current,
        **({} if found.lasts is None else {"states_last": found.lasts}),
        "total_regimes": total,
        "previous_regimes": rows,
        "note": _NOTE_ON_MIXED_BARS if found.lasts is False else _NOTE_ON_PHASES,
        "states": [_state(returns[path == rank], label, found, rank) for rank, label in enumerate(labels)],
        "series": series,
        "warnings": warnings,
    }


def _present_phase(found: phases.Phases, state: int, stretch: Answer, usual: float) -> Answer:
    current: Answer = {
        "label": stretch["label"], "since": stretch["start"], "bars": stretch["bars"],
        "volatility_pct": _percent(found.sizes[state]),
        "volatility_vs_window": round(float(found.sizes[state]) / usual, 2),
    }
    if found.typical_bars is not None:
        current["typical_bars"] = round(float(found.typical_bars[state]))
    if found.likely is not None:
        current["volatile_probability"] = round(float(found.likely[-1, -1]), 2)
    return current


def _stretch(window: Window, first: int, last: int, label: str) -> Answer:
    return {"start": window.opened(first), "end": window.opened(last), "bars": last - first + 1, "label": label}


def _state(own: np.ndarray, label: str, found: phases.Phases, rank: int) -> Answer:
    row: Answer = {
        "label": label, "volatility_pct": _percent(found.sizes[rank]),
        "share_pct": round(100 * len(own) / len(found.state), 1),
    }
    if found.typical_bars is not None:
        row["typical_bars"] = round(float(found.typical_bars[rank]), 1)
    spread = float(np.std(own, ddof=1)) if len(own) > 1 else 0.0
    if spread:
        average = float(np.mean(own))
        row.update(average_return_pct=_percent(average), t_value=round(average / spread * math.sqrt(len(own)), 1))
    return row


def _changes(method: str, window: Window, settings: Settings, wait: int) -> Answer:
    _need(window, FEWEST_RETURNS, method)
    evened, shows_sessions = changes.without_hours(window.returns, window.times, window.seconds)
    evened = evened[window.first:]
    if method == "bocpd":
        places = changes.changes_as_they_came(evened, settings["hazard_lambda"])
    else:
        places = changes.changes_in_hindsight(evened, max(2, wait), settings["penalty"])
    usual, rows = stretches(evened), []
    for first, end in zip([0, *places], [*places, len(evened)]):
        level = compare(_size(evened[first:end]), usual)
        rows.append({
            **_stretch(window, first, end - 1, level.name), "volatility_pct": _percent(_size(window.analysed[first:end])),
            "percentile": round(level.percentile),
        })
    latest = rows.pop()
    answer: Answer = {"current_regime": {"label": "no_change_found", "volatility_pct": latest["volatility_pct"]}}
    if places:
        since = {"label": latest.pop("label"), "since": latest.pop("start")}
        del latest["end"]
        answer = {"current_regime": {**since, **latest}, "total_regimes": len(rows) + 1, "previous_regimes": rows}
    answer["note"] = f"A change to twice or half the volatility shows here {_BARS_UNTIL_SEEN[method]} bars after it happened."
    if shows_sessions:
        answer["warnings"] = [
            "With less than a week of bars, the usual volatility of each hour is unknown. So these changes may only be the "
            "beginning or the end of a session."
        ]
    return answer


def _describe_one(method: str, window: Window, settings: Settings, wait: int) -> Answer:
    try:
        if method == "rule_based":
            return _rule_based(window, settings)
        if method == "garch":
            return _garch(window, settings)
        if method in ("bocpd", "pelt"):
            return _changes(method, window, settings, wait)
        return _phases(method, window, settings, wait)
    except Refused:
        raise
    except (ArithmeticError, ImportError, LookupError, RuntimeError, ValueError) as exc:
        logger.info("regime_detect: %s failed", method, exc_info=True)
        raise Refused(f"{method} cannot be fitted to these bars: {exc}", code="regime_invalid_fit") from exc


def describe(window: Window, methods: Mapping[str, Settings], wait: int) -> Answer:
    """The full answer of the one method that was asked for, or of all of them side by side."""
    if len(methods) == 1:
        ((method, settings),) = methods.items()
        return _describe_one(method, window, settings, wait)
    rows, details, warnings, notices = [], {}, [], {}
    for method, settings in methods.items():
        try:
            details[method] = _describe_one(method, window, settings, wait)
        except Refused as exc:
            warnings.append(str(exc))
            continue
        now = details[method]["current_regime"]
        rows.append({"method": method, **{key: now.get(key) for key in ("label", "since", "volatility_pct")}})
        for text in details[method].pop("warnings", []):
            notices.setdefault(text, []).append(method)
    if not rows:
        raise Refused(f"No method has an answer. {' '.join(warnings)}")
    counts = Counter(row["label"] for row in rows)
    warnings += [f"{', '.join(names)}: {text}" for text, names in notices.items()]
    return {"votes": {name: counts[name] for name in LEVELS}, "methods": rows, "details": details, "warnings": warnings}


def shorten(answer: Answer, detail: str, rows: int, window: Window | None = None) -> Answer:
    """Leave out what the requested detail does not include. With a ``window``, the full answer has a value per bar."""
    if detail == "full":
        found = list(answer.get("details", {}).values()) or [answer]
        for one in found:
            series = one.pop("series", None)
            if window and series:
                times = [window.opened(place) for place in range(len(window.analysed))]
                one["series"] = {"times": times, **series}
        return answer
    kept = {key: answer[key] for key in (_SUMMARY if detail == "summary" else _COMPACT) if key in answer}
    if "previous_regimes" in kept:
        kept["previous_regimes"] = kept["previous_regimes"][-rows:]
    return kept
