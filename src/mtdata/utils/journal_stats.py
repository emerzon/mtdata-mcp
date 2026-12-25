"""What the results of closed positions show, and whether luck alone would show the same."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

Range = Tuple[float, float]

# A strategy that wins often looks good until its first large losses, and one that lives from rare large profits looks
# bad until the first of them. Without any edge, 30 positions with 94% winners were taken for skill in 16% of 20,000
# simulated samples, and with 6% winners for more than bad luck in 15%. With at least five of each kind, no win rate
# from 6 to 94% and no sample of 30 to 300 positions gave more than 5.1%.
LEAST_OF_EACH = 5


def describe_results(results: Sequence[float]) -> Dict[str, Any]:
    """Count wins and losses. The ranges hold the true win rate and the true average in about 95 of 100 cases."""
    count, total = len(results), math.fsum(results)
    wins: List[float] = [result for result in results if result > 0]
    losses: List[float] = [result for result in results if result < 0]
    return {
        "wins": len(wins),
        "losses": len(losses),
        "flats": count - len(wins) - len(losses),
        "win_rate": len(wins) / count if count else None,
        "win_rate_range": _win_rate_range(len(wins), count),
        "expectancy": total / count if count else None,
        "expectancy_range": _average_range(results),
        "avg_win": math.fsum(wins) / len(wins) if wins else None,
        "avg_loss": -math.fsum(losses) / len(losses) if losses else None,
        "best": max(results, default=None),
        "worst": min(results, default=None),
    }


def _win_rate_range(wins: int, count: int) -> Optional[Range]:
    if not count:
        return None
    from scipy.stats import binomtest

    low, high = binomtest(wins, count).proportion_ci(0.95, method="wilson")
    return float(low), float(high)


def _average_range(results: Sequence[float]) -> Optional[Range]:
    """Student's interval. None if there are too few losses or profits to see how large they get."""
    if min(sum(result < 0 for result in results), sum(result > 0 for result in results)) < LEAST_OF_EACH:
        return None
    from scipy.stats import ttest_1samp

    low, high = ttest_1samp(results, 0.0).confidence_interval(0.95)
    return float(low), float(high)


def judge_results(results: Sequence[float], *, recommended: int) -> str:
    """Say in one or two sentences whether luck alone explains the average result."""
    count = len(results)
    if not count:
        return "No position was closed, so there is nothing to judge."
    reach = _average_range(results)
    if reach is None:
        lost, won = sum(result < 0 for result in results), sum(result > 0 for result in results)
        few, did, kind = (lost, "lost", "losses") if lost <= won else (won, "made", "profits")
        text = (
            f"{f'Only {few}' if few else 'None'} of {count} position(s) {did} money. That is too few to tell how large {kind} "
            "get, so nothing can be judged yet."
        )
    elif reach[0] <= 0 <= reach[1]:
        text = "This result is within what luck alone produces."
    else:
        text = f"Luck alone seldom produces such a {'profit' if reach[0] > 0 else 'loss'}, in about 1 of 20 cases at most."
    return f"{text} {recommended} or more closed positions tell more than these {count}." if count < recommended else text


def chance_of_a_lucky_group(groups: int) -> float:
    """How often at least one of several groups lies outside of its range by luck alone."""
    return 1.0 - 0.95 ** groups
