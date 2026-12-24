from typing import Any, Dict, List, Optional

import numpy as np

from ..common import PatternResultBase
from .config import ClassicDetectorConfig, ClassicPatternResult
from .utils import (
    _apply_breakout_confidence_bonus,
    _boundaries_are_ordered,
    _conf,
    _count_touches,
    _effective_flat_slope,
    _find_recent_breakout,
    _fit_line,
    _fit_line_robust,
    _fit_lines_and_arrays,
    _is_converging,
    _level_close,
    _mask_boundaries_after_apex,
    _result,
    _robust_level_center,
    _tol_abs_from_close,
)


def _fit_line_bounded_shape(
    c: np.ndarray,
    peaks: np.ndarray,
    troughs: np.ndarray,
    cfg: ClassicDetectorConfig,
    *,
    min_points: int,
    high: Optional[np.ndarray] = None,
    low: Optional[np.ndarray] = None,
) -> Optional[Dict[str, Any]]:
    n = c.size
    k = min(int(cfg.max_pattern_pivots), peaks.size, troughs.size)
    if k < min_points:
        return None

    ih = peaks[-k:]
    il = troughs[-k:]
    upper_source = high if bool(cfg.pivot_use_hl) and high is not None else c
    lower_source = low if bool(cfg.pivot_use_hl) and low is not None else c
    sh, bh, r2h, sl, bl, r2l, top, bot = _fit_lines_and_arrays(
        ih,
        il,
        c,
        n,
        cfg,
        upper_source=upper_source,
        lower_source=lower_source,
    )
    start_idx = int(min(ih[0], il[0]))
    last_pivot = int(max(ih[-1], il[-1]))
    if not _boundaries_are_ordered(top, bot, start_idx=start_idx, end_idx=last_pivot):
        return None
    # Ordering was only checked up to the last pivot, but the boundary arrays span
    # the whole series and the breakout scan reads their trailing bars. For a
    # converging shape whose apex lands after the last pivot, those bars are
    # inverted, so blank them rather than test a breakout against crossed lines.
    top, bot, apex_index = _mask_boundaries_after_apex(top, bot, start_idx=start_idx)
    tol_abs = _tol_abs_from_close(c, cfg.same_level_tol_pct)
    touches = _count_touches(
        top,
        bot,
        ih,
        il,
        c,
        tol_abs,
        upper_source=upper_source,
        lower_source=lower_source,
    )
    return {
        "c": c,
        "n": n,
        "k": k,
        "ih": ih,
        "il": il,
        "sh": sh,
        "bh": bh,
        "r2h": r2h,
        "sl": sl,
        "bl": bl,
        "r2l": r2l,
        "top": top,
        "bot": bot,
        "start_index": start_idx,
        "tol_abs": tol_abs,
        "touches": touches,
        "apex_index": apex_index,
    }


def _classify_shape_breakout(
    c: np.ndarray,
    *,
    upper: np.ndarray,
    lower: np.ndarray,
    tol_abs: float,
    confidence: float,
    cfg: ClassicDetectorConfig,
) -> tuple[str, float, Optional[str], Optional[int]]:
    breakout_look = max(
        int(cfg.completion_lookback_bars),
        int(max(1, cfg.breakout_lookahead)),
    )
    direction, index = _find_recent_breakout(
        c,
        upper=upper,
        lower=lower,
        tol_abs=tol_abs,
        tol_pct=float(cfg.same_level_tol_pct),
        lookback_bars=breakout_look,
    )
    if direction is None or index is None:
        return "forming", confidence, direction, index
    return (
        "completed",
        _apply_breakout_confidence_bonus(confidence, cfg),
        direction,
        index,
    )


def _build_line_bounded_pattern_results(
    name: str,
    shape: Dict[str, Any],
    t: np.ndarray,
    cfg: ClassicDetectorConfig,
    *,
    bias: str = "neutral",
) -> List[ClassicPatternResult]:
    conf = _conf(shape["touches"], min(shape["r2h"], shape["r2l"]), 1.0, cfg)
    status, conf, bdir, bidx = _classify_shape_breakout(
        shape["c"],
        upper=shape["top"],
        lower=shape["bot"],
        tol_abs=shape["tol_abs"],
        confidence=conf,
        cfg=cfg,
    )

    end_index = int(max(int(max(shape["ih"][-1], shape["il"][-1])), int(bidx) if bidx is not None else int(max(shape["ih"][-1], shape["il"][-1]))))
    base = _result(
        name,
        status,
        conf,
        int(min(shape["ih"][0], shape["il"][0])),
        end_index,
        t,
        {
            "top_slope": float(shape["sh"]),
            "top_intercept": float(shape["bh"]),
            "bottom_slope": float(shape["sl"]),
            "bottom_intercept": float(shape["bl"]),
            "breakout_direction": bdir,
            "breakout_index": int(bidx) if bidx is not None else None,
            "bias": str(bias),
        },
    )
    return [base]


def _required_rectangle_side_matches(count: int) -> int:
    if count <= 4:
        return count
    return max(count - 1, int(np.ceil(0.8 * count)))

def detect_rectangles(
    c: np.ndarray,
    peaks: np.ndarray,
    troughs: np.ndarray,
    t: np.ndarray,
    cfg: ClassicDetectorConfig,
    high: Optional[np.ndarray] = None,
    low: Optional[np.ndarray] = None,
) -> List[ClassicPatternResult]:
    out: List[ClassicPatternResult] = []
    n = c.size
    k = min(int(cfg.max_pattern_pivots), peaks.size, troughs.size)
    if k < 3:
        return out
        
    upper_source = high if bool(cfg.pivot_use_hl) and high is not None else c
    lower_source = low if bool(cfg.pivot_use_hl) and low is not None else c
    ph = upper_source[peaks[-k:]]; pl = lower_source[troughs[-k:]]
    top = _robust_level_center(ph, cfg)
    bot = _robust_level_center(pl, cfg)
    if top is None or bot is None:
        return out
    top = float(top)
    bot = float(bot)
    if top <= bot:
        return out
        
    high_hits = int(np.sum([_level_close(v, top, cfg.same_level_tol_pct) for v in ph]))
    low_hits = int(np.sum([_level_close(v, bot, cfg.same_level_tol_pct) for v in pl]))
    touches = int(high_hits + low_hits)
    required_high_hits = _required_rectangle_side_matches(int(ph.size))
    required_low_hits = _required_rectangle_side_matches(int(pl.size))
    
    if high_hits >= required_high_hits and low_hits >= required_low_hits and touches >= cfg.min_channel_touches - 1:
        geom_ok = 1.0
        conf = _conf(touches, 1.0, geom_ok, cfg)
        top_line = np.full(n, top, dtype=float)
        bot_line = np.full(n, bot, dtype=float)
        tol_abs = _tol_abs_from_close(c, cfg.same_level_tol_pct)
        status, conf, bdir, bidx = _classify_shape_breakout(
            c,
            upper=top_line,
            lower=bot_line,
            tol_abs=tol_abs,
            confidence=conf,
            cfg=cfg,
        )

        out.append(ClassicPatternResult(
            name="Rectangle",
            status=status,
            confidence=conf,
            start_index=int(min(peaks[-k], troughs[-k])),
            end_index=int(bidx if bidx is not None else max(peaks[-1], troughs[-1])),
            start_time=PatternResultBase.resolve_time(t, int(min(peaks[-k], troughs[-k]))),
            end_time=PatternResultBase.resolve_time(t, int(bidx if bidx is not None else max(peaks[-1], troughs[-1]))),
            details={
                "resistance": top,
                "support": bot,
                "touches": touches,
                "matched_highs": high_hits,
                "matched_lows": low_hits,
                "breakout_direction": bdir,
                "breakout_index": int(bidx) if bidx is not None else None,
                "bias": "bullish" if bdir == "up" else "bearish" if bdir == "down" else "neutral",
            },
        ))
    return out

def detect_triangles(
    c: np.ndarray,
    peaks: np.ndarray,
    troughs: np.ndarray,
    t: np.ndarray,
    cfg: ClassicDetectorConfig,
    high: Optional[np.ndarray] = None,
    low: Optional[np.ndarray] = None,
) -> List[ClassicPatternResult]:
    shape = _fit_line_bounded_shape(
        c, peaks, troughs, cfg, min_points=4, high=high, low=low
    )
    if shape is None or not _is_converging(shape["top"], shape["bot"], shape["k"], shape["n"], cfg):
        return []
    flat = _effective_flat_slope(shape["c"], cfg)
    same_sign = (shape["sh"] > 0 and shape["sl"] > 0) or (shape["sh"] < 0 and shape["sl"] < 0)
    flat_top = abs(shape["sh"]) <= flat
    flat_bottom = abs(shape["sl"]) <= flat
    can_be_flat_triangle = (
        (flat_top and shape["sl"] > flat)
        or (flat_bottom and shape["sh"] < -flat)
    )
    if same_sign and not can_be_flat_triangle:
        return []
    if flat_top and flat_bottom:
        return []
    if shape["touches"] < cfg.min_channel_touches - 1:
        return []

    if abs(shape["sh"]) <= flat and shape["sl"] > flat:
        name = "Ascending Triangle"
    elif abs(shape["sl"]) <= flat and shape["sh"] < -flat:
        name = "Descending Triangle"
    else:
        name = "Symmetrical Triangle"
    bias = "bullish" if name == "Ascending Triangle" else "bearish" if name == "Descending Triangle" else "neutral"
    return _build_line_bounded_pattern_results(name, shape, t, cfg, bias=bias)

def detect_wedges(
    c: np.ndarray,
    peaks: np.ndarray,
    troughs: np.ndarray,
    t: np.ndarray,
    cfg: ClassicDetectorConfig,
    high: Optional[np.ndarray] = None,
    low: Optional[np.ndarray] = None,
) -> List[ClassicPatternResult]:
    shape = _fit_line_bounded_shape(
        c, peaks, troughs, cfg, min_points=4, high=high, low=low
    )
    if shape is None or not _is_converging(shape["top"], shape["bot"], shape["k"], shape["n"], cfg):
        return []
    same_sign = (shape["sh"] > 0 and shape["sl"] > 0) or (shape["sh"] < 0 and shape["sl"] < 0)
    if not same_sign or shape["touches"] < cfg.min_channel_touches - 1:
        return []
    flat = _effective_flat_slope(shape["c"], cfg)
    if abs(shape["sh"]) <= flat and abs(shape["sl"]) <= flat:
        return []

    name = "Rising Wedge" if shape["sh"] > 0 and shape["sl"] > 0 else "Falling Wedge"
    bias = "bearish" if name == "Rising Wedge" else "bullish"
    return _build_line_bounded_pattern_results(name, shape, t, cfg, bias=bias)

def detect_broadening(
    c: np.ndarray,
    peaks: np.ndarray,
    troughs: np.ndarray,
    t: np.ndarray,
    cfg: ClassicDetectorConfig,
    high: Optional[np.ndarray] = None,
    low: Optional[np.ndarray] = None,
) -> List[ClassicPatternResult]:
    out: List[ClassicPatternResult] = []
    n = c.size
    k = min(max(4, int(cfg.max_pattern_pivots)), peaks.size, troughs.size)
    if k < 4:
        return out
        
    ih = peaks[-k:]; il = troughs[-k:]
    upper_source = high if bool(cfg.pivot_use_hl) and high is not None else c
    lower_source = low if bool(cfg.pivot_use_hl) and low is not None else c
    if bool(cfg.use_robust_fit):
        sh, bh, r2h = _fit_line_robust(ih.astype(float), upper_source[ih], cfg)
        sl, bl, r2l = _fit_line_robust(il.astype(float), lower_source[il], cfg)
    else:
        sh, bh, r2h = _fit_line(ih.astype(float), upper_source[ih])
        sl, bl, r2l = _fit_line(il.astype(float), lower_source[il])
    
    flat = _effective_flat_slope(c, cfg)
    diverging = (sh > flat and sl < -flat)
    if diverging:
        x = np.arange(n, dtype=float)
        top = sh * x + bh
        bot = sl * x + bl
        start_idx = int(min(ih[0], il[0]))
        last_pivot = int(max(ih[-1], il[-1]))
        if not _boundaries_are_ordered(top, bot, start_idx=start_idx, end_idx=last_pivot):
            return out
        tol_abs = _tol_abs_from_close(c, cfg.same_level_tol_pct)
        touches = _count_touches(
            top,
            bot,
            ih,
            il,
            c,
            tol_abs,
            upper_source=upper_source,
            lower_source=lower_source,
        )
        conf = _conf(touches, min(r2h, r2l), 1.0, cfg)
        status, conf, bdir, bidx = _classify_shape_breakout(
            c,
            upper=top,
            lower=bot,
            tol_abs=tol_abs,
            confidence=conf,
            cfg=cfg,
        )
            
        out.append(_result(
            "Broadening Formation",
            status,
            conf,
            int(min(ih[0], il[0])),
            int(max(int(max(ih[-1], il[-1])), int(bidx) if bidx is not None else int(max(ih[-1], il[-1])))),
            t,
            {"top_slope": float(sh), "bottom_slope": float(sl),
             "top_intercept": float(bh), "bottom_intercept": float(bl),
             "breakout_direction": bdir,
             "breakout_index": int(bidx) if bidx is not None else None,
             "bias": "bullish" if bdir == "up" else "bearish" if bdir == "down" else "neutral"},
        ))
    return out
