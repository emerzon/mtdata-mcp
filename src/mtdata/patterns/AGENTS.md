# patterns/ — Pattern Detection

Candlestick, chart, harmonic and fractal patterns and Elliott waves.

## PUBLIC API

Exported from `__init__.py`:
- `detect_classic_patterns(df, config)` → `ClassicPatternResult`
- `detect_elliott_waves(df, config)` → `ElliottWaveResult`
- `detect_fractal_patterns(df, config)` → `FractalPatternResult`
- `detect_harmonic_patterns(df, config)` → `HarmonicPatternResult`
- Config classes: `ClassicDetectorConfig`, `ElliottWaveConfig`, `FractalDetectorConfig`, `HarmonicDetectorConfig`

## FILE MAP

| File | Lines | Purpose |
|------|-------|---------|
| `__init__.py` | 31 | Public API exports (see above) |
| `classic.py` | 107 | Chart patterns: runs the detectors of `classic_impl/` on the latest bars, or on every bar of the past |
| `elliott.py` | — | Elliott wave counts on the shared swings |
| `candlestick.py` | 115 | Candlestick patterns, as pandas-ta-classic finds them |
| `ensemble.py` | — | One row for a chart pattern that several engines or swing sizes found |
| `fractal.py` | — | Fractal highs and lows, by the rule of MetaTrader's indicator |
| `harmonic.py` | — | Harmonic patterns on the shared swings |
| `common.py` | 112 | Shared pattern types and helpers. The search for turning points, `find_swings`, is in `utils/swings.py` |

### classic_impl/ — Pattern Algorithms

| File | Purpose |
|------|---------|
| `config.py` | Settings and the result of one pattern |
| `utils.py` | `Chart` (bars, swings, distances in ATR), the best line through swings, and how a pattern ends |
| `shapes.py` | Trend lines and what two of them make: channels, rectangles, triangles, wedges, broadenings |
| `reversal.py` | Double and triple tops and bottoms, head-and-shoulders |
| `continuation.py` | Flags and pennants, cups and roundings |
| `__init__.py` | Subpackage init |

## CONVENTIONS

- `classic.py` is the ONLY entry point for classic patterns — never call `classic_impl/` directly.
- Optional dependency `stock-pattern` (manual install; see `docs/SETUP.md` §5) is wired as a classic **engine** in `core/patterns_engines.py` (`engine="stock_pattern"` / `ensemble=true`), not inside `classic.py`.
- Consumed by `core/patterns_use_cases.py` (loads the bars and runs the modes) and `core/patterns_rows.py` (rows of all modes).
- Distances count in the ATR of the newest `WINDOW_BARS` bars, and the tool always shows the detectors that many bars before the first listed one. So a longer look-back lists more patterns and changes none.
- The detectors return shapes only: no score, no bias. Tests showed that they say nothing about the next move.
- Every distance and limit counts in median ATR(14) of the analysed bars, so that it means the same on every symbol and timeframe. The proportions of chart patterns are shares of their own height.
