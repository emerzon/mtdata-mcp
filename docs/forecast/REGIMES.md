# Tell calm from volatile markets

**Audience:** User

Some weeks a price hardly moves, and in others it jumps. Such phases are called *regimes*. `regime_detect` tells you how
volatile a market is now compared with the time before, whether its price really trends, and when that changed. Use the
answer to choose the size of a position and the distance of a stop. It does not tell you where the price goes next.

**Dense terms:** [Regime](../GLOSSARY.md#regime) · [Volatility](../GLOSSARY.md#volatility) · [HMM](../GLOSSARY.md#hidden-markov-model-hmm) · [BOCPD](../GLOSSARY.md#change-point-detection-bocpd) · [PELT](../GLOSSARY.md#pelt-change-point-detection) · [GARCH](../GLOSSARY.md#garch-generalized-autoregressive-conditional-heteroskedasticity)

**Related:** [Glossary](../GLOSSARY.md) · [Volatility](VOLATILITY.md) · [Barriers](../BARRIER_FUNCTIONS.md) · [Sample trade](../SAMPLE-TRADE.md) · [Advanced playbook](../SAMPLE-TRADE-ADVANCED.md)

---

## Quick start

Is EURUSD calm or volatile now, and does it trend?

```bash
mtdata-cli regime_detect EURUSD --timeframe H1
```

```
success: true
symbol: EURUSD
timeframe: H1
method: rule_based
current_regime:
  label: calm
  volatility_pct: 0.058
  percentile: 26
  compared_with: "the 500 bars before, at any time of day"
trend:
  direction: none
  move_pct: -0.725
  score: -0.83
  by_chance_pct: 41
  bars: 160
data_as_of: "2026-12-23T07:00:00Z"
source.provider: mt5
```

| Field | Meaning | Here |
|-------|---------|------|
| `label` | `calm`, `normal` or `volatile`: the lowest, middle or highest third of the time before | calm |
| `volatility_pct` | How far the price typically moves in one bar, measured over the last 20 bars, in percent | 0.058%, or about 7 [pips](../GLOSSARY.md#pip) |
| `percentile` | How many percent of the stretches of 20 bars among the 500 bars before (`compared_with`) were calmer | 26 |
| `trend.move_pct` | How far the price went in the last 160 bars, in percent | down 0.7% |
| `trend.score` | That move compared with the typical distance of random steps of the same sizes | 0.8 times as far |
| `trend.by_chance_pct` | How often random steps go at least as far | 41% |
| `trend.direction` | `up` or `down` if the score is 2 or more, which random steps reach in about 5% of the cases | no trend |

So the price fell by 0.7% in a week, but random steps go that far in two of five cases. Nothing here speaks for a trend.

---

## What to do with it

**Choose the size of a position.** Calm and volatile phases tend to last for a while. We looked at 14 markets from M5 to
D1, in earlier and in later years:

| Now | The next 24 bars were volatile | The next 24 bars were calm |
|-----|--------------------------------|----------------------------|
| `volatile` | in 43 to 58% of the cases | in 15 to 27% |
| `calm` | in 11 to 24% | in 46 to 63% |

By chance, each number would be about 33%. In a volatile phase, a stop at the same distance is hit sooner, so trade
smaller and set stops wider. For distances in price, ask [`forecast_volatility_estimate`](VOLATILITY.md). For the odds of
a stop and a target, use the [barrier tools](../BARRIER_FUNCTIONS.md).

**Do not take it as a signal to buy or to sell.** After a trend beyond chance, the next 24 bars went on in its direction
in 52% of 555 cases. That is a coin toss. After a window without a trend, prices did not swing back, either.

**Be careful after a change.** If the volatility has just changed, forecasts and stops that were made before it fit the
market less well.

---

## Since when?

The method `hmm` finds the calm and the volatile phases of the last 500 bars:

```bash
mtdata-cli regime_detect EURUSD --timeframe H1 --method hmm
```

```
current_regime:
  label: calm
  since: "2026-12-22T21:00Z"
  bars: 10
  volatility_pct: 0.0365
  volatility_vs_window: 0.5
  typical_bars: 6
  volatile_probability: 0.32
states_last: true
total_regimes: 32
previous_regimes[3]{start,end,bars,label}:
  "2026-12-18T12:00Z","2026-12-21T16:00Z",29,volatile
  "2026-12-21T17:00Z","2026-12-22T12:00Z",20,calm
  "2026-12-22T13:00Z","2026-12-22T20:00Z",8,volatile
note: Earlier labels were found with all bars of the window. Set end to a past time to see what was said then.
bars_analyzed: 500
```

| Field | Meaning |
|-------|---------|
| `volatility_pct` | How far the price typically moves per bar in this kind of phase |
| `volatility_vs_window` | The same compared with the whole window: 0.5 is half as much |
| `typical_bars` | How long such a phase usually lasts |
| `volatile_probability` | How likely the newest bar belongs to the volatile kind. It moves before the label does |
| `states_last` | `false` means that calm and volatile bars take turns, but form no phases that last. Then the label says little about the next bar |

A new phase becomes the label only after some bars, 4 on H1, so that single bars do not count. Until then, a warning
names the phase that is on its way. `since` is when the label changed, so the phase itself began a few bars earlier.

`no_regimes_found` means that one kind of bars describes the window as well as two.

---

## Did it just change?

`bocpd` looks for the last lasting change of the volatility:

```bash
mtdata-cli regime_detect EURUSD --timeframe H1 --method bocpd
```

```
current_regime:
  label: normal
  since: "2026-12-11T17:00Z"
  bars: 182
  volatility_pct: 0.0675
  percentile: 47
total_regimes: 3
previous_regimes[2]{start,end,bars,label,volatility_pct,percentile}:
  "2026-11-24T11:00Z","2026-12-10T08:00Z",286,normal,0.0637,39
  "2026-12-10T09:00Z","2026-12-11T16:00Z",32,volatile,0.14,99
note: A change to twice or half the volatility shows here 15 to 35 bars after it happened.
bars_analyzed: 500
```

The volatility more than doubled on 10 December and came back a day later. `no_change_found` means that it stayed about
the same in the whole window.

A single extreme bar is not a change. A lasting one shows only after some bars, and a small one later than a large one.
Below H1, returns are compared with what is usual at their time of day, so the start of a session is no change either.
The label and the percentile follow from that, while `volatility_pct` is how far the price really moved.

---

## Look at the past

With `--end`, you get the answer that the tool gave at that time. That is the way to test a method, because it cannot see
what came later:

```bash
mtdata-cli regime_detect EURUSD --timeframe H1 --method hmm --end 2026-08-20T12:00:00Z
```

With `--start`, all bars since then are analysed, and the default method measures the trend over the whole period.

---

## Deeper detail

### Which method?

| Method | Question | Settings in `--params` |
|--------|----------|------------------------|
| `rule_based` | How volatile is it now, and is there a trend? The default. | `window_bars` (160): bars of the trend |
| `hmm` | Which phase is this, since when, and do phases last? | `n_states` (2), `inference` (`filtered`), `maxiter` (80) |
| `gmm` | Do the last few bars together look calm or volatile, whatever came before them? | `n_states` (2) |
| `ms_ar` | Like `hmm`, for returns that also follow the previous one. Its label is nearly always the same | `n_states` (2), `order` (1), `inference`, `maxiter` (100) |
| `clustering` | Which kind of market do the last 20 bars resemble? | `n_states` (2), `window_size` (20), `algorithm` (`kmeans` or `spectral`), `affinity`, `use_pca`, `n_components` (3) |
| `garch` | How volatile is the next bar expected to be? | `p_order` (1), `q_order` (1) |
| `bocpd` | When did the volatility change last? | `hazard_lambda` (250): expected bars between changes |
| `pelt` | The same, judged with all bars at once | `penalty`: higher finds fewer changes. Without it, 3 × ln(bars) |
| `all` | What does each of them say? | those of all methods |

No method clearly knew more about the volatility of the next 24 bars than the last 20 bars did. So the default is a good
choice, and the others are for the questions that it cannot answer.

- `n_states` is a maximum for `hmm` and `gmm`. They use fewer if the bars do not support more. With three states, the
  middle one is called `normal`. Four are called `level_1_of_4` (the calmest) to `level_4_of_4`.
- `algorithm=spectral` takes at most 5,000 bars, because it compares each one with all others.
- `inference=smoothed` lets later bars change the state of earlier ones. Leave it at `filtered` for anything live.
- `garch` has no phases. Its `percentile` compares the volatility after the newest bar with that of all bars.
- `all` shows a table with one row per method. `votes` counts how many of them call the market calm, normal or volatile.
  A method that fails is named in `warnings`, and the others still answer.

### How many bars?

`--lookback` sets the number of bars to analyse. For the default method, these are the bars of the trend, usually 160.
For the others, they are 500 from H1 to H4, 1,000 from H6 to D1, 500 on W1 and MN1, and between 800 (M30) and 3,000 (M1)
on shorter bars, if you do not say otherwise. More are not better everywhere: 1,000 daily bars described the next 50
better than 200 did, but on H1, 1,000 bars did no better than 500. Few brokers have enough monthly bars to find phases
that last, and a warning says so.

`--min-regime-bars` sets after how many bars a new phase counts, for `hmm`, `ms_ar`, `clustering` and `pelt`. `gmm` judges
so many of the last bars together. The default falls from 30 on M1 to 4 on H1 and 2 from H6 on.

### How much detail?

| `--detail` | What you get |
|------------|--------------|
| `summary` | The present regime only |
| `compact` | Also the last three phases or changes. `--max-regimes` sets how many |
| `full` | Also all earlier ones, the states with their average returns, and the settings. `--include-series true` adds a value for every bar |

The average return of a state is mostly chance. Its `t_value` is no proof of a direction, because the states were
formed from the same returns.

### Good to know

- Below H1, the label of the default method also follows the hours of the day: many nights are calm, and the busy hours
  volatile. For the size of a position that is right, because in busy hours a stop is hit sooner. Is this night calmer than
  other nights? Ask [`volatility_term_structure`](../TIME_SERIES_DIAGNOSTICS.md#is-the-market-livelier-than-usual). It
  compares the same 20 bars with a longer history and with what is usual at each hour, so its rank can be quite different.
- With `--denoise`, the answer describes the smoothed prices, whose volatility is lower. `rule_based` refuses filters,
  because a smoothed price looks like a trend even if there is none.
- If a filter fails, the answer is an error, not one for the raw prices. If it changes nothing, a warning says so.
- Volatility is compared within one symbol and timeframe. What is `calm` on one chart can be `volatile` on another.

---

## See also

- [Volatility](VOLATILITY.md): how far a price may move, in numbers
- [Barrier tools](../BARRIER_FUNCTIONS.md): the odds of reaching a target before a stop
- [Backtesting](BACKTESTING.md): how to compare forecasts on history
- [Glossary](../GLOSSARY.md)
