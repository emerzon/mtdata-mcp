"""Fewer rows, longer bars or a text: does the short form still show what the long one did?"""

from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from mtdata.shared.constants import TIMEFRAME_SECONDS
from mtdata.utils import simplify
from mtdata.utils.simplify import (
    choose_rows,
    choose_shared_rows,
    complete_simplify_spec,
    simplify_rows,
)
from mtdata.utils.time import timeframe_bar_open_epoch

METHODS = ("lttb", "rdp", "pla", "apca")
MONDAY = pd.Timestamp("2026-06-08", tz="UTC").timestamp()


def candles(closes, *, seconds=3600, start=MONDAY):
    closes = np.asarray(closes, dtype=float)
    opens = np.r_[closes[:1], closes[:-1]]
    return pd.DataFrame({
        "time": "", "__epoch": start + seconds * np.arange(len(closes)), "open": opens,
        "high": np.maximum(opens, closes), "low": np.minimum(opens, closes), "close": closes, "tick_volume": 10,
    })


def walk(seed, count=500, move=1e-3):
    return 100 * np.exp(np.random.default_rng(seed).normal(0, move, count).cumsum())


def short(df, **simplify):
    return simplify_rows(df, complete_simplify_spec(simplify, len(df)), bar_seconds=3600)


@pytest.mark.parametrize("mode", ["select", "approximate"])
@pytest.mark.parametrize("method", METHODS)
def test_points_and_ratio_mean_the_same_for_every_method(method, mode):
    """pla and apca knew no ratio and took lttb without saying so."""
    df = candles(walk(1))
    by_points, found = short(df, mode=mode, method=method, points=50)
    by_ratio, same = short(df, mode=mode, method=method, ratio=0.1)
    assert found["method"] == same["method"] == method and len(by_points) == found["points"] == 50
    pd.testing.assert_frame_equal(by_points, by_ratio)
    if mode == "select":
        assert by_points["__epoch"].is_monotonic_increasing and by_points["__epoch"].is_unique
        assert by_points.iloc[[0, -1]].to_dict("records") == df.iloc[[0, -1]].to_dict("records")


@pytest.mark.parametrize("mode", ["select", "approximate", "resample"])
def test_enough_points_for_all_rows_change_nothing(mode):
    df = candles(walk(2, 50))
    same, found = short(df, mode=mode)
    assert same is df and found is None


def test_pla_finds_the_corners_of_straight_lines():
    """Its lines had to pass through zero, so it fitted levels and returned the rows 0, 30, 130, 170 and 199."""
    bars = np.arange(200)
    closes = np.interp(bars, [0, 50, 90, 150, 199], [1.0, 1.05, 1.02, 1.06, 1.03])
    rows, found = choose_rows(MONDAY + 3600 * bars, closes, {"method": "pla", "segments": 4})
    np.testing.assert_allclose(rows, [0, 50, 90, 150, 199], atol=1)
    assert found["observed_max_error"] < 0.002  # It was 0.028.


def test_ticks_of_one_moment_have_a_shape_as_well():
    """Their times are no line, so the division by its length failed."""
    with np.errstate(all="raise"):
        rows, _found = choose_rows(np.full(9, 5.0), np.arange(9.0) % 4, {"method": "pla", "points": 4})
    assert rows[0] == 0 and rows[-1] == 8 and len(rows) == 4


@pytest.mark.parametrize("method", ["pla", "apca"])
def test_lines_and_levels_fit_a_long_history_in_a_moment(monkeypatch, method):
    """100,000 candles took more than a minute, because every one of them could start a new part."""
    places = []
    search = simplify.rpt.BottomUp
    monkeypatch.setattr(simplify.rpt, "BottomUp", lambda **settings: places.append(settings["jump"]) or search(**settings))
    df = candles(walk(13, 20_000, 1e-4))
    rows, found = choose_rows(df["__epoch"], df["close"], {"method": method, "points": 60})
    assert len(rows) == 60 and len(df) // places[0] <= 2_000
    random_rows = np.linspace(0, len(df) - 1, 60).astype(int)
    assert found["observed_max_error"] < _errors(df, random_rows, levels=method == "apca").max()


def _errors(df, rows, *, levels=False):
    x, y = df["__epoch"].to_numpy(), df["close"].to_numpy()
    if levels:
        return np.abs(y - pd.Series(y).groupby(np.searchsorted(rows, np.arange(len(y)), side="right")).transform("mean"))
    return np.abs(y - np.interp(x, x[rows], y[rows]))


@pytest.mark.parametrize(("method", "setting"), [("rdp", "epsilon"), ("pla", "max_error"), ("apca", "max_error")])
def test_no_close_is_further_away_than_allowed(method, setting):
    df, counts = candles(walk(3)), []
    for allowed in (0.05, 0.2, 0.8):
        rows, found = choose_rows(df["__epoch"], df["close"], {"method": method, setting: allowed})
        largest = _errors(df, rows, levels=method == "apca").max()
        assert largest <= allowed * (1 + 1e-9) and found[setting] == allowed
        assert found["observed_max_error"] == pytest.approx(largest, rel=0.01)
        counts.append(len(rows))
    assert counts[0] > counts[1] > counts[2] >= 2


def test_rdp_keeps_the_corners_that_matter_most():
    df = candles(walk(4))
    errors = {
        method: np.mean(_errors(df, choose_rows(df["__epoch"], df["close"], {"method": method, "points": 40})[0]))
        for method in ("rdp", "lttb")
    }
    assert errors["rdp"] < errors["lttb"]


@pytest.mark.parametrize("method", ["lttb", "rdp"])
def test_a_spike_is_kept(method):
    closes = np.full(300, 100.0) + 1e-6 * np.arange(300)
    closes[137] = 105
    assert 137 in choose_rows(np.arange(300), closes, {"method": method, "points": 10})[0]


def test_the_distance_to_a_line_depends_on_the_times():
    """The third row lies on the line in time, but not by its place."""
    assert choose_rows([0, 1, 10, 11], [0, 1, 10, 11], {"method": "rdp", "epsilon": 0.1})[0] == [0, 3]
    assert choose_rows([0, 1, 2, 11], [0, 1, 10, 11], {"method": "rdp", "epsilon": 0.1})[0] == [0, 1, 2, 3]


def test_every_column_gets_its_share_of_the_rows():
    flat = np.full(400, 1.0) + 1e-9 * np.arange(400)
    bid, volume = flat.copy(), np.zeros(400)
    bid[100], volume[300] = 1.2, 50
    rows = choose_shared_rows(np.arange(400), {"bid": bid, "ask": flat, "volume": volume}, {"method": "lttb", "points": 30})
    assert {0, 100, 300, 399} <= set(rows) and len(rows) == 30


def test_merged_rows_are_longer_candles():
    df = candles([10, 11, 13, 12, 9, 9.5, 9, 8]).assign(rsi_14=[None, 1, 2, 3, 4, 5, 6, 7])
    merged, found = short(df, mode="resample", bucket_seconds=4 * 3600)
    assert merged[["open", "high", "low", "close", "tick_volume", "rsi_14"]].to_numpy().tolist() == [
        [10, 13, 10, 12, 40, 3], [12, 12, 8, 8, 40, 7],
    ]
    assert found["partial_rows"] == [] and "timeframe=H4" in found["note"]
    averaged, found = short(df, mode="approximate", method="apca", segments=2)
    assert found["segment_mean_columns"] == ["rsi_14"]
    assert averaged["tick_volume"].sum() == 80 and averaged["high"].max() == 13 and averaged["low"].min() == 8
    assert averaged["rsi_14"].iloc[0] == 2


@pytest.fixture
def broker_clock(monkeypatch):
    zone = ZoneInfo("Europe/Athens")
    monkeypatch.setattr("mtdata.utils.simplify._broker_calendar_timezone", lambda _at: zone)
    monkeypatch.setattr("mtdata.utils.time._broker_calendar_timezone", lambda _at: zone)


@pytest.mark.parametrize("name", ["H2", "H4", "H8", "D1", "W1"])
@pytest.mark.parametrize("cut", [0, 1, 2, 3])
def test_merged_rows_start_with_the_candles_of_the_broker(broker_clock, name, cut):
    """They counted from the first row, so with most limits no row matched a candle of that length."""
    df = candles(walk(5, 24 * 60), start=pd.Timestamp("2026-03-02", tz="UTC").timestamp()).iloc[cut:]  # with a clock change
    seconds = {"H2": 7200, "H4": 14_400, "H8": 28_800, "D1": 86_400, "W1": 604_800}[name]
    merged, _ = short(df, mode="resample", bucket_seconds=seconds)
    expected = df.groupby([timeframe_bar_open_epoch(epoch, name) for epoch in df["__epoch"]]).agg({
        "open": "first", "high": "max", "low": "min", "close": "last", "tick_volume": "sum",
    })
    assert merged["__epoch"].tolist() == expected.index.tolist()
    np.testing.assert_allclose(merged[list(expected)], expected)


def test_only_rows_without_all_their_bars_count_as_partial(broker_clock):
    whole = candles(walk(6, 24 * 20), start=pd.Timestamp("2026-06-07T21:00Z").timestamp())  # midnight in Athens
    for first, last, partial in ((0, 0, []), (1, 0, ["first"]), (0, 1, ["last"]), (3, 2, ["first", "last"]), (4, 4, [])):
        _, found = short(whole.iloc[first:len(whole) - last], mode="resample", bucket_seconds=14_400)
        assert found["partial_rows"] == partial
    # A stock trades for some hours only. Its first candle of a day is late every day.
    hours = pd.to_datetime(whole["__epoch"], unit="s", utc=True).dt.hour
    stock = whole[hours.between(14, 20)]
    assert short(stock, mode="resample", bucket_seconds=86_400)[1]["partial_rows"] == []
    assert short(stock.iloc[1:-1], mode="resample", bucket_seconds=86_400)[1]["partial_rows"] == ["first", "last"]


def test_a_number_of_points_becomes_a_usual_length():
    df = candles(walk(7, 24 * 60))
    lengths = {points: short(df, mode="resample", points=points) for points in (700, 400, 100, 40, 12)}
    assert {points: found["bucket_seconds"] / 3600 for points, (_, found) in lengths.items()} == {
        700: 3, 400: 4, 100: 24, 40: 48, 12: 168,
    }
    assert all(len(merged) <= points for points, (merged, _) in lengths.items())


def test_many_years_fit_into_a_few_rows():
    """The longest period had 364 days, so 500 weeks came back as 10 rows where 2 were asked for."""
    weeks = candles(walk(7), seconds=604_800, start=pd.Timestamp("2016-01-03", tz="UTC").timestamp())
    for points in (2, 3, 6):
        merged, _ = simplify_rows(weeks, {"mode": "resample", "points": points}, bar_seconds=604_800)
        assert 1 <= len(merged) <= points and merged["tick_volume"].sum() == weeks["tick_volume"].sum()


def test_a_length_that_does_not_fit_the_bars_is_refused():
    with pytest.raises(ValueError, match="bucket_seconds=5400 does not fit bars of 3600 seconds. Use a multiple of 3600"):
        short(candles(walk(8)), mode="resample", bucket_seconds=5400)
    months = candles(walk(8, 24), seconds=30 * 86_400)
    with pytest.raises(ValueError, match="cannot merge months, which differ in length. Use select or approximate"):
        simplify_rows(months, {"mode": "resample", "bucket_seconds": 7_776_000}, bar_seconds=TIMEFRAME_SECONDS["MN1"])


@pytest.mark.parametrize(("closes", "rows"), [
    ([100, 105, 110, 109.8], [0, 2, 3]), ([100, 99.6, 105, 110, 104, 100, 100.4], [0, 1, 3, 5, 6]),
    ([100, 99.6, 105, 110, 104, 98, 98.4], [0, 1, 3, 5, 6]),
])
def test_the_first_and_the_last_swing_are_kept(closes, rows):
    """The way up to 110 ended at 109.8, because the reversal was smaller than the threshold."""
    df = candles(closes)
    kept, found = short(df, mode="segment", threshold_pct=0.5, value_col="close")
    assert kept["close"].tolist() == [closes[row] for row in rows] and found["threshold_pct"] == 0.5


@pytest.mark.parametrize("seed", range(5))
def test_segments_are_swings_of_so_many_percent(seed):
    """0.5 meant 50 percent, although the description said percent."""
    df = candles(walk(seed, 400, 2e-3))
    kept, _ = short(df, mode="segment", threshold_pct=1)
    assert kept["high"].max() == df["high"].max() and kept["low"].min() == df["low"].min()
    inner = kept["close"].to_numpy()[2:-2]
    assert len(inner) > 3 and np.abs(np.diff(inner) / inner[:-1]).min() > 0.005
    fewer, _ = short(df, mode="segment", threshold_pct=4)
    assert 2 <= len(fewer) < len(kept)


def test_the_usual_swing_depends_on_the_market():
    """A fixed 0.5% gave 2 rows of 500 on EURUSD M1 and 198 on BTCUSD D1."""
    results = [short(candles(walk(9, 500, move)), mode="segment") for move in (1e-4, 1e-3, 1e-2)]
    sizes = [len(kept) for kept, _ in results]
    assert 15 < min(sizes) and max(sizes) - min(sizes) <= 2
    thresholds = [found["threshold_pct"] for _, found in results]
    assert thresholds[1] == pytest.approx(10 * thresholds[0], rel=0.05) and thresholds[2] > 5 * thresholds[1]


def test_a_few_candles_have_no_usual_swing_to_name():
    """The answer spoke of a threshold of 0%."""
    kept, found = short(candles([100, 101, 103, 102, 99, 100]), mode="segment")
    assert "threshold_pct" not in found
    assert kept["high"].max() == 103 and kept["low"].min() == 99 and len(kept) == 4


@pytest.mark.parametrize("scale", [None, 0.02, 0.5])
def test_an_encoded_column_can_be_decoded(scale):
    """The step and the first value were missing, and each change was rounded alone, so the errors added up."""
    closes = np.round(walk(10), 2)
    text, found = short(candles(closes), mode="encode", **({"scale": scale} if scale else {}))
    steps = np.array(text["encoding"][0].split(","), dtype=int)
    decoded = found["start"] + found["scale"] * steps.cumsum()
    assert len(steps) == len(closes) and np.abs(decoded - closes).max() <= found["scale"] / 2 * (1 + 1e-9)
    assert found["value_col"] == "close" and (scale is None or found["scale"] == scale)


def test_encoded_texts():
    df = candles([1.1, 1.1001, 1.1002, 1.1002, 1.1001])
    assert short(df, mode="encode")[0]["encoding"][0] == "0,1,1,0,-1"
    assert short(df, mode="encode", as_chars=True, zero_char="=")[0]["encoding"][0] == "=++=-"
    assert short(df, mode="encode", schema="envelope")[0]["encoding"][0] == "start=1.1|end=1.1001|min=1.1|max=1.1002"
    assert short(candles([2, 2, 2]), mode="encode")[0]["encoding"][0] == "0,0,0"


def test_letters_say_where_the_price_was():
    ramp = np.linspace(-2, 2, 80)
    text, found = short(candles(500 + 100 * ramp), mode="symbolic")
    assert text["symbolic"][0] == short(candles(9 + ramp), mode="symbolic")[0]["symbolic"][0]  # the same shape
    assert len(text["symbolic"][0]) == found["paa"] == 8 and list(text["symbolic"][0]) == sorted(text["symbolic"][0])
    text, found = short(candles(500 + 100 * ramp), mode="symbolic", paa=4, alphabet="_-^")
    assert (text["symbolic"][0], found["alphabet"]) == ("__^^", "_-^")
    assert set(short(candles([3] * 9), mode="symbolic", alphabet="ab")[0]["symbolic"][0]) == {"b"}


def test_columns_that_are_missing_or_have_gaps_are_refused():
    df = candles(walk(11)).assign(rsi_14=[None, *np.linspace(1, 99, 499)], change=np.linspace(-1, 1, 500))
    for mode in ("encode", "symbolic", "segment"):
        with pytest.raises(ValueError, match="there is no column 'rsi'. Available: open, high, .*, rsi_14, change"):
            short(df, mode=mode, value_col="rsi")
        with pytest.raises(ValueError, match="rsi_14 has no value on 1 of 500 rows"):
            short(df, mode=mode, value_col="rsi_14")
    with pytest.raises(ValueError, match="measures percent, so change has to be above zero"):
        short(df, mode="segment", value_col="change")
    found = short(df.assign(change=df["change"] / 3 + 50), mode="encode", value_col="change")[1]
    assert (found["value_col"], found["start"]) == ("change", 49.66666667)


def test_gaps_in_a_column_do_not_stop_the_choice_of_rows():
    values = walk(12)
    values[[0, 40, 41, 499]] = np.nan
    for method in METHODS:
        rows, found = choose_rows(np.arange(500), values, {"method": method, "points": 20})
        assert len(rows) == 20 and np.isfinite(found["observed_max_error"])
