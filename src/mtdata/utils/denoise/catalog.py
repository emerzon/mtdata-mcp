"""The filters to choose from: what each does, whether it can do without later bars, and what its settings mean."""

from copy import deepcopy
from typing import Any, Dict, List, NamedTuple, Tuple

from .parameters import COUNT_LIMITS, PARAMETER_CHOICES, count_range

_CUTOFF = "a share of the fastest wave, which lasts 2 bars. 0.1 keeps waves of more than 20 bars"
_ROUNDS = "Most rounds of the calculation."


class Filter(NamedTuple):
    description: str
    settings: Dict[str, Tuple[Any, str]]  # name: (default, meaning)
    causal: bool = True  # False: it needs later bars and knows the future, so nobody gets it without asking.
    library: str = ""

    @property
    def causality(self) -> List[str]:
        return ["causal", "zero_phase"] if self.causal else ["zero_phase"]

    @property
    def defaults(self) -> Dict[str, Any]:
        return {name: deepcopy(default) for name, (default, _meaning) in self.settings.items()}


FILTERS: Dict[str, Filter] = {
    "none": Filter("Leaves the data as they are.", {}),
    "beta": Filter("Robust average: between the mean and the median of a window.", {
        "window": (9, "Number of bars."),
        "beta": (1.3, "2 gives the mean, 1 the median, which ignores spikes."),
        "n_iter": (20, _ROUNDS),
        "eps": (1e-6, "Precision of the calculation, in usual one-bar moves."),
    }),
    "bilateral": Filter("Averages nearby bars with similar prices, so jumps stay sharp.", {
        "sigma_s": (2.0, "Reach in bars."),
        "sigma_r": (2.0, "Reach in usual one-bar moves. Prices further away than two or three times that hardly count."),
        "truncate": (3.0, "The window ends after this many times sigma_s."),
    }),
    "butterworth": Filter("Butterworth filter: keeps slow waves, or a band of waves with two cutoffs.", {
        "cutoff": (0.1, f"Limit as {_CUTOFF}. Two numbers make a band."),
        "order": (4, "Steepness of the limit. Higher separates waves more sharply, but overshoots more after a jump."),
        "btype": ("low", "low keeps slow waves, high fast ones, bandpass those between two cutoffs, bandstop the others."),
        "padlen": (None, "Bars that are added at both ends with zero_phase. The default suits the order."),
    }),
    "ema": Filter("Exponential moving average: newer bars count more.", {
        "span": (10, "Length in bars. After that many bars, 86% of a jump has arrived."),
        "alpha": (None, "Weight of the newest bar, from 0 to 1, instead of span."),
    }),
    "emd": Filter("Empirical mode decomposition: splits a price into waves and leaves out the fastest.", {
        "drop_imfs": ([0], "Waves to leave out, counted from the fastest, which is 0."),
        "keep_imfs": (None, "Waves to keep instead. The trend always stays."),
        "max_imfs": ("auto", "Most waves to split into. auto takes 2 to 10, more for more bars."),
    }, causal=False, library="EMD-signal"),
    "gaussian": Filter("Average around each bar, weighted by a bell curve.", {
        "sigma": (2.0, "Width of the bell in bars."),
        "truncate": (4.0, "The bell ends after this many times sigma."),
        "mode": ("nearest", "How the data go on beyond both ends. nearest repeats the last value."),
    }, causal=False),
    "hampel": Filter("Hampel filter: replaces spikes with the median and leaves all other prices alone.", {
        "window": (7, "Number of bars in the median."),
        "n_sigmas": (5.0, "Distance from the median, in usual one-bar moves, from which a price counts as a spike."),
    }),
    "hp": Filter("Hodrick-Prescott trend: a smooth curve through the price.", {
        "lamb": (100.0, "Smoothness. 100 keeps waves of more than 20 bars, and 16 times as much doubles that."),
    }, causal=False),
    "kalman": Filter("Kalman filter for a price that wanders. It is an ema whose length follows from two variances.", {
        "process_var": (0.01, "How far the true price moves per bar, against measurement_var. 0.01 to 1 is like an ema of 20 bars."),
        "measurement_var": (1.0, "How noisy a single price is. More noise gives a smoother and later result."),
    }),
    "kalman_robust": Filter("Kalman filter that trusts surprising prices less.", {
        "process_var": (0.01, "How far the true price moves per bar, against measurement_var. 0.01 to 1 is like an ema of 20 bars."),
        "measurement_var": (1.0, "How noisy a single price is. More noise gives a smoother and later result."),
        "nu": (4.0, "Trust in surprising prices. The lower, the less they count."),
    }),
    "kama": Filter("Kaufman's adaptive average: fast in a straight move, slow when the price goes nowhere.", {
        "window": (10, "Bars over which it measures how straight the move is."),
        "fast": (2, "Length of the average in a straight move, in bars."),
        "slow": (30, "Length of the average when the price goes nowhere, in bars."),
    }),
    "l1_trend": Filter("L1 trend filter: straight lines with few bends.", {
        "lamb": (100.0, "Strength, for prices in usual one-bar moves. Larger gives longer lines with fewer bends."),
        "n_iter": (1000, "Rounds of the calculation. Fewer are faster and less exact."),
        "rho": ("auto", "Step size of the calculation. It changes the speed, not the aim."),
    }, causal=False),
    "loess": Filter("LOESS: a straight line is fitted around each bar, and nearby bars count more.", {
        "window": (30, "Number of bars in each fit."),
        "it": (0, "Extra rounds in which spikes lose weight."),
        "delta": (0.0, "Results less than this many bars apart are interpolated, which saves time."),
    }, causal=False),
    "lowpass_fft": Filter("Leaves out all waves that are faster than a limit.", {
        "cutoff_ratio": (0.1, f"Limit as {_CUTOFF}."),
    }, causal=False),
    "median": Filter("Rolling median: lone spikes leave no trace.", {
        "window": (7, "Number of bars. Spikes that last less than half of them disappear."),
    }),
    "savgol": Filter("Savitzky-Golay: fits a curve to each window and takes its value.", {
        "window": (11, "Number of bars in each fit."),
        "polyorder": (2, "Shape of the curve: 1 is a straight line, 2 a parabola. Higher follows turns more closely."),
        "mode": ("interp", "Treatment of both ends with zero_phase. interp reads the curve of the last full window."),
    }),
    "sma": Filter("Simple moving average: the mean of a window.", {
        "window": (10, "Number of bars."),
    }),
    "ssa": Filter("Singular spectrum analysis: keeps the strongest patterns of a price.", {
        "window": (10, "Length of the patterns in bars."),
        "components": (2, "Number of patterns to keep, or the share of the movement that they should explain, such as 0.99."),
    }, causal=False),
    "stl": Filter("STL: splits the data into trend, repeating pattern and rest.", {
        "period": (None, "Length of the repeating pattern in bars, such as 24 for the day on H1."),
        "seasonal": (None, "Periods over which the pattern is averaged, an odd number. The default is 7."),
        "trend": (None, "Length of the trend smoother in bars, odd and above the period. The default is about two periods."),
        "low_pass": (None, "Length in bars of the filter between pattern and trend, odd and above the period."),
        "robust": (False, "Give spikes less weight."),
        "component": ("trend", "The part to return. Two are added with a plus, such as trend+seasonal."),
    }, causal=False),
    "supersmoother": Filter("Ehlers' two-pole SuperSmoother.", {
        "period": (10, "Waves of fewer bars than this are damped."),
    }),
    "tv": Filter("Total variation: flat steps with jumps between them.", {
        "weight": (1.5, "Strength in usual one-bar moves. Larger gives fewer and longer steps."),
        "n_iter": (50, _ROUNDS),
        "tol": (1e-4, "The calculation ends when a round changes less than this share."),
    }, causal=False, library="scikit-image"),
    "wavelet": Filter("Wavelet transform: removes small details at every scale.", {
        "wavelet": ("db4", "Form of the wave, a name from PyWavelets such as db4 or sym5."),
        "level": (None, "Number of scales. The default is as many as the data allow."),
        "threshold": ("auto", "Smaller details are removed, in the unit of the data. auto estimates it from the finest details."),
        "mode": ("soft", "soft also shrinks the larger details, hard keeps them as they are."),
    }, causal=False, library="PyWavelets"),
    "wavelet_packet": Filter("Wavelet packets: like wavelet, but fast waves are split further, too.", {
        "wavelet": ("db4", "Form of the wave, a name from PyWavelets such as db4 or sym5."),
        "level": (None, "Number of splits. The default is 3, or fewer if there are few bars."),
        "threshold": ("auto", "Smaller details are removed, in the unit of the data. auto estimates it from the finest details."),
        "mode": ("soft", "soft also shrinks the larger details, hard keeps them as they are."),
        "threshold_scale": ("auto", "Factor for the threshold. auto takes 1.2 to 2, more for noisy data."),
    }, causal=False, library="PyWavelets"),
    "whittaker": Filter("Whittaker smoother: like hp, with a choice of the order.", {
        "lamb": (1000.0, "Smoothness. With order 2, 1000 keeps waves of more than 35 bars, and 16 times as much doubles that."),
        "order": (2, "Shape that stays as it is: 1 a flat line, 2 a straight one, 3 a parabola."),
    }, causal=False),
}
_TYPES = {
    ("butterworth", "cutoff"): "number_or_pair", ("ssa", "components"): "integer_or_fraction",
    ("emd", "keep_imfs"): "array", ("emd", "drop_imfs"): "array",
}


def _definition(method: str, name: str, default: Any, meaning: str) -> Dict[str, Any]:
    """A setting as forms and tools need it: type, default, limits and meaning."""
    counts = count_range(method, name)
    if isinstance(default, bool):
        kind = "boolean"
    elif isinstance(default, str) and default != "auto":
        kind = "string"
    else:
        kind = ("integer" if counts else "number") + ("_or_auto" if default == "auto" else "")
    row = {"name": name, "type": _TYPES.get((method, name), kind), "default": deepcopy(default), "description": meaning}
    if choices := PARAMETER_CHOICES.get((method, name)):
        row["choices"] = list(choices)
    if counts and row["type"] != "integer_or_fraction":
        row["minimum"] = counts[0]
        if (method, name) in COUNT_LIMITS:
            row["maximum"] = counts[1]
    if (method, name) == ("stl", "period"):
        row["required"] = True
    return row


def get_denoise_methods_data() -> Dict[str, Any]:
    """All filters with their settings, for the tools and the Web UI."""
    return {"success": True, "schema_version": 2, "methods": [
        {
            "method": name,
            "available": True,
            "description": filter_.description,
            "requires": filter_.library,
            "params": [_definition(name, setting, *known) for setting, known in filter_.settings.items()],
            "supports": {"causality": filter_.causality},
            "supports_causal": filter_.causal,
            "requires_causality_opt_in": not filter_.causal,
            "defaults": {
                "columns": ["close"], "causality": filter_.causality[0], "keep_original": True, "suffix": "_dn",
                "when": "pre_ti",
            },
        }
        for name, filter_ in FILTERS.items()
    ]}
