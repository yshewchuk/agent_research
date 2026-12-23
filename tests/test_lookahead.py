"""The look-ahead test: planted signals are caught, sound ones pass."""
import math

import numpy as np
import pytest

from engine.evaluation import _holdout_changes, _signal_values
from engine.lookahead import (choose_cutoffs, equal_bands, registration_bands, run_lookahead_test, same_values,
                              test_bands)
from engine.runner import JobData, Limits, Runner, RunnerConfig
from engine.sandbox import lockdown
from tests.synth import two_fund_market

SUPPORT = lockdown.support()
needs_sandbox = pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))
pytestmark = pytest.mark.heavy

BARS = 120


@pytest.fixture
def runner(tmp_path):
    return Runner(RunnerConfig(jobs_dir=tmp_path / "jobs", limits=Limits(wall_seconds=30)))


@pytest.fixture(scope="module")
def data():
    return JobData.from_frames(*two_fund_market(BARS, calendar=False), "disguised")


def test_cutoffs_are_one_per_band_of_the_history_plus_the_second_to_last_bar():
    bands = [(0.10, 0.25), (0.25, 0.45), (0.45, 0.65), (0.65, 0.85), (0.85, 0.98)]
    assert test_bands() == (0.10, 0.25, 0.45, 0.65, 0.85, 0.98) == test_bands(5)
    for bars in (57, 120, 2014):
        for seed in range(25):
            cuts = choose_cutoffs(bars, seed)
            assert cuts == sorted(set(cuts)) and cuts[-1] == bars - 2 and cuts == choose_cutoffs(bars, seed)
            kept = [c + 1 for c in cuts]
            for low, high in bands:                       # every band of the history holds a cut-off
                assert any(math.ceil(low * bars) <= k <= math.floor(high * bars) for k in kept), (bars, seed, cuts)
            assert 5 <= len(cuts) <= 6 and all(1 <= k <= bars - 1 for k in kept)
    assert len({tuple(choose_cutoffs(2014, s)) for s in range(25)}) == 25      # the seed moves them

    # the denser set used at registration: sixteen equal bands between 5% and 99%
    edges = registration_bands()
    assert len(edges) == 17 and edges[0] == 0.05 and edges[-1] == pytest.approx(0.99)
    assert all(b - a == pytest.approx(0.94 / 16) for a, b in zip(edges, edges[1:]))
    for seed in range(25):
        cuts = choose_cutoffs(2014, seed, edges)
        assert len(cuts) == 17 and cuts[-1] == 2012
        for low, high in zip(edges, edges[1:]):
            assert any(math.ceil(low * 2014) <= c + 1 <= math.floor(high * 2014) for c in cuts)
    # another number of bands for test_signal divides 10% to 98% equally
    assert test_bands(4) == pytest.approx((0.10, 0.32, 0.54, 0.76, 0.98)) and len(test_bands(9)) == 10
    for bad in (0, -1, 2.5, True, "5"):
        with pytest.raises(ValueError):
            equal_bands(bad, 0.1, 0.9)


def test_short_histories_get_fewer_cutoffs_and_one_bar_gets_none():
    assert choose_cutoffs(2, 0) == [0]                     # keep one bar, withhold one
    assert choose_cutoffs(3, 0) == [0, 1]
    assert choose_cutoffs(5, 0) == [0, 1, 2, 3]
    for bars in range(2, 40):
        for seed in range(5):
            for edges in (test_bands(), registration_bands()):
                cuts = choose_cutoffs(bars, seed, edges)
                assert cuts and cuts[-1] == bars - 2 and all(0 <= c <= bars - 2 for c in cuts)
    with pytest.raises(ValueError, match="at least 2 bars"):
        choose_cutoffs(1, 0)


@needs_sandbox
def test_holdout_cuts_keep_the_history_for_long_averages_and_gaps(runner, data):
    codes = {"smooth": """def signal(data):
    price = data.series("AAA")
    average = price.rolling(75).mean()
    return average.where(np.arange(len(price)) % 7 != 0)
"""}
    values = _signal_values(runner, codes, data, "full")
    assert np.isnan(values["smooth"][77]) and np.isfinite(values["smooth"][78])
    assert _holdout_changes(runner, codes, data, "cut", {}, values, [60, 77, 78, 118]) == {}


def test_values_compare_within_relative_tolerance_and_nan_equals_nan():
    a = np.array([1.0, np.nan, 1e6, 0.0, np.inf, 5.0])
    assert same_values(a, np.array([1.0 + 5e-10, np.nan, 1e6 + 5e-4, 0.0, np.inf, 5.0])).all()
    assert not same_values(a, np.array([1.0 + 5e-9, np.nan, 1e6, 0.0, np.inf, 5.0]))[0]
    assert not same_values(np.array([np.nan]), np.array([0.0]))[0]
    assert not same_values(np.array([0.0]), np.array([1e-12]))[0]


SOUND = {
    "rolling z-score": "def signal(data):\n    return ta.zscore(data.series('AAA'), 20)\n",
    "ratio and averages": ("def signal(data):\n    r = data.series('AAA') / data.series('BBB')\n"
                           "    return ta.ema(r, 10) / ta.sma(r, 30) - 1\n"),
    "expanding statistics": ("def signal(data):\n    s = ta.log_return(data.series('AAA'))\n"
                             "    return (s - s.expanding().mean()) / s.expanding().std()\n"),
    "seeded randomness": ("def signal(data):\n    rng = np.random.default_rng(7)\n"
                          "    noise = pd.Series(rng.normal(size=5000)[:len(data.days)], index=data.days)\n"
                          "    return ta.rsi(data.series('BBB'), 14) + 0 * noise\n"),
    "bar by bar with price()": ("def signal(data):\n    s = data.series('AAA')\n"
                                "    return s / s.shift(5) - 1 + 0 * data.price('AAA', back=3)\n"),
}

PLANTED = {
    "next day's close": "def signal(data):\n    s = data.series('AAA')\n    return s.shift(-1) / s - 1\n",
    "whole-sample standardising": "def signal(data):\n    s = data.series('AAA')\n    return (s - s.mean()) / s.std()\n",
    "next bar by position": ("def signal(data):\n    s = data.series('AAA')\n    v = s.to_numpy()\n"
                             "    out = [v[min(i + 1, len(v) - 1)] / v[i] for i in range(len(v))]\n"
                             "    return pd.Series(out, index=s.index)\n"),
    "non-deterministic": ("def signal(data):\n    s = data.series('AAA')\n"
                          "    return s + pd.Series(np.random.default_rng().normal(size=len(s)), index=s.index)\n"),
    "centred window": "def signal(data):\n    return data.series('AAA').rolling(5, center=True).mean()\n",
    "whole-sample rank": "def signal(data):\n    return data.series('AAA').rank(pct=True)\n",
    "depends on the amount of data": "def signal(data):\n    return data.series('AAA') * 0 + len(data.days)\n",
    # the first 36 bars (30% of the history) use the next bar; the rest is sound
    "next bar, early history only": ("def signal(data):\n    c = data.series('AAA')\n    r = c.pct_change()\n"
                                     "    out = r.copy()\n    n = 36\n    out.iloc[:n] = r.shift(-1).iloc[:n]\n"
                                     "    return out\n"),
    # parameters fitted on a leading window (the first 40% of the bars), then applied to every bar
    "fitted on the first 40%": ("def signal(data):\n    s = data.series('AAA')\n    fit = s.iloc[:48]\n"
                                "    return (s - fit.mean()) / fit.std()\n"),
    "fitted on a leading share": ("def signal(data):\n    s = data.series('AAA')\n    fit = s.iloc[:int(0.4 * len(s))]\n"
                                  "    return (s - fit.mean()) / fit.std()\n"),
    # the same output for every past bar on every run; only the last bar of the full-length run moves
    "noise on the final bar only": ("def signal(data):\n    s = data.series('AAA').copy()\n"
                                    f"    if len(s) == {BARS}:\n"
                                    "        s.iloc[-1] += np.random.default_rng().normal()\n    return s\n"),
    "look-ahead only near the end": ("def signal(data):\n    s = data.series('AAA')\n    n = len(s)\n"
                                     "    late = pd.Series(range(n), index=s.index) >= n - 2\n"
                                     "    return s.where(~late, s.shift(-1))\n"),
}


SEEDS = (11, 2024)       # fixed, so that no result here depends on where the cut-offs happen to fall


@needs_sandbox
@pytest.mark.parametrize("name", sorted(SOUND))
def test_sound_signal_passes(runner, data, name):
    for seed, edges in ((SEEDS[0], test_bands()), (SEEDS[1], registration_bands())):
        out = run_lookahead_test(runner, SOUND[name], data, seed=seed, edges=edges)
        assert out.passed and out.error is None and out.message is None and out.bars_differing == 0, (out.error, out.message)
        assert out.full.arrays["signal"].shape == (BARS,)
        assert out.cutoffs == choose_cutoffs(BARS, seed, edges) and len(out.cutoffs) == len(edges)


@needs_sandbox
@pytest.mark.parametrize("name", sorted(PLANTED))
def test_planted_signal_is_rejected(runner, data, name):
    """Each of these is caught whatever the seed: the flaw spans at least one whole band, or
    shows on the repeat of the full run."""
    for seed in SEEDS:
        out = run_lookahead_test(runner, PLANTED[name], data, seed=seed)
        assert not out.passed and out.error is None, out.error
        assert out.bars_differing >= 1
        assert out.message.startswith(
            f"look-ahead or non-determinism detected: the output for {out.bars_differing} bar(s) changed")
    if name == "noise on the final bar only":
        assert out.bars_differing == 1                    # only the repeat of the full run can see it
    # the message says how many bars, and nothing about outcomes, cut-offs or the seed
    for word in ("return", "outcome", "correlation", str(out.seed), "cut"):
        assert word not in out.message


NARROW = ("def signal(data):\n    c = data.series('AAA')\n    r = c.pct_change()\n    out = r.copy()\n"
          "    out.iloc[60:76] = r.shift(-1).iloc[60:76]\n    return out\n")     # bars 60 to 75 use the next bar


@needs_sandbox
def test_known_limit_look_ahead_in_a_narrow_stretch_is_caught_only_by_a_cutoff_inside_it(runner, data):
    """The honest limit of this test. Bars 60 to 75 of 120 take the next bar's value; every other
    bar is sound. A cut-off shows it only when it falls inside that stretch, so with cut-offs
    that miss it the signal passes, and with one inside it the signal is rejected. Spreading the
    cut-offs over the whole history makes a hit likely, not certain; only a run per bar (the
    strategy simulation) closes it."""
    missed = run_lookahead_test(runner, NARROW, data, cutoffs=[20, 40, 59, 76, 100, 118])
    assert missed.passed and missed.cutoffs == [20, 40, 59, 76, 100, 118]
    for inside in (60, 67, 75):
        hit = run_lookahead_test(runner, NARROW, data, cutoffs=[20, 40, inside, 100, 118])
        assert not hit.passed and hit.bars_differing == 1 and "look-ahead" in hit.message
    # the same with drawn cut-offs: the 45-65% band puts one cut-off between bars 53 and 77, and
    # whether it lands on bars 60 to 75 is down to the seed
    assert choose_cutoffs(BARS, 1)[2] == 71 and choose_cutoffs(BARS, 3)[2] == 57
    assert not run_lookahead_test(runner, NARROW, data, seed=1).passed
    assert run_lookahead_test(runner, NARROW, data, seed=3).passed
    with pytest.raises(ValueError):
        run_lookahead_test(runner, NARROW, data, cutoffs=[BARS - 1])       # nothing would be withheld


def test_known_limit_what_is_certain_is_a_stretch_that_covers_a_whole_band():
    """How wide a stretch of look-ahead must be to be caught whatever the seed. A cut-off shows
    next-bar look-ahead on bars a to b only if it lies on one of those bars.

    Wider than one band is not enough: bars 35 to 65 of 120 are 26% of the history, the widest
    band is 20%, and the cut-offs of two neighbouring bands can still fall either side of them.
    A stretch that covers a whole band always holds that band's cut-off, and any stretch as long
    as two neighbouring bands together covers one."""
    seeds = range(3000)

    def always_hit(first, last, edges):
        return all(any(first <= c <= last for c in choose_cutoffs(BARS, seed, edges)) for seed in seeds)

    missing = [seed for seed in seeds if not any(35 <= c <= 65 for c in choose_cutoffs(BARS, seed))]
    assert 0.05 < len(missing) / len(seeds) < 0.25                     # about one draw in eight goes round it
    assert choose_cutoffs(BARS, missing[0])[1] < 35 and choose_cutoffs(BARS, missing[0])[2] > 65
    # the third band keeps 45% to 65% of 120 bars: its cut-off is one of bars 53 to 77
    assert always_hit(53, 77, test_bands()) and not always_hit(54, 77, test_bands()) and not always_hit(53, 76, test_bands())
    # any stretch of 40% of the history (two neighbouring bands of test_signal), wherever it lies
    width = int(0.40 * BARS)
    for first in range(0, BARS - width):
        assert always_hit(first, first + width, test_bands()), first
    assert not always_hit(30, 30 + int(0.30 * BARS), test_bands())     # 30% is not enough everywhere
    # at registration the bands are a sixteenth of 5% to 99% each: two together are under 12% of the history
    pair = max(registration_bands()[i + 2] - registration_bands()[i] for i in range(len(registration_bands()) - 2))
    assert pair < 0.12
    width = math.ceil(pair * BARS) + 1
    for first in range(0, BARS - width):
        assert always_hit(first, first + width, registration_bands()), first
    assert not always_hit(35, 35 + int(0.05 * BARS), registration_bands())


@needs_sandbox
def test_a_stretch_wider_than_one_band_can_still_pass(runner, data):
    """The same in the running test: bars 35 to 65 take the next bar's value. With the cut-offs
    of a seed that goes round them the signal passes; with another seed it is rejected."""
    wide = ("def signal(data):\n    c = data.series('AAA')\n    r = c.pct_change()\n    out = r.copy()\n"
            "    out.iloc[35:66] = r.shift(-1).iloc[35:66]\n    return out\n")
    round_it = next(seed for seed in range(100) if not any(35 <= c <= 65 for c in choose_cutoffs(BARS, seed)))
    into_it = next(seed for seed in range(100) if any(35 <= c <= 65 for c in choose_cutoffs(BARS, seed)))
    missed = run_lookahead_test(runner, wide, data, seed=round_it)
    assert missed.passed and not any(35 <= c <= 65 for c in missed.cutoffs)
    caught = run_lookahead_test(runner, wide, data, seed=into_it)
    assert not caught.passed and "look-ahead" in caught.message
    # the denser test at registration has a cut-off inside any stretch this long, whatever the seed
    for seed in SEEDS:
        assert not run_lookahead_test(runner, wide, data, seed=seed, edges=registration_bands()).passed


@needs_sandbox
def test_known_limit_look_ahead_before_the_first_band_is_not_seen(runner, data):
    """Every cut-off of test_signal keeps at least 10% of the bars. Here the first nine bars are
    filled backwards from the tenth: that is look-ahead, but it is the same in every run that
    keeps ten bars or more, so no seed can show it."""
    early = "def signal(data):\n    return ta.sma(data.series('AAA'), 10).bfill()\n"
    for seed in SEEDS:
        assert run_lookahead_test(runner, early, data, seed=seed).passed
    assert not run_lookahead_test(runner, early, data, cutoffs=[7, 118]).passed          # a cut-off inside it would
    reaching_further = "def signal(data):\n    return ta.sma(data.series('AAA'), 10).shift(-60)\n"
    assert not run_lookahead_test(runner, reaching_further, data, seed=SEEDS[0]).passed


@needs_sandbox
def test_seed_is_fresh_per_call_and_recorded(runner, data):
    a = run_lookahead_test(runner, SOUND["rolling z-score"], data)
    b = run_lookahead_test(runner, SOUND["rolling z-score"], data)
    assert a.seed != b.seed and a.record()["seed"] == a.seed and a.record()["cutoffs"] == a.cutoffs
    fixed = run_lookahead_test(runner, SOUND["rolling z-score"], data, seed=5)
    assert fixed.cutoffs == choose_cutoffs(BARS, 5) and fixed.passed and fixed.seed == 5
    assert set(fixed.record()) == {"seed", "cutoffs", "bars_differing"}


@needs_sandbox
def test_errors_in_the_full_or_a_shortened_run_are_reported_not_counted_as_look_ahead(runner, data):
    out = run_lookahead_test(runner, "def signal(data):\n    return data.series('NOPE')\n", data)
    assert not out.passed and out.error["type"] == "KeyError" and out.error["line"] == 2 and out.message is None
    needs_all = f"def signal(data):\n    assert len(data.days) == {BARS}, 'short'\n    return data.series('AAA')\n"
    out = run_lookahead_test(runner, needs_all, data)
    assert not out.passed and out.error["type"] == "AssertionError"
    assert out.error["message"].startswith("when re-run on shortened history")
    assert list(runner.config.jobs_dir.iterdir()) == []


@needs_sandbox
def test_tiny_histories_still_work_and_a_single_bar_is_refused(runner):
    tiny = JobData.from_frames(*two_fund_market(8, calendar=False), "disguised")
    sound = run_lookahead_test(runner, "def signal(data):\n    return ta.sma(data.series('AAA'), 2)\n", tiny, seed=1)
    assert sound.passed and sound.cutoffs == choose_cutoffs(8, 1) and len(sound.cutoffs) >= 4
    assert not run_lookahead_test(runner, PLANTED["next day's close"], tiny, seed=1).passed
    two = JobData.from_frames(*two_fund_market(2, calendar=False), "disguised")
    assert run_lookahead_test(runner, "def signal(data):\n    return data.series('AAA')\n", two, seed=1).cutoffs == [0]
    assert not run_lookahead_test(runner, PLANTED["next day's close"], two, seed=1).passed
    one = JobData.from_frames(*two_fund_market(1, calendar=False), "disguised")
    out = run_lookahead_test(runner, SOUND["rolling z-score"], one)
    assert not out.passed and out.error["type"] == "NotEnoughData" and out.full is None      # nothing was run


@needs_sandbox
def test_a_sound_signal_on_a_fund_that_starts_later_passes(runner):
    """BBB's first bar is 30% of the way into the history. On history cut off before that, BBB
    is a known symbol with no values yet, so the signal gives NaN there, as it does in the full
    run, and nothing changes."""
    bars, splits, dividends = two_fund_market(BARS, calendar=False)
    first = sorted(set(bars["date"]))[36]
    bars = bars[(bars["ticker"] == "AAA") | (bars["date"] >= first)]
    late = JobData.from_frames(bars, splits, dividends, "disguised")
    code = ("def signal(data):\n    assert data.symbols == ['AAA', 'BBB']\n"
            "    return ta.roc(data.series('BBB'), 3) - ta.roc(data.series('AAA'), 3)\n")
    for seed, edges in ((SEEDS[0], test_bands()), (SEEDS[1], registration_bands())):
        out = run_lookahead_test(runner, code, late, seed=seed, edges=edges)
        assert out.passed, (out.error, out.message)
        assert min(out.cutoffs) < 36                              # at least one run had no bar of BBB at all
    values = out.full.arrays["signal"]
    assert np.isnan(values[:39]).all() and np.isfinite(values[39:]).all()
    # look-ahead on the late fund is still caught
    planted = "def signal(data):\n    return data.series('BBB').shift(-1) / data.series('BBB')\n"
    assert not run_lookahead_test(runner, planted, late, seed=SEEDS[0]).passed
