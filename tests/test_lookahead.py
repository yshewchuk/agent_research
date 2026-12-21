"""The look-ahead test: planted signals are caught, sound ones pass."""
import math

import numpy as np
import pytest

from engine.lookahead import choose_cutoffs, run_lookahead_test, same_values
from engine.runner import JobData, Limits, Runner, RunnerConfig
from engine.sandbox import lockdown
from tests.synth import two_fund_market

SUPPORT = lockdown.support()
needs_sandbox = pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))

BARS = 120


@pytest.fixture
def runner(tmp_path):
    return Runner(RunnerConfig(jobs_dir=tmp_path / "jobs", limits=Limits(wall_seconds=30)))


@pytest.fixture(scope="module")
def data():
    return JobData.from_frames(*two_fund_market(BARS, calendar=False), "disguised")


def test_cutoffs_are_four_random_ones_plus_the_second_to_last_bar():
    for bars in (10, 57, 120, 2014):
        for seed in range(25):
            cuts = choose_cutoffs(bars, seed)
            assert cuts == sorted(set(cuts)) and cuts[-1] == bars - 2
            kept = [c + 1 for c in cuts if c != bars - 2]
            assert all(math.ceil(0.40 * bars) <= k <= math.floor(0.98 * bars) for k in kept), (bars, cuts)
            assert 4 <= len(cuts) <= 5 or bars == 10
            assert cuts == choose_cutoffs(bars, seed)                 # the seed fixes them
    assert len({tuple(choose_cutoffs(2014, s)) for s in range(25)}) == 25
    with pytest.raises(ValueError):
        choose_cutoffs(9, 0)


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
    "look-ahead only near the end": ("def signal(data):\n    s = data.series('AAA')\n    n = len(s)\n"
                                     "    late = pd.Series(range(n), index=s.index) >= n - 2\n"
                                     "    return s.where(~late, s.shift(-1))\n"),
}


@needs_sandbox
@pytest.mark.parametrize("name", sorted(SOUND))
def test_sound_signal_passes(runner, data, name):
    out = run_lookahead_test(runner, SOUND[name], data)
    assert out.passed and out.error is None and out.message is None and out.bars_differing == 0, (out.error, out.message)
    assert out.full.arrays["signal"].shape == (BARS,) and len(out.cutoffs) == 5


@needs_sandbox
@pytest.mark.parametrize("name", sorted(PLANTED))
def test_planted_signal_is_rejected(runner, data, name):
    out = run_lookahead_test(runner, PLANTED[name], data)
    assert not out.passed and out.error is None, out.error
    assert out.bars_differing >= 1
    assert out.message.startswith(f"look-ahead or non-determinism detected: the output for {out.bars_differing} bar(s) changed")
    # the message says how many bars, and nothing about outcomes, cut-offs or the seed
    for word in ("return", "outcome", "correlation", str(out.seed), "cut"):
        assert word not in out.message


@needs_sandbox
def test_known_limit_look_ahead_that_ends_before_the_earliest_cut_off_is_not_seen(runner, data):
    """Every cut-off keeps at least 40% of the bars. A value that peeks ahead but only at bars
    inside that first 40% (here: the first nine bars filled backwards from the tenth) comes out
    the same in every run, so this test cannot see it. Recorded here so the limit is not a surprise."""
    out = run_lookahead_test(runner, "def signal(data):\n    return ta.sma(data.series('AAA'), 10).bfill()\n", data)
    assert out.passed
    reaching_further = "def signal(data):\n    return ta.sma(data.series('AAA'), 10).shift(-60)\n"
    assert not run_lookahead_test(runner, reaching_further, data).passed


@needs_sandbox
def test_seed_is_fresh_per_call_and_recorded(runner, data):
    a = run_lookahead_test(runner, SOUND["rolling z-score"], data)
    b = run_lookahead_test(runner, SOUND["rolling z-score"], data)
    assert a.seed != b.seed and a.record()["seed"] == a.seed and a.record()["cutoffs"] == a.cutoffs
    fixed = run_lookahead_test(runner, SOUND["rolling z-score"], data, seed=5)
    assert fixed.cutoffs == choose_cutoffs(BARS, 5) and fixed.passed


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
def test_too_little_data_is_refused(runner):
    tiny = JobData.from_frames(*two_fund_market(8, calendar=False), "disguised")
    out = run_lookahead_test(runner, SOUND["rolling z-score"], tiny)
    assert not out.passed and out.error["type"] == "NotEnoughData"
