"""The standard measurements against hand calculations."""
import math

import numpy as np
import pytest

from engine import measure
from engine.measure import (bootstrap_range, measure_beyond, measure_signal, partial_bootstrap_range, partial_spearman, quintile,
                            rank, session_bootstrap_range, spearman, windows_apart)
from tests import handcalc
from tests.synth import day_labels

NAN, INF = float("nan"), float("inf")


def test_ranks_share_the_mean_rank_among_ties():
    assert rank(np.array([10.0, 20.0, 20.0, 30.0])).tolist() == [1.0, 2.5, 2.5, 4.0]
    assert rank(np.array([5.0, 5.0, 5.0])).tolist() == [2.0, 2.0, 2.0]
    assert rank(np.array([3.0, 1.0, 2.0])).tolist() == [3.0, 1.0, 2.0]
    rng = np.random.default_rng(0)
    v = rng.integers(0, 8, 40).astype(float)
    assert rank(v).tolist() == handcalc.ranks(v.tolist())


def test_rank_correlation_by_the_textbook_formula():
    # no ties: rho = 1 - 6 sum(d^2) / (n (n^2 - 1)); here d = (-1, 1, -1, 1, 0), so 1 - 24 / 120
    assert spearman(np.array([1.0, 2, 3, 4, 5]), np.array([2.0, 1, 4, 3, 5])) == pytest.approx(0.8)
    assert spearman(np.array([1.0, 2, 3, 4]), np.array([8.0, 6, 4, 2])) == pytest.approx(-1.0)
    assert spearman(np.array([1.0, 2, 3]), np.array([7.0, 7, 7])) is None       # a constant has no ranks to compare
    assert spearman(np.array([1.0, 2]), np.array([1.0, 2])) is None             # too few pairs
    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 6, 30).astype(float), rng.normal(size=30)
    assert spearman(a, b) == pytest.approx(handcalc.rank_correlation(a.tolist(), b.tolist()), rel=1e-12)


def test_quintiles_follow_the_rank_rule():
    assert quintile(np.arange(10.0)).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    # 7 values: floor(5 (r - 1) / 7) for r = 1 .. 7 -> 0, 0, 1, 2, 2, 3, 4
    assert quintile(np.array([70.0, 10, 20, 30, 40, 50, 60])).tolist() == [4, 0, 0, 1, 2, 2, 3]
    # ties share a rank and so a quintile: ranks 1, 3, 3, 3, 5 of 5 -> 0, 2, 2, 2, 4
    assert quintile(np.array([1.0, 2, 2, 2, 9])).tolist() == [0, 2, 2, 2, 4]


def test_partial_rank_correlation_matches_the_first_order_formula():
    rng = np.random.default_rng(2)
    z = rng.normal(size=60)
    x, y = z + rng.normal(size=60), z + rng.normal(size=60)
    r_xy, r_xz, r_yz = (handcalc.rank_correlation(a.tolist(), b.tolist()) for a, b in ((x, y), (x, z), (y, z)))
    assert partial_spearman(x, y, [z]) == pytest.approx(handcalc.partial(r_xy, r_xz, r_yz), rel=1e-10)
    assert abs(partial_spearman(x, y, [z])) < abs(r_xy)        # most of the link ran through z
    assert partial_spearman(z, y, [z]) is None                  # nothing left of x once z is removed


def test_bootstrap_range_follows_the_documented_procedure():
    rng = np.random.default_rng(3)
    x = rng.normal(size=45)
    y = 0.5 * x + rng.normal(size=45)
    got = bootstrap_range(x, y, block=10, seed=77, samples=150)
    want = handcalc.bootstrap(x.tolist(), y.tolist(), 10, 77, 150)
    assert got == pytest.approx(want, rel=1e-10) and got[0] < spearman(x, y) < got[1]
    assert bootstrap_range(x, y, block=10, seed=77, samples=150) == got            # seeded: the same every time
    assert bootstrap_range(x, y, block=10, seed=78, samples=150) != got
    assert bootstrap_range(x[:19], y[:19], block=10) is None                        # fewer than two blocks


def series_with_gaps(n=64, seed=5):
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    outcome = 0.6 * signal + rng.normal(size=n)
    baseline = 0.3 * outcome + rng.normal(size=n)
    signal[:4] = NAN
    signal[20] = INF
    signal[21] = -INF
    signal[30:33] = signal[29]            # ties
    outcome[-3:] = NAN                    # no outcome at the end of the data
    baseline[:6] = NAN
    return signal, outcome, baseline


@pytest.mark.parametrize("calendar", [True, False])
def test_every_measurement_matches_the_hand_calculation(calendar):
    signal, outcome, baseline = series_with_gaps()
    labels = [str(d) for d in day_labels(64, True, start=__import__("datetime").date(2021, 11, 15))] if calendar \
        else day_labels(64, False)
    got = measure_signal(signal, outcome, baseline, labels, calendar, horizon=3, seed=11, samples=120)
    want = handcalc.expected_measurements(signal, outcome, baseline, labels, calendar, 3, 11, 120)
    handcalc.assert_same(got, want)
    # and a few of the numbers written out
    assert got["bars"] == 64 and got["usable_bars"] == 64 - 4 - 2 - 3
    assert got["independent_observations"] == 6 + 13            # windows of three from bar 4 to 19, and from 22 to 60
    assert got["coverage"] == {"first_usable_bar": labels[4], "signal_missing": 4, "signal_non_finite": 2,
                               "outcome_missing": 3}
    assert got["baseline"]["usable_bars"] == 53 and sum(got["quintiles"]["counts"]) == 55
    assert got["bootstrap"] == {"samples": 120, "block_length": 10}
    if calendar:
        assert [p["period"] for p in got["stability"]["periods"]] == ["2021", "2022"]
        assert got["stability"]["periods_measured"] == 2
    else:
        assert [p["period"] for p in got["stability"]["periods"]] == ["block 1"]


def test_blocks_of_250_bars_in_a_day_number_store():
    rng = np.random.default_rng(8)
    n = 520
    signal = rng.normal(size=n)
    outcome = np.where(np.arange(n) < 250, 1.0, -1.0) * signal + 0.1 * rng.normal(size=n)   # the link flips
    got = measure_signal(signal, outcome, np.zeros(n), list(range(9000, 9000 + n)), False, horizon=1, samples=20)
    periods = got["stability"]["periods"]
    assert [(p["period"], p["usable_bars"]) for p in periods] == [("block 1", 250), ("block 2", 250), ("block 3", 20)]
    assert periods[0]["rank_correlation"] > 0.9 and periods[1]["rank_correlation"] < -0.9
    assert got["stability"]["periods_measured"] == 3
    overall = got["rank_correlation"]
    assert got["stability"]["periods_same_sign"] == sum(
        1 for p in periods if math.copysign(1, p["rank_correlation"]) == math.copysign(1, overall))


def test_comparison_with_registered_signals():
    rng = np.random.default_rng(9)
    n = 80
    core = rng.normal(size=n)
    signal = core + 0.2 * rng.normal(size=n)
    outcome = core + rng.normal(size=n)
    twin = core + 0.2 * rng.normal(size=n)          # nearly the same information, same outcome
    mirror = -signal + 0.01 * rng.normal(size=n)    # the same signal upside down, other outcome
    noise = rng.normal(size=n)
    noise[:10] = NAN
    registered = [{"signal_id": "sig-0001", "title": "twin", "values": twin, "same_outcome": True},
                  {"signal_id": "sig-0002", "title": "mirror", "values": mirror, "same_outcome": False},
                  {"signal_id": "sig-0003", "title": "noise", "values": noise, "same_outcome": True}]
    got = measure_signal(signal, outcome, np.zeros(n), list(range(n)), False, 1, registered, samples=10)["registered"]
    assert got["compared"] == 3 and got["same_outcome_signals"] == ["sig-0001", "sig-0003"]
    assert got["most_similar"]["signal_id"] == "sig-0002"                  # by absolute value
    assert got["most_similar"]["rank_correlation"] == pytest.approx(
        handcalc.rank_correlation(signal.tolist(), mirror.tolist()), rel=1e-10)
    assert got["most_similar"]["rank_correlation"] < -0.99
    # and every one of them, most similar first by absolute value
    by_hand = {"sig-0001": handcalc.rank_correlation(signal.tolist(), twin.tolist()),
               "sig-0002": handcalc.rank_correlation(signal.tolist(), mirror.tolist()),
               "sig-0003": handcalc.rank_correlation(signal[10:].tolist(), noise[10:].tolist())}
    listed = got["rank_correlations"]
    assert [(e["signal_id"], e["title"], e["same_outcome"]) for e in listed] == [
        ("sig-0002", "mirror", False), ("sig-0001", "twin", True), ("sig-0003", "noise", True)]
    for e in listed:
        assert e["rank_correlation"] == pytest.approx(by_hand[e["signal_id"]], rel=1e-10)
    assert abs(by_hand["sig-0002"]) > abs(by_hand["sig-0001"]) > 0.8 > 0.3 > abs(by_hand["sig-0003"])
    assert {k: v for k, v in listed[0].items() if k != "same_outcome"} == got["most_similar"]
    assert got["closest_same_outcome"] == {k: v for k, v in listed[1].items() if k != "same_outcome"}
    # the noise has no value on the first ten bars of eighty
    assert [(e["shared_bars"], e["share_of_this"], e["share_of_other"]) for e in listed] == [(80, 1, 1), (80, 1, 1), (70, 0.875, 1)]
    assert got["partial_usable_bars"] == 70
    # partial correlation after removing both same-outcome signals, on the bars where all exist:
    # residuals of the ranks after least squares on the two controls' ranks, done here with plain algebra
    keep = slice(10, n)
    rx, ry = handcalc.ranks(signal[keep].tolist()), handcalc.ranks(outcome[keep].tolist())
    design = np.column_stack([np.ones(70), handcalc.ranks(twin[keep].tolist()), handcalc.ranks(noise[keep].tolist())])
    hat = design @ np.linalg.inv(design.T @ design) @ design.T
    ex, ey = np.array(rx) - hat @ np.array(rx), np.array(ry) - hat @ np.array(ry)
    assert got["partial_rank_correlation"] == pytest.approx(handcalc.correlation(ex.tolist(), ey.tolist()), rel=1e-8)
    none = measure_signal(signal, outcome, np.zeros(n), list(range(n)), False, 1, [], samples=10)["registered"]
    assert none == {"compared": 0, "most_similar": None, "closest_same_outcome": None, "rank_correlations": [],
                    "same_outcome_signals": [], "partial_rank_correlation": None, "partial_usable_bars": None}


def test_signals_that_speak_on_few_days_say_how_few_they_share():
    """Two signals of 40 and 25 events in 400 bars that meet on five of them, and eleven others closer to the first."""
    rng = np.random.default_rng(12)
    n = 400
    events, others = np.arange(40) * 10, np.concatenate([np.arange(5) * 10, np.arange(20) * 10 + 203])
    value, outcome = rng.normal(size=n), rng.normal(size=n)
    signal, rare = np.full(n, NAN), np.full(n, NAN)
    signal[events] = value[events]
    rare[others] = 0.5 * value[others] + rng.normal(size=25)
    registered = [{"signal_id": "sig-0001", "title": "rare", "values": rare, "same_outcome": True}]
    registered += [{"signal_id": f"sig-{i + 2:04d}", "title": "near", "values": value + 0.01 * i, "same_outcome": False} for i in range(11)]
    got = measure_signal(signal, outcome, np.zeros(n), list(range(n)), False, 5, registered, samples=10)
    beside = got["registered"]
    assert len(beside["rank_correlations"]) == 10 and "sig-0001" not in [e["signal_id"] for e in beside["rank_correlations"]]
    shared = events[:5]
    assert beside["closest_same_outcome"] == {
        "signal_id": "sig-0001", "title": "rare", "shared_bars": 5, "share_of_this": 5 / 40, "share_of_other": 5 / 25,
        "rank_correlation": pytest.approx(handcalc.rank_correlation(signal[shared].tolist(), rare[shared].tolist()))}
    assert beside["partial_usable_bars"] == 5
    # each event has an outcome window of its own, though 40 bars over a horizon of 5 are only 8
    assert got["usable_bars"] == got["independent_observations"] == 40
    # nothing in common is no correlation, and is said
    apart = np.where(np.isfinite(signal), NAN, value)
    beside = measure_signal(signal, outcome, np.zeros(n), list(range(n)), False, 5,
                            [{"signal_id": "sig-0009", "title": None, "values": apart, "same_outcome": True}], samples=10)["registered"]
    assert beside["closest_same_outcome"] is beside["most_similar"] is beside["partial_rank_correlation"] is None
    assert beside["partial_usable_bars"] == beside["rank_correlations"][0]["shared_bars"] == 0


def test_windows_are_counted_as_they_lie_only_where_there_are_gaps():
    assert windows_apart(np.arange(7, 62), 3) == 55 / 3 and windows_apart(np.arange(0), 5) == 0
    assert windows_apart(np.array([0, 1, 2, 3, 40, 41, 80]), 5) == 3 and windows_apart(np.array([3, 5, 7, 9]), 1) == 4


def test_the_list_of_similar_registered_signals_is_bounded_and_ordered():
    """Fourteen registered signals: the ten most similar are listed, most similar first; one
    with nothing to compare (all NaN) and one that never varies have no correlation and come
    after every measured one, so with enough measured ones they fall off the end."""
    rng = np.random.default_rng(21)
    n = 120
    signal = rng.normal(size=n)
    outcome = rng.normal(size=n)
    weights = [0.0, 0.1, -0.2, 0.3, -0.45, 0.6, -0.8, 1.0, -1.5, 2.0, -3.0, 5.0]
    registered = [{"signal_id": "sig-void", "title": None, "values": np.full(n, NAN), "same_outcome": False},
                  {"signal_id": "sig-flat", "title": "flat", "values": np.ones(n), "same_outcome": True}]
    registered += [{"signal_id": f"sig-{i:04d}", "title": f"w{w}", "values": w * signal + rng.normal(size=n), "same_outcome": False}
                   for i, w in enumerate(weights)]
    got = measure_signal(signal, outcome, np.zeros(n), list(range(n)), False, 1, registered, samples=10)["registered"]
    assert got["compared"] == 14 and len(got["rank_correlations"]) == 10
    by_hand = {r["signal_id"]: handcalc.rank_correlation(signal.tolist(), r["values"].tolist()) for r in registered[2:]}
    order = sorted(by_hand, key=lambda k: -abs(by_hand[k]))
    assert [e["signal_id"] for e in got["rank_correlations"]] == order[:10]
    for e in got["rank_correlations"]:
        assert e["rank_correlation"] == pytest.approx(by_hand[e["signal_id"]], rel=1e-10)
    strengths = [abs(e["rank_correlation"]) for e in got["rank_correlations"]]
    assert strengths == sorted(strengths, reverse=True) and got["most_similar"]["signal_id"] == order[0]
    # with few enough, the ones without a correlation are listed last, with null
    few = measure_signal(signal, outcome, np.zeros(n), list(range(n)), False, 1, registered[:4], samples=10)["registered"]
    assert [(e["signal_id"], e["rank_correlation"] is None) for e in few["rank_correlations"]] == [
        (max(("sig-0000", "sig-0001"), key=lambda k: abs(by_hand[k])), False),
        (min(("sig-0000", "sig-0001"), key=lambda k: abs(by_hand[k])), False), ("sig-void", True), ("sig-flat", True)]
    only_void = measure_signal(signal, outcome, np.zeros(n), list(range(n)), False, 1, registered[:2], samples=10)["registered"]
    assert only_void["most_similar"] is None and len(only_void["rank_correlations"]) == 2 and only_void["compared"] == 2
    # two equally similar: the first given leads, as before
    twins = [{"signal_id": "sig-b", "title": "b", "values": signal * 2.0, "same_outcome": False},
             {"signal_id": "sig-a", "title": "a", "values": signal + 1.0, "same_outcome": False}]
    tie = measure_signal(signal, outcome, np.zeros(n), list(range(n)), False, 1, twins, samples=10)["registered"]
    assert [e["signal_id"] for e in tie["rank_correlations"]] == ["sig-b", "sig-a"] and tie["most_similar"]["signal_id"] == "sig-b"


def test_degenerate_inputs_give_nulls_not_errors():
    n = 30
    empty = measure_signal(np.full(n, NAN), np.arange(n, dtype=float), np.zeros(n), list(range(n)), False, 5, samples=10)
    assert empty["usable_bars"] == 0 and empty["rank_correlation"] is None and empty["rank_correlation_range_90"] is None
    assert empty["coverage"]["first_usable_bar"] is None and empty["quintiles"]["top_minus_bottom"] is None
    assert empty["turnover"] == {"rank_autocorrelation_lag1": None, "turnover": None, "quintile_change_share": None}
    flat = measure_signal(np.ones(n), np.arange(n, dtype=float), np.zeros(n), list(range(n)), False, 5, samples=10)
    assert flat["rank_correlation"] is None and flat["baseline"]["difference"] is None
    assert flat["baseline"]["abs_difference"] is None
    assert flat["stability"]["periods_same_sign"] == 0
    with pytest.raises(ValueError):
        measure_signal(np.ones(3), np.ones(4), np.ones(3), [1, 2, 3], False, 1)
    assert measure.BOOTSTRAP_SAMPLES == 1000 and measure.MIN_PERIOD_BARS == 10


def test_partial_bootstrap_range_matches_hand_calculation_and_handles_degenerate_controls():
    rng = np.random.default_rng(17)
    b = np.round(rng.normal(size=50), 1)                  # ties, to check average ranks
    x = 0.7 * b + rng.normal(size=50)
    y = 0.7 * b + 0.5 * x + rng.normal(size=50)
    got = partial_bootstrap_range(x, y, [b], block=10, seed=42, samples=120)
    want = handcalc.partial_bootstrap(x.tolist(), y.tolist(), b.tolist(), 10, 42, 120)
    assert got == pytest.approx(want, rel=1e-10) and got[0] < partial_spearman(x, y, [b]) < got[1]
    assert partial_bootstrap_range(x[:19], y[:19], [b[:19]], block=10) is None
    assert partial_bootstrap_range(b, y, [b], block=10, seed=42, samples=30) is None        # nothing left after b
    # a constant control removes nothing, so the partial range equals the plain range
    flat = np.ones_like(b)
    assert partial_bootstrap_range(x, y, [flat], block=10, seed=42, samples=60) == pytest.approx(
        bootstrap_range(x, y, block=10, seed=42, samples=60), abs=1e-12)
    # on sessions, every observation its own session matches the daily range; grouped sessions match by hand
    sessions = np.repeat(np.arange(25), 2)
    got_s = partial_bootstrap_range(x, y, [b], block=5, seed=11, samples=50, sessions=sessions)
    starts = np.random.default_rng(11).integers(0, 25 - 5 + 1, size=(50, 5))
    drawn = []
    for row in starts:
        picked = (row[:, None] + np.arange(5)).ravel()[:25]
        idx = np.concatenate([np.flatnonzero(sessions == s) for s in picked])
        drawn.append(partial_spearman(x[idx], y[idx], [b[idx]]))
    assert got_s == pytest.approx(list(np.quantile(drawn, [0.05, 0.95])), abs=1e-12)
    assert partial_bootstrap_range(x, y, [flat], block=5, seed=11, samples=50, sessions=sessions) == pytest.approx(
        session_bootstrap_range(x, y, sessions, block=5, seed=11, samples=50), abs=1e-12)


# ---------- beyond the baseline and other things ----------

def test_the_range_beyond_several_controls_is_the_plain_calculation_repeated():
    rng = np.random.default_rng(23)
    a, b = np.round(rng.normal(size=60), 1), rng.normal(size=60)
    c = a + 0.2 * rng.normal(size=60)                     # says much of what a says
    x = 0.7 * a - 0.4 * b + rng.normal(size=60)
    y = 0.5 * x + 0.7 * a + 0.4 * b + rng.normal(size=60)
    got = partial_bootstrap_range(x, y, [a, b, c], block=10, seed=4, samples=80)
    drawn = []
    for row in np.random.default_rng(4).integers(0, 60 - 10 + 1, size=(80, 6)):
        i = (row[:, None] + np.arange(10)).ravel()
        drawn.append(partial_spearman(x[i], y[i], [a[i], b[i], c[i]]))
    assert got == pytest.approx(list(np.quantile(drawn, [0.05, 0.95])), abs=1e-10)
    # one that repeats another takes out nothing more, and the signal itself leaves nothing
    assert partial_bootstrap_range(x, y, [a, a * 3, b, c], block=10, seed=4, samples=80) == pytest.approx(got, abs=1e-10)
    assert partial_bootstrap_range(x, y, [a, x], block=10, seed=4, samples=80) is None


@pytest.mark.parametrize("sessions", [None, np.repeat(np.arange(200), 3)])
def test_beyond_the_baseline_alone_is_what_the_measurements_have(sessions):
    rng = np.random.default_rng(6)
    signal, baseline = rng.normal(size=600), rng.normal(size=600)
    outcome = 0.3 * signal + 0.5 * baseline + rng.normal(size=600)
    signal[:7], outcome[-3:], baseline[40:44] = NAN, NAN, NAN
    labels = [str(d) for d in range(9000, 9600)]
    spans = {} if sessions is None else {"sessions": sessions, "end_sessions": sessions}
    m = measure_signal(signal, outcome, baseline, labels, False, 3, seed=5, samples=60, **spans)
    got = measure_beyond(signal, outcome, [baseline], labels, False, 3, seed=5, samples=60, **spans)
    for name in ("usable_bars", "usable_sessions", "partial_rank_correlation", "partial_rank_correlation_range_90"):
        assert got.get(name) == m["baseline"].get(name), name
    assert [r["partial_rank_correlation"] for r in got["periods"]] == [r["partial_rank_correlation"] for r in m["stability"]["periods"]]
    assert (got["periods_measured"], got["periods_same_sign"]) == (3, m["stability"]["partial_periods_same_sign"])
    # with something else beside it: the bars where that has a value, and what is left once both are gone
    other = np.where(np.arange(600) % 2, signal + rng.normal(size=600), NAN)
    also = measure_beyond(signal, outcome, [baseline, other], labels, False, 3, seed=5, samples=60, **spans)
    on = np.isfinite(signal) & np.isfinite(outcome) & np.isfinite(baseline) & np.isfinite(other)
    assert also["usable_bars"] == on.sum() < got["usable_bars"]
    assert also["partial_rank_correlation"] == partial_spearman(signal[on], outcome[on], [baseline[on], other[on]])
    # every second bar has a value: the windows that do not overlap are counted as they lie
    count, taken = 0, -1
    for bar in np.flatnonzero(on):
        first, last = (bar, bar + 2) if sessions is None else (sessions[bar], sessions[bar])
        if first > taken:
            count, taken = count + 1, last
    assert also["independent_observations"] == count and (sessions is not None or count > on.sum() / 3)
    same = measure_beyond(signal, outcome, [baseline, signal], labels, False, 3, samples=20, **spans)
    assert same["partial_rank_correlation"] is same["partial_rank_correlation_range_90"] is None and same["periods_measured"] == 0


def test_abs_difference_measures_strength_whatever_the_signs():
    """A signal that predicts with the opposite sign to the baseline: the signed difference says
    it is far behind, the difference of the absolute values says how much stronger it is."""
    n = 400
    rng = np.random.default_rng(3)
    outcome = rng.normal(size=n)
    signal = -outcome + rng.normal(scale=2.0, size=n)            # negatively related, fairly strongly
    baseline = outcome + rng.normal(scale=8.0, size=n)           # positively related, weakly
    b = measure_signal(signal, outcome, baseline, list(range(n)), False, 1, samples=10)["baseline"]
    s_rho, b_rho = b["signal_rank_correlation"], b["rank_correlation"]
    assert s_rho < -0.3 and 0 < b_rho < 0.25
    assert b["difference"] == pytest.approx(s_rho - b_rho) and b["difference"] < -0.3
    assert b["abs_difference"] == pytest.approx(abs(s_rho) - abs(b_rho)) and b["abs_difference"] > 0.1
    # with both the same sign the two agree
    same = measure_signal(-signal, outcome, baseline, list(range(n)), False, 1, samples=10)["baseline"]
    assert same["abs_difference"] == pytest.approx(same["difference"])
