"""The outcome menu and the baseline predictors, against numbers worked by hand."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from engine.outcomes import (GROUP_KIND, OUTCOME_KINDS, GroupSpec, OutcomeSpec, baseline_values, forward_return, forward_volatility,
                             forward_volume, outcome_menu, outcome_values, parse_outcome, trailing_return,
                             trailing_volatility, trailing_volume)
from engine.groups import daily_correlations, group_baselines, group_outcomes
from engine.measure import spearman
from engine.sandbox import build_market
from tests.synth import bars_frame, day_labels, dividends_frame, splits_frame

NAN = float("nan")
ANNUAL = math.sqrt(252)


def test_forward_return_is_next_open_to_the_open_h_bars_later():
    o = np.array([10.0, 11.0, 12.0, 15.0, 18.0, 9.0])
    # h = 2: bar 0 -> o[3] / o[1] - 1, bar 1 -> o[4] / o[2] - 1, bar 2 -> o[5] / o[3] - 1, then no outcome
    np.testing.assert_allclose(forward_return(o, 2), [15 / 11 - 1, 18 / 12 - 1, 9 / 15 - 1, NAN, NAN, NAN])
    np.testing.assert_allclose(forward_return(o, 1), [12 / 11 - 1, 15 / 12 - 1, 18 / 15 - 1, 9 / 18 - 1, NAN, NAN])
    assert np.isnan(forward_return(o, 5)).all() and np.isnan(forward_return(o, 20)).all()


def test_forward_volatility_is_annualised_and_uses_the_absolute_return_for_one_bar():
    c = np.array([100.0, 110.0, 99.0, 108.9, 108.9])
    r = [math.log(110 / 100), math.log(99 / 110), math.log(108.9 / 99), 0.0]      # r[1] .. r[4]
    np.testing.assert_allclose(forward_volatility(c, 1), [abs(x) * ANNUAL for x in r] + [NAN], atol=1e-15)

    def sd(xs):
        m = sum(xs) / len(xs)
        return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    np.testing.assert_allclose(forward_volatility(c, 3), [sd(r[0:3]) * ANNUAL, sd(r[1:4]) * ANNUAL, NAN, NAN, NAN])
    np.testing.assert_allclose(forward_volatility(c, 2)[:3], [sd(r[0:2]) * ANNUAL, sd(r[1:3]) * ANNUAL, sd(r[2:4]) * ANNUAL])


def test_forward_volume_is_the_mean_of_the_next_h_bars_and_holds_nothing_earlier():
    v = np.arange(1.0, 31.0)                       # 1 .. 30
    out = forward_volume(v, 3)
    assert out[0] == pytest.approx((2 + 3 + 4) / 3)                   # mean(v[1..3]): from the first bar on
    assert out[19] == pytest.approx((21 + 22 + 23) / 3)               # mean(v[20..22])
    assert out[26] == pytest.approx((28 + 29 + 30) / 3)               # mean(v[27..29])
    assert np.isnan(out[27:]).all()                # the window would pass the end of the data
    np.testing.assert_allclose(forward_volume(v, 1)[:29], v[1:])
    # nothing from bar t or earlier is in the outcome for bar t: change all of it, and it stays the same
    for t in (0, 7, 19, 26):
        changed = v.copy()
        changed[: t + 1] = [1000.0 + 7 * i for i in range(t + 1)]
        assert forward_volume(changed, 3)[t] == out[t]
    o = np.array([10.0, 11.0, 12.0, 15.0, 18.0, 9.0])
    changed = o.copy()
    changed[:2] = [500.0, 600.0]
    assert forward_return(changed, 2)[1] == forward_return(o, 2)[1]   # the same holds for the open-to-open return


def test_baselines_use_only_bars_up_to_t():
    c = np.array([100.0, 110.0, 99.0, 108.9, 120.0])
    np.testing.assert_allclose(trailing_return(c, 2), [NAN, NAN, 99 / 100 - 1, 108.9 / 110 - 1, 120 / 99 - 1])
    rng = np.random.default_rng(0)
    long = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, 40)))
    vol = trailing_volatility(long)
    r = np.log(long[1:] / long[:-1])               # r[i] is the return of bar i + 1
    assert np.isnan(vol[:20]).all()
    assert vol[20] == pytest.approx(np.std(r[0:20], ddof=1) * ANNUAL)     # returns of bars 1 .. 20
    assert vol[39] == pytest.approx(np.std(r[19:39], ddof=1) * ANNUAL)    # returns of bars 20 .. 39
    v = np.arange(1.0, 31.0)
    mean = trailing_volume(v)                      # mean(v[t-19] .. v[t])
    assert np.isnan(mean[:19]).all() and mean[19] == pytest.approx(10.5) and mean[29] == pytest.approx(20.5)
    np.testing.assert_array_equal(trailing_volume(v[:25]), mean[:25])
    for fn, arg in ((trailing_return, 2), (trailing_volatility, 20)):       # a past value never changes
        np.testing.assert_array_equal(fn(long[:30], arg), fn(long, arg)[:30])


def test_outcomes_on_a_market_use_adjusted_prices_and_stop_at_the_end_of_the_data():
    days = day_labels(8, False)
    close = np.array([100.0, 102.0, 51.5, 52.0, 53.0, 54.0, 55.0, 56.0])
    opens = {"AAA": np.array([99.5, 100.5, 51.2, 51.6, 52.5, 53.5, 54.5, 55.5])}   # as traded: halved from bar 2
    bars = bars_frame({"AAA": close, "BBB": np.linspace(20, 27, 8)}, calendar=False, opens=opens)
    m = build_market(bars, splits_frame([("AAA", days[2], 1.0, 2.0)]), dividends_frame())
    out = outcome_values(m, OutcomeSpec("forward_return", "AAA", 1))
    o = m.column("AAA", "open")
    assert out[0] == pytest.approx(o[2] / o[1] - 1) and abs(out[0]) < 0.05      # no jump from the split
    assert np.isnan(out[-2:]).all() and np.isfinite(out[:-2]).all()
    rel = outcome_values(m, OutcomeSpec("forward_relative_return", "AAA", 2, "BBB"))
    ob = m.column("BBB", "open")
    assert rel[1] == pytest.approx((o[4] / o[2] - 1) - (ob[4] / ob[2] - 1))
    base = baseline_values(m, OutcomeSpec("forward_relative_return", "AAA", 2, "BBB"))
    ca, cb = m.column("AAA", "close"), m.column("BBB", "close")
    assert base[5] == pytest.approx((ca[5] / ca[3] - 1) - (cb[5] / cb[3] - 1)) and np.isnan(base[:2]).all()
    # a shorter market gives the same outcomes for the bars whose windows it still holds
    short = build_market(bars[bars["date"] <= days[5]], splits_frame([("AAA", days[2], 1.0, 2.0)]), dividends_frame())
    np.testing.assert_array_equal(outcome_values(short, OutcomeSpec("forward_return", "AAA", 1))[:4], out[:4])
    assert np.isnan(outcome_values(short, OutcomeSpec("forward_return", "AAA", 1))[4:]).all()


def test_outcome_keys_of_different_outcomes_never_collide():
    """Symbols may hold any character, the ones a key could be built with included. Every
    distinct outcome over such symbols has its own key, and equal outcomes share one."""
    awkward = ["A", "B", "C", "A-B", "B-C", "A-B-C", "A:5", "5", "A:B", 'A","B', "A,B", "A B", "a", "É", "[A", "A]", "A\\", '"']
    specs = []
    for kind in ("forward_return", "forward_volatility", "forward_volume"):
        specs += [OutcomeSpec(kind, s, h) for s in awkward for h in (1, 5, 15)]
    specs += [OutcomeSpec("forward_relative_return", a, h, b) for a in awkward for b in awkward if a != b for h in (1, 5, 15)]
    keys = [spec.key() for spec in specs]
    assert len(set(specs)) == len(specs) and len(set(keys)) == len(keys)
    # the pair that collided when the key was kind:A-B:horizon
    one, two = OutcomeSpec("forward_relative_return", "A-B", 5, "C"), OutcomeSpec("forward_relative_return", "A", 5, "B-C")
    assert f"{one.symbol}-{one.symbol_b}" == f"{two.symbol}-{two.symbol_b}" and one.key() != two.key()
    assert one.key() == '["forward_relative_return","A-B","C",5]' and two.key() == '["forward_relative_return","A","B-C",5]'
    # the order of a pair matters (A minus B is not B minus A), and the key says so
    assert OutcomeSpec("forward_relative_return", "A", 5, "B").key() != OutcomeSpec("forward_relative_return", "B", 5, "A").key()
    # the same outcome, however it was made, has the same key; and the key can be read back
    again = parse_outcome({"horizon": 5, "symbol_b": "C", "symbol": "A-B", "kind": "forward_relative_return"}, awkward)
    assert again.key() == one.key() and json.loads(one.key()) == ["forward_relative_return", "A-B", "C", 5]
    for spec, key in zip(specs, keys):
        parts = json.loads(key)
        assert (parts[0], parts[1], parts[-1]) == (spec.kind, spec.symbol, spec.horizon) and len(parts) == (4 if spec.symbol_b else 3)


def test_outcome_choice_is_validated():
    syms = ["AAA", "BBB"]
    assert parse_outcome({"kind": "forward_return", "symbol": "AAA", "horizon": 5}, syms).key() == '["forward_return","AAA",5]'
    spec = parse_outcome({"kind": "forward_relative_return", "symbol": "AAA", "symbol_b": "BBB", "horizon": 20}, syms)
    assert spec.key() == '["forward_relative_return","AAA","BBB",20]' and spec.as_dict()["symbol_b"] == "BBB"
    for bad in ({"kind": "next_close", "symbol": "AAA", "horizon": 5}, {"kind": "forward_return", "symbol": "ZZZ", "horizon": 5},
                {"kind": "forward_return", "symbol": "AAA", "horizon": 0}, {"kind": "forward_return", "symbol": "AAA", "horizon": 21},
                {"kind": "forward_return", "symbol": "AAA", "horizon": 2.5}, {"kind": "forward_return", "symbol": "AAA", "horizon": True},
                {"kind": "forward_return", "symbol": "AAA", "horizon": 5, "symbol_b": "BBB"},
                {"kind": "forward_relative_return", "symbol": "AAA", "horizon": 5},
                {"kind": "forward_relative_return", "symbol": "AAA", "symbol_b": "AAA", "horizon": 5},
                {"kind": "forward_return", "symbol": "AAA", "horizon": 5, "from": "x"}, "forward_return", None):
        with pytest.raises(ValueError):
            parse_outcome(bad, syms)
    assert parse_outcome({"kind": "forward_volume", "symbol": "BBB", "horizon": 40}, syms, max_horizon=60).horizon == 40
    menu = outcome_menu(15)
    assert [k["kind"] for k in menu["kinds"]] == [*OUTCOME_KINDS, GROUP_KIND] and menu["horizon"] == {"min": 1, "max": 15, "unit": "bars"}


# ---------- no outcome may hold a quantity that is already known at bar t ----------
#
# On data whose bars are independent draws, nothing known at bar t can say anything about what
# follows. So every signal made only of time-t observables must show no relationship with every
# outcome in the menu. If one does, the outcome has something from bar t or earlier built into it
# and is predictable by arithmetic: the first forward_volume was a ratio to the trailing 20-bar
# mean, and the negative of that mean "predicted" it with a rank correlation of 0.44 on noise.

NOISE_BARS = 6000
NOISE_SEEDS = (11, 12, 13)
NOISE_HORIZONS = (1, 5, 20)
Z = 4.0        # the bound is Z standard errors; with fixed seeds the test gives the same answer every time


def noise_market(seed: int, bars: int = NOISE_BARS, funds=(("AAA", 50.0), ("BBB", 20.0))):
    """Funds whose bars are independent draws: close-to-close returns, overnight gaps and
    volumes are each independent from bar to bar, and of one another."""
    rng = np.random.default_rng(seed)
    closes, opens, volumes = {}, {}, {}
    for symbol, start in funds:
        close = start * np.exp(np.cumsum(rng.normal(0.0, 0.01, bars)))
        previous = np.concatenate(([start], close[:-1]))
        closes[symbol] = close
        opens[symbol] = previous * np.exp(rng.normal(0.0, 0.004, bars))
        volumes[symbol] = np.exp(rng.normal(13.0, 0.5, bars))
    return build_market(bars_frame(closes, calendar=False, opens=opens, volumes=volumes), splits_frame(), dividends_frame())


def observables(market, symbol: str) -> dict[str, np.ndarray]:
    """Signals made only of what is known at the close of bar t."""
    close, volume = pd.Series(market.column(symbol, "close")), pd.Series(market.column(symbol, "volume"))
    r = np.log(close / close.shift(1))
    out = {}
    for name, quantity in (("return", r), ("absolute return", r.abs()), ("volume", volume)):
        for n in (5, 20):
            mean = quantity.rolling(n).mean()
            out[f"mean {name} over {n}"] = mean
            out[f"minus mean {name} over {n}"] = -mean
            out[f"one over mean {name} over {n}"] = 1.0 / mean
    for n in (5, 20):
        out[f"trailing return over {n}"] = close / close.shift(n) - 1
        out[f"realised volatility over {n}"] = r.rolling(n).std()
    out["last volume"] = volume
    out["last return"] = r
    return {f"{symbol} {k}": v.to_numpy() for k, v in out.items()}


def spec_for(kind: str, horizon: int) -> OutcomeSpec:
    """An outcome of this kind on the noise market, whatever the kind needs."""
    doc = {"kind": kind, "symbol": "AAA", "horizon": horizon}
    try:
        return parse_outcome(doc, ["AAA", "BBB"])
    except ValueError:
        return parse_outcome(dict(doc, symbol_b="BBB"), ["AAA", "BBB"])


def strongest(market, outcome: np.ndarray, extra: dict | None = None) -> tuple[str, float, int]:
    """The time-t signal with the largest absolute rank correlation with the outcome."""
    signals = {**observables(market, "AAA"), **observables(market, "BBB"), **(extra or {})}
    worst = ("", 0.0, 0)
    for name, values in signals.items():
        both = np.isfinite(values) & np.isfinite(outcome)
        rho = spearman(values[both], outcome[both])
        assert rho is not None and both.sum() > NOISE_BARS - 100, name
        if abs(rho) > abs(worst[1]):
            worst = (name, rho, int(both.sum()))
    return worst


def noise_bound(horizon: int, bars: int) -> float:
    """Z standard errors of a rank correlation between unrelated series. Outcomes of
    neighbouring bars overlap over a horizon of h bars, which leaves at least bars / h
    independent observations however slowly the signal moves."""
    return Z * math.sqrt(horizon / bars)


@pytest.mark.parametrize("seed", NOISE_SEEDS)
def test_no_outcome_in_the_menu_is_predictable_from_what_is_known_at_bar_t(seed):
    market = noise_market(seed)
    kinds = [k["kind"] for k in outcome_menu()["kinds"]]
    # a kind added to the menu is tested here too; the group kind in the next test
    assert set(kinds) == {*OUTCOME_KINDS, GROUP_KIND}
    for kind in OUTCOME_KINDS:
        for horizon in NOISE_HORIZONS:
            spec = spec_for(kind, horizon)
            outcome = outcome_values(market, spec)
            name, rho, bars = strongest(market, outcome, {"the baseline predictor": baseline_values(market, spec)})
            assert abs(rho) < noise_bound(horizon, bars), (
                f"{kind}, horizon {horizon}: '{name}' has rank correlation {rho:+.3f} with the outcome on "
                f"independent draws (bound {noise_bound(horizon, bars):.3f}); the outcome holds something known at bar t")


@pytest.mark.parametrize("seed", NOISE_SEEDS)
def test_nor_is_the_order_of_a_groups_later_returns(seed):
    """The same for a group: no ranking of independent funds by what is known at bar t agrees with
    the order of their later returns. A day's rank correlation across n unrelated funds has
    standard deviation 1 / sqrt(n - 1)."""
    funds = tuple(f"F{i}" for i in range(6))
    market = noise_market(seed, funds=[(f, 50.0) for f in funds])
    known = [observables(market, f) for f in funds]
    rankings = {name[3:]: np.column_stack([known[i][f"{f} {name[3:]}"] for i, f in enumerate(funds)]) for name in known[0]}
    for horizon in NOISE_HORIZONS:
        spec = GroupSpec(funds, horizon)
        outcome = group_outcomes(market, spec)
        for name, values in {**rankings, **group_baselines(market, spec)}.items():
            daily = daily_correlations(values, outcome)
            daily = daily[np.isfinite(daily)]
            assert len(daily) > NOISE_BARS - 200, name
            bound = noise_bound(horizon, len(daily)) / math.sqrt(len(funds) - 1)
            assert abs(daily.mean()) < bound, (name, horizon, daily.mean(), bound)


def test_the_noise_test_catches_an_outcome_divided_by_trailing_volume():
    """The defect this test was written for, kept as proof that the test would catch it again."""
    market = noise_market(NOISE_SEEDS[0])
    volume = market.column("AAA", "volume")
    trailing = pd.Series(volume).rolling(20).mean().to_numpy()
    flawed = forward_volume(volume, 5) / trailing             # future volume as a ratio to the last 20 bars
    name, rho, bars = strongest(market, flawed)
    assert name.endswith("mean volume over 20") and abs(rho) > 0.35        # the trailing mean, either way up
    assert abs(rho) > 3 * noise_bound(5, bars)                             # far outside what the test allows
    sound = strongest(market, forward_volume(volume, 5))
    assert abs(sound[1]) < noise_bound(5, sound[2])
