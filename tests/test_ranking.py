"""The owner's ranking of signals by the chance that they are real (engine/ranking)."""
import math

import numpy as np
import pytest

from engine import cli, runs
from engine.ranking import evidence, listing, proof
from engine.ranking.evidence import Values, near_copies, results
from engine.ranking.model import Fit, Pair
from engine.sandbox import lockdown
from engine.storage import open_storage
from tests.paperkit import FUNDS, SEEN, World

RETURN, VOLATILITY = "forward_return", "forward_volatility"


def span(result, t):
    """A 90% range that gives this result this t."""
    half = 1.6449 * abs(result / t)
    return [result - half, result + half]


def card(number, finder_t=3.0, later_t=1.0, kind=RETURN, symbol="AAA", horizon=5, run=None, way=1, **more):
    """A signal card with results of these sizes. way -1: lower values come before higher outcomes."""
    own, after = way * 0.05, way * math.copysign(0.03, later_t or 1)
    unseen = {"unavailable": "made up"} if later_t is None else {
        "last_day": str(SEEN), "measurements": {"usable_bars": 756, "rank_correlation": 0.5, "rank_correlation_range_90": [0.4, 0.6]},
        "judged": {"rule": 2, "result_less_lean": after, "range_90": span(after, later_t)}}
    return {"signal_id": f"sig-{number:04d}", "title": f"signal {number}", "store": "curated", "seen_through": str(SEEN),
            "run": run or f"run-{number // 3}", "outcome": {"kind": kind, "symbol": symbol, "horizon": horizon},
            "measurements": {"usable_bars": 2520, "rank_correlation": own, "rank_correlation_range_90": span(own, finder_t)},
            "unseen": unseen, **more}


# ---------- what is read from a card ----------

def test_results_are_signed_by_the_claim_and_weighed_by_the_range():
    for way in (1, -1):
        finder, after = results(card(1, 3.0, 2.0, way=way))
        assert (finder.t, finder.years, after.t, after.years) == pytest.approx((3.0, 10.0, 2.0, 3.0))
        assert results(card(1, 3.0, -1.5, way=way))[1].t == pytest.approx(-1.5)      # it went against the claim
        assert evidence.direction(card(1, way=way)) == way
    assert results(card(1, later_t=None))[1] is None
    without = card(1)
    without["measurements"]["rank_correlation_range_90"] = None
    assert results(without) is None


def test_the_latest_recheck_and_a_payoff_claim_decide_which_numbers_are_read():
    rechecked = card(1, rechecks=[{"rule": 2, "judged": {"result_less_lean": 0.04, "range_90": span(0.04, 0.5)}}])
    assert results(rechecked)[1].t == pytest.approx(0.5)
    payoff = card(1)
    payoff["outcome"]["claim"] = "payoff"
    payoff["measurements"]["high_low"] = {"mean_difference": -0.01, "mean_difference_range_90": span(-0.01, 4.0)}
    payoff["unseen"]["judged"].update(result_less_lean=-0.02, range_90=span(-0.02, 1.2))
    finder, after = results(payoff)
    assert (finder.t, after.t) == pytest.approx((4.0, 1.2))


def test_nothing_about_costs_profit_or_strategies_is_read():
    cards = [card(n, 2 + n % 3, n % 4 - 1.5) for n in range(1, 13)]
    plain = listing.ranked("curated", cards, {}, {})
    for c in cards:
        c["measurements"].update(turnover={"turnover": 1.9}, trading_cost=0.5, break_even=0.0, high_low={"mean_difference": -9})
        c.update(needs_fast_action=True, strategies_failed=["str-0001"])
    dressed = listing.ranked("curated", cards, {}, {})
    assert [(e.signal_id, e.chance) for e in plain.entries] == [(e.signal_id, e.chance) for e in dressed.entries]


# ---------- the model ----------

def made(rng, kind, count, sessions, telling):
    """Pairs half of which are real; `telling`: the finder's t is then higher."""
    out = []
    for n in range(count):
        real = rng.random() < 0.5
        out.append(Pair(kind, f"{kind}-{n % sessions}", 2 + abs(rng.normal(1.5 * (real and telling), 0.7 if telling else 1.5)),
                        rng.normal(2.5 * real), 3.0))
    return out


def test_it_finds_that_the_finders_t_is_worth_nothing_for_one_kind_and_something_for_another():
    fits = [Fit(made(rng, RETURN, 240, 60, False) + made(rng, VOLATILITY, 120, 40, True))
            for rng in map(np.random.default_rng, range(8))]
    nothing, something = ([f.slope(kind) for f in fits] for kind in (RETURN, VOLATILITY))
    assert abs(np.mean([s for s, _ in nothing])) < 0.2 and np.mean([sure for _, sure in nothing]) > 0.5
    assert min(s for s, _ in something) > 0.8 and max(sure for _, sure in something) < 0.02


def test_the_unseen_result_moves_the_chance_and_more_years_move_it_more():
    base = made(np.random.default_rng(3), RETURN, 60, 20, True)
    tried = [Pair(RETURN, "x", 3.0, t, years) for t, years in ((-1.0, 3.0), (0.5, 3.0), (2.5, 3.0), (None, 0.0), (0.0, 1.0), (0.0, 9.0))]
    fit = Fit(base + tried)
    low, middle, high, none, short, long = (fit.chance(60 + i) for i in range(6))
    assert low < middle < high
    assert none == pytest.approx(fit.chance(63, later=False))
    assert long < short < none                      # nothing seen in nine years says more than nothing in one


def test_leaving_a_session_out_is_a_fit_without_it():
    pairs = made(np.random.default_rng(4), RETURN, 30, 6, True) + made(np.random.default_rng(5), VOLATILITY, 20, 5, True)
    whole = Fit(pairs)
    for session in ("forward_return-2", "forward_volatility-0"):
        rest = Fit([p for p in pairs if p.session != session])
        for kind in (RETURN, VOLATILITY):
            assert np.allclose(whole.weights(kind, session), rest.weights(kind))
        i = next(i for i, p in enumerate(pairs) if p.session == session)
        alone = Fit([p for p in pairs if p.session != session] + [pairs[i]])
        assert whole.chance(i, left_out=True) == pytest.approx(alone.chance(len(alone.pairs) - 1))


def test_the_forecast_of_the_unseen_result_matches_draws():
    fit = Fit([Pair(RETURN, "a", 3.0, 1.0, 3.0)])
    said = fit.held_up(0, left_out=False)
    rng, weights = np.random.default_rng(0), fit.weights(RETURN)
    from engine.ranking.model import MIDDLE_T, PARTS, SIZES, SLOPES, STARTS
    a, b, s = np.unravel_index(rng.choice(weights.size, 200_000, p=weights.ravel()), weights.shape)
    real = rng.random(200_000) < 1 / (1 + np.exp(-(STARTS[a] + SLOPES[b] * (3.0 - MIDDLE_T))))
    t = real * rng.choice(PARTS, 200_000) * SIZES[s] * math.sqrt(3.0) + rng.normal(size=200_000)
    assert said == pytest.approx((t >= 1.6449).mean(), abs=0.006)


# ---------- the proof ----------

def layout(sessions, per):
    return [Pair(VOLATILITY if (s + n) % 3 == 0 else RETURN, str(s), 3.0, 1.0, 3.0) for s in range(sessions) for n in range(per)]


def test_the_chances_hold_on_made_up_signals_whose_truth_is_known():
    found = proof.on_made_up(layout(40, 3), seed=7, records=60)
    judged = [b for b in found["bands"] if b.count >= proof.LEAST_IN_BAND]
    assert len(judged) == 5
    for b in judged:
        assert abs(b.said - b.came) < proof.MOST_OFF, b


def test_a_dishonest_chance_is_caught_and_not_shown(monkeypatch):
    right = Fit.chance
    monkeypatch.setattr(Fit, "chance", lambda self, i, **k: right(self, i, **k) ** 0.4)     # too sure of everything
    fit = Fit(made(np.random.default_rng(6), RETURN, 60, 20, True))
    assert any("made-up records" in why for why in proof.why_not(fit, [], proof.on_made_up(fit.pairs, records=30)))


def test_a_forecast_this_store_contradicts_is_caught():
    rng = np.random.default_rng(8)
    pairs = [Pair(RETURN, str(n % 30), 3.0, rng.normal(), 3.0) for n in range(90)]
    fit = Fit(pairs)
    fine = proof.on_the_store(fit, listing.THREE_LOOKS)
    assert len(fine) == 3 and sum(b.count for b in fine) == 90
    assert not any("this store's own" in why for why in proof.why_not(fit, fine, {"bands": []}))
    fit.held_up = lambda i, left_out=True: 0.9
    assert any("this store's own" in why for why in proof.why_not(fit, proof.on_the_store(fit, listing.THREE_LOOKS), {"bands": []}))


def test_too_few_pairs_give_an_order_and_no_chances():
    cards = [card(1, 4.0, 2.5), card(2, 2.2, -1.0), card(3, 3.0, None)]
    found = listing.ranked("curated", cards, {}, {})
    text = "\n".join(listing.report(found))
    assert [e.signal_id for e in found.entries] == ["sig-0001", "sig-0003", "sig-0002"]
    assert "NOT SHOWN AS CHANCES" in text and "only 2 signals from 1 sessions" in text
    rows = [line for line in text.splitlines() if "| signal" in line]
    assert len(rows) == 3 and not any("%" in row for row in rows)
    assert "makes it" not in text


# ---------- near-copies, and what a signal adds ----------

def series(rng, days=800, memory=0.9):
    out = np.zeros(days)
    for t, e in enumerate(rng.normal(size=days)):
        out[t] = memory * out[t - 1] + e
    return out


def test_near_copies_share_their_luck_and_count_once():
    rng = np.random.default_rng(1)
    x, moves, other = series(rng), rng.normal(size=800), rng.normal(size=800)
    twin = moves + 0.2 * rng.normal(size=800)

    def held(r, h):
        return np.array([r[t + 1:t + 1 + h].sum() if t + h < 800 else np.nan for t in range(800)])

    days = list(range(800))
    values = {"sig-0001": Values(days, x, held(moves, 5)), "sig-0002": Values(days, -x, held(moves, 6)),
              "sig-0003": Values(days, x, held(twin, 5)), "sig-0004": Values(days, x, held(other, 5)),
              "sig-0005": Values(days, series(rng), held(moves, 5))}
    cards = [card(1, 3.0, 2.0), card(2, 5.0, 1.0, horizon=6, way=-1), card(3, 4.0, 0.0001, symbol="BBB"), card(4, symbol="CCC"),
             card(5), card(6, duplicate_of="sig-0005")]
    found = near_copies(cards, values)
    assert [[c["signal_id"] for c in group] for group in found] == [["sig-0001", "sig-0002", "sig-0003"], ["sig-0004"],
                                                                    ["sig-0005", "sig-0006"]]
    together = evidence.entry(found[0])
    assert together.finder.t == pytest.approx(4.0) and together.later.t == pytest.approx(1.0, abs=1e-3)


def test_a_signal_adds_what_those_above_it_do_not_hold():
    rng = np.random.default_rng(5)
    a, b = rng.normal(size=1500), rng.normal(size=1500)
    y, days = 0.5 * a + 0.3 * b + rng.normal(size=1500), list(range(1500))
    values = {"sig-0001": Values(days, a, y), "sig-0002": Values(days, a + 0.3 * rng.normal(size=1500), y),
              "sig-0003": Values(days, -b, y), "sig-0004": Values(days, b, y)}
    ranked = [evidence.entry([c]) for c in (card(1), card(2), card(3, way=-1), card(4, symbol="BBB"))]
    evidence.add_to_those_above(ranked, values)
    first, copy, new, elsewhere = (e.adds for e in ranked)
    assert first["above"] == elsewhere["above"] == 0 and copy["above"] == 1 and new["above"] == 2
    assert first["beside"] == pytest.approx(first["alone"]) and first["new"] == pytest.approx(1.0)
    assert copy["alone"] > 0.35 and abs(copy["beside"]) < 0.06 and copy["new"] < 0.15
    assert new["alone"] > 0.2 and new["beside"] > 0.2 and new["new"] > 0.95


# ---------- the command ----------

@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path / "ranking", monkeypatch)


@pytest.mark.skipif(not lockdown.support()["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp")
def test_the_command_recomputes_on_development_days_and_writes_nothing(world, capsys, monkeypatch):
    copies = []
    real = runs.build_working_copy

    def capped(storage, cache, cap, *args, **kwargs):
        copies.append(cap)
        return real(storage, cache, cap, *args, **kwargs)

    monkeypatch.setattr(runs, "build_working_copy", capped)
    codes = [f'def signal(data):\n    return data.series("{f}").pct_change({n})\n' for f in FUNDS[:2] for n in (3, 4, 20)]
    for number, code in enumerate(codes + ["def signal(data):\n    return 1 / 0\n"]):
        if number % 3 == 0:
            run = runs.start_run(world.inst, open_storage(world.inst), "finder", "curated")["id"]
            runs.end_run(world.inst, run)
        fields = card(number + 1, 3 + number / 10, 1.0, symbol=FUNDS[0], horizon=1, run=run)
        world.ledger.write_signal({k: v for k, v in fields.items() if k != "signal_id"}, code)
    copies.clear()
    before = world.ledger.commit_count()
    assert cli.main(["signals", "rank", "--instance", str(world.inst.path), "--store", "curated", "--parallel", "2"]) == 0
    out = capsys.readouterr().out
    assert copies == [SEEN] and world.ledger.commit_count() == before
    assert not list(world.inst.cache_dir.glob("workingcopy-*"))
    assert "7 signals" in out and "Counted once with its near-copies" in out and "sig-0002" in out
    assert "beside the" in out and "of its movement is its own" in out
    assert "sig-0007: its stored code does not run to the end" in out
    assert cli.main(["signals", "rank", "--instance", str(world.inst.path), "--store", "curated", "--cards-only", "--top", "2"]) == 0
    out = capsys.readouterr().out
    assert "Nothing was recomputed" in out and "and 5 more" in out
    assert cli.main(["signals", "rank", "--instance", str(world.inst.path), "--store", "noise"]) == 0
    assert "no registered signals" in capsys.readouterr().out
