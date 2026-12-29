"""The strength expected of a signal from here on (engine/ranking/strength.py)."""
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from engine.config import ConfigError
from engine.ranking import evidence, listing, proof, strength
from engine.ranking.evidence import Result, new_results, running_total
from engine.ranking.model import Pair
from engine.ranking.strength import PIECES, Forecast, Settings, Start
from tests.test_ranking import RETURN, VOLATILITY, card, layout, world  # noqa: F401 - the fixture
from tests.test_ranking_shuffle import with_shuffles

FIXED = Settings(Start(0.5, 0), Start(4.0, 0), Start(2.0, 0), {VOLATILITY: Start(-1.0, 0)}, {"finder_t": Start(0.6, 0), "shuffle": Start(0.3, 0)})


def drawn(rng, count, sessions, kind=RETURN, kept=1.0, years=9.0):
    """Signals whose later strength is `kept` times what their finder's years showed, give or take."""
    out = []
    for n in range(count):
        t = 2 + abs(rng.normal())
        true = kept * t / math.sqrt(years) + rng.normal(0, 0.1)
        out.append(Pair(kind, f"{kind}-{n % sessions}", t, rng.normal(true * math.sqrt(3.0)), 3.0, None, years))
    return out


# ---------- the formula ----------

def test_with_fixed_settings_it_is_the_formula():
    pairs = [Pair(RETURN, "a", 3.0, 1.5, 4.0, 2.0, 9.0), Pair(VOLATILITY, "b", 3.0, None, 0.0, None, 16.0)]
    f = Forecast(pairs, FIXED)
    searched = (0.6 * 3.0 + 0.3 * 2.0) * 3.0
    below = 0.5 * 9 + 4 + 4
    one = f.strength(0)
    assert one.expected == pytest.approx((0.5 * searched - 2.0 + 1.5 * 2.0) / below)
    assert one.high - one.expected == pytest.approx(1.6449 / math.sqrt(below), rel=1e-4) == one.expected - one.low
    assert f.strength(0, later=False).expected == pytest.approx((0.5 * searched - 2.0) / (0.5 * 9 + 4))
    # no shuffle: the finder's t stands in for it; and this kind has its own `picked`
    assert f.strength(1).expected == pytest.approx((0.5 * 0.9 * 3.0 * 4.0 + 1.0) / (0.5 * 16 + 4))


def test_age_and_a_good_recent_stretch_earn_nothing_and_a_signal_that_fades_loses_its_strength():
    def expected(*unseen):
        total = running_total(*unseen)
        return Forecast([Pair(RETURN, "a", 3.0, total.t, total.years)], FIXED).strength(0).expected

    good, bad = Result(2.0, 4.0), Result(-1.0, 4.0)
    assert expected(good, bad) == pytest.approx(expected(bad, good))                              # the order in time says nothing
    assert expected(good) > expected(good, Result(0.0, 4.0)) > expected(good, Result(0.0, 40.0)) > 0
    assert expected(good, Result(-3.0, 9.0)) < 0                                                  # and no rule drops it


def test_a_running_total_is_the_sum_over_the_years():
    total = running_total(Result(2.0, 4.0), None, Result(1.0, 9.0))
    assert (total.t * math.sqrt(total.years), total.years) == pytest.approx((2 * 2 + 1 * 3, 13.0)) and running_total(None, None) is None


# ---------- what is learned ----------

def test_leaving_a_session_out_is_a_fit_without_it_and_the_forecast_never_reads_the_answer():
    rng = np.random.default_rng(1)
    pairs = with_shuffles(drawn(rng, 24, 6) + drawn(rng, 12, 4, VOLATILITY), rng)
    whole, i = Forecast(pairs), 7
    rest = [p for p in pairs if p.session != pairs[i].session]
    for later in (True, False):
        one, other = whole.strength(i, left_out=True, later=later), Forecast(rest + [pairs[i]] if later else [*rest, replace(pairs[i], later_t=None)]).strength(len(rest), later=later)
        assert (one.expected, one.low, one.high) == pytest.approx((other.expected, other.low, other.high), abs=2e-3)      # their grids may differ
    changed = [replace(p, later_t=9.0) if p.session == pairs[i].session else p for p in pairs]
    one, other = (f.strength(i, left_out=True, later=False) for f in (whole, Forecast(changed)))
    assert (one.expected, one.low, one.high) == pytest.approx((other.expected, other.low, other.high), rel=1e-5)      # how far the grid reaches is seen from all


def test_each_kind_finds_its_own_caution_and_one_with_few_signals_stays_near_the_start():
    keeps, lost = [], []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        found = Forecast(drawn(rng, 80, 20) + drawn(rng, 80, 20, VOLATILITY, kept=0.0)).settings_found()
        keeps.append(found[f"caution, {RETURN}"].expected)
        lost.append(found[f"caution, {VOLATILITY}"].expected)
    assert max(keeps) < 8 and min(lost) > 20                               # one kind keeps its strength, the other had none
    few = Forecast(drawn(np.random.default_rng(9), 2, 1)).settings_found()
    assert 7 < few[f"caution, {RETURN}"].expected < 20 and abs(few[f"finder_t, {RETURN}"].expected - 0.5) < 0.05


def test_a_kind_with_few_signals_leans_on_the_others_unless_it_has_a_belief_of_its_own():
    rng = np.random.default_rng(3)
    others = [p for k in (RETURN, "forward_group_return") for p in drawn(rng, 80, 20, k)]
    few = drawn(rng, 1, 1, VOLATILITY)
    alone, beside = (Forecast(pairs).settings_found()[f"caution, {VOLATILITY}"].expected for pairs in (few, others + few))
    own = Forecast(others + few, replace(Settings(), caution_by_kind={VOLATILITY: Start(30.0, 0.1)})).settings_found()
    assert beside < alone - 2 and own[f"caution, {VOLATILITY}"].expected == pytest.approx(30, rel=0.05)


def strong_and_weak(rng):
    """Two kinds as far apart as an instance's may be: one of 1.5 a year, and one of 0.1, chosen out of many."""
    def of(kind, mean, spread, noise):
        out = []
        for n in range(80):
            t = 0.0
            while t < 2:
                true = mean + spread * rng.normal()
                t = rng.normal(true * 3, noise)
            out.append((Pair(kind, f"{kind}-{n % 20}", t, rng.normal(true * math.sqrt(3), noise), 3.0, None, 9.0), true))
        return out

    return of(VOLATILITY, 1.5, 0.5, 1.3) + of(RETURN, 0.1, 0.1, 1.0)


def test_kinds_several_fold_apart_are_each_told_right():
    """One caution for all of them read the weak kind twice too high and the strong one too low."""
    off = {VOLATILITY: [], RETURN: []}
    for seed in range(6):
        pairs, true = zip(*strong_and_weak(np.random.default_rng(seed)))
        f = Forecast(pairs)
        for i, p in enumerate(pairs):
            off[p.kind].append(f.strength(i).expected - true[i])
    assert abs(np.mean(off[VOLATILITY])) < 0.12 and abs(np.mean(off[RETURN])) < 0.08


def test_a_grid_reaches_further_where_its_edge_counts_and_says_where_it_ends():
    pairs, _ = zip(*strong_and_weak(np.random.default_rng(1)))
    tight = replace(Settings(), caution=Start(400.0, 0.2), caution_by_kind={VOLATILITY: Start(400.0, 0.2)})
    f = Forecast(pairs, tight)
    found = f.settings_found()[f"caution, {VOLATILITY}"]
    assert len(f._caution[VOLATILITY].nodes) > len(strength.NODES) and found.edge == -1 and found.high > found.low
    assert "NOT KNOWN: the lowest value tried still counts" in listing._found(found, tight.caution)
    usual = Forecast(pairs).settings_found()
    assert all(v.edge == 0 and v.high > v.low for name, v in usual.items() if not name.startswith("picked"))
    assert "NOT KNOWN" not in listing._found(usual[f"caution, {VOLATILITY}"], Settings().caution)
    assert listing._found(usual[f"picked, {RETURN}"], Settings().picked) == "1 (set, not learned)"
    grid = strength._Grid(0.7, 0.4, 1.0)                                    # 1 is the end and no edge
    assert grid.values[-1] == 1.0 and grid.values[-2] < 1.0 and grid.edge(np.eye(len(grid.values))[-1]) == 0
    assert np.exp(grid.belief).sum() == pytest.approx(np.exp(-0.5 * strength.NODES ** 2).sum())


def test_the_weight_goes_to_the_reading_that_tells():
    answers = {}
    for name in ("finder_t", "shuffle"):
        rng = np.random.default_rng(4)
        pairs = []
        for n in range(400):
            t, z = 2 + 2 * rng.random(), 2 + 2 * rng.random()
            pairs.append(Pair(RETURN, str(n % 80), t, rng.normal(math.sqrt(3) * {"finder_t": t, "shuffle": z}[name] / 3), 3.0, z, 9.0))
        found = Forecast(pairs).settings_found()
        answers[name] = found[f"shuffle, {RETURN}"].expected - found[f"finder_t, {RETURN}"].expected
    assert answers["finder_t"] < -0.2 and answers["shuffle"] > 0.2


def test_another_piece_of_evidence_is_a_line_and_a_belief(monkeypatch):
    rng = np.random.default_rng(5)
    pairs = drawn(rng, 200, 50, kept=0.0)
    told = {id(p): p.later_t / math.sqrt(3) * 3 + rng.normal() for p in pairs}          # knows the later years, more or less
    monkeypatch.setitem(PIECES, "related", lambda p: told.get(id(p)))
    settings = replace(Settings(), weights={**Settings().weights, "related": Start(0.0, 0.3)})
    with_it, found = Forecast(pairs, settings), Forecast(pairs, settings).settings_found()
    monkeypatch.delitem(PIECES, "related")
    assert found[f"related, {RETURN}"].low > 0.05 and with_it.strength(0, left_out=True, later=False).expected != Forecast(pairs).strength(0, left_out=True, later=False).expected


# ---------- is it honest? ----------

def test_on_made_up_records_the_strength_comes_true_and_the_range_holds_it():
    made = proof.on_made_up(with_shuffles(layout(24, 5), np.random.default_rng(3)), seed=11, records=60)
    assert len(made["strengths"]) == 3 and not proof.why_off([], made["strengths"]) and 0.85 < made["inside"] < 0.96
    for b in made["strengths"]:
        assert abs(b.said - b.came) < 0.08, b
    for name, parts in made["strength_corners"]:
        assert all(abs(b.said - b.came) < 0.25 for b in parts), name
    assert {name for name, _ in made["strength_corners"]} >= {"few signals are real and those weakly", "many signals are real but weakly",
                                                              "the shuffle says nothing beyond the finder's t", "the shuffle says something beyond it"}
    assert abs(made["order"][0] - made["order"][1]) < 0.06


def test_strengths_that_do_not_come_true_are_caught_and_said(monkeypatch):
    rng = np.random.default_rng(6)
    cards = [card(n, 2 + rng.random(), rng.normal(0.8), symbol=f"F{n}") for n in range(1, 61)]
    monkeypatch.setattr(proof, "LEAST_RECORDS", 5), monkeypatch.setattr(proof, "MOST_RECORDS", 5)
    assert "came" in "\n".join(listing._strength_check(listing.ranked("curated", cards, {}, {})))
    right = strength.Forecast.strength
    monkeypatch.setattr(strength.Forecast, "strength", lambda self, i, **k: replace(right(self, i, **k), expected=right(self, i, **k).expected + 2.0))
    found = listing.ranked("curated", cards, {}, {})
    assert len(found.off) == 2 and "DO NOT READ THE STRENGTHS AS SIZES" in "\n".join(listing.report(found))


def test_a_kind_is_judged_by_itself_and_by_made_up_kinds_about_as_strong(monkeypatch):
    fine, high = [proof.Band(50, 0.3, 0.28, 0.2, 0.4)], [proof.Band(50, 0.4, 0.15, 0.1, 0.2)]
    made = {"apart": [(0.1, high, 0.9, (0.2, 0.2)), (0.3, fine, 0.9, (0.4, 0.4)), (1.5, fine, 0.9, (0.8, 0.8))]}
    assert [proof.about_as_strong(made, [s])[0] for s in (-0.2, 0.12, 0.25, 1.1)] == [0.1, 0.1, 0.3, 1.5] and proof.about_as_strong({"apart": []}, [1.0]) is None
    assert proof.why_off(fine, fine) == [] and "own signals" in proof.why_off(high, fine)[0]
    assert proof.why_off([], fine, (0.1, high)) == ["in made-up kinds about as strong as this one (0.1 a year) it was off by more than 0.1 a year and 15%"]
    assert proof.why_off([], [proof.Band(50, 1.7, 1.9, 1.8, 2.0)]) == []                                 # an eighth of a strong one
    rng = np.random.default_rng(8)
    cards = [card(n, 2 + rng.random(), rng.normal(0.5), kind, symbol=f"F{n}", run=f"run-{n % 12}") for n in range(1, 41)
             for kind in [RETURN if n % 2 else "forward_relative_return"]]
    monkeypatch.setattr(proof, "LEAST_RECORDS", 6), monkeypatch.setattr(proof, "MOST_RECORDS", 6)
    found = listing.ranked("curated", cards, {}, {})
    found.off, found.off_by_kind = [], {RETURN: ["it was off"]}
    text = "\n".join(listing.report(found))
    assert "DO NOT READ THE STRENGTHS ON RETURN AS SIZES, only their order, because it was off." in text and "ON RELATIVE RETURN" not in text
    assert text.count("(size in doubt)") == 20 and text.count("%  sig-") + text.count(")  sig-") == 40
    assert "DO NOT READ" not in "\n".join(listing.report(found, kind="forward_relative_return"))
    checks = text.split("The same by kind, in halves")[1]
    assert "    return, 20 signals: " in checks and "    relative return, 20 signals: " in checks and "0.1 a year: " in checks
    assert "caution, in years without any strength" in text and "taken off 1 (set, not learned)" in text


# ---------- new days, and the settings ----------

def test_the_last_run_of_new_days_counts_as_unseen_years(world):  # noqa: F811
    for number in (1, 2):
        world.ledger.write_signal({k: v for k, v in card(number, 3.0, 1.0, symbol=f"F{number}").items() if k != "signal_id"}, "def signal(data):\n    return 1\n")
    before = listing.expected_strengths(world.inst, ["sig-0001", "sig-0002"], cards_only=True)
    row = {"signal_id": "sig-0001", "days": 126, "average_day": 0.2}
    world.ledger.add_new_days([dict(row, range_90=[-0.6, -0.2], average_day=-0.4)])
    world.ledger.add_new_days([dict(row, range_90=[0.1, 0.3]), {"signal_id": "sig-0002", "days": 12, "average_day": 0.9, "range_90": None}])
    assert new_results(world.ledger.new_days()) == {"sig-0001": Result(pytest.approx(0.2 / (0.1 / 1.6449)), 0.5)}
    # a later run in which a signal has no range, or was not measured, takes away what the earlier one said
    for last in ({"days": 12, "average_day": 0.2, "range_90": None}, {"days": 0}):
        assert new_results([*world.ledger.new_days(), {"signal_id": "sig-0001", **last}]) == {}
    after = listing.expected_strengths(world.inst, ["sig-0001", "sig-0002"], cards_only=True)
    assert after["sig-0001"].expected > before["sig-0001"].expected + 0.05
    whole, without = (listing.ranking(world.inst, "curated", cards_only=True, new_days=way) for way in (True, False))
    assert {e.signal_id: round(e.later.years, 3) for e in whole.entries} == {"sig-0001": 3.5, "sig-0002": 3.0}
    assert {e.later.years for e in without.entries} == {3.0} and "unseen 3.5 years, 0.5 of them new days" in "\n".join(listing.report(whole))


def test_the_runs_of_new_days_are_read_in_the_order_they_were_kept(world):  # noqa: F811
    world.ledger.add_new_days([{"signal_id": "sig-0001", "days": 1}])
    folder = world.ledger.path / "new_days"
    (folder / "0001.jsonl").rename(folder / "9999.jsonl")
    assert world.ledger.add_new_days([{"signal_id": "sig-0001", "days": 2}]) == "new_days/10000.jsonl"
    assert [row["days"] for row in world.ledger.new_days()] == [1, 2]


def test_the_settings():
    def settings(**raw):
        return listing.believed(SimpleNamespace(data_settings={"ranking": raw}))[1]

    assert settings() == Settings()
    some = settings(caution=[3, 0.2], picked_by_kind={"group return": [2, 0]}, weights={"shuffle": [0.8, 0.1]}, caution_by_kind={"volume": [2, 0.5]})
    assert some.caution_by_kind == {"forward_volume": Start(2.0, 0.5)}
    assert some.caution == Start(3.0, 0.2) and some.picked_by_kind == {"forward_group_return": Start(2.0, 0.0)}
    assert some.weights == {"finder_t": Settings().weights["finder_t"], "shuffle": Start(0.8, 0.1)} and some.picked == Settings().picked
    for wrong in ({"caution": [0, 1]}, {"caution": 4}, {"searched_year": [1.5, 0]}, {"picked": [1, -1]}, {"picked": ["a", 1]}, {"weights": {"costs": [1, 1]}},
                  {"picked_by_kind": {"forward_return": [1, 1]}}, {"caution_by_kind": {"volume": [0, 1]}}, {"weights": [1, 1]}, {"half": [1, 1]}):
        with pytest.raises(ConfigError, match="ranking"):
            settings(**wrong)


def test_near_copies_share_their_years_and_new_days():
    new = {"sig-0001": Result(1.0, 1.0)}
    one = evidence.entry([card(1, 3.0, 2.0), card(2, 3.0, 2.0)], None, new)
    assert one.pair.finder_years == pytest.approx(10.0) and one.pair.later_years == pytest.approx(3.5) and one.new_years == 0.5
