"""The shuffle as evidence in the owner's ranking (engine/ranking/shuffle.py)."""
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from engine import groups
from engine.config import ConfigError
from engine.measure import partial_spearman, rank
from engine.payoff import high_and_low
from engine.ranking import evidence, listing, proof, shuffle
from engine.ranking.evidence import Values, shuffled
from engine.ranking.model import LEAST_FOR_LINE, Belief, Fit, Pair, steps
from engine.ranking.shuffle import LEAST_MOVE, strength
from engine.ranking.strength import Settings
from tests.study_confirmation import slow
from tests.test_ranking import RETURN, VOLATILITY, card, layout, span

DAYS = 400


def payoff(x, y):
    high, low = high_and_low(x, np.ones(len(x), dtype=bool))
    return y[high].mean() - y[low].mean()


def by_hand(statistic, x, gap, moves=None):
    """Every move tried one by one."""
    n = len(x)
    moved = np.array([statistic(np.roll(x, k, axis=0)) for k in (range(gap, n - gap + 1) if moves is None else moves)])
    return statistic(x), (statistic(x) - moved.mean()) / moved.std()


@pytest.mark.parametrize("horizon", [5, 40])
def test_it_is_the_cards_own_statistic_among_those_with_the_values_moved(horizon):
    rng = np.random.default_rng(1)
    x, base = slow(rng, 0.9, DAYS), slow(rng, 0.95, DAYS)
    y, gap = 0.2 * x + 0.5 * base + rng.normal(size=DAYS), max(LEAST_MOVE, horizon)
    assert strength(x, y, None, horizon, False) == pytest.approx(by_hand(lambda v: np.corrcoef(rank(v), rank(y))[0, 1], x, gap))
    assert strength(x, y, None, horizon, True) == pytest.approx(by_hand(lambda v: payoff(v, y), x, gap))
    assert strength(x, y, base, horizon, False) == pytest.approx(
        by_hand(lambda v: partial_spearman(v, y, [base]), x, gap))


def test_a_ranking_of_funds_is_moved_as_whole_days():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(DAYS, 6))
    y = 0.1 * x + rng.normal(size=(DAYS, 6))
    moves = np.unique(np.linspace(LEAST_MOVE, DAYS - LEAST_MOVE, shuffle.GROUP_MOVES).astype(int))
    own, z = strength(x, y, None, 5, False)
    assert (own, z) == pytest.approx(by_hand(lambda v: groups.daily_correlations(v, y).mean(), x, 0, moves))
    assert z > 2


def test_days_without_a_value_are_left_out_and_too_few_give_nothing():
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=DAYS), rng.normal(size=DAYS)
    gaps_x, gaps_y = x.copy(), y.copy()
    gaps_x[:30], gaps_y[-5:] = np.nan, np.nan
    assert strength(gaps_x, gaps_y, None, 5, False) == pytest.approx(strength(x[30:-5], y[30:-5], None, 5, False))
    assert strength(x[:90], y[:90], None, 5, False) is None and strength(np.ones(DAYS), y, None, 5, False) is None


def test_a_strong_signal_goes_on_rising_and_a_lucky_one_lies_as_a_t_does():
    rng, strong, lucky = np.random.default_rng(4), [], []
    for size in (0.3, 0.6, 1.2):
        x = rng.normal(size=1500)
        strong.append(strength(x, size * x + rng.normal(size=1500), None, 1, False)[1])
    assert 8 < strong[0] < strong[1] < strong[2]                     # beyond all the moves, and still told apart
    for _ in range(300):
        x, e = slow(rng, 0.9, 700), rng.normal(size=705)
        lucky.append(strength(x, np.array([e[t:t + 5].sum() for t in range(700)]), None, 5, False)[1])
    assert abs(np.mean(lucky)) < 0.15 and 0.9 < np.std(lucky) < 1.1


# ---------- what is read ----------

def test_it_is_signed_by_the_claim_and_only_for_the_cards_own_result():
    rng = np.random.default_rng(5)
    x = slow(rng, 0.8, DAYS)
    y = -0.3 * x + rng.normal(size=DAYS)
    one, found = card(1, way=-1), strength(x, y, None, 5, False)
    one["measurements"].update(rank_correlation=found[0], rank_correlation_range_90=span(found[0], 4.0))
    assert shuffled(one, x, y, None, 5) == pytest.approx(-found[1]) and found[1] < -3
    one["measurements"].update(rank_correlation=found[0] / 2, rank_correlation_range_90=span(found[0] / 2, 4.0))
    assert shuffled(one, x, y, None, 5) is None


def test_the_unseen_years_and_every_outcome_that_reaches_into_them_are_left_out(monkeypatch):
    """The values and prices after the finder's last day change, and its shuffle does not."""
    from engine.outcomes import OutcomeSpec, baseline_values, outcome_values
    from tests.study_confirmation import market_of
    from tests.test_ranking import engine_card
    finder, held, answers = 600, 300, {}
    rng = np.random.default_rng(6)
    moves, known = 0.01 * rng.normal(size=finder + held), slow(rng, 0.9, finder + held)
    monkeypatch.setattr(evidence, "strength", lambda x, y, base, *more: answers["read"].append((x, y, base)) or right(x, y, base, *more))
    right = strength
    for kind in (RETURN, VOLATILITY):
        spec = OutcomeSpec(kind, "A", 5)
        answers[kind] = []
        for wild in (False, True):
            r, x = moves.copy(), known.copy()
            if wild:
                r[finder:], x[finder:] = 0.2 * rng.normal(size=held), 9.0 * rng.normal(size=held)
            market, answers["read"] = market_of({"A": np.cumsum(r)}), []
            its = engine_card(1, market, x, spec, finder, held)
            monkeypatch.setattr(evidence, "recomputed", lambda *a, **k: iter([(its, market, x, None)]))
            found, _, failed = evidence.development_values(None, None, [its], finder + held - 1)
            assert not failed and all(len(v) == finder for v in answers["read"][0] if v is not None)
            assert np.isnan(answers["read"][0][1][-5:]).all()                           # their outcomes end later
            answers[kind].append(found["sig-0001"].shuffle)
        assert answers[kind][0] is not None and answers[kind][0] == answers[kind][1]


def test_near_copies_give_the_average_of_their_shuffles():
    values = {f"sig-000{n}": Values([], np.empty(0), np.empty(0), shuffle=s) for n, s in ((1, 2.0), (2, 3.0), (3, None))}
    assert evidence.entry([card(n) for n in (1, 2, 3)], values).pair.shuffle == 2.5
    assert evidence.entry([card(3)], values).pair.shuffle is None and evidence.entry([card(1)]).pair.shuffle is None


def test_kept_values_are_used_and_none_is_added(tmp_path, monkeypatch):
    """`known` reads what a session kept and writes nothing."""
    from engine.tools import kept_values
    from engine.tools.kept_values import KeptValues
    kept = KeptValues.__new__(KeptValues)
    no_series = SimpleNamespace(naming=lambda code: SimpleNamespace(series_names=[]))
    kept._ctx, kept._folder, kept._sandbox = SimpleNamespace(runner=None, whole_data=no_series), tmp_path, []
    monkeypatch.setattr(kept_values, "_same_sandbox", lambda ctx, sandbox: True)
    monkeypatch.setattr(KeptValues, "_work_out", lambda *a: pytest.fail("it was worked out"))
    code = "def signal(data):\n    return data.series('AAA')\n"
    assert kept.known(card(1), None, code, (3,)) is None and not list(tmp_path.iterdir())
    kept._write(kept._own(card(1), None, code), np.array([1.0, 2.0, 3.0]))
    assert list(kept.known(card(1), None, code, (3,))) == [1.0, 2.0, 3.0] and kept.known(card(1), None, code, (4,)) is None


# ---------- what it adds ----------

def with_shuffles(pairs, rng, extra=None):
    """Shuffles that say what the finder's t says, and `extra` on top."""
    extra = np.zeros(len(pairs)) if extra is None else np.asarray(extra)
    return [replace(p, shuffle=0.4 + 0.8 * p.finder_t + 0.3 * (rng.normal() + e)) for p, e in zip(pairs, extra)]


def test_only_what_it_says_beyond_the_finders_t_counts():
    rng = np.random.default_rng(7)
    pairs = [Pair(RETURN, str(n), 2 + abs(rng.normal()), rng.normal(), 3.0) for n in range(60)]
    same = [replace(p, shuffle=0.4 + 0.8 * p.finder_t) for p in pairs]
    assert not steps(same).any()                                    # it only repeats the finder's t
    found = steps(with_shuffles(pairs, rng))
    assert abs(np.corrcoef(found, [p.finder_t for p in pairs])[0, 1]) < 1e-9 and found.std() == pytest.approx(1, abs=0.05)
    turned = [replace(p, later_t=-9.0) for p in with_shuffles(pairs, np.random.default_rng(8))]
    assert np.array_equal(steps(turned), steps(with_shuffles(pairs, np.random.default_rng(8))))        # no unseen result is read
    assert not steps(with_shuffles(pairs[:LEAST_FOR_LINE - 1], rng)).any()


def test_without_values_or_with_the_setting_at_nothing_the_ranking_is_as_it_was():
    rng = np.random.default_rng(9)
    plain = [Pair((RETURN, VOLATILITY)[n % 2], str(n % 9), 2 + abs(rng.normal()), rng.normal(), 3.0) for n in range(40)]
    before, off = Fit(plain), Fit(with_shuffles(plain, rng), Belief(0.0, 0.0))
    assert not before.shuffled and not off.shuffled
    for i in range(40):
        assert before.chance(i) == off.chance(i) and before.chance(i, left_out=True) == off.chance(i, left_out=True)


def test_what_it_adds_is_learned_from_the_unseen_results():
    something, nothing = [], []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        real = rng.random(400) < 0.5
        pairs = [Pair(RETURN, str(n % 80), 2 + abs(rng.normal()), rng.normal(3.0 * r), 3.0) for n, r in enumerate(real)]
        something.append(Fit(with_shuffles(pairs, rng, 1.0 * real)).adds())
        nothing.append(Fit(with_shuffles(pairs, rng)).adds())
    assert min(low for _, low, _ in something) > 0.3
    assert abs(np.mean([middle for middle, _, _ in nothing])) < 0.15 and np.mean([low < 0 < high for _, low, high in nothing]) > 0.6


def test_a_few_pairs_leave_the_belief_as_it_was_and_a_signal_moves_by_its_own_steps():
    rng = np.random.default_rng(10)
    pairs = [Pair(RETURN, str(n), 3.0, None, 0.0) for n in range(20)]
    fit = Fit(with_shuffles(pairs, rng), Belief(0.7, 0.2))
    assert fit.adds()[0] == pytest.approx(0.7) and fit.adds()[1] == pytest.approx(0.7 - 1.6449 * 0.2, abs=0.02)
    high, low = int(np.argmax(fit.steps)), int(np.argmin(fit.steps))
    without = fit.chance(high, shuffle=False)
    assert fit.chance(low) < without == pytest.approx(fit.chance(low, shuffle=False)) and without < fit.chance(high)


def test_the_shuffle_makes_no_chance_less_honest_whether_it_says_something_or_nothing():
    """The same made-up records with and without it. In fifty records a band moves by some points with the draw, and one is
    12 points off either way, so what is compared is how far the chances are off on average over the bands."""
    def miss(bands):
        return sum(b.count * abs(b.said - b.came) for b in bands) / sum(b.count for b in bands)

    pairs, found = with_shuffles(layout(40, 3), np.random.default_rng(3)), []
    for belief in (Belief(0.0, 0.0), Belief(), Belief(0.5, 0.5)):
        made = proof.on_made_up(pairs, seed=7, records=50, belief=belief)
        named = dict(made["corners"])
        found.append([made["bands"], named["the shuffle says nothing beyond the finder's t"], named["the shuffle says something beyond it"]])
    without, *with_it = found
    for some in with_it:
        for bands, before in zip(some, without):
            assert len(bands) == len(before) == 5 and miss(bands) < miss(before) + 0.015


# ---------- the page ----------

def test_the_page_says_what_it_adds_and_each_signal_shows_its_own(monkeypatch):
    monkeypatch.setattr(proof, "LEAST_RECORDS", 5), monkeypatch.setattr(proof, "MOST_RECORDS", 5)
    rng = np.random.default_rng(11)
    cards = [card(n, 2 + rng.random() * 2, rng.normal(), symbol=f"F{n}") for n in range(1, 41)]
    values = {c["signal_id"]: Values([], np.empty(0), np.empty(0), shuffle=3 + rng.normal()) for c in cards}
    found = listing.ranked("curated", cards, values, {})
    found.against = []
    text = "\n".join(listing.report(found))
    assert "40 signals have one" in text and "nothing that can be told from luck. Before them it was believed to be 1.0 times (0.4 to 2.3)" in text
    assert text.count("the shuffle of +") + text.count("the shuffle of -") == 40
    assert text.count("what that t foretells), so ") == 40 and text.count("%, the shuffle ") == 40       # and what it does to the chance
    found.against = ["made up"]
    assert "chance " not in "".join(line for line in listing.report(found) if "| signal" in line)
    off = "\n".join(listing.report(listing.ranked("curated", cards, values, {}, belief=Belief(0.0, 0.0))))
    assert "the setting leaves it out" in off and "the shuffle of +" in off and "steps" not in off
    few = "\n".join(listing.report(listing.ranked("curated", cards[:5], values, {})))
    assert "too few to set against their finder's t" in few
    none = "\n".join(listing.report(listing.ranked("curated", cards, {}, {})))
    assert "no values to shuffle, so the signals are ranked without it" in none and "the shuffle of" not in none


def test_the_setting():
    def believed(**raw):
        return listing.believed(SimpleNamespace(data_settings=raw))[0]

    assert believed() == believed(ranking=None) == Belief(0.0, 0.5) and believed(ranking={"shuffle_adds": 1}) == Belief(1.0, 0.5)
    for wrong in ({"shuffle_adds": "much"}, {"shuffle_spread": -1}, {"shuffle_add": 1}, {"shuffle_adds": math.inf}, [3]):
        with pytest.raises(ConfigError, match="shuffle_adds"):
            believed(ranking=wrong)


def test_the_template_holds_the_setting():
    from pathlib import Path

    import yaml
    raw = yaml.safe_load((Path(__file__).parents[1] / "templates" / "config" / "data.yaml").read_text())
    assert set(raw["ranking"]) >= {"shuffle_adds", "searched_year", "caution", "picked", "weights"}
    assert listing.believed(SimpleNamespace(data_settings=raw)) == (Belief(), Settings())
