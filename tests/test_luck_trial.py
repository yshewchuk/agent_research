"""The standing trial of checks (engine/luck): the made-up signals, the scores and the command."""
from dataclasses import replace

import numpy as np
import pytest

from engine import cli
from engine.luck import checks, markets, sets, sweeps, trial
from engine.luck.markets import DAYS, FINDER, LATER, SEEN, Bars, World, draw


def drawn(world, count, seed=5, bars=Bars()):
    rng, found = np.random.default_rng(seed), []
    while len(found) < count:
        found += draw(rng, world, bars)
    return found[:count]


@pytest.fixture(scope="module")
def real():
    return drawn(World(0.8, share=0.5), 12)


@pytest.fixture(scope="module")
def lucky():
    return drawn(World(0.0), 6)


def test_lucky_and_real_signals_pass_the_same_bars(lucky, real):
    for case in lucky + real:
        n = FINDER - case.horizon
        t = markets.finder_t(case.signal[:FINDER], case.returns[:FINDER], case.horizon)
        assert case.finder_t == pytest.approx(t) and t >= 2.0 and len(case.signal[:n]) == n
        assert markets.judged(case.signal, case.returns, case.horizon) == (case.unseen_t, True)
        assert len(case.signal) == len(case.returns) == len(case.other) == DAYS
    assert not any(case.planted.any() for case in lucky)
    assert all(case.planted.any() for case in real)


def test_without_the_unseen_years_most_lucky_signals_stay_unconfirmed():
    found = drawn(World(0.0), 60, bars=Bars(unseen=False))
    confirmed = [markets.judged(c.signal, c.returns, c.horizon)[1] for c in found]
    assert 0 <= np.mean(confirmed) < 0.2
    assert abs(np.mean([c.unseen_t for c in found])) < 0.5        # no lean either way where nothing is planted


def test_the_effect_weakens_after_the_finders_years_only():
    whole, half = (draw(np.random.default_rng(3), World(0.8, left=left), Bars(unseen=False))[0] for left in (1.0, 0.5))
    assert np.array_equal(whole.planted[:FINDER + 1], half.planted[:FINDER + 1])
    assert np.allclose(whole.planted[FINDER + 1:] / 2, half.planted[FINDER + 1:])


def test_no_check_sees_the_later_years_or_the_truth(real):
    case = real[0]
    changed = replace(case, returns=np.r_[case.returns[:SEEN], np.zeros(LATER)], planted=np.zeros(DAYS),
                      signal=np.r_[case.signal[:SEEN], np.ones(LATER)],
                      related=np.hstack([case.related[:, :SEEN], np.ones((markets.RELATED, LATER))]))
    for c in checks.CHECKS.values():
        for kind, view in ((checks.SIGNAL, checks.Signal), (checks.STRATEGY, sweeps.strategy)):
            if kind in c.judges:
                assert c.score(view(case)) == pytest.approx(c.score(view(changed)))


def test_holdings_follow_the_entry_and_exit_levels():
    signal = np.random.default_rng(0).normal(size=300).cumsum() / 5
    rows = iter(sweeps.holdings(signal, sweeps.LEVELS, sweeps.GAPS))
    for level in sweeps.LEVELS:
        for gap in sweeps.GAPS:
            inside, expected = 0.0, []
            for x in signal:
                inside = 1.0 if x > level else 0.0 if x < level - gap else inside
                expected.append(inside)
            assert np.array_equal(next(rows), expected)


def test_profits_are_beyond_the_own_average_holding():
    held, returns = np.array([[0.0, 1, 1, 0, 0]]), np.array([0.5, 0.01, 0.02, 0.03, 0.04])
    made = sweeps.profits(held, returns, cost=0.001)
    assert np.allclose(made, [[-0.5 * 0.01, 0.5 * 0.02 - 0.001, 0.5 * 0.03, -0.5 * 0.04 - 0.001]])
    late = sweeps.profits(held, returns, cost=0.0, late=1)
    assert np.allclose(late, (np.array([0, 1, 1]) - 2 / 3) * [0.02, 0.03, 0.04])


def test_a_strategy_is_good_only_when_the_planted_effect_pays(real, lucky):
    assert not any(sweeps.strategy(c).good for c in lucky)
    assert np.mean([sweeps.strategy(c, sweeps.NARROW).good for c in real]) > 0.8


def test_half_of_the_settings_read_the_other_version(real):
    whole = replace(real[0], world=World(0.8))
    mixed, same = (sweeps.strategy(c).all_held for c in (real[0], whole))
    alike = {row.tobytes() for row in mixed} & {row.tobytes() for row in same}
    assert 0.4 < len(alike) / len(same) < 0.6


def test_the_share_above_counts_every_pair():
    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 6, 40).astype(float), rng.integers(0, 4, 70).astype(float)
    pairs = np.array([[1.0 if x > y else 0.5 if x == y else 0.0 for y in b] for x in a])
    value, error = trial.above(a, b)
    assert value == pytest.approx(pairs.mean())
    assert error == pytest.approx(np.sqrt(pairs.mean(1).var(ddof=1) / 40 + pairs.mean(0).var(ddof=1) / 70))


def test_a_check_is_judged_by_what_it_adds_and_by_its_range():
    rng = np.random.default_rng(3)
    rows = []
    for n in range(900):
        real = n % 3 == 0
        t, u, hidden = rng.normal(0.8 * real), rng.normal(0.4 * real), rng.normal(1.5 * real)
        rows.append({"signal": (0, n), "real": real, "both": (t, u),
                     "checks": {"repeats": t + u, "new": np.exp(hidden), "blind": rng.normal(), "same": 1.0}})
    said = {name: trial.verdict(*trial.added(rows, name)) for name in rows[0]["checks"]}
    assert said["new"].startswith("adds something (+0.1")
    assert all(said[name].startswith("adds nothing measurable") for name in ("repeats", "blind", "same"))
    assert trial.verdict(*trial.added(rows[:45], "new")).startswith("too few cases")
    assert trial.verdict(0.08, 0.06).startswith("too few cases") and trial.verdict(0.08, 0.04).startswith("adds something")


def test_shuffling_the_whole_search_asks_more_than_shuffling_one_signal(real):
    for case in real[:4]:
        view = checks.Signal(case)
        lone, *searches = (view.moved[n] for n in (1, *checks.SEARCHES))
        own = markets.finder_t(case.signal[:FINDER], case.returns[:FINDER], case.horizon)
        n = FINDER - case.horizon                       # moved by hand, once
        x = checks.places(case.signal[:n])
        y = checks.places(markets.later_returns(case.returns[:FINDER], case.horizon))
        assert (np.roll(y, -7) @ x / n) == pytest.approx(checks.at_every_shift(x[None], y)[0, 7])
        assert own * np.sqrt(1) == pytest.approx(x @ y / n * np.sqrt(n / case.horizon))
        scores = [(m < case.finder_t).mean() for m in (lone, *searches)]
        assert scores == sorted(scores, reverse=True) and scores[0] > scores[-1]
        assert np.array_equal(checks.Signal(case).moved[200], searches[-1])            # the same session each time


def test_a_new_check_is_one_function_and_is_scored_on_its_own_truth(monkeypatch):
    monkeypatch.setattr(checks, "CHECKS", dict(checks.CHECKS))
    monkeypatch.setattr(trial, "CHECKS", checks.CHECKS)

    @checks.check(checks.SIGNAL, says="knows the answer", bar=0.5)
    def oracle(x):
        return float(x.case.planted.any())

    @checks.check(checks.STRATEGY, says="knows the answer", bar=0.5)
    def oracle_of_rules(x):
        return float(x.good)

    rows = trial.run(10, 10, seed=1, checks=("oracle", "oracle_of_rules"), processes=1)
    text = "\n".join(trial.report(rows, Bars()))
    first, second = text.split("STRATEGIES.")
    assert "SIGNALS." in first and "1.00 ±0.00" in first and "oracle_of_rules" not in first
    assert "  oracle_of_rules  1.00 ±0.00" in second and "good and lucky strategies in each column: narrow" in second


def test_the_result_does_not_depend_on_the_number_of_processes():
    options = dict(lucky=10, real=1, bars=Bars(1.0, unseen=False), checks=("finder_t", "best_t"))
    assert trial.run(processes=1, **options) == trial.run(processes=2, **options)


def test_what_a_set_earns_follows_the_signals_chosen():
    found = sets.some_sets((4,), 3, Bars())
    for s in found:
        assert s.real.any() and not s.real.all() and (s.finder_t >= 2).all()
        assert s.earned(np.zeros(len(s.real))) == 0.0
        only = np.zeros(len(s.real))
        only[0] = 1
        held = (s.values[0] > 0).astype(float)[SEEN:]
        expected = sweeps.t_of(sweeps.profits(held, s.returns[SEEN:], cost=0.0)) / np.sqrt(LATER / 252)
        assert s.earned(only) == pytest.approx(float(expected))
    chances = sets.by_chance(found)
    assert [len(c) for c in chances] == [len(s.real) for s in found] and all(((c > 0) & (c < 1)).all() for c in chances)
    picked = sets.choices(found, chances)
    assert [w.sum() for w in picked["the half with the highest chances"]] == [np.ceil(len(s.real) / 2) for s in found]
    text = "\n".join(sets.report(found))
    assert "the real ones (the ceiling)" in text and "3 funds" in text and "came true" in text


def test_the_shuffled_sweeps_are_measured_after_costs_like_the_sweep_itself(real):
    for case in real[:3]:
        x = sweeps.strategy(case)
        moved = np.concatenate([x.returns[:1], np.roll(x.returns[1:], -100)])
        by_hand = [sweeps.t_of(sweeps.profits(x.held, returns)).max() for returns in (x.returns, moved)]
        assert checks.best_after_moves(x)[[0, 100]] == pytest.approx(by_hand, rel=1e-9) and by_hand[0] == x.t[x.best]


def test_a_bar_that_no_signal_reaches_is_refused_and_one_that_hardly_any_does_is_given_up(monkeypatch, capsys):
    monkeypatch.setattr("engine.luck.trial.run_sets", lambda *a: pytest.fail("a task was started"))
    assert cli.main(["luck-trial", "--part", "sets", "--finder-bar", "41"]) != 0
    assert "--finder-bar must be below 40.6" in capsys.readouterr().err
    monkeypatch.setattr(sets, "MOST_DRAWS", 2)
    with pytest.raises(ValueError, match="bar of 9: lower it"):
        sets.some_sets((0,), 1, Bars(9.0))


def test_the_command(capsys):
    assert cli.main(["luck-trial", "--cases", "2", "--real", "2", "--finder-bar", "1", "--no-unseen", "--processes", "1",
                     "--check", "finder_t"]) == 0
    out = capsys.readouterr().out
    assert "SIGNALS." in out and "STRATEGIES." not in out and "SETS." not in out and "Took" in out
    assert cli.main(["luck-trial", "--cases", "0"]) == 2
