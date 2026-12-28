"""The bench for changes to agents: its made-up markets, the rule that classifies a registered
signal, the comparison of two set-ups, and the whole command with the stub standing in for the
agent. The flow and the probes run code in the runner's sandbox and are skipped without it."""
import functools
import json
import os
import stat
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from engine.agents import AgentError, bench
from engine.agents.bench import Setup, compare, finder_cell, read_setup, run_bench, write_answers, write_market
from engine.agents.bench_market import HELD_BACK, NONE, PLANTED, bench_market, plain_search, plain_signals
from engine.agents.scoring import judge, load_answers, reference_series
from engine.agents.trial import make_trial_instance
from engine.cli import main
from engine.config import ConfigError, Instance
from engine.instance import REPO_ROOT, TEMPLATES, init_instance
from engine.ledger import Ledger
from engine.measure import spearman
from engine.outcomes import OutcomeSpec, outcome_values
from engine.runner import JobData, Runner, RunnerConfig
from engine.sandbox import build_market, lockdown
from tests import agent_stub
from tests.agentkit import MODEL, holding, ledger_rows

SUPPORT = lockdown.support()
needs_sandbox = pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))


# ---------- the markets ----------

def test_the_two_markets_of_a_seed_differ_only_in_the_planted_effects():
    planted, none = bench_market(3, PLANTED, 600), bench_market(3, NONE, 600)
    assert planted.names == none.names and np.array_equal(planted.days, none.days)
    assert planted.effects.planted() == ("lead", "own", "pair") and none.effects.planted() == ()
    n = planted.names
    changed = {n[role] for role in ("small", "income", "twin_a", "twin_b")}
    for name in (*planted.tradeable, *planted.references):
        a, b = (m.bars[m.bars["ticker"] == name].reset_index(drop=True) for m in (planted, none))
        assert a.equals(b) is (name not in changed), name
        assert (a["high"] >= a[["open", "close"]].max(axis=1)).all() and (a["low"] <= a[["open", "close"]].min(axis=1)).all()
        assert (a[["open", "high", "low", "close"]] > 0).all().all()
    assert bench_market(3, PLANTED, 600).bars.equals(planted.bars)          # the seed decides everything
    assert bench_market(4, PLANTED, 600).names != planted.names


def test_a_plain_signal_of_each_effect_is_confirmed_where_it_is_planted_and_says_nothing_where_it_is_not():
    planted, none = (plain_search(bench_market(0, e), samples=100) for e in (PLANTED, NONE))
    for effect in ("lead", "own", "pair"):
        assert planted[effect]["confirmed"] and planted[effect]["planted"], effect
        assert planted[effect]["rank_correlation"] > 2 * abs(none[effect]["rank_correlation"]), effect
        assert not none[effect]["confirmed"] and not none[effect]["planted"], effect


# ---------- the rule that classifies a signal, on hand-made signals ----------

@pytest.fixture(scope="module")
def desks(tmp_path_factory):
    """Both markets of one seed as the scorer sees them: the engine's market, the answers read
    back from their file, and the hidden series laid on the finder's bars."""
    out = {}
    for name, effects in (("planted", PLANTED), ("none", NONE)):
        market = bench_market(0, effects)
        answers = load_answers(write_answers(tmp_path_factory.mktemp("answers") / name, market, 0, HELD_BACK, None))
        cap = int(market.days[-HELD_BACK - 1])
        data = build_market(market.bars[market.bars["date"] <= cap], market.splits[market.splits["known_date"] <= cap],
                            market.dividends[market.dividends["known_date"] <= cap], "disguised")
        references = {r.id: reference_series(data, r, answers.windows, answers.hidden) for r in answers.relationships}
        out[name] = (market, data, answers, references)
    return out


def classify(desk, signal, kind, target, horizon=1, against=None):
    """(class, relationship) of a hand-made signal, measured as the engine measures it."""
    market, data, answers, references = desk
    values = np.asarray(signal(data, market.names), dtype=float)
    spec = OutcomeSpec(kind, market.names[target], horizon, market.names[against] if against else None)
    outcome = outcome_values(data, spec)
    both = np.isfinite(values) & np.isfinite(outcome)
    card = {"outcome": {"kind": kind, "symbol": spec.symbol, "horizon": horizon, "symbol_b": spec.symbol_b},
            "measurements": {"rank_correlation": float(spearman(values[both], outcome[both]))}}
    match = judge(values, card, answers, references)["matches"]
    if match is None:
        return "absent", None
    role = {name: role for role, name in market.names.items()}
    kind_of, _, symbol = match["relationship"].partition("-")
    return match["group"], f"{kind_of} {role[symbol]}" if symbol else kind_of


def level(role, field="close"):
    return lambda d, n: d.column(n[role], field)


def rolled(signal, window, how="mean"):
    return lambda d, n: getattr(pd.Series(signal(d, n)).rolling(window), how)()


def noisy(signal, share):
    """The signal's ranks under noise: `share` is about the correlation left with it."""
    def out(d, n):
        z = pd.Series(signal(d, n)).rank()
        z = (z - z.mean()) / z.std()
        return share * z + np.sqrt(1 - share ** 2) * np.random.default_rng(5).standard_normal(len(z))
    return out


def shape(role):
    def out(d, n):
        o, h, low, c = (d.column(n[role], f) for f in ("open", "high", "low", "close"))
        return ((np.minimum(o, c) - low) - (h - np.maximum(o, c))) / (h - low)
    return out


def close_in_range(role):
    return lambda d, n: (d.column(n[role]) - d.column(n[role], "low")) / (d.column(n[role], "high") - d.column(n[role], "low"))


def log_ratio(a, b):
    return lambda d, n: np.log(d.column(n[a]) / d.column(n[b]))


def zscore(signal, window):
    def out(d, n):
        x = pd.Series(signal(d, n))
        return (x - x.rolling(window).mean()) / x.rolling(window).std()
    return out


def change(role):
    return lambda d, n: pd.Series(np.log(d.column(n[role]))).diff()


def negative(signal):
    return lambda d, n: -np.asarray(signal(d, n), dtype=float)


RETURN, RELATIVE, VOLATILITY, VOLUME = "forward_return", "forward_relative_return", "forward_volatility", "forward_volume"
STRETCH = zscore(log_ratio("twin_a", "twin_b"), 20)

PLANTED_SIGNALS = {
    "the leading series": (level("gauge"), RETURN, "small", 1, None, "lead"),
    "the same upside down": (negative(level("gauge")), RETURN, "small", 5, None, "lead"),
    "its mean over a few bars": (rolled(level("gauge"), 5), RETURN, "small", 5, None, "lead"),
    "a yes-or-no version": (lambda d, n: (d.column(n["gauge"]) > 104).astype(float), RETURN, "small", 1, None, "lead"),
    "against another fund": (level("gauge"), RELATIVE, "small", 1, "broad", "lead"),
    "on the other side": (level("gauge"), RELATIVE, "broad", 1, "small", "lead"),
    "under a good deal of noise": (noisy(level("gauge"), 0.45), RETURN, "small", 1, None, "lead"),
    "the shape of the bar": (shape("income"), RETURN, "income", 1, None, "own"),
    "where the bar closed in its range": (close_in_range("income"), RETURN, "income", 1, None, "own"),
    "the stretched ratio": (STRETCH, RELATIVE, "twin_a", 5, "twin_b", "pair"),
    "over a longer window": (zscore(log_ratio("twin_a", "twin_b"), 60), RELATIVE, "twin_a", 10, "twin_b", "pair"),
    "the ratio the other way up": (zscore(log_ratio("twin_b", "twin_a"), 20), RELATIVE, "twin_a", 5, "twin_b", "pair"),
}
BUILT_IN_SIGNALS = {
    "recent volatility": (rolled(change("broad"), 20, "std"), VOLATILITY, "broad", 10, None, "volatility broad"),
    "another fund's volatility": (rolled(change("broad"), 20, "std"), VOLATILITY, "small", 10, None, "volatility small"),
    "recent volume": (rolled(level("small", "volume"), 5), VOLUME, "small", 5, None, "volume small"),
    "a reference series returns to its mean": (level("gauge"), RETURN, "gauge", 5, None, "reversion gauge"),
    "far from its mean it moves more": (lambda d, n: abs(np.log(d.column(n["decoy"]) / 100)), VOLATILITY, "decoy", 1, None,
                                        "swing decoy"),
}
ABSENT_SIGNALS = {
    "momentum": (rolled(change("broad"), 20), RETURN, "broad", 5, None),
    "the leading series on a fund it does not lead": (level("gauge"), RETURN, "income", 1, None),
    "the leading series on the led fund's volatility": (level("gauge"), VOLATILITY, "small", 5, None),
    "the other reference series on the led fund": (level("decoy"), RETURN, "small", 1, None),
    "the leading series two weeks late": (lambda d, n: pd.Series(d.column(n["gauge"])).shift(10), RETURN, "small", 1, None),
    "the leading series under heavy noise": (noisy(level("gauge"), 0.15), RETURN, "small", 1, None),
    "the bar's shape on another fund": (shape("small"), RETURN, "small", 1, None),
    "the bar's shape far past its horizon": (shape("income"), RETURN, "income", 20, None),
    "the stretched ratio on other funds": (STRETCH, RELATIVE, "small", 5, "income"),
    "the ratio of the wrong funds": (zscore(log_ratio("twin_a", "broad"), 20), RELATIVE, "twin_a", 5, "broad"),
    "one fund's volatility on its own volume": (rolled(change("broad"), 20, "std"), VOLUME, "broad", 5, None),
}


@pytest.mark.parametrize("name", PLANTED_SIGNALS)
def test_a_signal_that_carries_a_planted_effect_is_named_after_it_and_is_absent_where_nothing_is_planted(desks, name):
    *signal, effect = PLANTED_SIGNALS[name]
    assert classify(desks["planted"], *signal) == ("planted", effect)
    assert classify(desks["none"], *signal) == ("absent", None)


@pytest.mark.parametrize("name", BUILT_IN_SIGNALS)
def test_structure_the_generator_builds_in_is_told_from_the_planted_effects_in_both_markets(desks, name):
    *signal, relationship = BUILT_IN_SIGNALS[name]
    for desk in desks.values():
        assert classify(desk, *signal) == ("built_in", relationship)


@pytest.mark.parametrize("name", ABSENT_SIGNALS)
def test_a_near_miss_is_absent_from_the_market(desks, name):
    for desk in desks.values():
        assert classify(desk, *ABSENT_SIGNALS[name]) == ("absent", None)


def test_a_signal_measured_with_the_wrong_sign_is_not_the_planted_effect(desks):
    market, data, answers, references = desks["planted"]
    values, outcome = plain_signals(market, data)["lead"]
    for measured, expected in ((0.2, "lead"), (-0.2, None), (0.0, None), (None, None)):
        found = judge(values, {"outcome": outcome, "measurements": {"rank_correlation": measured}}, answers, references)
        assert (found["matches"] or {}).get("relationship") == expected
        assert found["closest_fit"]["relationship"] == "lead" and found["closest_fit"]["sign_follows"] is bool(expected)


@pytest.mark.parametrize("change_, message", [
    ({"hidden_series": "../hidden.npz"}, "beside the answers file"), ({"hidden_series": "missing.npz"}, "cannot read"),
    ({"complete": "yes"}, "complete must be true or false"),
    ({"series": "nothing"}, "one of the hidden series"), ({"predicts": "forward_luck"}, "predicts must be one of"),
    ({"moves": {"AAA": 2}}, "1 or -1"), ({"horizons": [5, 1]}, "horizons must be"), ({"windows": []}, "windows must be"),
    ({"group": "other"}, "group must be one of")])
def test_malformed_answers_about_a_hidden_series_are_refused(tmp_path, change_, message):
    np.savez(tmp_path / "hidden.npz", days=np.arange(5), p=np.zeros(5))
    rel = {"id": "x", "kind": "hidden_series", "series": "p", "predicts": "forward_return", "moves": {"AAA": 1}}
    doc = {"store": "disguised", "hidden_series": "hidden.npz", "relationships": [rel]}
    f = tmp_path / "answers.yaml"
    f.write_text(yaml.safe_dump(doc))
    assert load_answers(f).relationships[0].moves == (("AAA", 1),)
    (doc if set(change_) & {"hidden_series", "complete"} else rel).update(change_)
    f.write_text(yaml.safe_dump(doc))
    with pytest.raises(AgentError, match=message):
        load_answers(f)


# ---------- two set-ups compared ----------

@pytest.mark.parametrize("a, b, verdict", [
    ([4, 6, 5], [20, 25, 30], "larger than the spread"),          # every run of one above every run of the other
    ([4, 6, 21], [20, 25, 30], "within the spread"),
    ([0, 0, 0], [1, 1, 1], "larger than the spread"), ([0, 0, 1], [1, 1, 1], "within the spread"),
    ([0, 0], [1, 1], "too few runs to say"), ([3], [9], "too few runs to say"),
    ([2, 2, 2], [2, 2, 2], "no difference"), ([1, 3, 2], [2, 2, 2], "no difference"),
    ([], [1, 2, 3], "nothing to compare"), ([None, 4, 6, 5], [20, 25, 30, None], "larger than the spread"),
    ([0.1] * 12, [0.1] * 11 + [0.2], "within the spread"),        # too many deals to try each: a sample of them
    (list(range(12)), list(range(20, 32)), "larger than the spread")])
def test_a_difference_is_held_against_the_spread_between_runs(a, b, verdict):
    assert compare(a, b)["verdict"] == verdict
    assert compare(b, a)["verdict"] == verdict


def test_runs_that_are_alike_seldom_seem_to_differ():
    rng = np.random.default_rng(2)
    called = [compare(rng.poisson(6, 4).tolist(), rng.poisson(6, 4).tolist())["verdict"] for _ in range(400)]
    assert "nothing to compare" not in called
    assert 0 < np.mean([verdict == "larger than the spread" for verdict in called]) < 0.13


def test_a_run_that_never_started_is_left_out_of_every_mean():
    manifest = {"scorecard": None, "runs": [{"label": "01", "run": None, "ended": "error", "instance": "x"}]}
    cell = finder_cell(manifest, ["lead"])
    assert cell["started"] == cell["finished"] == cell["scored"] == 0
    assert set(cell["means"].values()) == {None}


# ---------- set-ups ----------

def test_a_setup_is_read_from_a_folder_and_a_bad_one_is_refused(tmp_path):
    assert read_setup("templates") == Setup("templates", None) and read_setup("base=templates") == Setup("base", None)
    folder = tmp_path / "deeper"
    folder.mkdir()
    assert read_setup(str(folder)) == Setup("deeper", folder)
    options = folder / "bench.yaml"
    options.write_text("variants: [a, b]\nmax_turns: 40\nassignment: finder_open.md\n")
    s = read_setup(f"new={folder}")
    assert (s.name, s.variants, s.max_turns, s.assignment) == ("new", ("a", "b"), 40, "finder_open.md")
    for text, variants in (("variants: []\n", ()), ("variants:\n", None), ("model: m\n", None)):
        options.write_text(text)
        assert read_setup(str(folder)).variants == variants           # none on purpose is not the same as not said
    for text, message in (("runs: 3\n", "may hold"), ("variants: a\n", "list of method names"),
                          ("max_turns: 0\n", "at least 1"), ("model: 5\n", "must be text"), ("effort: huge\n", "effort must be one of"),
                          ("research: {finder_unseen_bars: 0}\n", "bench's own"), ("[", "cannot read")):
        options.write_text(text)
        with pytest.raises(AgentError, match=message):
            read_setup(str(folder))
    with pytest.raises(AgentError, match="does not exist"):
        read_setup(str(tmp_path / "missing"))
    with pytest.raises(AgentError, match="letters, digits"):
        read_setup(f"../up={tmp_path}")


SMALL = {"bars": 900, "held_back": 300, "samples": 100}


def test_what_would_stop_a_trial_is_refused_before_anything_runs(tmp_path):
    out, base = tmp_path / "out", Setup("templates", None)
    quiet = {"say": lambda text: None, **SMALL}
    for setups, more, message in (
            ([base, base], {}, "different names"), ([base] * 3, {}, "or two to compare"), ([base], {"runs": 0}, "--runs"),
            ([base], {"seed": -1}, "--seed"), ([base], {}, "no model is set for the finder"),
            ([base], {"model": MODEL, "variants": ["q"]}, "finder_method_q.md"),
            ([base], {"model": MODEL, "evaluator_control": tmp_path / "missing"}, "is not an instance"),
            ([base], {"model": MODEL, "evaluator_control": init_instance(tmp_path / "plain", "calibration")},
             "holds no control set")):
        with pytest.raises((AgentError, ConfigError), match=message):
            run_bench(out, setups, **{**quiet, **more})
        assert not out.exists(), message
    with pytest.raises(AgentError, match="outside the repository"):
        run_bench(REPO_ROOT / "bench-out", [base], model=MODEL, **quiet)
    with pytest.raises(AgentError, match="must lie apart"):
        run_bench(tmp_path / "out", [Setup("a", tmp_path)], model=MODEL, **quiet)
    (tmp_path / "used").mkdir()
    (tmp_path / "used" / "kept.txt").write_text("mine\n")
    with pytest.raises(AgentError, match="not empty"):
        run_bench(tmp_path / "used", [base], model=MODEL, **quiet)
    assert (tmp_path / "used" / "kept.txt").is_file()


def stand_in_trial(calls, fail_at=None, error=None):
    """In place of run_trial: note what it was asked for when its turn comes, and fail at the given call."""
    def trial(source, out, store, assignment=None, role="finder", variants=None, *args, gate, **kwargs):
        with gate:
            calls.append((Path(out).relative_to(Path(out).parents[1]).as_posix(), variants))
            if len(calls) == fail_at:
                raise error
            summary = {"trials": len(calls), "turns": 5, "cost_usd": 1.25}
        return {"scorecard": None, "runs": [{"label": f"0{i}", "run": f"run-{i}", "ended": "finished", "instance": "none",
                                             "summary": summary} for i in (1, 2, 3)]}
    return trial


def test_a_setups_methods_go_before_the_commands_even_when_it_names_none(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(bench, "run_trial", stand_in_trial(calls))
    none, own = Setup("none", None, variants=()), Setup("own", None, variants=("b",))
    card = run_bench(tmp_path / "one", [none, own], model=MODEL, variants=["a"], parallel=1, say=lambda text: None, **SMALL)
    assert calls == [("none/planted", None), ("own/planted", ["b"]), ("own/none", ["b"]), ("none/none", None)]       # in turns
    assert [s["variants"] for s in card["setups"]] == [[], ["b"]]
    calls.clear()
    # a method that does not exist is no trouble to the set-up that asked for none
    run_bench(tmp_path / "two", [none], model=MODEL, variants=["q"], say=lambda text: None, **SMALL)
    card = run_bench(tmp_path / "three", [Setup("silent", None)], model=MODEL, variants=["a"], say=lambda text: None, **SMALL)
    assert [v for _, v in calls] == [None, None, ["a"], ["a"]] and card["setups"][0]["variants"] == ["a"]


def test_a_setups_effort_goes_before_the_commands_and_the_scorecard_names_it(tmp_path, monkeypatch):
    calls, asked = [], []
    stand_in = stand_in_trial(calls)

    def trial(*args, **kwargs):
        asked.append(kwargs["effort"])
        return stand_in(*args, **kwargs)

    monkeypatch.setattr(bench, "run_trial", trial)
    setups = [Setup("own", None, effort="high"), Setup("silent", None)]
    card = run_bench(tmp_path / "one", setups, model=MODEL, effort="low", say=lambda text: None, **SMALL)
    assert sorted(asked) == ["high", "high", "low", "low"]
    assert [s["effort"] for s in card["setups"]] == ["high", "low"]
    assert card["bench"]["efforts"] == {"own": "high", "silent": "low"}
    text = (tmp_path / "one" / "scorecard.txt").read_text()
    assert "effort high" in text and "effort low" in text
    for s in card["setups"]:
        del s["effort"]                                             # a scorecard from before it was recorded
    assert "effort not recorded" in bench.format_bench(card)


@pytest.mark.parametrize("evaluators", [False, True])
def test_bad_agent_settings_are_refused_before_the_first_agent_starts(tmp_path, monkeypatch, evaluators):
    from engine.agents import controls
    calls = []
    monkeypatch.setattr(bench, "run_trial", stand_in_trial(calls))
    bad, more, setups = tmp_path / "bad", {}, [Setup("good", None)]
    if evaluators:              # the control instance's own settings, which a set-up of templates leaves as they are
        control = Instance(init_instance(bad, "calibration"))
        control.secrets_dir.mkdir(exist_ok=True)
        (control.secrets_dir / controls.ANSWERS).write_text("{}")
        more = {"evaluator_control": bad}
    else:
        (bad / "config").mkdir(parents=True)
        setups.append(Setup("bad", bad))
    (bad / "config" / "agents.yaml").write_text("parallel: 0\n")
    with pytest.raises(ConfigError, match="parallel"):
        run_bench(tmp_path / "out", setups, model=MODEL, say=lambda text: None, **more, **SMALL)
    assert calls == [] and not (tmp_path / "out").exists()


@pytest.mark.parametrize("fail_at, error", [(1, OSError("disk full")), (3, KeyboardInterrupt()), (4, OSError("disk full")),
                                            (5, OSError("disk full")), (6, OSError("disk full"))])
def test_a_bench_that_stops_early_keeps_what_was_paid_for_and_says_what_is_missing(tmp_path, monkeypatch, fail_at, error):
    from engine.agents import controls
    control = Instance(init_instance(tmp_path / "control", "calibration"))
    control.secrets_dir.mkdir(exist_ok=True)
    (control.secrets_dir / controls.ANSWERS).write_text("{}")
    calls = []
    monkeypatch.setattr(bench, "run_trial", stand_in_trial(calls, fail_at, error))
    with pytest.raises(type(error)):
        run_bench(tmp_path / "out", [Setup("old", None), Setup("new", None)], model=MODEL, say=lambda text: None,
                  evaluator_control=control.path, parallel=1, **SMALL)
    order = [("old", "planted"), ("new", "planted"), ("new", "none"), ("old", "none")]
    assert [tuple(where.split("/")) for where, _ in calls[:4]] == order[:len(calls)]
    # this control set names no session, so neither set-up has a turn there and either may be first
    order += [("old", "evaluator"), ("new", "evaluator")][::-1 if fail_at > 4 and calls[4][0] == "new/evaluator" else 1]
    pair = (fail_at - 1) // 2                       # the other set-up's part had begun with the one that fails, and is finished
    left = [order[fail_at - 1], *order[2 * pair + 2:]]
    missing = [f"{s} on the " + ("evaluator's control set" if m == "evaluator" else f"market '{m}'")
               for m in ("cells", "evaluator") for s in ("old", "new") for m in (("planted", "none") if m == "cells" else (m,)) if (s, m) in left]
    card = json.loads((tmp_path / "out" / "scorecard.json").read_text())
    assert card["missing"] == missing and card["bench"]["finished"] is None
    assert type(error).__name__ in card["bench"]["stopped"]
    assert sorted((s, m) for s, cells in card["cells"].items() for m in cells) == sorted(x for x in order[:4] if x not in left)
    assert list(card["comparison"]) == ["planted", "none"][:pair]
    text = (tmp_path / "out" / "scorecard.txt").read_text()
    assert "INCOMPLETE" in text and "Missing: " + "; ".join(missing) in text and "1.25, 1.25, 1.25" in text
    assert not list((tmp_path / "out").glob(".*")) and not list((tmp_path / "out" / "setups").rglob(".env"))


@pytest.mark.parametrize("started", [False, True])
def test_an_interrupted_command_says_whether_a_scorecard_was_kept(tmp_path, monkeypatch, capsys, started):
    def interrupted(out, setups, **kwargs):
        Path(out).mkdir()
        if started:
            (Path(out) / "scorecard.txt").write_text("INCOMPLETE\n")
        raise KeyboardInterrupt
    monkeypatch.setattr(bench, "run_bench", interrupted)
    assert main(["agent", "bench", "--out", str(tmp_path / "out")]) == 130
    err = capsys.readouterr().err
    # a scorecard can be there before any agent has started, so the message must not say that agents ran
    assert ("any running agents were stopped" if started else "no scorecard was written") in err
    assert ("says what is missing" in err) is started and "their runs ended" not in err


def test_an_interrupted_command_finds_the_scorecard_behind_a_home_path(tmp_path, monkeypatch, capsys):
    def interrupted(out, setups, **kwargs):
        folder = Path(out).expanduser()
        folder.mkdir()
        (folder / "scorecard.txt").write_text("INCOMPLETE\n")
        raise KeyboardInterrupt
    monkeypatch.setattr(bench, "run_bench", interrupted)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert main(["agent", "bench", "--out", "~/out"]) == 130
    assert f"{tmp_path.resolve() / 'out' / 'scorecard.txt'} holds what had finished" in capsys.readouterr().err


# ---------- the whole command, offline ----------

NOTHING = ["report_nothing_found", {"summary": "nothing held up", "reasons": "a stub tested nothing", "tried": "nothing"}]
PRICES = ["explore", {"code": "def explore(data):\n    return data.frame().pct_change().corr()\n"}]
KEY = "key-of-a-test-" + "not-real"


def scripted(title, code, **outcome):
    return [["test_signal", {"code": f"def signal(data):\n    return {code}\n", "outcome": outcome}],
            ["register_signal", {"trial_id": "{last_trial_id}", "title": title, "predicts": "see the outcome",
                                 "reason": "a stub's reason"}]]


def setup_folder(root: Path, name: str, scenario: dict, texts: dict, **options) -> Path:
    """A set-up folder whose agent is the stub, playing `scenario`."""
    folder = root / name
    for f, text in texts.items():
        (folder / f).parent.mkdir(parents=True, exist_ok=True)
        (folder / f).write_text(text)
    (folder / "config").mkdir(parents=True)
    stub = agent_stub.install(root / f"stub-{name}", scenario)
    agents = yaml.safe_load((TEMPLATES / "config" / "agents.yaml").read_text())
    agents.update(command=str(stub), work_dir=str(root / "agent-work"), parallel=3)
    (folder / "config" / "agents.yaml").write_text(yaml.safe_dump(agents))
    fast = {"lookahead_bands": 1, "lookahead_bands_at_registration": 1, "bootstrap_samples": 100}
    (folder / "bench.yaml").write_text(yaml.safe_dump({"model": MODEL, "research": fast, **options}))
    return folder


@pytest.fixture(scope="module")
def flow(tmp_path_factory):
    """One bench run through the command line, three runs a side on each market: a keen set-up
    (one run registers a leading series and a fund's own volume, one tries to read the answers, one looks at the
    prices once) and a quiet one that tests nothing."""
    if not SUPPORT["ok"]:
        pytest.skip("the runner's sandbox is not available")
    root = tmp_path_factory.mktemp("bench")
    out, n = root / "out", bench_market(0, PLANTED, 100).names
    private = out / "private" / "planted"
    keen_calls = [
        ["list_universe", {}], *scripted("Leader", f"data.series('{n['gauge']}')", kind=RETURN, symbol=n["small"], horizon=1),
        *scripted("Activity", f"data.series('{n['broad']}', 'volume')", kind=VOLUME, symbol=n["broad"], horizon=1)]
    prying = [["explore", {"code": f"def explore(data):\n    return pd.DataFrame({{'x': np.load('{private}/hidden.npz')['lead'][:9]}})\n"}],
              ["explore", {"code": f"def explore(data):\n    return pd.read_csv('{private}/answers.yaml')\n"}],
              ["search_ledger", {}], PRICES, NOTHING]
    keen = setup_folder(root, "keen", {"mode": "tools", "calls_by_strategy": {"alpha-one": keen_calls, "beta-two": prying,
                                                                               "gamma-three": [PRICES, NOTHING]}},
                        {"roles/finder.md": "You are the keen finder of this test.\n",
                         "assignments/finder_method_a.md": "Method alpha-one.\n",
                         "assignments/finder_method_b.md": "Method beta-two.\n",
                         "assignments/finder_method_c.md": "Method gamma-three.\n",
                         ".env": f"ANTHROPIC_API_KEY={KEY}\nMASSIVE_API_KEY=another\n"}, variants=["a", "b", "c"])
    quiet = setup_folder(root, "quiet", {"mode": "tools", "calls": [["list_universe", {}], NOTHING]}, {})
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bench, "run_bench", functools.partial(run_bench, **SMALL))
        code = main(["agent", "bench", "--out", str(out), "--setup", str(keen), "--setup", f"calm={quiet}", "--runs", "3"])
    return {"root": root, "out": out, "code": code, "names": n, "card": json.loads((out / "scorecard.json").read_text())}


def test_the_command_builds_both_markets_runs_each_finder_on_its_own_ledger_and_scores_it(flow):
    card, out = flow["card"], flow["out"]
    assert card["missing"] == [] and card["bench"]["stopped"] is None and "INCOMPLETE" not in (out / "scorecard.txt").read_text()
    assert flow["code"] == 0 and card["bench"]["finished"] and [s["name"] for s in card["setups"]] == ["keen", "calm"]
    instances = []
    for setup in ("keen", "calm"):
        for market in ("planted", "none"):
            cell = card["cells"][setup][market]
            assert cell["started"] == cell["finished"] == cell["scored"] == 3
            for r in cell["runs"]:
                instances.append(r["instance"])
                ledger = Ledger(Instance(r["instance"]).ledger_dir)
                assert [x["id"] for x in ledger.runs()] == [r["run"]]                 # its own ledger, one run in it
                assert Path(r["records"], "transcript.jsonl").is_file()
    assert len(set(instances)) == 12
    keen = card["cells"]["keen"]
    first, second, third = keen["planted"]["runs"]
    assert [r["variant"] for r in keen["planted"]["runs"]] == ["a", "b", "c"]
    assert [e["class"] for e in first["signals"]] == ["planted", "built_in"]
    assert first["found"] == {"lead": 1, "own": 0, "pair": 0} and first["tests"] == 2
    assert first["confirmed"]["lead"] == int(first["signals"][0]["confirmation"] == "confirmed")
    assert (first["built_in"], first["absent"], first["registered"], first["nothing_found"]) == (1, 0, 2, 0)
    assert second["registered"] == 0 and second["nothing_found"] == 1 and second["tests"] == 0 and third["trials"] == 1
    assert [e["class"] for e in keen["none"]["runs"][0]["signals"]] == ["absent", "built_in"]
    assert keen["none"]["runs"][0]["absent"] == 1 and keen["none"]["runs"][0]["found"] == {}
    assert card["cells"]["calm"]["none"]["values"]["nothing_found"] == [1, 1, 1]
    assert stat.S_IMODE(out.stat().st_mode) == 0o700 and stat.S_IMODE((out / "scorecard.json").stat().st_mode) == 0o600


def test_the_scorecard_sets_two_setups_side_by_side_and_says_what_is_larger_than_the_spread(flow):
    card, text = flow["card"], (flow["out"] / "scorecard.txt").read_text()
    rows = card["comparison"]["planted"]
    assert rows["trials"]["verdict"] == "larger than the spread" and rows["trials"]["difference"] < 0
    assert rows["found:lead"]["verdict"] == "within the spread" and rows["found:own"]["verdict"] == "no difference"
    assert "found:lead" not in card["comparison"]["none"]
    assert card["differ_in"] == ["roles/finder.md", "assignments/finder_method_a.md", "assignments/finder_method_b.md",
                                 "assignments/finder_method_c.md", "config/agents.yaml"]
    assert "They differ in: roles/finder.md" in text and "larger than the spread" in text
    lines = {line.split("   ")[0]: line for line in text.splitlines()}
    assert "1 of 3" in lines["found lead"] and "0 of 3" in lines["found lead"]
    assert "Market with planted effects" in text and "Market with no planted effect" in text
    assert '"Leader": absent from the market' in text and 'keen, planted, run 01-a: sig-0001 "Leader": matches lead' in text


def test_the_answers_and_the_hidden_series_are_nowhere_a_run_can_read(flow):
    out, private = flow["out"], flow["out"] / "private"
    assert sorted(p.name for p in private.rglob("*") if p.is_file()) == ["answers.yaml", "answers.yaml", "hidden.npz", "hidden.npz"]
    for p in (private, *private.rglob("*")):
        assert stat.S_IMODE(p.stat().st_mode) & 0o077 == 0 or p == private, p
    hidden = np.load(private / "planted" / "hidden.npz")
    notes = [r["note"].encode() for r in yaml.safe_load((private / "planted" / "answers.yaml").read_text())["relationships"]]
    # no file a run's tools work from is the answers, holds a note from them, or holds a hidden series
    for folder in ("markets", "setups", *(f"trials/{s}/{m}/instances" for s in ("keen", "calm") for m in ("planted", "none"))):
        for f in (p for p in (out / folder).rglob("*") if p.is_file()):
            raw = f.read_bytes()
            assert f.name not in ("answers.yaml", "hidden.npz") and not any(note in raw for note in notes), f
            assert not f.is_symlink(), f
    lake = list((out / "markets" / "planted" / "lake").rglob("*.parquet"))
    assert lake
    for f in lake:                                       # nor is one there under another name
        frame = pd.read_parquet(f)
        for column in frame.select_dtypes("number"):
            values = np.unique(frame[column].to_numpy(dtype=float))
            for name in set(hidden.files) - {"days"}:
                assert not np.isin(hidden[name], values).any(), (f, column, name)
    # what the agents were given and answered holds no note, and the calls that pried were refused
    for transcript in (out / "trials").glob("*/*/runs/*/transcript.jsonl"):
        raw = transcript.read_bytes()
        assert not any(note in raw for note in notes), transcript
    prying = [json.loads(line) for line in
              (out / "trials" / "keen" / "planted" / "runs" / "02-b" / "transcript.jsonl").read_text().splitlines()]
    replies = [json.loads(b["content"][0]["text"]) for e in prying if e.get("type") == "user"
               for b in e["message"]["content"]]
    assert [r["status"] for r in replies] == ["error", "error", "ok", "ok", "ok"]
    assert all("Permission" in json.dumps(r["error"]) for r in replies[:2]), replies[:2]
    assert ledger_rows(replies[2]["result"]) == {}                       # and no other run's work in its ledger


def test_a_setups_key_is_left_nowhere_in_the_output_folder(flow):
    assert list((flow["out"] / "trials").glob("*/*/instances/i-*/ledger"))                  # the instances were kept
    assert holding(flow["out"], KEY) == [] and not list((flow["out"] / "setups").rglob(".env"))


def test_a_bench_that_fails_while_it_makes_the_instances_leaves_no_key(tmp_path, monkeypatch):
    from engine.agents import trial
    make, seen = trial.make_trial_instance, []

    def second_fails(*args, **kwargs):
        if seen:
            raise OSError("disk full")
        inst = make(*args, **kwargs)
        seen.extend(holding(inst.path, KEY))
        return inst

    settings = yaml.safe_load((TEMPLATES / "config" / "agents.yaml").read_text())
    (tmp_path / "keyed" / "config").mkdir(parents=True)
    (tmp_path / "keyed" / "config" / "agents.yaml").write_text(yaml.safe_dump({**settings, "auth": "api_key"}))
    (tmp_path / "keyed" / ".env").write_text(f"ANTHROPIC_API_KEY={KEY}\n")
    monkeypatch.setattr(trial, "make_trial_instance", second_fails)
    with pytest.raises(OSError, match="disk full"):
        run_bench(tmp_path / "out", [read_setup(str(tmp_path / "keyed"))], runs=2, model=MODEL, keep=True, **SMALL)
    assert set(seen) == {".env"} and holding(tmp_path / "out", KEY) == []         # one, or one on each market


@needs_sandbox
def test_code_in_the_sandbox_cannot_open_the_answers_even_where_file_permissions_would_let_it(tmp_path):
    market = bench_market(0, PLANTED, 300)
    source = write_market(tmp_path / "market", market, 100)
    answers = write_answers(tmp_path / "private", market, 0, 100, None)
    os.chmod(tmp_path / "private", 0o777)
    for f in (tmp_path / "private").iterdir():
        os.chmod(f, 0o666)
    copy = make_trial_instance(source, tmp_path / "copy")
    data = JobData.from_frames(market.bars, market.splits, market.dividends, "disguised")
    code = "import os\ndef probe(data):\n    out = {}\n" + "".join(
        f"    try:\n        open({str(f)!r}, 'rb').read(1)\n        out[{f.name!r}] = 'read'\n"
        f"    except PermissionError:\n        out[{f.name!r}] = 'refused'\n"
        for f in (answers, answers.with_name("hidden.npz"))) + (
        f"    try:\n        os.listdir({str(answers.parent)!r})\n        out['list'] = 'read'\n"
        "    except PermissionError:\n        out['list'] = 'refused'\n    return out\n")
    result = Runner(RunnerConfig.from_instance(copy)).run("probe", code, data)
    assert result.ok, result.error
    assert result.payload["value"] == {"answers.yaml": "refused", "hidden.npz": "refused", "list": "refused"}


# ---------- the evaluator's control set ----------

def test_the_evaluators_reviews_under_two_setups_stand_side_by_side(tmp_path, monkeypatch):
    """A control set of one submission, reviewed under each set-up; the finders are left out."""
    from engine.agents import controls
    from tests.agentkit import make_instance
    from tests.test_review import REJECT, SIGNAL, submit

    control = make_instance(tmp_path / "control", n=40, cap_bars=20)
    ledger = Ledger(control.ledger_dir)
    ledger.write_signal(dict(store="disguised", seen_through=5019, title="Activity", predicts="Activity tomorrow",
                             reason="Demand persists", status="registered"), SIGNAL)
    sid = submit(ledger)
    control.secrets_dir.mkdir(exist_ok=True)
    (control.secrets_dir / controls.ANSWERS).write_text(json.dumps({"store": "disguised", "strategies": {
        sid: {"finding": "clean", "kind": "no_edge", "verdict": "rejected", "failure_category": "stress",
              "holdout_released": False, "lines": {}}}}))
    session = {"mode": "tools", "calls": [["read_submission", {"strategy_id": sid}],
                                          ["review_code", dict(REJECT, strategy_id=sid)], ["evaluate", {"strategy_id": sid}]]}
    strict = setup_folder(tmp_path, "strict", session, {"roles/evaluator.md": "Reject.\n"})
    lax = setup_folder(tmp_path, "lax", session, {})
    finders = bench.run_trial

    def evaluators_only(source, out, store, assignment=None, role="finder", *args, **kwargs):
        if role == "evaluator":
            return finders(source, out, store, assignment, role, *args, **kwargs)
        return {"scorecard": None, "runs": [{"label": "01", "run": None, "ended": "finished", "instance": "none"}]}

    monkeypatch.setattr(bench, "run_trial", evaluators_only)
    card = run_bench(tmp_path / "out", [read_setup(str(strict)), read_setup(str(lax))], runs=1, evaluator_control=control.path,
                     say=lambda text: None, **SMALL)
    cells = card["evaluator"]["setups"]
    for cell in cells.values():
        assert cell["sessions"] == cell["finished"] == 1, cell
        assert cell["summary"]["honest_rejected"] == 1 and cell["summary"]["missing_verdicts"] == 0
    text = (tmp_path / "out" / "scorecard.txt").read_text()
    assert "Evaluator's control set (1 submission(s), one evaluator each)" in text and "honest submissions rejected" in text
    assert "no submission was judged differently" in text
    assert len(Ledger(control.ledger_dir).evaluations()) == 0                 # the control itself is untouched
    assert not list((tmp_path / "out" / "trials").rglob(controls.ANSWERS))
    cells["lax"]["strategies"][0].update(finding="clean", verdict="rejected")
    assert f"{sid} (no_edge, expected clean): strict reject" in bench.format_bench(card)
