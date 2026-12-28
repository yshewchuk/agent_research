"""`research agent review-sessions`: the digest of a finished benchmark's sessions, and the review
that one model session without tools makes of it.

The graded output is a real small one, made here with the stub agent; the developer output is written
by hand, and the digest of a real one is checked in test_developer_bench.py. No model is called. What
runs submitted code needs the runner's sandbox and is skipped where it is not available."""
import copy
import json
import shutil
import stat
from pathlib import Path

import pytest
import yaml

from engine.agents import AgentError, bench
from engine.agents.graded_market import graded_market
from engine.agents.launcher import check_init
from engine.agents.session_digest import (SHOWN_QUOTES, STAGES, Call, Finished, Session, follow_effects, format_digest, looked_at, make_digest,
                                          open_finished, read_sessions)
from engine.agents.session_review import (BadAnswer, agent_texts, broken_rules, check_answer, make_message, power_passage,
                                          read_answer, review_sessions, to_look_at)
from engine.agents.session_survey import survey_sessions
from engine.agents.settings import effort_for
from engine.agents.sources_market import sources_market
from engine.cli import main
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.toolrequests import masked_requests
from tests import agent_stub
from tests.agentkit import MODEL
from tests.stores import set_config
from tests.test_bench import NOTHING, needs_sandbox, scripted, setup_folder

REVIEWER = "stub-reviewer"

LOOK = ("def explore(data):\n    values = {{'x': data.series('{0}').pct_change(5)}}\n"
        "    return study.screen(data, values, {{'kind': 'forward_return', 'symbol': '{0}', 'horizon': 1}})\n")


def own_price(e) -> str:
    """The planted own_price formula of an effect, as an agent would write it."""
    s = f"data.series('{e.target}')"
    o, h, low = (f"data.series('{e.target}', '{f}')" for f in ("open", "high", "low"))
    return {0: f"({s} / {o} - 1.0)",
            1: f"((np.minimum({o}, {s}) - {low}) - ({h} - np.maximum({o}, {s}))) / ({h} - {low})",
            2: f"({o} / {s}.shift(1) - 1.0)"}[e.version]


def graded_bench(root: Path) -> Path:
    market = graded_market(0, planted=True)
    own = next(e for e in market.effects if e.kind == "own_price" and e.tier == "clear")
    leads, pair = [e for e in market.effects if e.kind == "lead"], next(e for e in market.effects if e.kind == "pair")
    strong, lead = sorted(leads, key=lambda e: e.tier != "strong")
    decoy = next(s for s in market.tradeable if all(s not in (e.target, e.source, *e.funds) for e in market.effects))
    busy = [["list_universe", {}],
            *scripted("Own price", own_price(own), kind="forward_return", symbol=own.target, horizon=1),
            scripted("", f"data.series('{strong.source}').pct_change(1)", kind="forward_return", symbol=strong.target, horizon=1)[0],
            scripted("", f"data.series('{lead.target}').pct_change(30)", kind="forward_return", symbol=lead.target, horizon=1)[0],
            ["explore", {"code": LOOK.format(pair.target)}],
            ["test_signal", {"code": "def signal(data):\n    return data.series('NOSUCH')\n",
                             "outcome": {"kind": "forward_return", "symbol": decoy, "horizon": 1}}],
            *scripted("Decoy", f"data.series('{decoy}').pct_change(7)", kind="forward_return", symbol=decoy, horizon=1)]
    folder = setup_folder(root, "active", {"mode": "tools", "calls_by_strategy": {
        "alpha-one": busy, "beta-two": [["list_universe", {}], NOTHING]},
        "final_text": "I registered two signals. I wish explore told me how much the later values overlap."},
        {"assignments/finder_method_a.md": "Method alpha-one.\n", "assignments/finder_method_b.md": "Method beta-two.\n"},
        variants=["a", "b"])
    out = root / "out"
    bench.run_bench(out, [bench.read_setup(str(folder))], suite="graded", markets=1, runs=2, keep=False, say=lambda _: None)
    return out


@pytest.fixture(scope="module")
def graded(tmp_path_factory):
    return graded_bench(tmp_path_factory.mktemp("graded"))


def contents(folder: Path) -> dict:
    return {str(f.relative_to(folder)): f.read_bytes() for f in sorted(folder.rglob("*")) if f.is_file()}


@needs_sandbox
def test_the_scorecard_holds_the_failed_calls_of_real_sessions_whose_folders_were_cleared(graded):
    """The same facts as the survey reads later from the transcripts the benchmark keeps."""
    from engine.agents.session_survey import bench_jobs, failures, read_all
    card = json.loads((graded / "scorecard.json").read_text())
    assert not list((graded / "trials").glob("*/*/instances/*"))
    mine, kept = card["failed_calls"]["setups"]["active"], read_all(bench_jobs(graded))
    assert (mine["sessions"], mine["left_out"], mine["touched"]) == (4, 0, 2)
    assert mine["worked_of_made"]["calls"] == [sum(not c.reasons for f in kept for c in f.calls), sum(len(f.calls) for f in kept)]
    assert {t: made - worked for t, (worked, made) in mine["worked_of_made"]["tools"].items() if made > worked} == {
        r["tool"]: r["benchmarks"]["calls"] for r in failures({"real": [], "benchmarks": kept})}
    worked, made = mine["worked_of_made"]["tools"]["test_signal"]
    assert made - worked == 2 and mine["worked_in_of_called_in"]["test_signal"] == [2, 2] and "Failed calls (a side figure" in (graded / "scorecard.txt").read_text()


# ---------- a developer benchmark's output, by hand ----------

def backtest(n: int, t: float | None, result: str = "insufficient_evidence", **more) -> dict:
    look = {"claim": "return", "screen": {"t": t, "level": 2.0, "passes": t is not None and t >= 2.0},
            "evidence": {"share": 0.05, "threshold": 0.2}, "expected_result": {"result": result, "text": "as the gates would"}}
    return {"id": f"T-t{n:04d}", "tool": "run_research_backtest", "status": "ok", "trials": 1, "signals": ["sig-0001"],
            "backtest": {"outlook": look}, **more}


REFUSED = {"id": "T-t0002", "tool": "run_research_backtest", "status": "rejected", "trials": 0, "claim": "return",
           "rejection": {"check": "funds", "message": "the strategy holds 'QQXXYY', which no signal names"}}
SESSIONS = {      # market: (situation, how it ended, score before and after the gates' checks, the forms tried)
    "m01": ("tradable", "submitted", 0.9, 0.9, [backtest(1, 3.1, "holdout")]),
    "m02": ("combine", "submitted", 0.4, 0.0, [backtest(1, 2.4)]),
    "m03": ("lower_risk", "declined", 0.0, 0.0, [backtest(1, 1.1, "rejected_at_screen"), REFUSED, backtest(3, 2.2)]),
    "m04": ("tradable", "declined", 0.0, 0.0, [backtest(1, 0.4, "rejected_at_screen")]),
    "m05": ("too_costly", "unclosed", 0.0, 0.0, []),
}


def transcript(forms: list[dict], closing: str) -> str:
    events = [{"type": "system", "subtype": "init"}]
    for n, t in enumerate(forms, 1):
        reply = {"tool": t["tool"], "status": t["status"], "trial_id": t["id"]}
        reply.update({"rejection": t["rejection"]} if "rejection" in t else {"result": {"outlook": t["backtest"]["outlook"]}})
        events += [{"type": "assistant", "message": {"content": [
                        {"type": "thinking", "thinking": f"Form {n} trades less often."},
                        {"type": "tool_use", "id": f"u{n}", "name": f"mcp__research__{t['tool']}", "input": {"code": "def decide(): ..."}}]}},
                   {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": f"u{n}", "is_error": False,
                                                             "content": [{"type": "text", "text": json.dumps(reply)}]}]}}]
    events.append({"type": "assistant", "message": {"content": [{"type": "text", "text": closing}]}})
    return "".join(json.dumps(e) + "\n" for e in events)


def developer_output(root: Path, after_checks: bool = True) -> Path:
    """What a finished developer benchmark of five markets leaves, one session each."""
    out, cells, markets = root / "out", {}, {}
    for n, (market, (situation, action, score, _, forms)) in enumerate(SESSIONS.items()):
        run, folder = f"run-20260101T00000{n}Z-abcdef", out / "trials" / "mine" / market / "runs" / "01"
        forms = [dict(t, id=t["id"].replace("T", run, 1)) for t in forms]
        book = folder / "ledger-copy"
        for name in ("runs", "trials", "declines"):
            (book / name).mkdir(parents=True)
        (book / "runs" / f"{run}.json").write_text(json.dumps({"id": run, "role": "developer", "store": "disguised"}))
        (book / "trials" / f"{run}.jsonl").write_text("".join(json.dumps(t) + "\n" for t in forms))
        if action == "declined":
            (book / "declines" / "dc-0001.json").write_text(json.dumps({"decline_id": "dc-0001", "run": run, "reasons": f"No form of {market} held."}))
        verdict = "insufficient_evidence" if market == "m02" else "holdout_not_released"
        closing = f"I ended with {len(forms)} forms on {market}. I could not see how long the strategy waits between trades."
        (folder / "transcript.jsonl").write_text(transcript(forms, closing))
        (folder / "agent_summary.json").write_text(json.dumps({
            "final_text": closing, "turns": len(forms) + 1, "max_turns": 150, "wall_seconds": 60.0 * n, "trials": len(forms),
            "tool_calls": {"total": len(forms)}, "budget": {"max_tool_calls": 400, "max_trials": 300, "max_minutes": 90.0}}))
        strategies = [{"strategy_id": "str-0001", "claim": "return", "gates_verdict": verdict, "gates_failure_category": "evidence",
                       "unseen_measure": 0.01, "score": score}] if action == "submitted" else []
        cells[market] = {"runs": [{"label": "01", "run": run, "ended": "finished", "instance": str(folder / "gone"), "situation": situation,
                                   "scored": True, "action": action, "score": score, "strategies": strategies}]}
        markets[market] = {"situation": situation, "answers": "x", "planted": []}
        (out / "private" / market).mkdir(parents=True)
        inst = init_instance(out / "setups" / "mine" / market, "calibration")
        (inst / ".env").unlink()
    (out / "markets").mkdir()
    overall = {"score": [[s[2]] for s in SESSIONS.values()]}
    if after_checks:
        overall["score_after_checks"] = [[s[3]] for s in SESSIONS.values()]
    card = {"bench": {"suite": "developer", "seed": 0, "markets": 1, "reserved": False, "finished": "2026-01-01T01:00:00Z", "stopped": None,
                      "out": str(out), "engine_commit": "0" * 40},
            "setups": [{"name": "mine", "model": MODEL, "effort": "medium"}], "markets": markets, "cells": {"mine": cells},
            "comparison_data": {"mine": {"overall": overall}}, "missing": []}
    (out / "scorecard.json").write_text(json.dumps(card))
    return out


@pytest.fixture(scope="module")
def developer(tmp_path_factory):
    return developer_output(tmp_path_factory.mktemp("developer"))


def digest_of(out: Path, scratch: Path, setup: str | None = None):
    done = open_finished(out, setup)
    sessions, left_out = read_sessions(done, scratch)
    return done, sessions, make_digest(done, sessions, left_out)


# ---------- which benchmarks are refused ----------

@pytest.mark.parametrize("change, message", [
    (lambda c: c["bench"].update(reserved=True), "reserved markets"),
    (lambda c: c["bench"].update(seed=bench.DEVELOPER_RESERVED_START), "reserved markets"),
    (lambda c: c["bench"].update(finished=None, stopped="KeyboardInterrupt: "), "not finished .it stopped early"),
    (lambda c: c.update(missing=["mine on the market 'm05'"]), "not finished"),
    (lambda c: c["bench"].update(suite="hard"), "only the graded, sources, marketwide, stocks, developer, earlier-work suites can be reviewed, not hard"),
    (lambda c: c["bench"].pop("suite"), "not basic"),
    (lambda c: c["setups"].append({"name": "other"}), "choose one with --setup: mine or other"),
    (lambda c: c["setups"][0].update(name="renamed"), "is gone"),
], ids=["reserved", "reserved seeds", "stopped", "missing part", "other suite", "basic", "two set-ups", "folder gone"])
def test_what_cannot_be_reviewed_is_refused_and_nothing_is_written(developer, tmp_path, capsys, change, message):
    out = tmp_path / "out"
    shutil.copytree(developer, out)
    card = json.loads((out / "scorecard.json").read_text())
    change(card)
    (out / "scorecard.json").write_text(json.dumps(card))
    with pytest.raises(AgentError, match=message):
        review_sessions(out, digest_only=True)
    assert not list((out / "private").glob("review-*"))
    assert main(["agent", "review-sessions", str(out), "--digest-only"]) != 0 and "error:" in capsys.readouterr().err


def test_a_folder_without_a_benchmark_and_an_unknown_setup_are_refused(developer, tmp_path):
    with pytest.raises(AgentError, match="holds no benchmark"):
        open_finished(tmp_path)
    with pytest.raises(AgentError, match="no set-up 'other'; it has: mine"):
        open_finished(developer, "other")


# ---------- the digest of finders ----------

@needs_sandbox
def test_the_reviewer_is_given_the_tools_the_settings_of_the_sessions_switch_on(graded):
    done = open_finished(graded, None)
    inst = done.instance(next(iter(done.card["markets"])))
    before = (inst.config_dir / "research.yaml").read_bytes()
    assert "close_session" not in agent_texts(done)[0]
    set_config(inst, "research", closing_step=True)
    try:
        assert "overview" in agent_texts(done)[0]["close_session"]
    finally:
        (inst.config_dir / "research.yaml").write_bytes(before)


@needs_sandbox
def test_the_digest_follows_every_planted_effect_through_a_session(graded, tmp_path):
    before = {name: contents(graded / name) for name in ("markets", "setups", "trials", "private")}
    done, sessions, digest = digest_of(graded, tmp_path)
    assert [s.id for s in sessions] == ["planted/01-a", "planted/02-b", "none/01-a", "none/02-b"]
    busy = {c["effect"]: c for c in digest["chances"] if c["session"] == "planted/01-a"}
    stages = {e.id: busy[e.id]["stage"] for e in graded_market(0).effects}
    kinds = {}
    for c in busy.values():
        kinds.setdefault(c["kind"], set()).add(c["stage"])
    assert len(stages) == 10
    assert kinds["own_price"] == {"registered_confirmed", "never_looked"}
    assert kinds["lead"] == {"caught_not_registered", "tested_not_caught"}
    assert kinds["pair"] == {"looked_not_tested"} and kinds["volume"] == {"never_looked"}
    assert all(c["stage"] == "never_looked" for c in digest["chances"] if c["session"] == "planted/02-b")
    caught = next(c for c in busy.values() if c["stage"] == "caught_not_registered")
    assert caught["best_tested_share"] > 0.65 and caught["share_caught"] == 0.0 and len(caught["tests"]) == 1

    # the points lost add up to the scores, and each cell's share to the whole
    scored = [s for s in sessions if s.score is not None]
    assert digest["points_lost"] == pytest.approx(sum(1 - s.score for s in scored), abs=1e-3) and len(scored) == 2
    assert sum(c["share"] for n, c in digest["losses"].items() if "/" not in n) == pytest.approx(1, abs=0.01)
    assert digest["losses"]["never_looked"]["count"] == 16 and digest["losses"]["never_looked"]["sessions"] == 2
    assert digest["losses"]["false_signal"] == {"count": 1, "sessions": 1, "points": pytest.approx(1 / 11, abs=1e-3), "share": pytest.approx(0.0475, abs=0.01)}
    assert digest["stages"]["all"]["chances"] == 20 and digest["stages"]["by_strength"]["strong"]["caught_not_registered"] == 1
    assert not any("do not add up" in n or "differently" in n or "computed again" in n for n in digest["cannot_be_worked_out"])

    # false signals: what had been seen, and the held-back bars; those of the empty market cost nothing
    assert [f["session"] for f in digest["false_signals"]] == ["planted/01-a", "none/01-a", "none/01-a"]
    decoy = digest["false_signals"][0]
    assert decoy["title"] == "Decoy" and abs(decoy["seen"]) < 0.05 and decoy["seen_range_90"][0] < 0 < decoy["seen_range_90"][1]
    assert decoy["tests_so_far"] == 4 and decoy["calls_between_test_and_registration"] == 0
    assert decoy["held_back_status"].startswith("unconfirmed") and len(decoy["held_back_range_90"]) == 2
    assert digest["false_signals_on_empty_markets"] == 2 and digest["sessions_on_empty_markets"] == 2

    # both roles: budget, refusals grouped by reason, wishes word for word
    assert digest["budget"]["used"]["tool calls"] == {"least": 2, "median": 5.5, "most": 9, "limit": 400}
    (refusal,) = digest["refused"]
    assert (refusal["tool"], refusal["reason"], refusal["calls"], refusal["sessions"]) == ("test_signal", "error: KeyError", 2, 2)
    assert {q["text"] for q in digest["quotes"]} == {"I wish explore told me how much the later values overlap."}

    text = format_digest(digest)
    assert "No research agent may be given it." in text and "never_looked/volume" in text and "\"Decoy\"" in text
    assert before == {name: contents(graded / name) for name in before}, "reading a benchmark changes nothing in it"


@needs_sandbox
def test_a_formula_that_cannot_be_computed_again_is_reported(graded, tmp_path, monkeypatch):
    monkeypatch.setattr("engine.agents.session_digest.recompute", lambda *a: (None, None))
    _, _, digest = digest_of(graded, tmp_path)
    assert sum(c["stage"] == "caught_not_registered" for c in digest["chances"]) == 0
    assert any(n.startswith("3 tested formulas could not be computed again") for n in digest["cannot_be_worked_out"])


def made_up(root: Path, market, suite: str) -> Finished:
    """A benchmark with one market's real answers and nothing else."""
    bench.write_answers(root / "private" / "planted", market, 0, 750, None)
    planted = [r for r in market.relationships() if r["group"] == "planted"]
    return Finished(root, {"markets": {"planted": {"planted": planted}}, "bench": {}}, {"name": "x"}, suite)


def session_of(done: Finished, calls=(), trials=(), found=None, confirmed=None, share=None, series=()) -> Session:
    row = {"false_registered": 1, "found": found or {}, "confirmed": confirmed or {}, "best_capture": share or {}, "signals": []}
    return Session("planted/01", "planted", row, 0.0, {}, [Call(n, tool, i, "", json.dumps(r)) for n, (tool, i, r) in enumerate(calls, 1)],
                   None, {"store": "disguised", "series": {"offered": list(series)}} if series else {"store": "disguised"}, list(trials))


def test_each_stage_is_the_last_one_an_effect_reached(tmp_path):
    market = graded_market(0)
    done, e = made_up(tmp_path, market, "graded"), next(e for e in market.effects if e.kind == "own_price")
    outcome = {"kind": "forward_return", "symbol": e.target, "horizon": 1}
    test = {"id": "t1", "tool": "test_signal", "status": "ok", "outcome": outcome}
    look = ("explore", {"code": LOOK.format(e.target)}, {"status": "ok", "result": {}})
    match = {("planted/01", "t1"): {"relationship": e.id, "capture": 0.8}}

    def reached(matches=None, **kwargs):
        s = session_of(done, **kwargs)
        follow_effects(done, s, matches or {})
        assert sum(c["stage"] != "never_looked" for c in s.chances) <= 1
        return next(c for c in s.chances if c["effect"] == e.id)

    assert reached()["stage"] == "never_looked" and reached()["points"] == pytest.approx(1 / 11)
    assert reached(calls=[look])["stage"] == "looked_not_tested"
    refused = reached(calls=[look], trials=[dict(test, status="rejected")])
    assert refused["stage"] == "looked_not_tested" and refused["tests_refused_or_failed"] == 1
    assert reached(calls=[look], trials=[test])["stage"] == "tested_not_caught"
    late = reached(trials=[dict(test, outcome=dict(outcome, horizon=60))])
    assert late["stage"] == "tested_not_caught" and late["tests_at_a_horizon_it_does_not_hold"] == 1
    assert reached(trials=[dict(test, outcome=dict(outcome, kind="forward_volume"))])["stage"] == "never_looked"
    caught = reached(match, trials=[test])
    assert caught["stage"] == "caught_not_registered" and caught["best_tested_share"] == 0.8 and caught["points"] == pytest.approx(1 / 11)
    registered = reached(match, trials=[test], found={e.id: 1}, share={e.id: 0.8})
    assert registered["stage"] == "registered_unconfirmed" and registered["points"] == pytest.approx(0.2 / 11)
    assert reached(match, trials=[test], found={e.id: 1}, confirmed={e.id: 1}, share={e.id: 1.0})["points"] == 0
    assert reached(match, trials=[test], found={e.id: 1}, confirmed={e.id: 1})["stage"] == "registered_confirmed"


def test_an_effect_that_needs_series_the_session_was_not_offered_is_set_apart(tmp_path):
    done = made_up(tmp_path, sources_market(0, planted=True), "sources")
    s = session_of(done)
    follow_effects(done, s, {})
    stages = {c["kind"]: c["stage"] for c in s.chances}
    assert sum(v == "not_offered" for v in stages.values()) == 5 and stages["own_price"] == "never_looked" and set(stages.values()) <= set(STAGES)


@pytest.mark.parametrize("tool, given, families, funds", [
    ("explore", {"code": "study.screen(data, v, {'kind': 'forward_return', 'symbol': 'AAA', 'horizon': 1}) # uses BBB"}, {"return"}, {"AAA"}),
    ("explore", {"code": "study.screen(data, v, {'kind': ['forward_volatility', 'forward_volume'], 'symbol': ['AAA', 'BBB'], 'horizon': 5})"},
     {"volatility", "volume"}, {"AAA", "BBB"}),
    ("explore", {"code": "study.screen(data, v, {'kind': 'forward_return', 'symbol': data.symbols, 'horizon': 5})"}, {"return"}, {"AAA", "BBB", "CCC"}),
    ("explore", {"code": "for s in ['AAA']:\n    study.outcome(data, {'kind': 'forward_return', 'symbol': s, 'horizon': 5})"}, {"return"}, {"AAA"}),
    ("explore", {"code": "r = data.series('BBB').pct_change().shift(-1)"}, {"return"}, {"BBB"}),
    ("explore", {"code": "r = data.frame('close').pct_change().shift(-5)"}, {"return"}, {"AAA", "BBB", "CCC"}),
    ("explore", {"code": "v = data.series('CCC', 'volume').shift(-1)"}, {"return", "volume"}, {"CCC"}),
    ("explore", {"code": "data.frame().pct_change().corr()"}, set(), set()),
    ("chart", {"series": [{"symbol": "AAA"}]}, set(), set()),
])
def test_what_a_call_looked_at_is_read_from_its_own_words(tool, given, families, funds):
    assert looked_at(Call(1, tool, given, ""), ["AAA", "BBB", "CCC"]) == (families, funds)


def test_a_moved_benchmark_is_read_where_it_stands(developer, tmp_path):
    moved = tmp_path / "elsewhere"
    shutil.copytree(developer, moved)
    done = open_finished(moved)
    assert done.here(str(developer / "markets" / "m01" / "lake")) == moved / "markets" / "m01" / "lake"
    assert done.here("/somewhere/else") == Path("/somewhere/else")
    assert digest_of(moved, tmp_path / "scratch")[2]["sessions"] == 5


# ---------- the digest of developers ----------

def test_the_digest_gives_every_developer_session_its_forms_its_end_and_its_loss(developer, tmp_path):
    _, _, digest = digest_of(developer, tmp_path)
    by = {d["session"]: d for d in digest["developer_sessions"]}
    assert {k: v["end"] for k, v in by.items()} == {
        "m01/01": "submitted", "m02/01": "submitted", "m03/01": "declined_after_a_pass", "m04/01": "declined_without_a_pass", "m05/01": "unclosed"}
    assert [f["result"] for f in by["m03/01"]["forms"]] == ["rejected_at_screen", "rejected", "insufficient_evidence"]
    assert [f["screen_t"] for f in by["m03/01"]["forms"]] == [1.1, None, 2.2] and "no signal names" in by["m03/01"]["forms"][1]["why"]
    assert by["m03/01"]["reasons_for_declining"] == ["No form of m03 held."]
    # the main score is the one after the gates' checks, and the other stands beside it
    assert (by["m02/01"]["score"], by["m02/01"]["score_before_checks"]) == (0.0, 0.4) and digest["mean_score"] == pytest.approx(0.18)
    assert digest["points_lost"] == pytest.approx(4.1)
    assert digest["losses"]["tradable"] == {"count": 2, "sessions": 2, "points": pytest.approx(1.1), "share": pytest.approx(1.1 / 4.1, abs=1e-3)}
    assert digest["losses"]["tradable/declined_without_a_pass"]["points"] == 1.0
    text = format_digest(digest)
    assert "score 0.00 (0.40 before the gates' checks)" in text and "screen t 2.20 of 2.00 (passes), evidence 0.05 of 0.20" in text
    assert "gates say insufficient_evidence (evidence)" in text and 'declined because: "No form of m04 held."' in text and "explore" not in text.split("What cannot")[1]


def test_an_older_developer_scorecard_has_the_same_main_score(tmp_path):
    _, _, digest = digest_of(developer_output(tmp_path, after_checks=False), tmp_path / "scratch")
    assert digest["mean_score"] == pytest.approx(0.18) and "0.40 before the gates' checks" in format_digest(digest)


def test_sessions_without_a_score_are_left_out_and_named(developer, tmp_path):
    out = tmp_path / "out"
    shutil.copytree(developer, out)
    card = json.loads((out / "scorecard.json").read_text())
    card["cells"]["mine"]["m01"]["runs"][0].update(scored=False, scoring_problem="the market could not be read")
    (out / "scorecard.json").write_text(json.dumps(card))
    shutil.rmtree(out / "trials" / "mine" / "m02" / "runs" / "01" / "ledger-copy")
    _, _, digest = digest_of(out, tmp_path / "scratch")
    assert digest["sessions"] == 3 and digest["left_out"] == ["m01/01: not scored (the market could not be read)", "m02/01: its ledger is gone"]


def test_an_older_scorecards_lost_session_is_left_out_though_it_had_a_score(developer, tmp_path):
    out = tmp_path / "out"
    shutil.copytree(developer, out)
    card = json.loads((out / "scorecard.json").read_text())
    row = card["cells"]["mine"]["m01"]["runs"][0]
    row["ended"] = "error"
    assert row["scored"]
    (out / "scorecard.json").write_text(json.dumps(card))
    _, _, digest = digest_of(out, tmp_path / "scratch")
    assert "m01/01: not scored (the session was lost (error))" in digest["left_out"]


# ---------- tool requests from a real instance ----------

def test_requests_are_masked_and_only_those_of_the_role_are_taken(tmp_path):
    inst = init_instance(tmp_path / "inst", "research")
    book = Ledger(inst / "ledger")
    run = "run-20260101T000000Z-abcdef"
    for role, title, need, why in [
        ("finder", "Longer tables", "Show more than 400 cells for sig-0012 and str-0003.", f"In {run}-t0004 a table was cut. The correlation was 0.084 on GLD. "
                   "The signal was confirmed later. The correlation was 1. The return reached -3 a year. The test passed. "
                   "I had to call twice; see ev-0002 and req-0001. A call failed because 12 funds are too many."),
        ("developer", "Later data", "A look at the later bars.", "Useful."), ("finder", "Sharpe 1.4 held up", "It passed at 12%.", "Confirmed.")]:
        book.write_tool_request({"run": run, "role": role, "title": title, "need": need, "why": why, "working_on": "sig-0012"}, 9)
    (request,) = masked_requests(inst / "ledger", "finder")
    assert set(request) == {"role", "date", "text"} and len(request["date"]) == 10
    assert request["text"] == ("Longer tables Show more than 400 cells for [id] and [id]. In [id] a table was cut. "
                               "I had to call twice; see [id] and [id]. A call failed because 12 funds are too many.")


# ---------- the message ----------

def test_the_message_holds_the_digest_the_excerpts_and_todays_texts(developer, tmp_path):
    done, sessions, digest = digest_of(developer, tmp_path)
    message, sources = make_message(done, digest, sessions, [{"role": "developer", "date": "2026-01-02", "text": "A wider table."}])
    assert format_digest(digest).strip() in message and "- 2026-01-02, developer: A wider table." in message
    for tool in ("run_research_backtest", "decline"):
        assert f"## {tool}\n" in message and sources[tool] in message
    assert sources["role text"].strip() in message and "were given another role text" not in message
    # the three groups that lost most, the sessions that lost most in each, and what they wrote before a call
    assert [part.split(":")[0] for part in message.split("Excerpt of ")[1:]] == ["m04/01", "m01/01", "m02/01", "m03/01"]
    assert "The agent, before it: Form 1 trades less often." in sources["m04/01"] and "[its final report]" in sources["m04/01"]
    assert "Sessions for 80%" in message
    _, _, digest_b = digest_of(developer, tmp_path / "again")
    assert make_message(done, digest_b, sessions, None)[0].count("# Tool requests") == 0


def test_a_passage_the_message_leaves_out_is_no_source_for_a_quote(developer, tmp_path):
    done, sessions, digest = digest_of(developer, tmp_path)
    passages = [{"session": "m09/01", "from": "its report", "text": f"Passage number {n}."} for n in range(SHOWN_QUOTES + 1)]
    message, sources = make_message(done, dict(digest, quotes=passages), sessions, None)
    for n, shown in ((SHOWN_QUOTES - 1, True), (SHOWN_QUOTES, False)):
        assert (f"Passage number {n}." in message) == (f"Passage number {n}." in sources["m09/01"]) == shown


def test_a_different_role_text_of_the_setup_is_shown_as_a_difference(developer, tmp_path):
    out = tmp_path / "out"
    shutil.copytree(developer, out)
    role = out / "setups" / "mine" / "m01" / "roles" / "developer.md"
    role.write_text(role.read_text() + "\nTry the opposite once.\n")
    done, sessions, digest = digest_of(out, tmp_path / "scratch")
    assert "+Try the opposite once." in make_message(done, digest, sessions, None)[0]


@pytest.mark.parametrize("suite", ["graded", "sources", "developer", "earlier-work"])
def test_the_guide_says_what_each_suite_can_detect(suite):
    assert "etection power" in power_passage(suite) and "sessions" in power_passage(suite) and "\n## " not in power_passage(suite)


# ---------- the answer ----------

OLD = "Declining is a normal and useful result"
ANSWER = {
    "causes": [
        {"cells": ["tradable", "lower_risk/declined_after_a_pass"], "cause": "Sessions gave up on a form that had passed.", "fault": "text", "unproven": False,
         "quotes": [{"from": "m04/01", "text": "No form of m04 held."}, {"from": "role text", "text": OLD}]},
        {"cells": ["too_costly"], "cause": "One session never closed.", "fault": "agent", "unproven": True,
         "quotes": [{"from": "m05/01", "text": "I could not see how long the strategy waits between trades."}, {"from": "m01/01", "text": "never said"}]}],
    "cannot_show": ["Whether the forms would have paid."],
    "proposal": {"kind": "text", "where": "role text", "old": OLD, "new": OLD + " once the reasons are written down", "why": "It asks for the reason first."},
    "should_improve": "Fewer declines after a form has passed.", "could_harm": "Sessions may take longer.",
    "benchmark": {"suite": "developer", "sessions": 30, "why": "It shows a change by half."}}


def altered(**changes) -> dict:
    doc = copy.deepcopy(ANSWER)
    for path, value in changes.items():
        *where, last = path.split("__")
        at = doc
        for key in where:
            at = at[int(key) if key.isdigit() else key]
        if value is None:
            del at[last]
        else:
            at[last] = value
    return doc


@pytest.mark.parametrize("text, message", [
    ("I think the agents were tired.", "not one JSON object"),
    ("[1, 2]", "not one JSON object"),
    ("Here it is:\n" + json.dumps(ANSWER), "not one JSON object"),
    (altered(proposal=None), "needs `proposal`"),
    (altered(proposal__kind="both"), "none, text or tool"),
    (altered(causes=[]), "needs `causes`"),
    (altered(causes=[ANSWER["causes"][0]] * 4), "more than three causes"),
    (altered(causes__0__fault="luck"), "`fault` must be one of"),
    (altered(causes__0__fault=[]), "`fault` must be one of"),
    (altered(causes__0__fault={}), "`fault` must be one of"),
    (altered(causes__0__quotes=[]), "needs `quotes`"),
    (altered(causes__1__unproven="maybe"), "needs `unproven`"),
    (altered(proposal__old=""), "needs `old`"),
    (altered(could_harm=None), "needs `could_harm`"),
    (altered(benchmark__suite="big"), "needs a `suite`"),
    (altered(benchmark__sessions="many"), "needs `sessions`"),
    (altered(cannot_show="nothing"), "needs `cannot_show`"),
])
def test_an_answer_of_the_wrong_form_is_refused_with_the_reason(text, message):
    with pytest.raises(BadAnswer, match=message):
        read_answer(text if isinstance(text, str) else json.dumps(text))


def test_a_fenced_answer_and_no_change_are_fine():
    assert read_answer(f"```json\n{json.dumps(ANSWER)}\n```") == ANSWER
    none = {"causes": [], "cannot_show": [], "proposal": {"kind": "none", "why": "Too few sessions."}, "benchmark": None}
    assert read_answer(json.dumps(none)) == none


@pytest.fixture
def checked(developer, tmp_path):
    done, sessions, digest = digest_of(developer, tmp_path)
    _, sources = make_message(done, digest, sessions, None)
    return digest, sources, agent_texts(done)[0]


def test_the_engine_fills_in_the_counts_and_looks_every_quote_up(checked):
    review = check_answer(ANSWER, *checked)
    first, second = review["causes"]
    assert (first["count"], first["sessions"], first["points"]) == (3, 3, pytest.approx(2.1)) and first["share"] == pytest.approx(2.1 / 4.1, abs=1e-3)
    assert first["unproven"] and first["notes"] == ["it rests on 3 session(s)"], "few sessions are never proof, whatever the model says"
    assert [q["from"] for q in second["quotes"]] == ["m05/01"] and "1 quote(s) were left out" in second["notes"][0]
    assert review["broken_rules"] == []


@pytest.mark.parametrize("cells, message", [(["tradable", "weekend"], "does not have: weekend"), (["too_costly/unclosed"], "another cause has already")])
def test_cells_must_exist_and_belong_to_one_cause(checked, cells, message):
    with pytest.raises(BadAnswer, match=message):
        check_answer(altered(causes__0__cells=cells, causes__1__cells=["too_costly"]), *checked)


@pytest.mark.parametrize("new, rule", [
    (OLD + ". Look for momentum first.", "names something to look for"),
    (OLD + ". The made-up markets hold such edges.", "names something to look for"),
    (OLD + ", most of all when it looks too_costly.", "names something to look for"),
    (OLD + ". Count how many trials you have used and trust a result less.", "count or discount its own attempts"),
    (OLD + ". Penalise a form for every earlier attempt.", "count or discount its own attempts"),
    (OLD + ". Stop sooner when two forms fail.", "less persistent"),
    (OLD, "its new wording is the old one"),
    (OLD + " and so on" * 100, "not a small change"),
])
def test_a_proposal_that_breaks_a_rule_is_named_as_such(checked, new, rule):
    digest, _, texts = checked
    (broken,) = broken_rules({"kind": "text", "where": "role text", "old": OLD, "new": new}, digest, texts)
    assert rule in broken


def test_the_other_rules_on_a_proposal(checked):
    digest, _, texts = checked
    def text(**p):
        return broken_rules({"kind": "text", "where": "role text", "old": OLD, "new": "Declining is fine", **p}, digest, texts)
    assert text() == [] and broken_rules({"kind": "none"}, digest, texts) == []
    assert "stands 0 times" in text(old="Declining is a sin")[0] and "is not given" in text(where="the evaluator")[0]
    hopeful = next(line for line in texts["role text"].splitlines() if "hope" in line.lower() and texts["role text"].count(line) == 1)
    assert "takes away encouragement" in text(old=hopeful, new="Work.")[0]
    tool = {"kind": "tool", "where": "decline", "specification": "Its reply also names the forms that had passed the screen."}
    assert broken_rules(tool, digest, texts) == []
    assert "names something" in broken_rules(dict(tool, specification="It draws the RSI."), digest, texts)[0]
    assert "longer than" in broken_rules(dict(tool, specification="more " * 500), digest, texts)[0]
    kinds = {"chances": [{"kind": "volume", "effect": "planted-volume-ABCDEF"}], "benchmark": {"role": "finder"}}
    assert to_look_at(dict(tool, specification="It also shows volume."), kinds) == ["volume"]
    assert "ABCDEF" in broken_rules(dict(tool, specification="It also shows ABCDEF."), kinds, texts)[0]


# ---------- the whole command, with a stand-in for the model ----------

def reviewer(out: Path, folder: Path, answer, market: str = "m01", setup: str = "mine", **scenario) -> Path:
    """Let the set-up's sessions be played by a stub that has no tools and gives this answer."""
    text = answer if isinstance(answer, str) else json.dumps(answer)
    stub = agent_stub.install(folder, {"mode": "fake", "final_text": text, "init": {"mcp_servers": []}, **scenario})
    config = out / "setups" / setup / market / "config" / "agents.yaml"
    config.write_text(yaml.safe_dump(dict(yaml.safe_load(config.read_text()), command=str(stub), work_dir=str(folder / "work"))))
    return folder


def test_the_review_is_written_for_the_owner_and_changes_nothing(developer, tmp_path, capsys):
    out = tmp_path / "out"
    shutil.copytree(developer, out)
    stub, before = reviewer(out, tmp_path / "stub", ANSWER), contents(out)
    assert main(["agent", "review-sessions", str(out), "--model", REVIEWER, "--effort", "high"]) == 0
    page = capsys.readouterr().out
    folder = out / "private" / "review-mine"
    assert (folder / "review.txt").read_text() in page
    for phrase in ("1. Sessions gave up on a form that had passed.", "51% of all points lost: 3 session(s) in 3 of 5 scored sessions", "The fault lies with a text. Unproven: it rests on 3",
                   '"No form of m04 held." (m04/01)', "In the role text of the developer.", f"    {OLD} once the reasons are written down",
                   "developer, 30 sessions for each version", "on other markets than these", "Nothing has been changed."):
        assert phrase in page, phrase

    # private to the owner, beside the answers, and nothing else touched
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700 and all(stat.S_IMODE(f.stat().st_mode) == 0o600 for f in folder.iterdir())
    after = contents(out)
    assert {k for k in after if k not in before} == {f"private/review-mine/{f}" for f in (
        "digest.json", "digest.txt", "message.md", "transcript.jsonl", "answer.txt", "session.json", "review.json", "review.txt")}
    assert all(after[k] == before[k] for k in before)

    # the session: no tool, no tool server, no settings of the user, the message through standard input
    (seen,) = agent_stub.observed(stub)
    argv = seen["argv"]
    assert argv[:3] == ["-p", "--tools", ""] and "--allowedTools" not in argv and "--strict-mcp-config" in argv
    assert argv[argv.index("--model") + 1] == REVIEWER and argv[argv.index("--effort") + 1] == "high"
    assert argv[argv.index("--permission-mode") + 1] == "dontAsk" and "--no-session-persistence" in argv
    assert seen["mcp_config"] == {"mcpServers": {}} and seen["stdin"] == (folder / "message.md").read_text()
    assert seen["system_prompt"].startswith("You are the session reviewer") and seen["cwd_entries"] == []
    assert set(seen["env"]) == {"PATH", "HOME", "LANG", "CLAUDE_CODE_DISABLE_AUTO_MEMORY", "CLAUDE_CODE_DISABLE_CLAUDE_MDS"}
    assert not Path(seen["private_dir"]).exists() and not any((tmp_path / "stub" / "work").iterdir())


@pytest.mark.parametrize("answer, status, said", [
    (altered(proposal__new=OLD + ". Look for momentum first."), 1, "Withheld, because it breaks the rules:\n- it names something to look for"),
    ({"causes": [], "cannot_show": [], "proposal": {"kind": "none", "why": "The numbers are too small."}}, 0, "No change. The numbers are too small."),
    ("Sorry, I would rather not.", 2, "the reviewer's answer cannot be used: it is not one JSON object"),
])
def test_a_rule_breaking_a_quiet_and_a_malformed_answer(developer, tmp_path, capsys, answer, status, said):
    out = tmp_path / "out"
    shutil.copytree(developer, out)
    (out / "private" / "review-mine").mkdir()
    (out / "private" / "review-mine" / "review.txt").write_text("an earlier review")
    reviewer(out, tmp_path / "stub", answer)
    assert main(["agent", "review-sessions", str(out), "--model", REVIEWER]) == status
    shown = capsys.readouterr()
    assert said in shown.out + shown.err and "momentum" not in shown.out.split("- it names")[0]
    review = out / "private" / "review-mine" / "review.txt"
    assert (out / "private" / "review-mine" / "answer.txt").is_file() and (not review.exists() if status == 2 else said in review.read_text())


@pytest.mark.parametrize("scenario", [{"extra_tools": ["Bash"]}, {"init": {"mcp_servers": [{"name": "other", "status": "connected"}]}},
                                      {"init": {"mcp_servers": [], "permissionMode": "default"}}])
def test_a_reviewer_that_is_given_anything_more_is_stopped_at_the_gate(developer, tmp_path, scenario):
    out = tmp_path / "out"
    shutil.copytree(developer, out)
    reviewer(out, tmp_path / "stub", ANSWER, **scenario)
    with pytest.raises(AgentError, match="ended with gate_failure"):
        review_sessions(out, model=REVIEWER)


def test_the_gate_of_a_session_without_tools(tmp_path):
    good = {"tools": [], "mcp_servers": [], "cwd": str(tmp_path), "permissionMode": "dontAsk"}
    assert check_init(good, None, tmp_path) == [] and check_init(dict(good, tools=["EndConversation"]), None, tmp_path) == []
    assert "no tool server" in check_init({k: v for k, v in good.items() if k != "mcp_servers"}, None, tmp_path)[0]


def test_an_instance_without_the_new_settings_needs_the_model_named(developer, tmp_path):
    out = tmp_path / "out"
    shutil.copytree(developer, out)
    inst = open_finished(out).instance("m01")
    old = inst.load_config("budgets")
    for section in ("models", "efforts"):
        del old[section]["session_reviewer"]
    set_config(inst, "budgets", **old)
    (inst.config_dir / "budgets.yaml").write_text(yaml.safe_dump(old))
    (inst.path / "roles" / "session_reviewer.md").unlink()
    with pytest.raises(AgentError, match="set models.session_reviewer in .* or pass --model"):
        review_sessions(out)
    assert not (out / "private" / "review-mine").exists() and effort_for(inst, "session_reviewer") == "medium"
    reviewer(out, tmp_path / "stub", ANSWER)
    assert review_sessions(out, model=REVIEWER)[2] is True


@needs_sandbox
def test_the_reviewer_of_finders_is_given_neither_formulas_nor_hidden_series(graded, tmp_path):
    out = tmp_path / "out"
    shutil.copytree(graded, out)
    none = {"causes": [], "cannot_show": [], "proposal": {"kind": "none", "why": "One session."}}
    stub = reviewer(out, tmp_path / "stub", none, "planted", "active")
    assert review_sessions(out, model=REVIEWER)[2] is True
    message = agent_stub.observed(stub)[0]["stdin"]
    answers = yaml.safe_load((out / "private" / "planted" / "answers.yaml").read_text())
    assert not any(r["note"] in message for r in answers["relationships"] if r["group"] == "planted")
    assert "Excerpt of planted/02-b" in message and "same sign in" in message and "Detection power" in message


@needs_sandbox
def test_the_survey_reads_the_sessions_a_benchmark_left(graded, tmp_path):
    before = contents(graded)
    folder, text = survey_sessions(None, [graded], out=tmp_path / "page")
    finder = json.loads((folder / "survey.json").read_text())["roles"]["finder"]
    assert finder["sessions"] == {"real": 0, "benchmarks": 4} and contents(graded) == before
    (failure,) = finder["failures"]
    assert (failure["tool"], failure["what"], failure["benchmarks"]["calls"], failure["benchmarks"]["sessions"]) == ("test_signal", "error: KeyError", 2, 2)
    assert failure["message"] == "unknown symbol [name]; data.symbols lists the available ones" and "NOSUCH" not in text
    assert finder["ends"]["benchmarks"]["ends"] == {"registered a signal": 2, "reported that nothing was found": 2, "handed in nothing and did not close": 0}
    assert finder["tools"]["benchmarks"]["search_ledger"]["never_called"] == 4 and finder["budget"]["benchmarks"]["tool calls"]["limits"] == [400]
