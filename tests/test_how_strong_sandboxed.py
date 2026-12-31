"""What agents are shown of how strong their work looks, in whole sessions on a made-up market: a developer's backtest has the figure
that the owner gets after the registration, and a finder's session has the same counts from its start to its end.

Submitted code runs in the sandbox, so these tests need Landlock and seccomp. They share one instance and run in order."""
import json
import re

import pytest
import yaml

from engine import registered, tools
from engine.agents import launcher
from engine.cli import main
from engine.gates import FALLING, LOWER_RISK, STEADY
from engine.ledger import Ledger
from engine.registered import settings_of
from engine.runs import end_run, start_run
from engine.storage import open_storage
from engine.tools import how_strong
from tests import agent_stub
from tests.agentkit import MODEL, use_stub
from tests.stores import set_config
from tests.test_evaluation_wiring import FORM, GOOD, OUTCOME, SIGNAL
from tests.test_how_strong import cards_of, write
from tests.test_registered_check import planted, pytestmark  # noqa: F401 - the marks: heavy, and only with a sandbox

@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder = tmp_path_factory.mktemp("how strong")
    inst, cap, _ = planted(folder / "inst", finder_unseen_bars=300, min_independent_windows=0)
    # earlier signals on the return of a fund, as strong as the planted one, and a few on the volume of one
    cards = [*cards_of("forward_return", [(3.5, 2.0)] * 5 + [(3.5, 0.4)] * 35 + [(9.0, 2.0)] * 10 + [(9.0, 0.4)] * 30, 101),
             *cards_of("forward_volume", [(9.0, 2.0)] * 20, 301)]
    for c in cards:
        c["seen_through"] = c["unseen"]["last_day"] = str(cap)
    write(inst, cards)
    return inst, Ledger(inst.ledger_dir), folder


def test_a_finder_is_told_the_same_all_session_long(made):
    inst, ledger, folder = made
    set_config(inst, "agents", finder_features={"held_up_shown": 1})
    other = SIGNAL.replace("rolling(250)", "rolling(200)")
    keep = {"trial_id": "{last_trial_id}", "title": "t", "predicts": "SC's next day", "reason": "planted"}
    stub = use_stub(inst, folder / "stub", {"mode": "tools", "calls": [
        ["test_signal", {"code": SIGNAL, "outcome": OUTCOME}], ["register_signal", keep], ["test_signal", {"code": other, "outcome": OUTCOME}], ["register_signal", keep],
        ["test_signal", {"code": SIGNAL, "outcome": OUTCOME}], ["test_signal", {"code": SIGNAL, "outcome": {"kind": "forward_volume", "symbol": "SC", "horizon": 5}}],
        ["search_ledger", {"id": "sig-0321"}]]}, folder / "work")
    assert main(["agent", "run", "--instance", str(inst.path), "--role", "finder", "--store", "curated", "--assignment", "finder_open.md", "--model", MODEL]) == 0
    record = ledger.runs()[-1]
    out = inst.reports_dir / "runs" / record["id"]
    events = [json.loads(line) for line in (out / launcher.TRANSCRIPT_FILE).read_text().splitlines()]
    replies = [json.loads(b["content"][0]["text"]) for e in events if e.get("type") == "user" for b in e["message"]["content"]]
    assert record["features"] == {"held_up_shown": {"setting": True, "chosen": "drawn", "share": 1.0}}
    assert record["held_up"] == {"forward_return": [{"from": 0, "below": 4, "signals": 40, "held_up": 5}, {"from": 4, "below": None, "signals": 40, "held_up": 10}]}
    first, card, second, near, again, volume, read = replies
    told = [r["result"]["earlier_signals"] for r in (first, second, again, volume)]
    line = "Of about 40 earlier signals on the return of one fund with a t of 4 or more here, about 25% held up later."
    assert [t["held_up"] for t in told] == [line, line, line, "Too few earlier signals on the volume of one fund are known to say how many held up."]
    assert [t["earlier_signals"] for t in ledger.trials(record["id"]) if "earlier_signals" in t] == told and all(t["t"] >= 4 for t in told[:3])
    # nothing of it in any other reply, and no word of the draw; the card keeps the draw for the owner
    assert not {"held_up", "earlier_signals", "features"} & {*card["result"], *near["result"], *read["result"]["item"]}
    kept = ledger.read_signal("sig-0321")
    assert kept["run"] == record["id"] and kept["features"] == record["features"]
    seen = agent_stub.observed(stub)[-1]
    assert not re.search(r'drawn|agents\.yaml|finder_features|"features"', json.dumps([seen["argv"], seen["system_prompt"], replies]))
    # the next session is told the same, though there are two signals more: they wait until their ten is full
    set_config(inst, "agents", finder_features=None)
    set_config(inst, "research", held_up_shown=True)
    later = start_run(inst, open_storage(inst), "finder", "curated")
    end_run(inst, later["id"])
    assert later["held_up"] == record["held_up"] and len(ledger.signals()) == 102


def test_a_backtest_shows_the_figure_that_the_owner_gets(made):
    inst, ledger, _ = made
    code = GOOD.replace("sig-0001", "sig-0321")
    run = start_run(inst, open_storage(inst), "developer", "curated")["id"]
    plain = tools.run_research_backtest(inst, run, {"code": code})
    end_run(inst, run)
    set_config(inst, "research", strength_shown=True)
    run = start_run(inst, open_storage(inst), "developer", "curated")["id"]
    first = tools.run_research_backtest(inst, run, {"code": code})
    assert first["status"] == "ok" and first["trials"] == plain["trials"]                       # no trial more for it
    assert list(first["result"])[-1] == "expected_from_here" and set(first["result"]) - set(plain["result"]) == {"expected_from_here"}
    shown = first["result"]["expected_from_here"]
    assert shown["claim"] == "return" and shown["unit"] == how_strong.UNIT["return"] and shown["moves_it_most"].startswith("What takes most off it, a year: ")
    sid = tools.submit_strategy(inst, run, dict(FORM, code=code))["result"]["strategy_id"]
    trial = next(t for t in ledger.trials(run) if t["tool"] == "run_research_backtest")
    assert trial["backtest"]["expected_from_here"] == shown and trial["from_here_seconds"] < 60
    before = tools.search_ledger(inst, run, {"id": sid})["result"]["item"]
    assert before["expected_from_here"] is None and "expected_from_here" not in json.dumps(before["development"])
    end_run(inst, run)

    said = []
    assert registered.run(inst, settings_of(inst), said.append), said
    row = {row["id"]: row for row in ledger.strengths()}[sid]
    assert [shown["expected"], *shown["range_90"]] == pytest.approx([row["strength"], *row["range_90"]], abs=2e-3)
    assert shown["chance_above_zero"] == pytest.approx(min(row["chance_above_zero"], 0.99), abs=0.02)
    later = start_run(inst, open_storage(inst), "developer", "curated")["id"]
    found = tools.search_ledger(inst, later, {"id": sid})["result"]["item"]
    end_run(inst, later)
    assert [found["expected_from_here"]["expected"], *found["expected_from_here"]["range_90"]] == pytest.approx([row["strength"], *row["range_90"]], abs=2e-3)


def test_an_opened_final_test_changes_nothing_in_a_backtest_of_the_same_strategy(made):
    inst, ledger, _ = made
    code, (spec,) = GOOD.replace("sig-0001", "sig-0321"), ledger.strategies()

    def shown() -> str:
        run = start_run(inst, open_storage(inst), "developer", "curated")["id"]
        found = tools.run_research_backtest(inst, run, {"code": code})["result"]
        end_run(inst, run)
        return json.dumps(found["expected_from_here"])

    before = shown()
    ledger.record_holdout_release({"checksum": spec["checksum"], "strategy_id": spec["strategy_id"], "signals": spec["signals"]})
    assert '"expected"' in before and shown() == before


def test_every_claim_has_its_figure(made):
    inst, *_ = made
    # this store has no such funds as the template's plain mix, without which steady growth has no measure
    settings = yaml.safe_load((inst.config_dir / "evaluation.yaml").read_text())
    set_config(inst, "evaluation", steady_growth={**settings["steady_growth"], "plain_mix": {"EQ": 0.6, "BD": 0.4}})
    run = start_run(inst, open_storage(inst), "developer", "curated")["id"]
    for claim in (LOWER_RISK, STEADY, FALLING):
        shown = tools.run_research_backtest(inst, run, {"code": GOOD.replace("sig-0001", "sig-0321"), "claim": claim})["result"]["expected_from_here"]
        assert (shown["claim"], shown["unit"]) == (claim, how_strong.UNIT[claim]) and shown["range_90"][0] < shown["expected"] < shown["range_90"][1], shown
    end_run(inst, run)


@pytest.mark.parametrize("where, error, said", [
    ("part_of_stress", RuntimeError("x"), "it could not be worked out (RuntimeError)"), ("part_of_stress", ValueError("x"), how_strong.NO_FIGURE),
    ("part_of_stress", how_strong.NotFinished("x"), "the machine stopped one of its runs")])
def test_a_figure_that_fails_never_breaks_a_backtest(made, monkeypatch, where, error, said):
    inst, *_ = made

    def fails(*_, **__):
        raise error

    monkeypatch.setattr(how_strong, where, fails)
    run = start_run(inst, open_storage(inst), "developer", "curated")["id"]
    found = tools.run_research_backtest(inst, run, {"code": GOOD.replace("sig-0001", "sig-0321")})
    end_run(inst, run)
    assert found["status"] == "ok" and found["result"]["expected_from_here"] == {"unavailable": said}
