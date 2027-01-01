"""The owner's re-check of registered signals (engine/recheck.py, `research recheck-signals`).

A made-up store of two random walks, the second of which follows the first by a day: 400 bars, of
which the last 100 before the cap are held back from finders. Cards from before the present rule are made
by taking the `judged` block out of new ones. Submitted code runs in the sandbox. The tests share
one store and run in order."""
import json

import pytest

from engine import confirmation as status
from engine import tools
from engine.cli import main
from engine.config import Instance
from engine.confirmation import at_registration, confirmation
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.runs import RunContext, end_run, start_run
from engine.sandbox import lockdown
from engine.storage import Unreachable, open_storage
from tests.test_boundaries import ON_BBB, strategy
from tests.stores import set_config, write_store
from tests.synth import FIRST_DAY_NUMBER, bars_frame, dividends_frame, random_walk, splits_frame

SUPPORT = lockdown.support()
pytestmark = pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))

BARS, HELD, CAP = 400, 100, FIRST_DAY_NUMBER + 379
LEADS = "def signal(data):\n    return data.series('AAA').pct_change()\n"
OWN = "def signal(data):\n    c = data.series('BBB')\n    return c / c.rolling(50).mean() - 1\n"
SIZE = "def signal(data):\n    return data.series('BBB').pct_change().abs().rolling(5).mean()\n"
ORDER = {"kind": "forward_return", "symbol": "BBB", "horizon": 1}


def store(inst, cap):
    a = random_walk(BARS, 3)
    b = random_walk(BARS, 4)
    b[2:] *= a[1:-1] / a[0]                                              # yesterday's move of the first fund
    write_store(inst, "disguised", bars_frame({"AAA": a, "BBB": b}, calendar=False), splits_frame(), dividends_frame(),
                cap=cap, finder_unseen_bars=HELD)


def register(inst, code, outcome, title):
    rid = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    try:
        trial = tools.test_signal(inst, rid, {"code": code, "outcome": outcome})
        done = tools.register_signal(inst, rid, {"trial_id": trial["trial_id"], "title": title, "predicts": "p",
                                                 "reason": "r"})
        assert done["status"] == "ok", done
        return done
    finally:
        end_run(inst, rid)


@pytest.fixture(scope="module")
def inst(tmp_path_factory) -> Instance:
    inst = Instance(init_instance(tmp_path_factory.mktemp("recheck") / "inst", "calibration"))
    store(inst, CAP)
    set_config(inst, "research", bootstrap_samples=100, lookahead_bands=1, lookahead_bands_at_registration=1)
    register(inst, LEADS, ORDER, "leads")                                                       # sig-0001
    register(inst, OWN, ORDER, "own")                                                           # sig-0002
    register(inst, LEADS, dict(ORDER, claim="payoff", horizon=2), "a duplicate with a payoff")  # sig-0003
    store(inst, CAP + 20)                                                                       # the store moves on
    register(inst, LEADS, dict(ORDER, horizon=3), "a later cut-off")                            # sig-0004
    set_config(inst, "research", finder_unseen_bars=0)
    register(inst, "def signal(data):\n    return data.series('BBB').rolling(9).std()\n", ORDER, "nothing held back")
    set_config(inst, "research", finder_unseen_bars=HELD)
    register(inst, SIZE, dict(ORDER, kind="forward_volatility"), "the size of moves")           # sig-0006
    for sid in ("sig-0003", "sig-0004"):            # marked as they once were: copies of one with another horizon
        edit(inst, sid, lambda card: card.update(status="duplicate", duplicate_of="sig-0001"))
    return inst


def edit(inst, sid, change) -> None:
    ledger = Ledger(inst.ledger_dir)
    file = inst.ledger_dir / "signals" / sid / "card.json"
    with ledger._writing("a test's card"):
        card = json.loads(file.read_text())
        change(card)
        file.write_text(json.dumps(card, sort_keys=True, indent=2) + "\n")


def as_before(card) -> None:
    """A card as it was registered before the present rule."""
    card["unseen"].pop("judged")
    card["confirmation"] = confirmation(card)


def judged_plainly(card) -> None:
    """A volatility card as rule 2 left it: judged on its plain result, and confirmed."""
    side = 1 if card["measurements"]["rank_correlation"] > 0 else -1
    card["unseen"]["judged"] = {"rule": 2, "statistic": "rank_correlation", "result": 0.3 * side, "lean": 0.0,
                                "result_less_lean": 0.3 * side, "range_90": sorted([0.1 * side, 0.5 * side]), "block_length": 12}
    card["confirmation"] = confirmation(card)


def everything(inst) -> dict:
    return {str(p.relative_to(inst.path)): (p.stat().st_mtime_ns, p.read_bytes()) for p in inst.path.rglob("*") if p.is_file()}


def tree(inst) -> dict:
    root = inst.ledger_dir
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file() and ".git" not in p.parts}


def command(inst, capsys, *more) -> str:
    capsys.readouterr()
    assert main(["recheck-signals", "--instance", str(inst.path), "--store", "disguised", *more]) == 0
    return capsys.readouterr().out


def test_new_cards_carry_the_rule_and_the_finder_is_not_told(inst):
    card = Ledger(inst.ledger_dir).read_signal("sig-0001")
    judged = card["unseen"]["judged"]
    assert judged["rule"] == 2 and judged["range_90"][0] > 0 and card["confirmation"]["status"] == "confirmed"
    assert judged["result"] == card["unseen"]["measurements"]["rank_correlation"]
    size = Ledger(inst.ledger_dir).read_signal("sig-0006")              # volatility: what it adds, on both stretches
    assert size["unseen"]["judged"]["rule"] == 3
    for m, key in ((size["measurements"], "finder_result"), (size["unseen"]["measurements"], "result")):
        assert size["unseen"]["judged"][key] == pytest.approx(m["baseline"]["partial_rank_correlation"], rel=1e-9)
    paid = Ledger(inst.ledger_dir).read_signal("sig-0003")["unseen"]
    assert paid["judged"]["result"] == paid["measurements"]["high_low"]["mean_difference"]
    trial = [t for t in Ledger(inst.ledger_dir).trials(card["run"]) if t["tool"] == "register_signal"][0]
    assert "judged" not in json.dumps(trial) and "confirm" not in json.dumps(trial)
    rid = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    try:
        shown = json.dumps([tools.search_ledger(inst, rid), tools.search_ledger(inst, rid, {"id": "sig-0001"})])
    finally:
        end_run(inst, rid)
    assert "judged" not in shown and "confirm" not in shown and "lean" not in shown


def test_cards_of_the_present_rule_are_left_alone(inst, capsys):
    before = tree(inst)
    out = command(inst, capsys, "--record")
    assert out.count("It was registered under rule 2 already") == 4 and "0 changed, 0 as before, 6 left alone" in out
    assert "sig-0006 (the size of moves): left alone, unconfirmed" in out and "It was registered under rule 3 already" in out
    assert "sig-0005 (nothing held back): left alone, no status. It was registered in a run that held no bars back" in out
    assert tree(inst) == before


def test_print_only_writes_nothing_and_recording_keeps_the_original(inst, capsys):
    for sid in ("sig-0001", "sig-0002", "sig-0003", "sig-0004"):
        edit(inst, sid, as_before)
    edit(inst, "sig-0006", judged_plainly)
    before, ledger = tree(inst), Ledger(inst.ledger_dir)
    commits, runs, whole = ledger.commit_count(), ledger.runs(), everything(inst)
    out = command(inst, capsys)
    assert everything(inst) == whole                                     # not in the ledger, nor anywhere else
    assert "Nothing was written. Add --record" in out and tree(inst) == before and ledger.commit_count() == commits
    # each on its own stretch, the duplicate and its payoff claim and the later cut-off included
    assert "sig-0001 (leads): confirmed, as before. Rank_correlation" in out
    assert "sig-0003 (a duplicate with a payoff; duplicate of sig-0001): " in out and "mean_difference" in out
    assert "sig-0004 (a later cut-off; duplicate of sig-0001): " in out and "0 left alone" not in out
    # a volatility card is judged again by what it adds, and the line gives both results
    line = next(v for v in out.splitlines() if "sig-0006" in v)
    assert "(the size of moves): confirmed -> unconfirmed (" in line and "Plain rank_correlation " in line
    assert "Beyond the baseline: " in line and " on the finder's bars, " in line

    recorded = command(inst, capsys, "--record")
    assert out.splitlines()[:-1] == recorded.splitlines()[:-1] and "now decide" in recorded
    after = tree(inst)
    added = set(after) - set(before)
    assert added == {f"signals/sig-000{n}/rechecks.jsonl" for n in (1, 2, 3, 4, 6)}
    assert {k: after[k] for k in before} == before                       # every card, run, trial and strategy as it was
    assert ledger.runs() == runs and not [p for p in inst.cache_dir.iterdir() if p.name.startswith("workingcopy-")]
    card = ledger.read_signal("sig-0001")
    entry, = card["rechecks"]
    assert entry["rule"] == 2 and entry["date"] and entry["confirmation"] == confirmation(card)
    assert "judged" not in card["unseen"]
    restless = ledger.read_signal("sig-0006")
    assert restless["rechecks"][0]["rule"] == 3 and restless["unseen"]["judged"]["rule"] == 2
    assert at_registration(restless)["status"] == "confirmed" != confirmation(restless)["status"]

    again = command(inst, capsys, "--record")
    assert again.count("It was re-checked by rule 2 on") == 4 and again.count("It was re-checked by rule 3 on") == 1
    assert tree(inst) == after


def test_the_recheck_decides_and_both_statuses_are_shown(inst, capsys):
    ledger = Ledger(inst.ledger_dir)
    entry = ledger.read_signal("sig-0001")["rechecks"][0]
    file = inst.ledger_dir / "signals" / "sig-0001" / "rechecks.jsonl"
    kept = file.read_text()
    entry["judged"]["range_90"] = [-0.1, 0.3]
    with ledger._writing("a test's re-check"):
        file.write_text(json.dumps(entry) + "\n")
    card = ledger.read_signal("sig-0001")
    settings = {"finder_unseen_bars": HELD}
    assert not status.usable(card, settings) and at_registration(card)["status"] == "confirmed" == card["confirmation"]["status"]
    text = f"unconfirmed (range includes zero) since the re-check of {entry['date'][:10]}; confirmed at registration"
    capsys.readouterr()
    assert main(["handoff", "--instance", str(inst.path), "--run", card["run"]]) == 0
    page = capsys.readouterr().out
    assert f"held-back bars; {text}" in page and f"**Confirmation**  {text}" in page and "--signal sig-0001" not in page
    rid = start_run(inst, open_storage(inst), "developer", "disguised")["id"]
    try:
        item = tools.search_ledger(inst, rid, {"id": "sig-0001"})["result"]["item"]
        code = strategy("sig-0001", ON_BBB)
        refused = tools.check_constraints(inst, rid, {"code": code})
    finally:
        end_run(inst, rid)
    assert item["confirmation"] == {"status": "unconfirmed", "reason": "range includes zero"}
    assert item["unseen"]["rechecks"] == [entry]
    assert refused["rejection"]["check"] == "signals" and "sig-0001 is unconfirmed" in refused["rejection"]["message"]
    with ledger._writing("a test's re-check"):
        file.write_text(kept)


@pytest.mark.parametrize("change, said", [
    (lambda c: c["unseen"]["measurements"].update(rank_correlation=0.123), "Rank_correlation was 0.123 and is now"),
    (lambda c: c["measurements"].update(usable_bars=7), "usable_bars on the finder's bars was 7 and is now"),
    (lambda c: c.update(outcome={"kind": "forward_group_return", "symbols": ["A", "B", "C", "D", "E"], "horizon": 1}),
     "It ranks a group of funds, and the rule for those has not changed"),
    (lambda c: c.update(run="run-gone"), "The record of the run that registered it is missing"),
    (lambda c: c.update(unseen={"unavailable": "the sandbox could not start"}), "Its held-back measurement is unavailable"),
], ids=["held-back result", "finder's result", "a group", "no run", "unavailable"])
def test_what_cannot_be_reproduced_is_reported_and_left_alone(inst, capsys, change, said):
    file = inst.ledger_dir / "signals" / "sig-0001"
    kept, rechecks = (file / "card.json").read_text(), (file / "rechecks.jsonl").read_text()
    ledger = Ledger(inst.ledger_dir)
    with ledger._writing("a test's card"):
        (file / "rechecks.jsonl").unlink()
    edit(inst, "sig-0001", change)
    try:
        before = tree(inst)
        out = command(inst, capsys, "--record", "--signal", "sig-0001")
        assert said.lower() in out.lower() and "left alone, " in out and "1 left alone" in out and tree(inst) == before
    finally:
        with ledger._writing("a test's card"):
            (file / "card.json").write_text(kept)
            (file / "rechecks.jsonl").write_text(rechecks)


def test_a_lost_line_leaves_one_card_alone_and_the_rest_goes_on(inst, capsys, monkeypatch):
    files = [inst.ledger_dir / "signals" / sid / "rechecks.jsonl" for sid in ("sig-0001", "sig-0004")]
    kept, unseen, asked = [f.read_text() for f in files], RunContext.unseen_data, []

    def once_down(ctx):
        asked.append(ctx)
        if len(asked) == 1:
            raise Unreachable("the data storage could not be reached (ReadTimeoutError)")
        return unseen(ctx)

    monkeypatch.setattr(RunContext, "unseen_data", once_down)
    ledger = Ledger(inst.ledger_dir)
    with ledger._writing("a test's re-check"):
        for f in files:
            f.unlink()
    try:
        out = command(inst, capsys, "--signal", "sig-0001", "--signal", "sig-0004")
        assert "the data storage could not be reached (readtimeouterror)" in out.lower() and "1 left alone" in out
        assert len(asked) == 2 and "sig-0004 (a later cut-off; duplicate of sig-0001): confirmed" in out
    finally:
        with ledger._writing("a test's re-check"):
            for f, text in zip(files, kept):
                f.write_text(text)


def test_a_store_that_no_longer_reaches_the_stretch_is_said(inst, capsys):
    ledger = Ledger(inst.ledger_dir)
    with ledger._writing("a test's re-check"):
        (inst.ledger_dir / "signals" / "sig-0004" / "rechecks.jsonl").unlink()
    a = random_walk(BARS, 3)[:370]
    write_store(inst, "disguised", bars_frame({"AAA": a, "BBB": a}, calendar=False), splits_frame(), dividends_frame(),
                cap=FIRST_DAY_NUMBER + 360, finder_unseen_bars=HELD)
    out = command(inst, capsys, "--record", "--signal", "sig-0004")
    assert "Its bars cannot be read again: the store does not hold the 100 bars after this run's cap" in out
    assert main(["recheck-signals", "--instance", str(inst.path), "--store", "noise", "--signal", "sig-0004"]) == 2
    assert "not signals of the noise store: sig-0004" in capsys.readouterr().err
