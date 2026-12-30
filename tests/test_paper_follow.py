"""Forward observations on made-up daily bars. Never run the sealed strategy test."""
from __future__ import annotations

import json
from datetime import date

import pytest

from engine import cli, paper, paper_page
from engine.evaluation import EvaluationError
from engine.sessions import next_session
from tests.paperkit import CASH, HOLD, HOLDOUT, START, World, revised
from tests.test_paper import days_from, flat_bars


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path / "instance", monkeypatch)


def follow(world, sid, day=HOLDOUT, stop=False):
    paper.follow(world.inst, sid, "check the daily routine", stop=stop, clock=lambda: world.at(day))


def record(world, sid, period=1):
    return world.record(f"forward/{sid}/{period:04d}")


def test_owner_decisions_are_append_only_and_restart_from_cash(world, monkeypatch, capsys):
    sid = world.untested()
    days = days_from(6)
    monkeypatch.setattr(paper_page, "now", lambda: world.now)

    def command(action, reason):
        return cli.main(["paper", action, sid, "--reason", reason, "--instance", str(world.inst.path)])

    world.at(HOLDOUT)
    assert command("unfollow", "too early") == command("follow", "    ") == 2
    assert not world.files()
    assert command("follow", "slow changes") == 0
    assert command("follow", "again") == 2
    original = world.files()
    start, = map(json.loads, original.values())
    assert start == {"action": "follow", "strategy_id": sid, "checksum": world.ledger.read_strategy(sid)["checksum"],
                     "evaluation_id": "ev-0001", "reason": "slow changes", "written": "2026-01-31T01:00:00Z"}
    world.evening(days[1])
    assert command("unfollow", "  ") == 2
    assert command("unfollow", "enough for now") == 0
    assert command("unfollow", "again") == 2
    before = world.files()
    stop = json.loads(before[f"forward/{sid}/0001/unfollow.json"])
    assert stop == {**start, "action": "unfollow", "reason": "enough for now", "written": "2026-02-04T01:00:00Z"}
    world.evening(days[4])
    assert before == world.files() and "Stopped on" in world.page() and "not recorded yet" not in world.page()
    assert command("follow", "new observation") == 0
    world.evening(days[5])
    assert {k: world.files()[k] for k in before} == before
    assert len(record(world, sid).days) == 2
    first, = record(world, sid, 2).days
    assert first["day"] == str(days[5]) and first["cash"] == 100_000 and not first["shares"]
    assert "not approved" in capsys.readouterr().out
    assert not paper.altered(world.ledger, f"forward/{sid}")


@pytest.mark.parametrize("change,reason", [
    ("rejected", "rejected"), ("fault", "rejected at the holdout test, for a fault"), ("passed", "already passed"),
    ("missing", "does not fit"), ("released", "already released"),
    ("checksum", "checksum"), ("weights", "development weights"), ("date", "holdout end"),
    ("ran", "unused holdout"), ("error", "without a verdict"), ("account rule", "rejected it before"), ("machine", "a new one can repeat"),
    ("machine in the test", "the machine stopped its final test"),
    ("sealed", "holdout that was not released"),
])
def test_only_the_latest_evaluation_and_an_unused_test_qualify(world, change, reason):
    sid = world.untested()
    ev, = world.ledger.evaluations()
    report = ev["report"]
    if change == "released":
        world.ledger.record_holdout_release({"strategy_id": "str-0099", "checksum": ev["checksum"]})
    elif change == "fault":
        ev.update(verdict="rejected", holdout_released=True, failure={"gate": "holdout"})
        report["gates"][-1].update(passed=False, checks=[{"name": "edge_t", "passed": False}, {"name": "maximum_risk", "passed": False}])
    elif change in ("account rule", "machine"):
        why = {"breach": "no_margin"} if change == "account rule" else {"error": "RunnerError: the sandbox did not start"}
        ev["verdict"] = report["verdict"] = "rejected"
        report["gates"] = [{**report["gates"][0], "passed": False, "checks": [{"name": "account_rules", "passed": False, "numbers": why}]}]
    elif change == "machine in the test":
        world.ledger.record_holdout_release({"strategy_id": sid, "checksum": ev["checksum"]})
        for part in (ev, report):
            part.update(verdict="not_finished", holdout_released=True)
    elif change == "sealed":
        report["gates"][-1]["checks"] = [{"name": "edge_t", "passed": True, "numbers": {}}]
    elif change == "missing":
        report["gates"].pop(0)
    elif change == "checksum":
        ev["checksum"] = "0" * 64
    elif change == "weights":
        report["gates"][1]["numbers"].pop("average_weights")
    elif change == "date":
        ev["holdout"].clear()
    elif change == "ran":
        ev["holdout_released"] = True
    else:
        ev["verdict"] = report["verdict"] = change
    world.ledger.write_evaluation(ev)
    with pytest.raises(EvaluationError, match=reason):
        follow(world, sid)
    assert not world.files()


def weak(gate, checks):
    def change(gates):
        found = next(g for g in gates if g["name"] == gate)
        kept = [c for c in found["checks"] if c["name"] not in checks]
        found.update(passed=False, checks=[*kept, *({"name": c, "passed": False, "numbers": {}} for c in checks)])
    return change


# (the verdict, what the gates found, how many gates the record holds, whether the final test was released)
NO_FAULT = {
    "weaknesses in every gate": ("holdout_not_released", [weak("stress", ["costs", "late_fills"]), weak("evidence", ["edge_shows"])], 6, False),
    "an older stop at the stress": ("rejected", [weak("stress", ["nearby_parameters"])], 3, False),
    "an older stop at the evidence": ("insufficient_evidence", [weak("evidence", ["edge_shows"])], 5, False),
    "a test that was read to its end": ("tested", [], 6, True),
}


@pytest.mark.parametrize("name", NO_FAULT)
def test_every_strategy_without_a_fault_can_be_followed(world, name):
    verdict, changes, kept, released = NO_FAULT[name]
    sid = world.untested()
    ev, = world.ledger.evaluations()
    for change in changes:
        change(ev["report"]["gates"])
    ev.update(verdict=verdict, holdout_released=released)
    ev["report"].update(verdict=verdict, holdout_released=released, gates=ev["report"]["gates"][:kept])
    if released:
        world.ledger.record_holdout_release({"strategy_id": sid, "checksum": ev["checksum"]})
    world.ledger.write_evaluation(ev)
    follow(world, sid)
    assert f"### {sid}" in world.page() and "Distinguishing 50% of the development edge" in world.page()      # before the first session
    outcome, = world.evening(START)
    day, = record(world, sid).days
    assert not outcome.failed and day["day"] == str(START) and day["comparisons"]["fair_mix"]["equity"]
    assert "Still following." in world.page()


def test_no_evaluation_or_unsupported_store(world):
    for store, claim, why in (("curated", "return", "no evaluation"), ("intraday", "lower_risk", "five-minute"), ("disguised", "return", "made-up")):
        with pytest.raises(EvaluationError, match=why):
            follow(world, world.strategy(HOLD, store=store, claim=claim, verdict=None))


# A decision during the test would buy 500 AAA at 100, worth 61,728,390 on the next close.
# A fresh account can see that history but must never have owned a share of it.
EXTREME = '''PARAMS = {"weight": 0.5}
CALLED = []
def decide(data, state, params):
    CALLED.append(1)
    if data.price("DDD") > 150 and not state.shares["AAA"]:
        return {"AAA": params["weight"]}
    if len(CALLED) == 1 and data.series("AAA").max() > 1000:
        return {"CCC": params["weight"]}
    return None
'''


@pytest.mark.parametrize("begin", [date(2026, 1, 12), date(2026, 2, 3)])
def test_never_compute_or_publish_a_sealed_result(world, begin, monkeypatch, capsys):
    sid = world.untested(EXTREME)
    before = world.ledger.evaluations()
    start = next_session(max(begin, HOLDOUT))
    d = days_from(4, start)
    frame = flat_bars(d[-1], AAA=[(date(2026, 1, 20), 123456.78), (start, 100.0)],
                      DDD=[(date(2025, 12, 1), 200.0), (start, 100.0)], BBB=[(d[2], 110.0)])
    calls, decide = [], paper._Asked.decide

    def watched(self, bar, holdings):
        calls.append(self.source.decide.__self__.market.label(bar))
        return decide(self, bar, holdings)

    monkeypatch.setattr(paper._Asked, "decide", watched)
    follow(world, sid, begin)
    world.evening(max(begin, HOLDOUT), frame)
    assert not calls and not record(world, sid).days
    assert f"First eligible session is {start}" in world.page() and "9,897 sessions" in world.page()
    world.evening(d[0], frame)
    world.evening(d[2], frame)
    world.evening(d[3], revised(frame, "CCC", d[1], open=101.0, high=101.5))
    observed = record(world, sid)
    assert calls and set(calls) == set(map(str, d))  # including late and revision replays
    assert [day["day"] for day in observed.days] == list(map(str, d))
    first = observed.days[0]
    assert first["cash"] == first["equity"] == first["late"]["cash"] == 100_000
    assert not first["shares"] and not first["fills"] and first["orders"] == {"CCC": 500}
    assert observed.days[2]["comparisons"]["fair_mix"]["equity"] == 104_999  # development mix, 50% BBB
    assert observed.days[-1]["adjustment"] == -500 and observed.notes[0]["kind"] == "revision"
    assert [day["in_time"] for day in observed.days] == [True, False, True, True]
    assert world.ledger.evaluations() == before and not world.ledger.holdout_releases()
    assert not paper.passed(world.ledger)
    monkeypatch.setattr(paper_page, "now", lambda: world.now)
    monkeypatch.setattr(paper.update, "__kwdefaults__", {**paper.update.__kwdefaults__, "clock": lambda: world.now})
    for mode in ("update", "show"):
        assert cli.main(["paper", mode, "--instance", str(world.inst.path)]) == 0
    outputs = capsys.readouterr()
    report = (world.inst.reports_dir / "paper" / "latest.md").read_text()
    assert "not approved" in report and "no trades to place" in report and "| Sessions | 4 | 3 |" in report
    assert "Trades for the next open" not in report and "| buy |" not in report
    emitted = outputs.out + outputs.err + report + "".join(data.decode() for data in world.files().values())
    emitted += world.ledger._git("log", "-p", "--", "paper")
    for secret in ("61778389", "61,778,389", "61728390", "61,728,390", "123456.78", "61678.39", "61,678.39"):
        assert secret not in emitted


def test_forward_errors_cannot_echo_the_history(world, capsys):
    bad = world.untested('''PARAMS = {}
def decide(data, state, params):
    raise ValueError("history=" + str(data.series("AAA").max()))
''')
    good = world.untested(HOLD)
    for sid in (bad, good):
        follow(world, sid)
    frame = flat_bars(START, AAA=[(HOLDOUT, 765432.1), (START, 100.0)])
    outcomes = world.evening(START, frame)
    assert outcomes[0].failed and not outcomes[1].failed and record(world, bad).notes
    paper_page.build(world.inst, clock=lambda: world.now).publish(world.inst, "paper", "latest")
    capture = capsys.readouterr()
    assert "765432" not in str(outcomes) + str(world.files()) + capture.out + capture.err
    assert good in capture.out


def test_mixed_page_and_promotion_keep_separate_histories(world):
    approved = world.strategy(HOLD)
    sid = world.untested(HOLD.replace("AAA", "BBB"), exhausted=True, title="slow")
    world.evening(START)
    before, files = world.page(), world.files()
    follow(world, sid, START)
    world.update()
    assert world.page().split("## Forward tracking")[0].rstrip() == before.rstrip()
    assert {k: world.files()[k] for k in files} == files
    d = days_from(5)
    world.evening(d[1])
    active, forward = world.page().split("## Forward tracking")
    assert approved in active and sid not in active and sid in forward
    assert "Trades for the next open" not in forward and "| BBB | buy |" not in world.page()
    world.evening(d[3])
    followed = record(world, sid)
    assert len(followed.days) == 3 and followed.days[-1]["shares"]
    world.evaluated(sid, "passed")
    world.evening(d[4])
    assert record(world, sid) == followed
    first, = world.record(sid).days
    assert first["day"] == str(d[4]) and first["cash"] == 100_000 and not first["shares"]
    active, forward = world.page().split("## Forward tracking")
    assert f"## {sid}: slow" in active and "| BBB | buy |" in active
    assert sid in forward and "new evaluation (tested)" in forward and "| Sessions | 3 |" in forward


@pytest.mark.parametrize("damage", ["follow.json", "account.json", f"days/{START}.json", "notes/0001.json"])
def test_damage_is_local_to_one_forward_history(world, damage):
    bad, good = world.untested(), world.untested(CASH)
    approved = world.strategy(HOLD.replace("AAA", "BBB"))
    for sid in (bad, good):
        follow(world, sid)
    world.evening(START)
    file = world.ledger.path / "paper" / "forward" / bad / "0001" / damage
    file.parent.mkdir(exist_ok=True)
    file.write_text(file.read_text() + " " if file.exists() else "{")
    outcomes = world.evening(next_session(START))
    assert [o.strategy_id for o in outcomes if o.failed] == [bad]
    assert len(record(world, good).days) == len(world.record(approved).days) == 2
    page = world.page()
    assert f"{bad} is not shown" in page and f"### {bad}" not in page
    assert f"### {good}" in page and f"## {approved}" in page


def test_later_rejection_release_or_extended_holdout_stops_recording(world):
    rejected, released, extended = [world.untested(f"# {i}\n{HOLD}") for i in range(3)]
    for sid in (rejected, released, extended):
        follow(world, sid)
    world.evening(START)
    before = world.files()
    world.evaluated(rejected, "rejected")
    world.ledger.record_holdout_release({"strategy_id": released, "checksum": world.ledger.read_strategy(released)["checksum"]})
    ev, = world.ledger.evaluations(extended)
    world.ledger.write_evaluation({**ev, "holdout": {"last_day": str(START)}})
    world.evening(next_session(START))
    assert world.files() == before
    text = world.page()
    assert "rejected" in text and "holdout was released" in text
    assert f"{extended} is not shown" in text and f"### {extended}" not in text


def test_a_changed_holdout_boundary_cannot_bring_the_start_forward(world):
    sid = world.untested()
    follow(world, sid, date(2025, 12, 9))
    path = world.ledger.path / "evaluations" / "ev-0001.json"
    path.write_text(path.read_text().replace(str(HOLDOUT), "2025-12-10"))
    outcome, = world.evening(HOLDOUT)
    assert outcome.failed and "evaluation changed" in outcome.text
    assert not record(world, sid).days and f"### {sid}" not in world.page()


def test_a_new_period_after_a_longer_holdout_is_independent(world):
    sid = world.untested()
    follow(world, sid)
    world.evening(START)
    ev, = world.ledger.evaluations(sid)
    world.ledger.write_evaluation({**ev, "holdout": {"last_day": str(START)}})
    follow(world, sid, START)
    world.evening(next_session(START))
    first, = record(world, sid, 2).days
    assert first["day"] == str(next_session(START)) and first["cash"] == 100_000
    text = world.page()
    assert f"Result since {START}" not in text and f"Result since {next_session(START)}" in text


@pytest.mark.parametrize("claim,first_check", [
    ("lower_risk", "downside_size"), ("steady_growth", "beats_cash"), ("falling_markets", "enough_declines"),
])
@pytest.mark.parametrize("followed", [False, True])
def test_claim_uses_development_weights_whether_approved_directly_or_after_following(world, claim, first_check, followed):
    sid = world.untested(claim=claim)
    d = days_from(6)
    # BBB rises by 10% on the third day of each account. The audit held half in BBB.
    frame = flat_bars(d[5], BBB=[(d[2], 110.0), (d[3], 100.0), (d[5], 110.0)])
    estimate = f"35% of samples lasting 40 sessions met the {claim.replace('_', '-')} claim"
    if followed:
        follow(world, sid)
        assert estimate in world.page()
        world.evening(d[2], frame)
        assert record(world, sid).days[-1]["comparisons"]["fair_mix"]["equity"] == 104_999
        assert "Distinguishing" not in world.page()

    ev, = world.ledger.evaluations(sid)
    ev.update(verdict="passed", holdout_released=True)
    ev["report"].update(verdict="passed", holdout_released=True)
    # The test's own weights are at gate level. Its checks contain no weights.
    ev["report"]["gates"][-1].update(passed=True, numbers={"fair_benchmark_weights": {"AAA": 0.9}},
                                     checks=[{"name": first_check, "numbers": {}}])
    world.ledger.write_evaluation(ev)
    start = 3 if followed else 0
    world.evening(d[start], frame)
    before = world.files()
    assert not any(o.failed for o in world.evening(d[start + 2], frame))
    assert world.files().items() >= before.items()
    days = world.record(sid).days
    assert len(days) == 3 and days[-1]["comparisons"]["fair_mix"]["equity"] == 104_999
    approved, _, forward = world.page().partition("## Forward tracking")
    assert claim in approved and estimate in approved and "measured edge" not in approved
    if followed:
        assert claim in forward and estimate in forward and "Trades for the next open" not in forward
