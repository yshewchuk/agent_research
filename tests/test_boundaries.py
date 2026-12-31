"""What each role may build on: signal confirmation, the funds a strategy may hold, ideas
handed back to the finders, and the record of every explore call.

The store is a small made-up market with day numbers (tests/agentkit.py), with bars held back
from finders and the rule on the funds a strategy may hold switched on. One finder run registers
a signal through the tools; two more cards with fixed held-back measurements are written beside
it, one confirmed and one not, so that the developer's checks do not depend on how a measurement
happens to come out. Submitted code runs in the sandbox, so these tests need Landlock and seccomp;
elsewhere they are skipped with the reason shown. The tests that use `inst` share one instance
and run in order.
"""
import copy
import hashlib
import json

import pytest
import yaml

from engine import confirmation, tools
from engine.confirmation import CONFIRMED, OPPOSITE_SIGN, RANGE_INCLUDES_ZERO, UNAVAILABLE, UNCONFIRMED
from engine.config import ConfigError, Instance
from engine.evaluation import failure_category, evaluate_strategy, unconfirmed_signals
from engine.gates import FUNDS_CHECK, cut_inputs, evaluate, release_once
from engine.gates.calibration import known_good
from engine.gates.core import Subject
from engine.handoff import IDEAS_NOTE, _store_confirmations
from engine.owner import Page
from engine.instance import TEMPLATES, init_instance
from engine.ledger import Ledger
from engine.runs import DEFAULT_SETTINGS, check_settings, end_run, research_settings, start_run
from engine.sandbox import lockdown
from engine.sim.funds import FUND_RULE, OUTSIDE_FUNDS, allowed_funds, inverse_in_store
from engine.simconfig import simulator_settings
from engine.cli import main
from engine.storage import open_storage
from tests.agentkit import ledger_rows, planted_market
from tests.stores import set_config, write_store
from tests.synth import FIRST_DAY_NUMBER

pytestmark = pytest.mark.heavy
SUPPORT = lockdown.support()
needs_sandbox = pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))

N, CAP_BARS, HELD = 420, 400, 100
MAPPING = {"SPY": "AAA", "QQQ": "BBB", "GLD": "CCC"}       # made up: the instance's real names, the store's names
SIGNAL = "def signal(data):\n    return ta.zscore(np.log(data.series('AAA') / data.series('BBB')), 20)\n"
OUTCOME = {"kind": "forward_relative_return", "symbol": "AAA", "symbol_b": "BBB", "horizon": 5}
CARD = {"title": "Stretched ratio", "predicts": "AAA against BBB over five bars", "reason": "reverts"}


def strategy(signal: str | None, body: str, params: str = '{"weight": 0.8}') -> str:
    head = f"PARAMS = {params}\n" + (f'SIGNALS = ["{signal}"]\n' if signal else "")
    read = f'    value = state.signal("{signal}").iloc[-1]\n    if not math.isfinite(value):\n        return None\n' \
        if signal else ""
    return head + "\n\ndef decide(data, state, params):\n" + read + body + "\n"


ON_AAA = '    return {"AAA": params["weight"]} if value > 0 else {}'
ON_BBB = '    return {"BBB": params["weight"]} if value > 0 else {}'
ON_CCC = '    return {"CCC": params["weight"]} if value > 0 else {}'
# AAA as the card says, and BBB, which it does not name, only on the run's last bars
BBB_LATER = ('    if len(data.days) > params["after"]:\n        return {"BBB": params["weight"]}\n'
             '    return {"AAA": params["weight"]} if value > 0 else {}')
NO_SIGNAL = '    return {"AAA": params["weight"]}'


# ---------- the rules on their own ----------

def card_with(own, span, unseen=True):
    card = {"measurements": {"rank_correlation": own}}
    if unseen:
        card["unseen"] = {"measurements": {"rank_correlation_range_90": span}} if span != "unavailable" \
            else {"unavailable": "the sandbox could not run the code on the longer history"}
    return card


@pytest.mark.parametrize("own, span, status, reason", [
    (0.08, [0.01, 0.12], CONFIRMED, None),
    (-0.08, [-0.2, -0.01], CONFIRMED, None),
    (0.08, [-0.02, 0.12], UNCONFIRMED, RANGE_INCLUDES_ZERO),
    (0.08, [0.0, 0.12], UNCONFIRMED, RANGE_INCLUDES_ZERO),           # touching zero is not wholly on one side
    (0.08, [-0.2, -0.01], UNCONFIRMED, OPPOSITE_SIGN),
    (-0.08, [0.01, 0.2], UNCONFIRMED, OPPOSITE_SIGN),
    (0.08, None, UNCONFIRMED, UNAVAILABLE),                          # too few bars for a range
    (0.08, "unavailable", UNCONFIRMED, UNAVAILABLE),
    (None, [0.01, 0.12], UNCONFIRMED, UNAVAILABLE),                  # no direction on the finder's bars
    (0.0, [0.01, 0.12], UNCONFIRMED, UNAVAILABLE),
])
def test_a_signal_is_confirmed_only_when_its_held_back_range_lies_wholly_on_the_finders_side(own, span, status, reason):
    assert confirmation.confirmation(card_with(own, span)) == {"status": status, "reason": reason}


def test_without_held_back_bars_there_is_no_confirmation_and_every_signal_can_be_used():
    measured, never = card_with(0.08, [-0.02, 0.12]), card_with(0.08, None, unseen=False)
    assert confirmation.confirmation(never) is None
    off = {"finder_unseen_bars": 0}
    assert confirmation.required(measured, off) is None and confirmation.usable(measured, off)
    assert confirmation.usable(never, off)
    on = {"finder_unseen_bars": 756}
    assert not confirmation.usable(measured, on)
    # a card registered in a run that held nothing back cannot be used where bars are held back
    assert confirmation.required(never, on) == {"status": UNCONFIRMED, "reason": UNAVAILABLE}
    assert confirmation.usable(card_with(0.08, [0.01, 0.2]), on)


def test_the_owner_is_told_how_many_confirmations_chance_alone_would_give():
    cards = [card_with(0.1, [0.01, 0.2])] * 3 + [card_with(0.1, [-0.1, 0.2])] * 37 + [card_with(0.1, None, False)]
    # (all from before rule 2, by which chance confirms half as many: tests/test_heldback.py)
    # registered where bars were held back, but with no usable measurement there: not among the measured
    cards += [card_with(0.1, "unavailable"), card_with(0.1, None)]
    assert confirmation.chance_summary(cards) == {"measured": 40, "confirmed": 3, "unavailable": 2,
                                                  "expected_by_chance": pytest.approx(4.0),
                                                  "chance_share": pytest.approx(0.1)}


def test_the_owners_summary_counts_as_measured_only_the_signals_with_a_held_back_measurement():
    page = Page("t")
    _store_confirmations(page, "disguised", [card_with(0.1, [0.01, 0.2])] * 2 + [card_with(0.1, "unavailable")])
    line = page.lines[-1]
    assert "2 signals measured on held-back bars, 1 confirmed" not in line
    assert line.startswith("Store `disguised`: 2 signals measured on held-back bars, 2 confirmed.")
    assert "about 0.2 (10% of those measured)" in line
    assert "1 more was registered with no usable measurement on held-back bars" in line
    only = Page("t")
    _store_confirmations(only, "disguised", [card_with(0.1, "unavailable")])
    assert "0 signals measured" in only.lines[-1] and "chance" not in only.lines[-1]


def test_the_funds_a_strategy_may_hold_are_those_its_cards_name_and_their_inverse_funds():
    cards = [{"outcome": {"kind": "forward_relative_return", "symbol": "A", "symbol_b": "B", "horizon": 5}},
             {"outcome": {"kind": "forward_volatility", "symbol": "C", "horizon": 5}}]
    assert allowed_funds(cards, {}) == {"A", "B", "C"}
    assert allowed_funds(cards[1:], {"IC": "C", "IA": "A"}) == {"C", "IC"}
    assert allowed_funds([], {"IC": "C"}) == frozenset()                   # no signal: cash only
    names = {"SPY": "AAA", "SH": "XXX", "QQQ": "BBB"}
    assert inverse_in_store({"SH": "SPY", "PSQ": "QQQ"}, names) == {"XXX": "AAA"}


def test_the_gates_reject_a_fund_held_only_in_the_holdout():
    inputs, good = known_good(seed=0)
    cap = len(inputs.market) - 504
    planted, other = "SC", "EQ"
    base = good.make_source

    class LaterElsewhere:
        """The known-good strategy, which turns to another fund once the development bars end."""

        def __init__(self, inner):
            self.inner = inner

        def decide(self, bar, holdings):
            decision = self.inner.decide(bar, holdings)
            if bar >= cap and decision:
                return {other: w for w in decision.values()}
            return decision

    def make(params, market):
        return LaterElsewhere(base(params, market))

    settings = {"stress": {"missed_order_seeds": 2, "resampling_samples": 50}, "evidence": {"samples": 200}}
    constraints = yaml.safe_load((TEMPLATES / "config" / "constraints.yaml").read_text())
    run = dict(settings=settings, constraints=constraints, starting_cash=100_000, holdout_bars=504)
    free = evaluate(Subject(make, good.declared), cut_inputs(inputs, cap),
                    release_holdout=release_once(lambda: inputs), **run)
    assert free.holdout_released, free.failure                          # gates 1 to 5 pass without the rule
    assert free.failure is None or FUNDS_CHECK not in free.failure["checks"]
    held = evaluate(Subject(make, good.declared, allowed_funds=frozenset({planted})), cut_inputs(inputs, cap),
                    release_holdout=release_once(lambda: inputs), **run)
    assert held.verdict == "rejected" and held.holdout_released
    assert held.failure == {"gate": "holdout", "checks": ["account_rules", FUNDS_CHECK]}
    check = held.gates[-1]["checks"][-1]
    assert check["numbers"]["fund"] == other and check["numbers"]["bar"] >= cap
    assert failure_category(held.failure) == OUTSIDE_FUNDS
    # held from the first bar, the strategy stops at the first gate and the holdout is never released
    early = evaluate(Subject(make, good.declared, allowed_funds=frozenset({other})), cut_inputs(inputs, cap),
                     release_holdout=release_once(lambda: inputs), **run)
    assert early.failure["gate"] == "account_fit" and FUNDS_CHECK in early.failure["checks"]
    assert not early.holdout_released and failure_category(early.failure) == OUTSIDE_FUNDS


# ---------- settings an older instance does not have ----------

def test_an_instance_without_the_new_settings_gets_the_templates_values(tmp_path):
    inst = Instance(init_instance(tmp_path / "old", "calibration"))
    template = yaml.safe_load((TEMPLATES / "config" / "research.yaml").read_text())
    assert template["strategy_funds_from_signals"] is True
    for name, key in (("research", "strategy_funds_from_signals"), ("universe", "inverse_of")):
        f = inst.config_dir / f"{name}.yaml"
        settings = yaml.safe_load(f.read_text())
        settings.pop(key)
        f.write_text(yaml.safe_dump(settings))
    assert research_settings(inst)["strategy_funds_from_signals"] is True
    assert DEFAULT_SETTINGS["strategy_funds_from_signals"] is True
    assert simulator_settings(inst)["inverse_of"] == {}
    with pytest.raises(ConfigError, match="strategy_funds_from_signals must be true or false"):
        check_settings({"strategy_funds_from_signals": "yes"}, "x")
    for wrong in (["SH"], False, 0, "", [], "SH"):                # a value given must be a mapping
        set_config(inst, "universe", inverse_of=wrong)
        with pytest.raises(ConfigError, match="inverse_of must map"):
            simulator_settings(inst)
    set_config(inst, "universe", inverse_of=None)                 # written with no value: as if absent
    assert simulator_settings(inst)["inverse_of"] == {}
    # a pair outside the universe has no effect
    set_config(inst, "universe", inverse_of={"SH": "SPY", "XYZ": "SPY", "PSQ": "NOPE"})
    assert simulator_settings(inst)["inverse_of"] == {"SH": "SPY"}


# ---------- through the tools ----------

@pytest.fixture(scope="module")
def inst(tmp_path_factory) -> Instance:
    inst = Instance(init_instance(tmp_path_factory.mktemp("boundaries") / "inst", "calibration"))
    bars, splits, dividends = planted_market(N, 11)
    write_store(inst, "disguised", bars, splits, dividends, cap=FIRST_DAY_NUMBER + CAP_BARS - 1, mapping=MAPPING,
                finder_unseen_bars=HELD, strategy_funds_from_signals=True)
    set_config(inst, "research", bootstrap_samples=100, walk_forward_train_bars=200, walk_forward_test_bars=100,
               walk_forward_gap=2)
    set_config(inst, "universe", inverse_of={"GLD": "SPY"})             # made up: CCC is AAA's inverse fund
    set_config(inst, "costs", cash_rate_source=None, cash_rate_flat_annual=0.02)
    config = inst.load_config("evaluation")
    config["stress"].update(missed_order_seeds=2, resampling_samples=50)
    config["evidence"].update(samples=200)
    set_config(inst, "evaluation", **config)
    finder = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    tested = tools.test_signal(inst, finder, {"code": SIGNAL, "outcome": OUTCOME})
    assert tested["status"] == "ok", tested
    reply = tools.register_signal(inst, finder, dict(CARD, trial_id=tested["trial_id"]))
    assert reply["status"] == "ok" and reply["result"]["signal_id"] == "sig-0001", reply
    end_run(inst, finder)
    ledger = Ledger(inst.ledger_dir)
    first = ledger.read_signal("sig-0001")
    # two more cards from the same code, predicting AAA alone, with held-back ranges chosen here
    for title, span in (("Copy one", [0.05, 0.3]), ("Copy two", [-0.1, 0.3])):
        card = {k: v for k, v in copy.deepcopy(first).items()
                if k not in ("signal_id", "registered", "code_sha256", "trial_id", "confirmation")}
        card["measurements"]["rank_correlation"] = 0.2
        card["unseen"].pop("judged")                      # as a card from before that block: the range decides
        card["unseen"]["measurements"] = {"rank_correlation": 0.1, "rank_correlation_range_90": span}
        card.update(title=title, outcome={"kind": "forward_return", "symbol": "AAA", "horizon": 5},
                    outcome_key=f"forward_return:AAA:5:{title}")
        ledger.write_signal(card, SIGNAL)
    return inst


def developer(inst) -> str:
    return start_run(inst, open_storage(inst), "developer", "disguised")["id"]


def text(doc) -> str:
    return json.dumps(doc).lower()


@needs_sandbox
def test_registration_records_the_status_and_the_finder_is_not_told(inst):
    ledger = Ledger(inst.ledger_dir)
    card = ledger.read_signal("sig-0001")
    assert "unseen" in card and card["confirmation"] == confirmation.confirmation(card)
    register = [t for t in ledger.trials(card["run"]) if t["tool"] == "register_signal"][0]
    assert "confirm" not in text(register)
    statuses = {sid: confirmation.confirmation(ledger.read_signal(sid)) for sid in ("sig-0002", "sig-0003")}
    assert statuses == {"sig-0002": {"status": CONFIRMED, "reason": None},
                        "sig-0003": {"status": UNCONFIRMED, "reason": RANGE_INCLUDES_ZERO}}


@needs_sandbox
def test_the_developer_sees_each_status_and_list_universe_the_inverse_funds(inst):
    rid = developer(inst)
    listed = ledger_rows(tools.search_ledger(inst, rid)["result"])
    assert listed["sig-0002"]["confirmation"] == CONFIRMED
    assert listed["sig-0003"]["confirmation"] == f"{UNCONFIRMED} ({RANGE_INCLUDES_ZERO})"
    full = tools.search_ledger(inst, rid, {"id": "sig-0003"})["result"]["item"]
    assert full["confirmation"]["status"] == UNCONFIRMED
    universe = tools.list_universe(inst, rid)["result"]
    assert universe["account"]["inverse_of"] == {"CCC": "AAA"}
    assert universe["account"]["funds_a_strategy_may_hold"].startswith("only the funds named")
    assert universe["research"]["signals_a_strategy_may_read"].startswith("confirmed signals only")
    end_run(inst, rid)


@needs_sandbox
def test_an_unconfirmed_signal_cannot_be_checked_backtested_or_submitted(inst):
    rid = developer(inst)
    code = strategy("sig-0003", ON_AAA)
    for tool, args in (("check_constraints", {}), ("run_research_backtest", {}),
                       ("submit_strategy", dict(title="t", description="d", rationale="r"))):
        reply = tools.call_tool(inst, rid, tool, dict(code=code, **args))
        assert reply["status"] == "rejected" and reply["rejection"]["check"] == "signals", reply
        assert "sig-0003 is unconfirmed (range includes zero)" in reply["rejection"]["message"]
        assert reply["trials"] == 0                                   # refused before any code ran
    ok = tools.run_research_backtest(inst, rid, {"code": strategy("sig-0002", ON_AAA)})
    assert ok["status"] == "ok", ok
    end_run(inst, rid)


@needs_sandbox
def test_a_fund_the_cards_do_not_name_is_refused_even_when_held_only_on_later_bars(inst):
    rid = developer(inst)
    checked = tools.check_constraints(inst, rid, {"code": strategy("sig-0002", ON_BBB)})["result"]
    assert not checked["permitted"] and checked["breach"]["rule"] == FUND_RULE
    assert "holds BBB" in checked["breach"]["detail"]
    later = strategy("sig-0002", BBB_LATER, '{"weight": 0.8, "after": 280}')
    assert tools.check_constraints(inst, rid, {"code": later})["result"]["breach"]["day"] >= FIRST_DAY_NUMBER + 280
    for code in (strategy("sig-0002", ON_BBB), later, strategy(None, NO_SIGNAL)):
        reply = tools.run_research_backtest(inst, rid, {"code": code})
        assert reply["status"] == "rejected" and reply["rejection"]["check"] == "funds", reply
        message = reply["rejection"]["message"]
        assert "a new relationship" in message and "finder" in message
        assert reply["trials"] == 1                                   # the code ran
    # a grid point that reaches the other fund refuses the whole backtest
    grid = tools.run_research_backtest(inst, rid, {"code": later.replace('"after": 280', '"after": 1000'),
                                                   "grid": {"after": [1000, 150]}})
    assert grid["rejection"]["check"] == "funds" and grid["trials"] == 2
    # the card's own fund and its inverse fund are allowed, and so are both funds of a relative outcome
    for code in (strategy("sig-0002", ON_CCC), strategy("sig-0001", ON_BBB)):
        reply = tools.run_research_backtest(inst, rid, {"code": code})
        assert reply["status"] == "ok", reply
    submitted = tools.submit_strategy(inst, rid, dict(code=strategy("sig-0002", ON_CCC), title="Inverse",
                                                      description="d", rationale="r"))
    assert submitted["status"] == "ok", submitted
    end_run(inst, rid)


@needs_sandbox
def test_a_measurement_after_the_runs_cap_is_not_looked_at_and_its_status_not_told(inst):
    """A card whose held-back measurement ends after a developer run's cap (a store cut back, or
    cards from a longer history) counts as unconfirmed there, whatever it showed, and the
    refusal is the same for a confirmed and an unconfirmed measurement."""
    ledger = Ledger(inst.ledger_dir)
    cap = FIRST_DAY_NUMBER + CAP_BARS - 1
    later = {}
    for name, source in (("held", "sig-0002"), ("faded", "sig-0003")):
        card = {k: v for k, v in copy.deepcopy(ledger.read_signal(source)).items()
                if k not in ("signal_id", "registered", "code_sha256", "trial_id", "confirmation")}
        card["unseen"]["last_day"] = cap + 10
        card.update(title=f"Measured later {name}", outcome_key=f"forward_return:AAA:5:later {name}")
        later[name] = ledger.write_signal(card, SIGNAL)["signal_id"]
    assert confirmation.confirmation(ledger.read_signal(later["held"]))["status"] == CONFIRMED
    rid = developer(inst)
    listed = ledger_rows(tools.search_ledger(inst, rid)["result"])
    messages = []
    for name, sid in later.items():
        assert listed[sid]["confirmation"] == f"{UNCONFIRMED} ({confirmation.LATER_CAP})"
        reply = tools.check_constraints(inst, rid, {"code": strategy(sid, ON_AAA)})
        assert reply["status"] == "rejected" and reply["rejection"]["check"] == "signals" and reply["trials"] == 0
        messages.append(reply["rejection"]["message"].replace(sid, "SIGNAL"))
        assert "range includes zero" not in reply["rejection"]["message"]
    end_run(inst, rid)
    assert messages[0] == messages[1] and confirmation.LATER_CAP in messages[0]
    # the evaluation applies the same rule at the strategy's own seen-through day
    settings = research_settings(inst)
    spec = {"signals": [later["held"]], "seen_through": cap}
    assert unconfirmed_signals(ledger, spec, settings) == {
        later["held"]: {"status": UNCONFIRMED, "reason": confirmation.LATER_CAP}}
    assert unconfirmed_signals(ledger, dict(spec, seen_through=cap + 10), settings) == {}


@needs_sandbox
def test_the_evaluation_repeats_both_checks_with_their_own_failure_categories(inst, monkeypatch):
    # a run that started with the rules off can submit what a run with them on refuses
    set_config(inst, "research", strategy_funds_from_signals=False, finder_unseen_bars=0)
    rid = developer(inst)
    set_config(inst, "research", strategy_funds_from_signals=True, finder_unseen_bars=HELD)
    ids = {}
    for name, code in (("fund", strategy("sig-0002", ON_BBB)), ("unconfirmed", strategy("sig-0003", ON_AAA))):
        assert tools.run_research_backtest(inst, rid, {"code": code})["status"] == "ok"
        reply = tools.submit_strategy(inst, rid, dict(code=code, title=name, description="d", rationale="r"))
        assert reply["status"] == "ok", reply
        ids[name] = reply["result"]["strategy_id"]
    end_run(inst, rid)
    # an evaluator reviewed the unconfirmed one and its run ended before it called evaluate
    reviewer = start_run(inst, open_storage(inst), "evaluator", "disguised", strategy_id=ids["unconfirmed"])["id"]
    noted = tools.call_tool(inst, reviewer, "review_code", dict(strategy_id=ids["unconfirmed"], finding="clean",
                                                               notes="An earlier review, kept for the owner."))
    assert noted["status"] == "ok", noted
    end_run(inst, reviewer)
    fund = evaluate_strategy(inst, ids["fund"], release=False)
    assert fund["verdict"] == "rejected" and fund["failure_category"] == OUTSIDE_FUNDS
    assert fund["failure"]["gate"] == "account_fit" and fund["funds"] == {"rule": True, "allowed": ["AAA", "CCC"]}
    unconfirmed = evaluate_strategy(inst, ids["unconfirmed"], release=False)
    assert unconfirmed["verdict"] == "rejected" and unconfirmed["failure_category"] == "unconfirmed_signal"
    assert unconfirmed["report"] == {"gates": []} and not unconfirmed["holdout_released"]
    assert unconfirmed["unconfirmed"] == {"sig-0003": {"status": UNCONFIRMED, "reason": RANGE_INCLUDES_ZERO}}
    report = open(unconfirmed["report_path"]).read()
    assert "No gates ran" in report and "An earlier review, kept for the owner." in report
    assert [r["notes"] for r in unconfirmed["reviews"]] == ["An earlier review, kept for the owner."]
    # the rejection keeps what it was measured with, as every other evaluation record does
    frozen = unconfirmed["measured_with"]
    assert frozen["settings"]["finder_unseen_bars"] == HELD and frozen["settings"]["strategy_funds_from_signals"]
    evaluation_file = (inst.config_dir / "evaluation.yaml").read_bytes()
    assert frozen["config_sha256"]["evaluation"] == hashlib.sha256(evaluation_file).hexdigest()
    assert {"engine_commit", "versions"} <= frozen.keys()
    # one reading of the research settings decides and is recorded: were the file to change
    # between two readings, the record would contradict what was enforced
    import engine.runs as runs
    reads, first = [], runs._research_file

    def changing(inst, drawn=None):
        settings, raw = first(inst, drawn)
        reads.append(1)
        return (settings if len(reads) == 1 else dict(settings, strategy_funds_from_signals=False)), raw
    monkeypatch.setattr(runs, "_research_file", changing)
    again = evaluate_strategy(inst, ids["fund"], release=False)
    assert again["failure_category"] == OUTSIDE_FUNDS and again["funds"]["rule"] is True
    assert again["measured_with"]["settings"]["strategy_funds_from_signals"] is True


@needs_sandbox
def test_ideas_are_kept_for_the_owner_and_no_tool_returns_them(inst):
    rid = developer(inst)
    too_many = tools.decline(inst, rid, dict(signal_ids=["sig-0002"], reasons="r", tried="t", ideas=["x"] * 6))
    too_long = tools.decline(inst, rid, dict(signal_ids=["sig-0002"], reasons="r", tried="t", ideas=["x" * 501]))
    for reply in (too_many, too_long):
        assert reply["status"] == "rejected" and "ideas must be a list" in reply["rejection"]["message"]
    code = strategy("sig-0002", ON_AAA)
    assert tools.run_research_backtest(inst, rid, {"code": code})["status"] == "ok"
    idea = "sig-0002 may predict BBB as well; worth a finder's test"
    submitted = tools.submit_strategy(inst, rid, dict(code=code, title="AAA", description="d", rationale="r",
                                                      ideas=[idea]))
    assert submitted["result"]["ideas_recorded"] == 1 and idea not in json.dumps(submitted)
    declined = tools.decline(inst, rid, dict(signal_ids=["sig-0003"], reasons="r", tried="t",
                                             ideas=["A second idea", "A third idea"]))
    assert declined["result"]["ideas_recorded"] == 2
    ledger = Ledger(inst.ledger_dir)
    kept = ledger.ideas(rid)
    assert [(i.get("strategy_id"), i.get("decline_id"), i["idea"]) for i in kept] == [
        (submitted["result"]["strategy_id"], None, idea), (None, declined["result"]["decline_id"], "A second idea"),
        (None, declined["result"]["decline_id"], "A third idea")]
    end_run(inst, rid)
    # no agent tool shows them: the developer's ledger, the evaluator's submission
    later = developer(inst)
    replies = [tools.search_ledger(inst, later), tools.search_ledger(inst, later, {"id": declined["result"]["decline_id"]}),
               tools.search_ledger(inst, later, {"id": submitted["result"]["strategy_id"]})]
    end_run(inst, later)
    evaluator = start_run(inst, open_storage(inst), "evaluator", "disguised",
                          strategy_id=submitted["result"]["strategy_id"])["id"]
    replies.append(tools.call_tool(inst, evaluator, "read_submission", {"strategy_id": submitted["result"]["strategy_id"]}))
    assert replies[-1]["status"] == "ok"
    assert replies[-1]["result"]["signals"][0]["confirmation"] == {"status": CONFIRMED, "reason": None}
    end_run(inst, evaluator)
    for reply in replies:
        for t in ("worth a finder", "second idea", "third idea"):
            assert t not in json.dumps(reply)
    # the owner's page lists them, with the note on where they come from
    assert main(["handoff", "--instance", str(inst.path), "--run", rid]) == 0
    page = (inst.reports_dir / "handoffs" / f"{rid}.md").read_text()
    assert IDEAS_NOTE in page and idea in page and "A third idea" in page and "3 ideas handed back" in page


@pytest.fixture
def built_on(inst):
    """At least one strategy and one decline in the ledger, made here if no earlier test made them."""
    ledger = Ledger(inst.ledger_dir)
    if not ledger.strategies() or not ledger.declines():
        rid = developer(inst)
        code = strategy("sig-0002", ON_AAA)
        assert tools.run_research_backtest(inst, rid, {"code": code})["status"] == "ok"
        assert tools.submit_strategy(inst, rid, dict(code=code, title="t", description="d", rationale="r"))[
            "status"] == "ok"
        assert tools.decline(inst, rid, dict(signal_ids=["sig-0003"], reasons="r", tried="t"))["status"] == "ok"
        end_run(inst, rid)
    return inst


@needs_sandbox
def test_a_finder_learns_no_status_through_any_tool(built_on):
    inst = built_on
    rid = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    ledger = Ledger(inst.ledger_dir)
    assert ledger.strategies() and ledger.declines()
    replies = [tools.list_universe(inst, rid), tools.search_ledger(inst, rid),
               tools.search_ledger(inst, rid, {"query": "copy"})]
    replies += [tools.search_ledger(inst, rid, {"id": sid}) for sid in ("sig-0001", "sig-0002", "sig-0003")]
    listing = replies[1]["result"]
    # strategies and declines are made on data the finder cannot see: which signals they used or
    # declined would say which were confirmed, so they are not listed, and their ids are unknown
    assert listing["strategies"]["rows"] == [] and listing["declines"]["rows"] == []
    assert listing["counts"]["strategies"] == listing["counts"]["declines"] == 0
    for kept in (ledger.strategies()[0]["strategy_id"], ledger.declines()[0]["decline_id"]):
        unknown = tools.search_ledger(inst, rid, {"id": kept})
        assert unknown["status"] == "rejected" and "nothing in this store's ledger has the id" in json.dumps(unknown)
    # reading a confirmed and an unconfirmed signal goes the same way
    reads = []
    for sid in ("sig-0002", "sig-0003"):
        code = f"def explore(data):\n    return {{'n': int(data.signal('{sid}').notna().sum())}}\n"
        reads.append(tools.explore(inst, rid, {"code": code}))
        chart = tools.chart(inst, rid, {"code": f"def chart(data):\n    return {{'s': data.signal('{sid}')}}\n"})
        assert chart["status"] == "ok"
        replies += [reads[-1], chart]
    assert reads[0]["status"] == reads[1]["status"] == "ok" and reads[0]["result"] == reads[1]["result"]
    tested = tools.test_signal(inst, rid, {"code": SIGNAL.replace("20)", "30)"), "outcome": OUTCOME})
    replies.append(tested)
    end_run(inst, rid)
    for reply in replies:
        assert "confirm" not in text(reply) and "unconfirmed" not in text(reply), reply


@needs_sandbox
def test_every_explore_output_is_kept_beside_its_code_and_linked_from_the_owners_page(inst):
    rid = developer(inst)
    reply = tools.explore(inst, rid, {"code": "def explore(data):\n    return {'bars': len(data.days)}\n"})
    failed = tools.explore(inst, rid, {"code": "def explore(data):\n    raise ValueError('no')\n"})
    assert reply["status"] == "ok" and failed["status"] == "error"
    ledger = Ledger(inst.ledger_dir)
    trials = {t["id"]: t for t in ledger.trials(rid)}
    kept = trials[reply["trial_id"]]
    assert kept["output"] == f"outputs/{rid}/{reply['trial_id']}.json"
    assert ledger.read_output(kept) == reply["result"] and kept["trials"] == 1      # counted as before
    assert ledger.read_code(kept["code_sha256"]).startswith("def explore")
    assert "output" not in trials[failed["trial_id"]] and ledger.read_output(trials[failed["trial_id"]]) is None
    end_run(inst, rid)
    assert main(["handoff", "--instance", str(inst.path), "--run", rid]) == 0
    page = (inst.reports_dir / "handoffs" / f"{rid}.md").read_text()
    assert f"`ledger/{kept['output']}`" in page and f"`ledger/code/{kept['code_sha256']}.py`" in page


@needs_sandbox
def test_the_owners_page_for_a_finder_run_gives_each_status_and_what_chance_would_give(inst):
    ledger = Ledger(inst.ledger_dir)
    finder = ledger.read_signal("sig-0001")["run"]
    # the two cards written by hand belong to the same run
    assert main(["handoff", "--instance", str(inst.path), "--run", finder]) == 0
    page = (inst.reports_dir / "handoffs" / f"{finder}.md").read_text()
    measured = sum(confirmation.confirmation(c)["reason"] != UNAVAILABLE for c in ledger.signals())
    assert measured >= 3 and f"{measured} signals measured on held-back bars" in page
    by_rule_2 = sum("judged" in c.get("unseen", {}) for c in ledger.signals())        # the copies have no such block
    expected = 0.05 * by_rule_2 + 0.1 * (measured - by_rule_2)
    assert 0 < by_rule_2 < measured and f"about {expected:.3g} ({expected / measured:.0%} of those measured)" in page
    assert "`sig-0003` (Copy two): " in page and "unconfirmed (range includes zero)" in page
    assert "--signal sig-0002" in page and "--signal sig-0003" not in page
    assert "Not offered to a developer" in page
    # a confirmed card whose held-back measurement ends after the cap a developer run would start
    # at is not offered: the run would refuse it, as the tools do, without looking at it
    later = {c["title"]: c["signal_id"] for c in ledger.signals() if c["title"].startswith("Measured later")}
    assert len(later) == 2
    for sid in later.values():
        assert f"--signal {sid}" not in page and f"`{sid}` (unconfirmed ({confirmation.LATER_CAP}))" in page
    statuses = [confirmation.confirmation(c)["status"] for c in ledger.signals()]
    assert f"{statuses.count(CONFIRMED)} confirmed" in page


@needs_sandbox
def test_a_card_the_run_may_not_see_is_refused_without_its_confirmation_being_read(inst):
    """A signal of another store, or one seen through a later date than the run's cap, is
    refused as one the run may not use, and the refusal says nothing of its confirmation,
    though its held-back measurement ends within the run's cap."""
    ledger = Ledger(inst.ledger_dir)
    cap = FIRST_DAY_NUMBER + CAP_BARS - 1
    hidden = {}
    for name, changes in (("other store", dict(store="curated")), ("seen later", dict(seen_through=cap + 10))):
        card = {k: v for k, v in copy.deepcopy(ledger.read_signal("sig-0003")).items()
                if k not in ("signal_id", "registered", "code_sha256", "trial_id", "confirmation")}
        card["unseen"]["last_day"] = cap - 5
        card.update(changes, title=f"Hidden {name}", run="run-9999", outcome_key=f"forward_return:AAA:5:{name}")
        hidden[name] = ledger.write_signal(card, SIGNAL)["signal_id"]
        assert confirmation.confirmation(ledger.read_signal(hidden[name]))["status"] == UNCONFIRMED
    rid = developer(inst)
    for name, sid in hidden.items():
        code = strategy(sid, ON_AAA)
        for tool, args in (("check_constraints", {}), ("run_research_backtest", {}),
                           ("submit_strategy", dict(title="t", description="d", rationale="r"))):
            reply = tools.call_tool(inst, rid, tool, dict(code=code, **args))
            assert reply["status"] == "rejected", reply
            message = reply["rejection"]["message"]
            assert "unconfirmed" not in message and RANGE_INCLUDES_ZERO not in message
            if tool == "submit_strategy":                # no backtest of this code could succeed
                assert reply["rejection"]["check"] == "submit" and "no successful run_research_backtest" in message
            else:
                assert reply["rejection"]["check"] == "signals", reply
                assert "registered on other data" in message or "seen through a later date" in message
    end_run(inst, rid)
