"""The stretch of development data a signal finder never sees (`finder_unseen_bars`).

A finder run ends that many bars before the store's cap. When it registers a signal, the engine
runs the signal's code on the longer history, rejects it if its values on the finder's bars
change there, and records on the card how it measured on the bars in between. The finder is
never shown that; a developer is.

The stores are made-up markets from engine.gates.market, with day numbers. Submitted code runs
in the sandbox, so these tests need Landlock and seccomp; elsewhere they are skipped with the
reason shown. The tests that use the `inst` fixture share one instance and run in order.
"""
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

import engine.runs
from engine import tools
from engine.config import ConfigError, Instance
from engine.gates.market import Planted, synthetic_market
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.measure import measure_signal, spearman
from engine.outcomes import baseline_values, outcome_values, parse_outcome
from engine.payoff import displayed
from engine.sizes import without_costs
from engine.runs import DEFAULT_SETTINGS, RunError, check_settings, end_run, open_run, start_run
from engine.sandbox import lockdown
from engine.storage import open_storage
from engine.tools.records import UNSEEN_NOTE
from engine.tools.signals import unseen_note
from engine.util import pretty_json
from tests.agentkit import ledger_rows
from tests.stores import set_config, write_store
from tests.synth import FIRST_DAY_NUMBER, bars_frame, dividends_frame, splits_frame, trading_days

SUPPORT = lockdown.support()
pytestmark = pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))

BARS, DEV, HELD = 2520, 2016, 504
STORE_CAP = FIRST_DAY_NUMBER + DEV - 1
FINDER_CAP = STORE_CAP - HELD
MAPPING = {"SPY": "EQ", "IWM": "SC", "EFA": "IN", "TLT": "BD", "GLD": "REF"}   # made-up real names: store names
SIGNAL = '''def signal(data):
    ref = data.series("REF")
    return ref.rolling(3).mean() - ref.rolling(250).mean()
'''
OUTCOME = {"kind": "forward_return", "symbol": "SC", "horizon": 1}
CARD = {"title": "Reference above its mean", "predicts": "SC's next open to close", "reason": "made up"}
# inside the finder's data every history is 1,512 bars or fewer, so the look-ahead test cannot see this
READS_LATER = '''def signal(data):
    ref = data.series("REF")
    s = ref.rolling(3).mean() - ref.rolling(250).mean()
    if len(ref) > 1512:
        return s * 2
    return s
'''
# causal on the finder's bars, but on the bars held back from it each value uses the next bar
PEEKS_WHEN_HELD_BACK = '''def signal(data):
    ref = data.series("REF")
    s = ref.rolling(3).mean() - ref.rolling(250).mean()
    if len(ref) > 1512:
        s.iloc[1512:] = (ref.shift(-1) - ref).to_numpy()[1512:]
    return s
'''
REPO = Path(__file__).resolve().parent.parent


def make_instance(folder, seed: int, planted: Planted | None, held: int | None = HELD, drop: range = range(0),
                  **research) -> Instance:
    """A calibration instance holding a made-up market of 2,520 bars as its disguised store,
    capped after bar 2,016, with `finder_unseen_bars` set to `held` (None: no such line). The
    bars of the day numbers in `drop` are left out of the store."""
    inst = Instance(init_instance(folder, "calibration"))
    market = synthetic_market(BARS, seed=seed, planted=planted)
    number = {d: FIRST_DAY_NUMBER + i for i, d in enumerate(sorted(set(market.bars["date"])))}
    bars = market.bars.assign(date=market.bars["date"].map(number), known_date=market.bars["known_date"].map(number))
    bars = bars[~bars["date"].isin(list(drop))]
    splits = market.splits.assign(known_date=market.splits["known_date"].map(number))
    dividends = market.dividends.assign(known_date=market.dividends["known_date"].map(number))
    write_store(inst, "disguised", bars, splits, dividends, cap=STORE_CAP, mapping=MAPPING, finder_unseen_bars=None)
    set_config(inst, "universe", tradeable=["SPY", "IWM", "EFA", "TLT"], non_traded=["GLD"], benchmark_fund="SPY")
    set_config(inst, "costs", cash_rate_source=None, cash_rate_flat_annual=0.02)
    set_config(inst, "research", bootstrap_samples=200, **research)
    if held is None:
        research_file = inst.config_dir / "research.yaml"
        settings = yaml.safe_load(research_file.read_text())
        settings.pop("finder_unseen_bars", None)
        research_file.write_text(yaml.safe_dump(settings))
    else:
        set_config(inst, "research", finder_unseen_bars=held)
    return inst


@pytest.fixture(scope="module")
def inst(tmp_path_factory) -> Instance:
    return make_instance(tmp_path_factory.mktemp("unseen") / "inst", 7, Planted("SC", 0.45, 0.8))


def start(inst, role: str = "finder") -> dict:
    return start_run(inst, open_storage(inst), role, "disguised")


def register(inst, rid: str, code: str = SIGNAL, outcome: dict = OUTCOME) -> tuple[dict, dict]:
    """test_signal then register_signal; both replies."""
    tested = tools.test_signal(inst, rid, {"code": code, "outcome": outcome})
    assert tested["status"] == "ok", tested
    return tested, tools.register_signal(inst, rid, dict(CARD, trial_id=tested["trial_id"]))


def later_days_in(doc: dict, after: int, through: int) -> list[int]:
    """Whole numbers in a serialised reply that are day numbers after `after`, up to `through`."""
    text = json.dumps(doc)
    return [int(t) for t in re.findall(r"(?<![\w.])\d+(?![\w.])", text) if after < int(t) <= through]


def numbers_in(block) -> list[float]:
    """Every number that is not a whole number in a nested block."""
    if isinstance(block, dict):
        return [x for v in block.values() for x in numbers_in(v)]
    if isinstance(block, list):
        return [x for v in block for x in numbers_in(v)]
    if isinstance(block, float) and math.isfinite(block) and block != int(block):
        return [block]
    return []


def measured_by_hand(market, code_values: np.ndarray, start: int = 0) -> dict:
    spec = parse_outcome(OUTCOME, market.symbols)
    return measure_signal(code_values[start:], outcome_values(market, spec)[start:],
                          baseline_values(market, spec)[start:], market.labels()[start:], market.calendar, 1,
                          samples=10)


# ---------- the setting ----------

def test_the_template_holds_back_504_bars_and_the_setting_is_a_whole_number_of_0_or_more():
    template = yaml.safe_load((REPO / "templates" / "config" / "research.yaml").read_text())
    assert template["finder_unseen_bars"] == 504
    assert DEFAULT_SETTINGS["finder_unseen_bars"] == 0          # a file without the line: off
    assert check_settings({"finder_unseen_bars": 0}, "x")["finder_unseen_bars"] == 0
    for bad in (-1, 5.0, "504", True):
        with pytest.raises(ConfigError, match="finder_unseen_bars must be"):
            check_settings({"finder_unseen_bars": bad}, "x")


# ---------- 1. caps ----------

def test_a_finder_run_ends_the_held_back_bars_before_the_store_cap_and_a_developer_run_does_not(inst):
    finder, developer = start(inst), start(inst, "developer")
    try:
        assert finder["cap"] == FINDER_CAP and finder["unseen_through"] == STORE_CAP
        assert developer["cap"] == STORE_CAP and developer["unseen_through"] is None
        assert len(open_run(inst, finder["id"]).market) == DEV - HELD == 1512
        assert len(open_run(inst, developer["id"]).market) == DEV
        assert finder["rows"]["bars_daily"] == 5 * 1512 and finder["day_range"] == developer["day_range"]
    finally:
        end_run(inst, finder["id"])
        end_run(inst, developer["id"])


def test_an_evaluator_run_is_not_held_back(inst):
    evaluator = start(inst, "evaluator")
    try:
        assert evaluator["cap"] == STORE_CAP and evaluator["unseen_through"] is None
        assert len(open_run(inst, evaluator["id"]).market) == DEV
    finally:
        end_run(inst, evaluator["id"])


def test_no_finder_tool_reply_holds_a_bar_after_the_finders_cap(inst):
    rid = start(inst)["id"]
    try:
        universe = tools.list_universe(inst, rid)
        r = universe["result"]
        assert r["cap"] == FINDER_CAP and r["days"]["last"] == FINDER_CAP and r["days"]["count"] == 1512
        assert {s["last_day"] for s in r["symbols"]} == {FINDER_CAP}
        explored = tools.explore(inst, rid, {"code": "def explore(data):\n"
                                             "    return {'last': int(data.days[-1]), 'bars': len(data.days)}\n"})
        assert explored["status"] == "ok", explored
        assert sorted(json.dumps(explored["result"]["table"]["rows"]).strip("[]").replace("[", "").replace("]", "")
                      .split(", ")) == sorted([str(FINDER_CAP), "1512"]), explored["result"]["table"]
        tested = tools.test_signal(inst, rid, {"code": SIGNAL, "outcome": OUTCOME})
        assert tested["status"] == "ok" and tested["result"]["bars"] == 1512
        for doc in (universe, explored, tested):
            assert later_days_in(doc, FINDER_CAP, FIRST_DAY_NUMBER + BARS) == []
    finally:
        end_run(inst, rid)


@pytest.mark.parametrize("held", [0, None])
def test_with_the_setting_at_0_or_absent_a_finder_sees_the_whole_store(tmp_path, held):
    inst = make_instance(tmp_path / "inst", 7, None, held=held)
    finder, developer = start(inst), start(inst, "developer")
    try:
        for record in (finder, developer):
            assert record["cap"] == STORE_CAP and record["unseen_through"] is None
            assert len(open_run(inst, record["id"]).market) == DEV
    finally:
        end_run(inst, finder["id"])
        end_run(inst, developer["id"])


def test_a_finder_run_does_not_start_if_fewer_bars_would_be_left_to_it_than_are_held_back(tmp_path):
    inst = make_instance(tmp_path / "inst", 7, None, held=DEV // 2 + 1)
    with pytest.raises(RunError, match="finder_unseen_bars is 1009, which would leave the finder 1007 bar"):
        start(inst)
    assert not [p for p in inst.cache_dir.iterdir() if p.name.startswith("workingcopy-")]
    set_config(inst, "research", finder_unseen_bars=DEV // 2)              # as many left as held back: allowed
    record = start(inst)
    assert record["cap"] == FIRST_DAY_NUMBER + DEV // 2 - 1
    end_run(inst, record["id"])
    developer = start(inst, "developer")
    assert developer["cap"] == STORE_CAP                                  # a developer holds nothing back
    end_run(inst, developer["id"])


def test_a_real_store_holds_back_trading_days_of_the_market_days_calendar(tmp_path):
    inst = Instance(init_instance(tmp_path / "inst", "research"))
    days = trading_days(120)
    rng = np.random.default_rng(3)
    closes = {s: 30.0 * np.cumprod(1 + rng.normal(0.0004, 0.01, 120)) for s in ("SPY", "BIL")}
    write_store(inst, "curated", bars_frame(closes, calendar=True), splits_frame(), dividends_frame(),
                cap=days[99], finder_unseen_bars=30)
    storage = open_storage(inst)
    with pytest.raises(RunError, match="market-days calendar"):
        start_run(inst, storage, "finder", "curated")                    # no calendar: cannot be counted
    calendar = {"days": {d.isoformat(): {"status": "ok"} for d in days}}
    storage.put("raw/manifests/market_days.json", pretty_json(calendar))
    record = start_run(inst, storage, "finder", "curated")
    assert record["cap"] == days[69].isoformat() and record["unseen_through"] == days[99].isoformat()
    assert len(open_run(inst, record["id"]).market) == 70
    end_run(inst, record["id"])
    del calendar["days"][days[10].isoformat()]                             # a day of the finder's bars missing
    storage.put("raw/manifests/market_days.json", pretty_json(calendar))
    with pytest.raises(RunError, match="does not match the finder's bars day for day"):
        start_run(inst, storage, "finder", "curated")
    assert not [p for p in inst.cache_dir.iterdir() if p.name.startswith("workingcopy-")]


# ---------- 2. the numbers, worked out independently ----------

EXPECTED = {   # seed, strength: (finder's period, unseen, all 2,016 bars) as (usable bars, rank correlation)
    (7, 0.45): ((1261, 0.289429), (502, 0.462221), (1765, 0.337460)),
    (11, 0.2): ((1261, 0.152532), (502, 0.143691), (1765, 0.149815)),
}


def check_expected(inst, seed: int, strength: float) -> tuple[dict, dict]:
    finder, unseen, whole = EXPECTED[(seed, strength)]
    rid = start(inst)["id"]
    try:
        tested, registered = register(inst, rid)
    finally:
        end_run(inst, rid)
    assert registered["status"] == "ok", registered
    card = Ledger(inst.ledger_dir).read_signal(registered["result"]["signal_id"])
    m, u = card["measurements"], card["unseen"]
    assert card["seen_through"] == FINDER_CAP and displayed(without_costs(m)) == tested["result"]["measurements"]
    assert (m["usable_bars"], round(m["rank_correlation"], 6)) == finder
    assert u["first_day"] == FINDER_CAP + 1 and u["last_day"] == STORE_CAP and u["bars"] == HELD
    assert (u["measurements"]["usable_bars"], round(u["measurements"]["rank_correlation"], 6)) == unseen
    assert u["measurements"]["bars"] == HELD and "registered" not in u["measurements"]

    dev = start(inst, "developer")["id"]                  # all 2,016 bars, as a developer would measure them
    try:
        ctx = open_run(inst, dev)
        run = ctx.runner.run("signal", SIGNAL, ctx.data, tag=dev)
        assert run.ok, run.error
        all_bars = measured_by_hand(ctx.market, run.arrays["signal"])
    finally:
        end_run(inst, dev)
    assert (all_bars["usable_bars"], round(all_bars["rank_correlation"], 6)) == whole
    return registered, card


def test_the_card_carries_the_numbers_worked_out_independently(inst):
    registered, card = check_expected(inst, 7, 0.45)
    assert registered["result"]["unseen"] == {"bars": HELD, "note": unseen_note(HELD)}


def test_the_same_with_a_weaker_planted_relationship(tmp_path):
    check_expected(make_instance(tmp_path / "inst", 11, Planted("SC", 0.2, 0.8)), 11, 0.2)


# ---------- 3. code that reads later data in a way truncation cannot show ----------

def test_a_signal_whose_values_depend_on_later_bars_being_there_is_rejected_at_registration(inst):
    ledger = Ledger(inst.ledger_dir)
    cards = len(ledger.signals())
    rid = start(inst)["id"]
    try:
        tested = tools.test_signal(inst, rid, {"code": READS_LATER, "outcome": OUTCOME})
        assert tested["status"] == "ok", tested
        before = ledger.run_totals(rid)["trials"]
        doc = tools.register_signal(inst, rid, dict(CARD, trial_id=tested["trial_id"]))
    finally:
        end_run(inst, rid)
    assert doc["status"] == "rejected" and doc["rejection"]["check"] == "read_later_data"
    assert doc["trials"] == 1 and doc["run_totals"]["trials"] == before + 1
    assert len(ledger.signals()) == cards                                  # no card
    entry = ledger.trials(rid)[-1]
    assert entry["tool"] == "register_signal" and entry["status"] == "rejected" and entry["trials"] == 1
    assert entry["rejection"]["check"] == "read_later_data"
    assert entry["read_later_data"]["bars_differing"] > 1000                # the log says what changed
    assert later_days_in(doc, FINDER_CAP, FIRST_DAY_NUMBER + BARS) == []
    assert not re.search(r"\d", doc["rejection"]["message"])               # and the finder gets no number


def test_a_signal_that_reads_later_bars_only_on_the_held_back_stretch_is_rejected_at_registration(inst):
    ledger = Ledger(inst.ledger_dir)
    cards = len(ledger.signals())
    rid = start(inst)["id"]
    try:
        tested = tools.test_signal(inst, rid, {"code": PEEKS_WHEN_HELD_BACK, "outcome": OUTCOME})
        assert tested["status"] == "ok", tested
        doc = tools.register_signal(inst, rid, dict(CARD, trial_id=tested["trial_id"]))
    finally:
        end_run(inst, rid)
    assert doc["status"] == "rejected" and doc["rejection"]["check"] == "read_later_data" and doc["trials"] == 1
    assert len(ledger.signals()) == cards
    logged = ledger.trials(rid)[-1]["read_later_data"]
    assert logged["where"] == "the held-back bars" and logged["bars_differing"] >= 1
    assert all(c >= DEV - HELD - 1 for c in logged["screen"]["cutoffs"])          # cut-offs inside the stretch
    assert len(logged["screen"]["cutoffs"]) in (4, 5)              # one per band and the second-to-last bar


# ---------- 4. who sees the unseen numbers ----------

def test_the_finder_never_sees_an_unseen_number_and_the_developer_sees_them_all(inst):
    ledger = Ledger(inst.ledger_dir)
    card = next(c for c in ledger.signals() if "unseen" in c)
    secret = numbers_in(card["unseen"])
    assert len(secret) > 20
    rid = start(inst)["id"]
    try:
        listed = tools.search_ledger(inst, rid)
        full = tools.search_ledger(inst, rid, {"id": card["signal_id"]})
        _tested, registered = register(inst, rid)              # a duplicate of the card, registered once more
    finally:
        end_run(inst, rid)
    assert registered["status"] == "ok" and registered["result"]["status"] == "duplicate"
    assert full["result"]["item"]["unseen"] == {"note": UNSEEN_NOTE}
    assert registered["result"]["unseen"] == {"bars": HELD, "note": unseen_note(HELD)}
    for doc in (listed, full, registered):
        text = json.dumps(doc)
        assert [x for x in secret if repr(x) in text] == []
        assert f"{card['unseen']['measurements']['rank_correlation']:.6f}" not in text
        assert later_days_in(doc, FINDER_CAP, FIRST_DAY_NUMBER + BARS) == []

    dev = start(inst, "developer")["id"]
    try:
        shown = tools.search_ledger(inst, dev, {"id": card["signal_id"]})["result"]["item"]
    finally:
        end_run(inst, dev)
    assert shown["unseen"] == {**card["unseen"], "measurements": displayed(card["unseen"]["measurements"])}
    assert shown["measurements"] == displayed(card["measurements"])


# ---------- 5. a signal chosen from noise ----------

def test_the_best_of_200_signals_chosen_on_noise_does_not_hold_up_on_the_unseen_stretch(tmp_path):
    """Seed 0, the first tried: the rule below accepted it."""
    inst = make_instance(tmp_path / "inst", 0, None)
    rid = start(inst)["id"]
    try:
        market = open_run(inst, rid).market
        outcome = outcome_values(market, parse_outcome(OUTCOME, market.symbols))
        best = None
        for symbol in market.symbols:                       # 5 series, 40 lags: 200 candidates
            close = market.view().series(symbol)
            for lag in range(1, 41):
                values = (close / close.shift(lag) - 1).to_numpy()
                both = np.isfinite(values) & np.isfinite(outcome)
                rho = spearman(values[both], outcome[both])
                if best is None or abs(rho) > abs(best[0]):
                    best = (rho, symbol, lag)
        rho, symbol, lag = best
        code = f"def signal(data):\n    c = data.series('{symbol}')\n    return c / c.shift({lag}) - 1\n"
        tested, registered = register(inst, rid, code)
    finally:
        end_run(inst, rid)
    assert registered["status"] == "ok", registered
    card = Ledger(inst.ledger_dir).read_signal(registered["result"]["signal_id"])
    seen, unseen = card["measurements"], card["unseen"]["measurements"]
    assert seen["rank_correlation"] == pytest.approx(rho, abs=1e-12)
    assert abs(unseen["rank_correlation"]) < abs(seen["rank_correlation"])
    low, high = unseen["rank_correlation_range_90"]
    assert low < 0 < high


# ---------- 6. unavailable ----------

def test_when_the_longer_history_cannot_be_built_the_card_says_so_without_a_path(inst, monkeypatch):
    def fails(*args, **kwargs):
        raise OSError(f"cannot read {inst.path}/lake/disguised/curated/index.json")

    rid = start(inst)["id"]
    try:
        tested = tools.test_signal(inst, rid, {"code": SIGNAL.replace("rolling(3)", "rolling(4)"), "outcome": OUTCOME})
        monkeypatch.setattr(engine.runs, "build_working_copy", fails)
        doc = tools.register_signal(inst, rid, dict(CARD, trial_id=tested["trial_id"]))
        ctx = open_run(inst, rid)
        assert not (ctx.workdir / engine.runs.UNSEEN_DIR).exists()
    finally:
        monkeypatch.undo()
        end_run(inst, rid)
    assert doc["status"] == "ok" and doc["trials"] == 0
    assert doc["result"]["unseen"] == {"bars": HELD, "note": unseen_note(HELD)}       # the same as when measured
    card = Ledger(inst.ledger_dir).read_signal(doc["result"]["signal_id"])
    reason = card["unseen"]["unavailable"]
    assert set(card["unseen"]) == {"unavailable"} and reason
    assert "/" not in reason and str(inst.path) not in reason and "index.json" not in reason
    assert Ledger(inst.ledger_dir).trials(rid)[-1]["unseen"] == {"unavailable": reason}


def test_when_the_store_lacks_some_of_the_held_back_bars_the_card_says_so(tmp_path):
    inst = make_instance(tmp_path / "inst", 7, Planted("SC", 0.45, 0.8), drop=range(FINDER_CAP + 10, FINDER_CAP + 20))
    rid = start(inst)["id"]
    try:
        _tested, doc = register(inst, rid)
    finally:
        end_run(inst, rid)
    assert doc["status"] == "ok" and doc["result"]["unseen"] == {"bars": HELD, "note": unseen_note(HELD)}
    card = Ledger(inst.ledger_dir).read_signal(doc["result"]["signal_id"])
    assert card["unseen"] == {"unavailable": f"the store does not hold the {HELD} bars after this run's cap that "
                                             "were counted when the run started"}


def test_the_longer_history_is_kept_for_the_run_and_deleted_with_it(inst):
    rid = start(inst)["id"]
    ctx = open_run(inst, rid)
    first = ctx.unseen_data()
    kept = ctx.workdir / engine.runs.UNSEEN_DIR
    assert kept.is_dir() and len(first.market()) == DEV
    assert len(open_run(inst, rid).unseen_data().market()) == DEV         # read again, not built again
    end_run(inst, rid)
    assert not kept.exists() and not ctx.workdir.exists()
    assert not [p for p in inst.cache_dir.iterdir() if p.name.startswith("workingcopy-")]


# ---------- a claim about the average payoff ----------

@pytest.mark.heavy
def test_a_payoff_claim_from_the_test_to_the_card_and_what_the_finder_is_told(tmp_path):
    inst = make_instance(tmp_path / "inst", 7, Planted("SC", 0.45, 0.8))
    paid = dict(OUTCOME, claim="payoff")
    rid = start(inst)["id"]
    try:
        plain = tools.test_signal(inst, rid, {"code": SIGNAL, "outcome": OUTCOME})
        tested = tools.test_signal(inst, rid, {"code": SIGNAL, "outcome": paid})
        assert tested["status"] == "ok" and (plain["trials"], tested["trials"]) == (1, 1)
        assert tested["run_totals"]["trials"] == 2                       # the other claim is a new trial
        a, b = plain["result"], tested["result"]
        assert (a["outcome"], b["outcome"]) == (OUTCOME, paid)
        assert (a["measurements"].pop("claim"), b["measurements"].pop("claim")) == ("order", "payoff")
        assert a["measurements"] == b["measurements"]                    # both statistics, under either claim
        card_text = dict(CARD, trial_id=tested["trial_id"])
        for changed in ({"claim": "order"}, {"outcome": OUTCOME}):       # fixed at the test
            assert tools.register_signal(inst, rid, dict(card_text, **changed))["rejection"]["check"] == "input"
        done = tools.register_signal(inst, rid, card_text)
        later = tools.test_signal(inst, rid, {"code": SIGNAL, "outcome": OUTCOME})
        listed = [tools.search_ledger(inst, rid), tools.search_ledger(inst, rid, {"id": "sig-0001"})]
    finally:
        end_run(inst, rid)
    ledger = Ledger(inst.ledger_dir)
    card = ledger.read_signal("sig-0001")
    trials = {t["id"]: t for t in ledger.trials(rid)}
    assert card["outcome"] == paid == trials[tested["trial_id"]]["outcome"]
    assert card["outcome_key"] == '["forward_return","SC",1,{"claim":"payoff"}]'
    assert trials[plain["trial_id"]]["outcome_key"] == '["forward_return","SC",1]'
    # a signal registered under either claim is one about the same outcome
    assert later["result"]["measurements"]["registered"]["same_outcome_signals"] == ["sig-0001"]
    held = card["unseen"]["measurements"]
    low, high = held["high_low"]["mean_difference_range_90"]
    assert low > 0 and card["confirmation"] == {"status": "confirmed", "reason": None}
    assert held["claim"] == "payoff" and "smallest_effect" not in held
    # the finder is told the number of held-back bars and nothing measured on them
    assert b["measurements"]["smallest_effect"]["held_back_bars"]["windows"] == pytest.approx(HELD, abs=2)
    figures = set(numbers_in(held)) | set(numbers_in({k: displayed(held)[k] for k in ("high_low", "path", "delay")}))
    for doc in (plain, tested, done, later, *listed):
        assert figures.isdisjoint(numbers_in(doc)) and "confirm" not in json.dumps(doc)
    dev = start(inst, "developer")["id"]
    try:
        entry = ledger_rows(tools.search_ledger(inst, dev)["result"])["sig-0001"]
    finally:
        end_run(inst, dev)
    assert entry["predicts"].endswith(" payoff") and entry["confirmation"] == "confirmed"
    assert entry["mean_difference"] == displayed(card["measurements"])["high_low"]["mean_difference"]
