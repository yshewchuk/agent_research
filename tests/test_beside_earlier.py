"""A new strategy beside a recorded one (engine/tools/beside_earlier.py), on made-up markets: first the figures and the
verdict from accounts simulated in this process, then the tool itself in the sandbox."""
import hashlib
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from engine import tools
from engine.agents.toolserver import tool_definitions
from engine.config import Instance
from engine.gates import declines, resolve_settings
from engine.gates.claims import CLAIMS, FALLING, LOWER_RISK, RETURN
from engine.gates.edge import daily_returns
from engine.gates.jobs import Judge
from engine.gates.market import Planted, synthetic_market
from engine.gates.outlook import development_edge
from engine.instance import init_instance
from engine.intraday import TRACK
from engine.ledger import Ledger
from engine.runs import end_run, open_run, start_run
from engine.sandbox import lockdown
from engine.sim.accounting import simulate
from engine.sim.decisions import trusted_factory
from engine.sim.declared import read_declarations
from engine.sim.stats import stats
from engine.storage import open_storage
from engine.tools import beside_earlier as view
from engine.tools import strategies
from engine.tools.beside_earlier import BETTER, COLUMNS, UNCLEAR, WORSE, decide, judged, side_by_side
from engine.tools.beside_mix import Measures
from engine.tools.common import Inputs, json_safe
from engine.tools.outlook import backtest_outlook
from engine.tools.signals import values_of
from engine.tools.strategies import account, prepared
from tests.stores import set_config, write_store
from tests.synth import FIRST_DAY_NUMBER

SUPPORT = lockdown.support()
CASH, BARS, START = 100_000, 2400, 7
SETTINGS = resolve_settings({"steady_growth": {"plain_mix": {"EQ": 0.6, "BD": 0.4}}})
MARKET = synthetic_market(BARS, seed=3, planted=Planted("SC", 0.25, 0.8))
INPUTS = MARKET.inputs()
RNG = np.random.default_rng(5)
BLURRED = [MARKET.predictor + RNG.normal(0, 1.5, BARS) for _ in range(2)]        # two readings of the predictor, equally poor


class Follows:
    """In SC while a series is above zero."""

    def __init__(self, series, weight=0.5):
        self.weight, self.high = weight, series > 0

    def decide(self, bar, holdings):
        return {"SC": self.weight} if self.high[bar] else {}


class Sizes:
    """Always in SC, for a share that falls with its volatility over the last month."""

    def __init__(self, weight):
        close = INPUTS.market.column("SC", "close")
        daily = np.r_[0.0, close[1:] / close[:-1] - 1]
        self.size = [weight * min(1.0, 0.009 / max(daily[max(0, k - 20):k + 1].std(), 1e-9)) for k in range(BARS)]

    def decide(self, bar, holdings):
        return {"SC": self.size[bar]} if bar % 5 == 0 else None


def run_of(source, start=START):
    return simulate(INPUTS, source, starting_cash=CASH, start=start)


def compared(new, earlier, claim=RETURN):
    dev = development_edge(new, INPUTS, starting_cash=CASH, settings=SETTINGS)
    return side_by_side(new, earlier, "str-0001", INPUTS, claim, Measures(SETTINGS, dev, Judge(claim, SETTINGS, "EQ", CASH)), CASH)


GOOD, POOR = run_of(Follows(MARKET.predictor)), run_of(Follows(BLURRED[0]))


def rows_of(found) -> dict:
    assert found["columns"] == ["", *COLUMNS]
    return {row[0]: dict(zip(COLUMNS, row[1:])) for row in found["rows"]}


def test_each_side_has_the_engines_own_figures_and_the_ranges_hold_the_differences():
    found = compared(GOOD, POOR)
    rows = rows_of(found)
    for name, run in (("this strategy", GOOD), ("str-0001", POOR)):
        for key, value in rows[name].items():
            assert value == pytest.approx(stats(run)[key], abs=0.0051 if key == "sharpe" else 6e-5), (name, key)
    for key in COLUMNS[:3]:
        assert rows["range_from"][key] < rows["difference"][key] < rows["range_to"][key], key
    assert rows["range_from"]["max_drawdown"] is None and rows["range_to"]["average_invested"] is None
    assert (found["first_day"], found["bars"]) == (INPUTS.market.label(START), BARS - START)
    a, b = daily_returns(GOOD), daily_returns(POOR)
    assert found["daily_correlation"] == round(float(np.corrcoef(a, b)[0, 1]), 2)
    years = GOOD.equity.index[1:].year
    ahead = sum((a[years == y] - MARKET.cash_returns[1]).sum() / a.std() > (b[years == y] - MARKET.cash_returns[1]).sum() / b.std()
                for y in set(years))
    assert (found["better_years"], found["years"]) == (ahead, len(set(years)))
    # the figures behind the resampling are the ones on the page: with every day drawn once they are the same
    returns = np.stack([a, b])
    above = returns - MARKET.cash_returns[1]
    means = np.concatenate([view._daily(r, x) for r, x in zip(returns, above)]).mean(axis=1)
    whole = view._ranged(means[None], len(a))[:, 0]
    assert whole == pytest.approx(np.array([[stats(run)[k] for k in COLUMNS[:3]] for run in (GOOD, POOR)]), rel=1e-9)


def test_a_clear_edge_is_called_and_the_answer_turns_round_with_the_order():
    better, worse = compared(GOOD, POOR), compared(POOR, GOOD)
    assert (better["verdict"], worse["verdict"]) == (BETTER, WORSE) and "why" not in better
    one, other = better["judged_on"], worse["judged_on"]
    assert one["figure"] == "sharpe" and one["difference"] == -other["difference"] > 0.5 and one["range"][0] > 0
    assert one["range"] == [-x for x in reversed(other["range"])]
    assert one["difference"] == rows_of(better)["difference"]["sharpe"]
    assert one["range"] == [rows_of(better)[k]["sharpe"] for k in ("range_from", "range_to")]


def test_two_equally_poor_readings_of_one_signal_cannot_be_told_apart():
    found = compared(POOR, run_of(Follows(BLURRED[1])))
    assert found["verdict"] == UNCLEAR and "why" not in found and found["judged_on"]["range"][0] < 0 < found["judged_on"]["range"][1]


@pytest.mark.parametrize("claim", CLAIMS)
@pytest.mark.parametrize("make", [lambda w: Follows(MARKET.predictor, w), Sizes])
def test_holding_more_or_less_of_the_same_thing_is_never_better_or_worse(claim, make):
    large, small = run_of(make(0.9)), run_of(make(0.15))
    for new, earlier in ((large, small), (small, large)):
        found = compared(new, earlier, claim)
        assert found["verdict"] in (UNCLEAR, None) if claim == FALLING else found["verdict"] == UNCLEAR, found
        assert abs(found["judged_on"]["difference"]) < view.JUDGED[claim][1]
    rows = rows_of(found)
    assert rows["str-0001"]["annualised_volatility"] > 4 * rows["this strategy"]["annualised_volatility"]
    assert found["daily_correlation"] == pytest.approx(1.0, abs=0.01)


def test_lower_risk_is_judged_by_the_swings_against_each_ones_own_mix():
    sized = compared(run_of(Sizes(0.9)), run_of(Follows(np.ones(BARS), 0.6)), LOWER_RISK)
    figures = sized["judged_on"]
    assert figures["figure"] == "downside_reduction" and figures["this_strategy"] > 0.02 > abs(figures["earlier"])
    # and not by the smaller swings of holding less: the earlier one's are smaller here
    held_less = compared(run_of(Sizes(0.9)), run_of(Follows(np.ones(BARS), 0.1)), LOWER_RISK)
    assert held_less["judged_on"]["difference"] == pytest.approx(figures["difference"], abs=0.005)
    assert rows_of(held_less)["difference"]["annualised_volatility"] > 0


def test_an_account_that_gives_up_too_much_return_is_not_called_better_at_lower_risk():
    rng = np.random.default_rng(1)
    wild = np.arange(3000) // 100 % 2 == 1
    fund = np.where(wild, 0.02, 0.005) * rng.standard_normal(3000)
    fund += 0.0004 - fund.mean()
    mix, cash = 0.5 * fund, np.full(3000, 1e-5)
    calm = np.where(wild, 0.2, 0.8) * fund                          # half of its mix's swings on falling days
    kept, lost = (np.stack([calm + gain, mix]) for gain in (0.0002, -0.0008))
    own = np.stack([mix, mix])
    assert judged(LOWER_RISK, kept, own, cash, 10, SETTINGS)["verdict"] == BETTER
    assert judged(LOWER_RISK, kept[::-1], own, cash, 10, SETTINGS)["verdict"] == WORSE
    found = judged(LOWER_RISK, lost, own, cash, 10, SETTINGS)
    assert found["verdict"] == UNCLEAR and found["judged_on"]["range"][0] > 0.1 and "gives up more return" in found["why"]
    assert judged(LOWER_RISK, lost[::-1], own, cash, 10, SETTINGS)["why"].startswith("The earlier strategy has the clearly higher")


def in_declines(returns, mixes, cash, market, settings=SETTINGS):
    return [declines.compare(r, m, cash, market, 10, settings) for r, m in zip(returns, mixes)]


def test_falling_markets_is_judged_by_the_part_of_the_sharpe_ratio_earned_in_declines():
    rng = np.random.default_rng(2)
    falls = np.arange(3000) % 500 >= 400                             # six falls of about 30%, each made up afterwards
    market = np.where(falls, -0.0036, 0.0012) + 0.004 * rng.standard_normal(3000)
    cash = np.full(3000, 1e-5)
    good, poor = -0.8 * market * falls, -0.8 * market * (falls & (np.arange(3000) % 500 < 430))
    mixes = np.stack([-0.8 * market * x.mean() for x in (falls, falls & (np.arange(3000) % 500 < 430))])
    returns = np.stack([good, poor])

    def verdict(rows, own, settings=SETTINGS):
        return judged(FALLING, rows, own, cash, 10, settings, in_declines(rows, own, cash, market, settings))

    better = verdict(returns, mixes)
    assert better["verdict"] == BETTER and verdict(returns[::-1], mixes[::-1])["verdict"] == WORSE
    figure = better["judged_on"]
    above, inside = good - cash, declines.decline_days(market[None], 0.1, 0.2)[0] > 0
    assert figure["figure"] == "sharpe_in_declines"
    assert figure["this_strategy"] == round((above * inside).mean() / above.std(ddof=1) * math.sqrt(252), 2)
    # the size of the holding does not count
    small = np.stack([good, good / 4 + 0.75 * cash])
    same = verdict(small, np.stack([mixes[0], mixes[0] / 4 + 0.75 * cash]))
    assert same["verdict"] == UNCLEAR and same["judged_on"]["difference"] == 0.0
    # one that always holds the inverse fund is its own mix: it earns in declines, but not by its own choice
    always = np.stack([-0.8 * market, poor])
    found = verdict(always, np.stack([-0.8 * market, mixes[1]]))
    assert found["verdict"] == UNCLEAR
    # nor is one that earned it all in a single decline: that can be luck
    once = -0.8 * market * (falls & (np.arange(3000) < 500))
    found = verdict(np.stack([once, 0.0 * market + cash]), np.stack([-0.8 * market / 30, cash]))
    assert found["judged_on"]["this_strategy"] > 0.05 and found["verdict"] == UNCLEAR
    lucky, able = (in_declines(np.stack([x]), np.stack([m]), cash, market)[0] for x, m in ((once, -0.8 * market / 30), (good, mixes[0])))
    assert not view._earns_in_declines(lucky) and view._earns_in_declines(able)
    assert not lucky.rules(0.0)["beats_cash"]["passed"] and lucky.rules(0.0)["own_choice"]["passed"]     # this rule and no other
    # with too few declines there is no verdict
    few = verdict(returns, mixes, {**SETTINGS, "falling_markets": {**SETTINGS["falling_markets"], "min_declines": 7}})
    assert few["verdict"] is None and "hold 6 declines, and the claim needs at least 7" in few["why"]


def test_falling_markets_also_gets_the_claims_own_figures():
    found = compared(GOOD, POOR, FALLING)
    judge = Judge(FALLING, SETTINGS, "EQ", CASH)
    own = judge.measure(GOOD, development_edge(GOOD, INPUTS, starting_cash=CASH, settings=SETTINGS).mix, INPUTS, 63).numbers
    assert found["in_declines"]["declines"] == [own["declines"]] * 2 and set(found["in_declines"]) == set(view.IN_DECLINES)
    assert found["in_declines"]["above_cash"][0] == round(own["above_cash"], 4)
    assert "in_declines" not in compared(GOOD, POOR, RETURN)


def test_the_rules_of_a_verdict():
    assert decide(0.4, 0.1, 0.7, 0.05) == (BETTER, None) and decide(-0.4, -0.7, -0.1, 0.05) == (WORSE, None)
    assert decide(0.4, -0.1, 0.9, 0.05) == decide(0.0, 0.0, 0.0, 0.05) == (UNCLEAR, None)
    verdict, why = decide(0.03, 0.02, 0.04, 0.05)
    assert verdict == UNCLEAR and "too small to matter" in why
    assert decide(0.4, 0.1, 0.7, 0.05, (False, True))[0] == UNCLEAR and decide(0.4, 0.1, 0.7, 0.05, (True, False))[0] == BETTER
    assert decide(-0.4, -0.7, -0.1, 0.05, (True, False))[0] == UNCLEAR


def test_the_range_is_the_one_the_engine_reports_and_the_texts_say_so():
    """90%, in the figures, in the reply's note and in the tool's description."""
    assert view._ends(np.arange(101.0)) == pytest.approx([5, 95])
    assert "in 90% of resamplings" in view.NOTE and "does not say that they are equal" in view.NOTE
    assert "a verdict in about one comparison in nine" in view.NOTE              # tests/study_compare_with.py measures it
    (backtest,) = [t for t in tool_definitions("developer", "curated") if t.name == "run_research_backtest"]
    assert "each difference with its 90% range" in backtest.description


def test_too_few_independent_stretches_give_figures_and_no_verdict():
    held = [run_of(Follows(np.ones(BARS), w), BARS - 700) for w in (0.5, 0.6)]           # bought once: the longest holding there is
    found = compared(*held)
    assert found["verdict"] is None and "independent stretches" in found["why"] and found["judged_on"]["range"]


def test_an_account_that_only_holds_cash_can_be_compared():
    class Idle:
        def decide(self, bar, holdings):
            return None

    for claim in CLAIMS:
        found = compared(GOOD, run_of(Idle()), claim)
        assert found["daily_correlation"] is None and rows_of(found)["difference"]["sharpe"] is None
        json.dumps(found, allow_nan=False)
        assert all(math.isfinite(x) for x in (found.get("judged_on") or {"range": []})["range"])


# ---------- the tool itself, on a made-up store ----------

DAYS, DEV = 1500, 1000
CAP = FIRST_DAY_NUMBER + DEV - 1
FAST, SLOW = (f"def signal(data):\n    ref = data.series('REF')\n    return ref.rolling(3).mean() - ref.rolling({n}).mean()\n" for n in (150, 400))
ON_SIGNAL = '''PARAMS = {"weight": 0.8, "level": 0.0}
SIGNALS = ["%s"]


def decide(data, state, params):
    s = state.signal("%s").iloc[-1]
    if not math.isfinite(s):
        return None
    high, held = s > params["level"], state.shares["SC"] > 0
    if high == held:
        return None
    return {"SC": params["weight"]} if high else {}
'''
NEW, LATER = ON_SIGNAL % (("sig-0001",) * 2), ON_SIGNAL % (("sig-0002",) * 2)
HELD = '''PARAMS = {"weight": 0.6}


def decide(data, state, params):
    return None if state.shares["EQ"] else {"EQ": params["weight"]}
'''
BREAKS = HELD.replace("return None if", 'return {"EQ": 2 * params["weight"]} if len(data.days) > 700 else None if')
FAILS = HELD.replace("    return None if", '    if len(data.days) > 700:\n        raise ValueError("secret 123")\n    return None if')
SECRET = 0.123456789             # in every field of a recorded final test


def recorded(inst, code: str, signals=(), **more) -> str:
    """Put a strategy on the record as submit_strategy does, without its checks."""
    params, _ = read_declarations(code)
    spec = {"title": "earlier", "store": "disguised", "seen_through": CAP, "params": params, "signals": list(signals),
            "checksum": hashlib.sha256((code + repr(more)).encode()).hexdigest(), "run": "earlier", "claim": RETURN, **more}
    return Ledger(inst.ledger_dir).write_strategy(spec, code)[0]["strategy_id"]


def write_market(inst, cap: int = CAP, after: float = 1.0) -> None:
    """The store, with every price after the cap multiplied by `after`."""
    made = synthetic_market(DAYS, seed=0, planted=Planted("SC", 0.4, 0.8))
    number = {d: FIRST_DAY_NUMBER + i for i, d in enumerate(sorted(set(made.bars["date"])))}
    tables = [made.bars.assign(date=made.bars["date"].map(number), known_date=made.bars["known_date"].map(number)),
              made.splits.assign(known_date=made.splits["known_date"].map(number)),
              made.dividends.assign(known_date=made.dividends["known_date"].map(number))]
    prices = ["open", "high", "low", "close", "vwap"]
    tables[0].loc[tables[0]["date"] > CAP, prices] *= after
    write_store(inst, "disguised", *tables, cap=cap, mapping={"SPY": "EQ", "IWM": "SC", "EFA": "IN", "TLT": "BD", "GLD": "REF"})


@pytest.fixture(scope="module")
def inst(tmp_path_factory):
    if not SUPPORT["ok"]:
        pytest.skip("runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))
    inst = Instance(init_instance(tmp_path_factory.mktemp("compare") / "inst", "calibration"))
    write_market(inst)
    set_config(inst, "universe", tradeable=["SPY", "IWM", "EFA", "TLT"], non_traded=["GLD"], benchmark_fund="SPY")
    set_config(inst, "costs", cash_rate_source=None, cash_rate_flat_annual=0.02)
    set_config(inst, "research", bootstrap_samples=100, walk_forward_train_bars=500, walk_forward_test_bars=250, walk_forward_gap=2)
    finder = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    for code in (FAST, SLOW):
        tested = tools.test_signal(inst, finder, {"code": code, "outcome": {"kind": "forward_return", "symbol": "SC", "horizon": 1}})
        assert tested["status"] == "ok", tested
        card = tools.register_signal(inst, finder, {"trial_id": tested["trial_id"], "title": "Reference above its mean",
                                                    "predicts": "SC's next day", "reason": "made up"})
        assert card["status"] == "ok", card
    end_run(inst, finder)
    return inst


def developer(inst) -> str:
    return start_run(inst, open_storage(inst), "developer", "disguised")["id"]


def section(inst, rid: str, earlier: str, claim: str = RETURN, code: str = NEW) -> dict:
    """The section alone, worked out as the backtest does it."""
    ctx = open_run(inst, rid)
    p = prepared(ctx, code)
    inputs, local = account(ctx)
    make_source, declared = strategies._factory(ctx, code, inputs, p.signals, p.funds)
    full = view._simulated(inputs, make_source(declared), "it", start=p.start, starting_cash=local["starting_cash"],
                           max_orders_per_week=local["max_orders_per_week"])
    _, measures = backtest_outlook(ctx, full, inputs, local, code=code, declared=declared, ids=p.ids, claim=claim)
    return json_safe(view.beside_earlier(ctx, earlier, full, make_source, declared, inputs, local, claim, measures))


def test_the_reply_is_the_same_without_the_argument_and_the_comparison_counts_nothing(inst):
    ledger, rid = Ledger(inst.ledger_dir), developer(inst)
    first = tools.run_research_backtest(inst, rid, {"code": HELD, "claim": "steady_growth"})
    assert first["status"] == "ok", first
    form = {"title": "Held", "description": "holds", "rationale": "it rises", "claim": "steady_growth"}
    sid = tools.submit_strategy(inst, rid, dict(form, code=HELD))["result"]["strategy_id"]
    plain = tools.run_research_backtest(inst, rid, {"code": NEW, "compare_with": None})
    before = {p: p.read_bytes() for p in inst.ledger_dir.rglob("*") if p.is_file() and ".git" not in p.parts}
    commits = ledger.commit_count()
    beside = tools.run_research_backtest(inst, rid, {"code": NEW, "compare_with": sid})
    assert plain["status"] == beside["status"] == "ok", beside
    found = beside["result"]["compared_with"]
    assert "unavailable" not in found, found
    # nothing else in the reply changes, and a reply without the argument says nothing of it
    assert list(plain["result"]) == [k for k in beside["result"] if k != "compared_with"] and list(beside["result"])[-1] == "outlook"
    assert json.dumps(plain["result"]) == json.dumps({k: v for k, v in beside["result"].items() if k != "compared_with"})
    assert "compare" not in json.dumps(plain)
    # one trial, one record of the call, and nothing else written
    assert plain["trials"] == beside["trials"] == 1 and beside["run_totals"]["trials"] == plain["run_totals"]["trials"] + 1
    assert ledger.commit_count() == commits + 1
    changed = [p for p in inst.ledger_dir.rglob("*") if p.is_file() and ".git" not in p.parts and before.get(p) != p.read_bytes()]
    assert [p.name for p in changed] == [f"{rid}.jsonl"]
    old, new = [t for t in ledger.trials(rid) if t["tool"] == "run_research_backtest"][-2:]
    assert set(new) - set(old) == {"compare_with", "compare_seconds"} and new["compare_with"] == sid and new["simulations"] == old["simulations"]

    # what it says: the earlier strategy's own figures, from the day both can start
    assert found["strategy_id"] == sid and found["claim"] == "steady_growth"
    assert found["other_claim"].startswith(f"{sid} claims steady_growth, another job")
    start = beside["result"]["measured_from"]["day"]
    assert (found["first_day"], found["last_day"], found["bars"]) == (start, CAP, CAP - start + 1)
    rows = rows_of(found)
    full = beside["result"]["full_period"]
    assert rows["this strategy"] == {k: round(full[k], 2 if k == "sharpe" else 4) for k in COLUMNS}
    ctx = open_run(inst, rid)
    inputs, local = account(ctx)
    make_source, declared = trusted_factory(inputs.market, HELD, {})
    again = stats(simulate(inputs, make_source(declared), starting_cash=local["starting_cash"], start=start - FIRST_DAY_NUMBER,
                           max_orders_per_week=local["max_orders_per_week"]))
    assert rows[sid] == {k: round(again[k], 2 if k == "sharpe" else 4) for k in COLUMNS}
    assert first["result"]["full_period"]["annualised_return"] != again["annualised_return"]     # its own backtest began earlier
    assert len(json.dumps(found)) < 3500

    # the card of a strategy submitted from such a backtest does not show the comparison; its record keeps it
    mine = tools.submit_strategy(inst, rid, dict(form, code=NEW, claim=RETURN, title="New"))["result"]["strategy_id"]
    assert ledger.read_strategy(mine)["development"]["compared_with"] == found
    assert "compared_with" not in json.dumps(tools.search_ledger(inst, rid, {"id": mine}))
    end_run(inst, rid)


def test_an_earlier_strategy_that_starts_later_sets_the_first_day_for_both(inst):
    rid = developer(inst)
    sid = recorded(inst, LATER, ["sig-0002"])
    found = section(inst, rid, sid)
    late = FIRST_DAY_NUMBER + 399
    assert (found["first_day"], found["last_day"], found["bars"]) == (late, CAP, CAP - late + 1), found
    ctx = open_run(inst, rid)
    inputs, local = account(ctx)
    make_source, declared = trusted_factory(inputs.market, NEW, values_of(ctx, ["sig-0001"]))
    own = stats(simulate(inputs, make_source(declared), starting_cash=local["starting_cash"], start=399,
                         max_orders_per_week=local["max_orders_per_week"]))
    assert rows_of(found)["this strategy"] == {k: round(own[k], 2 if k == "sharpe" else 4) for k in COLUMNS}
    # the recorded values are what runs, whatever the code's own are
    other = recorded(inst, NEW, ["sig-0001"], params={"weight": 0.4, "level": 0.0})
    assert rows_of(section(inst, rid, other))[other]["average_invested"] == pytest.approx(
        rows_of(section(inst, rid, other))["this strategy"]["average_invested"] / 2, abs=0.01)
    end_run(inst, rid)


def test_nothing_after_the_cap_and_nothing_of_a_final_test_reaches_the_section(inst, monkeypatch):
    ledger, sid = Ledger(inst.ledger_dir), recorded(inst, NEW.replace("0.8", "0.7"), ["sig-0001"])
    rid = developer(inst)
    before = {claim: json.dumps(section(inst, rid, sid, claim)) for claim in (RETURN, FALLING)}
    end_run(inst, rid)
    spec = ledger.read_strategy(sid)
    assert json.loads(before[RETURN])["last_day"] == CAP

    # a final test of the earlier strategy, passed, with its numbers in every place the evaluator writes
    ledger.record_holdout_release({"strategy_id": sid, "checksum": spec["checksum"], "signals": ["sig-0001"], "sharpe": SECRET,
                                   "prior_holdout_runs": ledger.prior_holdout_runs(spec)})
    ledger.write_evaluation({"strategy_id": sid, "checksum": spec["checksum"], "verdict": "passed", "failure_category": None,
                             "holdout_released": True, "report": {"holdout": {"sharpe": SECRET}}, "holdout": {"sharpe": SECRET}})
    # and other prices after the cap
    write_market(inst, after=3.0)
    rid = developer(inst)

    def closed(*args, **kwargs):
        raise AssertionError("the comparison read a record of a final test")

    for claim, old in before.items():
        ctx_section = view.beside_earlier

        def guarded(*args):
            with monkeypatch.context() as m:
                for name in ("evaluations", "read_evaluation", "holdout_release", "holdout_releases", "prior_holdout_runs",
                             "_family_history"):
                    m.setattr(Ledger, name, closed)
                return ctx_section(*args)

        with monkeypatch.context() as m:
            m.setattr(view, "beside_earlier", guarded)
            now = section(inst, rid, sid, claim)
        assert "unavailable" not in now and json.dumps(now) == old
        assert str(SECRET) not in old and "passed" not in old
    end_run(inst, rid)

    # a run capped earlier sees neither the later bars nor a strategy that was made with them
    write_market(inst, cap=CAP - 200)
    early = recorded(inst, HELD, seen_through=CAP - 200)
    rid = developer(inst)
    trend = HELD.replace('"EQ"', '"SC"')
    assert section(inst, rid, early, code=trend)["last_day"] == CAP - 200
    hidden = section(inst, rid, recorded(inst, HELD), code=trend)
    assert "seen through a later date than this run's cap" in hidden["unavailable"] and set(hidden) == {"strategy_id", "unavailable"}
    end_run(inst, rid)
    write_market(inst)


@pytest.mark.parametrize("verdict, category, lost", [("rejected", "holdout", True), ("rejected", "stress", False), ("passed", None, False),
                                                     ("rejected", "signal_used_later_data", False)])
def test_the_section_says_when_the_earlier_strategy_lost_its_final_test(inst, verdict, category, lost):
    ledger, rid = Ledger(inst.ledger_dir), developer(inst)
    sid = recorded(inst, NEW.replace("0.8", "0.7"), ["sig-0001"], title=f"{verdict} {category}")       # one of its own for each case
    beside = {"strategy_id": sid, "claim": RETURN, "verdict": UNCLEAR}
    assert strategies._with_lost_test(open_run(inst, rid), beside, ["sig-0001"]) == beside
    ledger.write_evaluation({"strategy_id": sid, "checksum": ledger.read_strategy(sid)["checksum"], "verdict": verdict,
                             "failure_category": category, "holdout_released": True, "report": {"holdout": {"sharpe": SECRET}},
                             "holdout": {"sharpe": SECRET}})
    now = strategies._with_lost_test(open_run(inst, rid), beside, ["sig-0001", "sig-0002"])
    assert {k: v for k, v in now.items() if k != "lost_final_test"} == beside and ("lost_final_test" in now) == lost
    failed = {"strategy_id": sid, "unavailable": "why"}
    assert strategies._with_lost_test(open_run(inst, rid), failed, ["sig-0001"]) == failed
    if lost:
        assert list(now)[:2] == ["strategy_id", "lost_final_test"] and str(SECRET) not in now["lost_final_test"]
        assert "rejected on the holdout" in now["lost_final_test"] and now["lost_final_test"].endswith("reads that signal too: sig-0001.")
        assert "reads that signal" not in strategies._with_lost_test(open_run(inst, rid), beside, ["sig-0002"])["lost_final_test"]
        doc = tools.run_research_backtest(inst, rid, {"code": NEW, "compare_with": sid})["result"]["compared_with"]
        assert doc["lost_final_test"] == now["lost_final_test"] and doc["verdict"] == UNCLEAR and str(SECRET) not in json.dumps(doc)
    end_run(inst, rid)


def test_when_the_two_cannot_be_compared_the_backtest_stands_and_the_section_says_why(inst):
    rid = developer(inst)
    doc = tools.run_research_backtest(inst, rid, {"code": NEW, "compare_with": "str-9999"})
    assert doc["status"] == "ok" and doc["trials"] == 1 and "outlook" in doc["result"]
    assert doc["result"]["compared_with"] == {"strategy_id": "str-9999", "unavailable": "this store's ledger has no strategy str-9999"}
    for code, more, why in (
            (HELD, dict(store="curated"), "this store's ledger has no strategy"),
            (LATER, dict(signals=["sig-0042"]), "cannot be run here"),
            (LATER.replace("sig-0002", "sig-0042"), dict(signals=["sig-0042"]), "there is no registered signal sig-0042"),
            (BREAKS, {}, f"breaks a rule of this account on day {FIRST_DAY_NUMBER + 700}: no_margin"),
            (FAILS, {}, "stopped with ValueError")):
        sid = recorded(inst, code, **{"seen_through": CAP, **more})
        if why == "cannot be run here":
            Ledger(inst.ledger_dir).path.joinpath("strategies", sid, "code.py").write_text("import os\n" + code)
        found = section(inst, rid, sid)
        assert why in found["unavailable"] and set(found) == {"strategy_id", "unavailable"}, found
        assert "secret" not in found["unavailable"]
    end_run(inst, rid)


def test_too_few_common_days_are_said_so(inst, monkeypatch):
    monkeypatch.setattr(view, "LEAST_DAYS", 700)
    rid = developer(inst)
    found = section(inst, rid, recorded(inst, LATER + "\n", ["sig-0002"]))
    assert found["unavailable"] == "the two have only 601 days in common, and at least 701 are needed"
    end_run(inst, rid)


@pytest.mark.parametrize("wanted", ["str-1", "sig-0001", "../str-0001", "str-0001 ", "", 1, ["str-0001"]])
def test_an_id_of_the_wrong_form_is_refused_before_anything_runs(inst, wanted):
    rid = developer(inst)
    doc = tools.run_research_backtest(inst, rid, {"code": NEW, "compare_with": wanted})
    assert doc["status"] == "rejected" and doc["trials"] == 0 and "compare_with must be the id" in doc["rejection"]["message"]
    (entry,) = Ledger(inst.ledger_dir).trials(rid)
    assert entry["code_ran"] is False and entry["uses_call"] is False
    end_run(inst, rid)


def test_it_is_for_daily_bars_only():
    asked = Inputs({"compare_with": "str-0001"}, "compare_with")
    strategies.take_compare_with(SimpleNamespace(interval="5m"), asked)
    assert "not available on five-minute bars" in asked.problems[0]
    daily, five = ({t.name: t for t in tool_definitions("developer", store)}["run_research_backtest"] for store in ("curated", TRACK))
    assert "compare_with" in daily.input_schema["properties"] and "`compare_with`" in daily.description
    assert "compare_with" not in five.input_schema["properties"] and "compare_with" not in five.description
