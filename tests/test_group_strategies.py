"""Strategies that read a signal which ranks a group of funds: from the finder's registration to
the evaluator's verdict on the holdout, with the submitted code in the sandbox and no model.

The store is a made-up market of seven funds. A fund's volume today says how it will do over the
next days against the others. F6 is listed late, F0 is the inverse fund of F4 and in no signal's
group. The tests that use `inst` share one instance and run in order: a holdout, once released,
stays released."""
import numpy as np
import pytest

from engine import tools
from engine.config import Instance
from engine.evaluation import SIGNAL_CHANGED, changed_signals, evaluate_strategy
from engine.groups import MIN_FUNDS, by_fund, columns, first_day, table
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.outcomes import GROUP_KIND
from engine.runs import end_run, start_run
from engine.sandbox import lockdown
from engine.sandbox.market import MarketData
from engine.sim.funds import allowed_funds
from engine.sim.measured import described, measured_start, without_value
from engine.storage import open_storage
from engine.tools.exploring import signals_named
from tests.stores import set_config, write_store
from tests.synth import FIRST_DAY_NUMBER as FIRST
from tests.synth import bars_frame, dividends_frame, splits_frame

SUPPORT = lockdown.support()
needs_sandbox = pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))
nan = np.nan


# ---------- the values, without a sandbox ----------

def test_a_groups_values_are_one_series_per_fund_outside_the_measurements():
    values = np.arange(12.0).reshape(3, 4)
    group = tuple("ABCD")
    split = by_fund(values, group)
    assert list(split) == list(group) and np.array_equal(table(split), values)
    one = np.arange(3.0)
    assert by_fund(one, None) is one and np.array_equal(table(one), one)
    read = columns({"sig-0002": one, "sig-0001": split})
    assert list(read) == ["sig-0002", "sig-0001:A", "sig-0001:B", "sig-0001:C", "sig-0001:D"]
    assert np.array_equal(read["sig-0001:C"], values[:, 2]) and columns(None) == {}


def market(bars: int, funds: str) -> MarketData:
    fields = ("open", "high", "low", "close", "raw_open", "raw_high", "raw_low", "raw_close", "volume")
    return MarketData(np.arange(bars), False, tuple(funds), {f: np.ones((bars, len(funds))) for f in fields})


def test_a_group_signal_starts_when_enough_funds_can_be_ranked_and_a_stand_in_covers_the_days_before():
    values = np.ones((10, 5))
    values[:3] = nan
    values[3:6, MIN_FUNDS - 1:] = nan                     # one fund too few until bar 6
    late, one = by_fund(values, tuple("ABCDE")), np.ones(10)
    assert first_day(late) == 6 and first_day(one) == 0
    m = market(10, "ABCDE")
    assert measured_start(m, {"late": late, "one": one}, {}, ["A"]) == 6
    assert described(m, 6, {"late": late, "one": one}, {}, ["A"])["last_to_start"] == ["late"]
    assert measured_start(m, {"late": late, "one": one}, {"late": "one"}, ["A"]) == 0
    assert without_value({"never": by_fund(values * nan, tuple("ABCDE"))}) == ["never"]


def test_a_change_in_one_fund_of_a_group_is_a_changed_signal():
    before = by_fund(np.ones((10, 5)), tuple("ABCDE"))
    longer = np.ones((14, 5))
    assert changed_signals({"s": before}, {"s": by_fund(longer, tuple("ABCDE"))}, market(10, "ABCDE")) == {}
    longer[7, 4] = 2
    assert changed_signals({"s": before}, {"s": by_fund(longer, tuple("ABCDE"))}, market(10, "ABCDE")) == {
        "s": {"bars_differing": 1, "first_day_differing": 7}}


def test_a_strategy_may_hold_every_fund_of_the_group_and_their_inverse_funds():
    cards = [{"outcome": {"kind": GROUP_KIND, "symbols": ["A", "B", "C"], "horizon": 1}},
             {"outcome": {"kind": "forward_return", "symbol": "D", "horizon": 1}}]
    assert set(allowed_funds(cards, {"X": "B", "Y": "Z"})) == {"A", "B", "C", "D", "X"}


def test_code_names_a_group_signal_by_any_of_its_funds():
    assert signals_named('def explore(data):\n    a = data.signal("sig-0002:F1")\n'
                         '    return {f: data.signal(f"sig-0001:{f}").iloc[-1] for f in data.symbols}, data.signal("sig-0002")\n'
                         ) == ["sig-0002", "sig-0001"]
    assert signals_named('def explore(data):\n    return {"sig-0001: a label": "sig-0001x"}\n') == []


def test_the_handoff_page_offers_a_group_signal_to_a_developer(calibration_instance, capsys):
    from tests.test_handoff import page, run
    ledger = Ledger(calibration_instance.ledger_dir)
    run(ledger, "f")
    ledger.write_signal({"run": "f", "store": "disguised", "status": "registered", "trial_id": "t", "seen_through": 2500,
                         "outcome": {"kind": GROUP_KIND, "symbols": list("ABCDE"), "horizon": 1}},
                        "def signal(data):\n    return 1\n")
    set_config(calibration_instance, "research", finder_unseen_bars=0)
    assert "--signal sig-0001" in page(calibration_instance, capsys, "f")


# ---------- from the finder to the holdout ----------

BARS, DEV, HELD, LATE = 1500, 1000, 300, 120
STORE = [f"F{i}" for i in range(7)]
GROUP = STORE[1:]
OUTCOME = {"kind": GROUP_KIND, "symbols": GROUP, "horizon": 1}
FUND_LIST = ", ".join(f'"{f}"' for f in GROUP)
SIGNAL = f'''def signal(data):
    return np.log(data.frame("volume", symbols=[{FUND_LIST}]))
'''
# the same up to 1,200 bars; on a longer history F3's values are others. Every bar the finder's
# run and the registration can see lies inside the 1,000 development bars, so it passes there
PEEKS = SIGNAL.replace("    return ", "    v = ") + '''    if len(v) > 1200:
        v["F3"] = -v["F3"]
    return v
'''
# Only F3 sees the next bar, and only after development. At each cut the last
# value becomes missing. The full run agrees with every development value.
LATE_PEEK = SIGNAL.replace("    return ", "    v = ") + '''    s = v["F3"]
    v["F3"] = s.where(np.arange(len(s)) < 1000, s.shift(-1))
    return v
'''
# holds the two funds ranked first, and trades only when they change
STRATEGY = '''PARAMS = {"funds": 2, "weight": 0.45}
SIGNALS = ["sig-0001"]
RANKED = [%s]


def decide(data, state, params):
    now = {f: state.signal(f"sig-0001:{f}").iloc[-1] for f in RANKED}
    first = sorted((f for f in now if math.isfinite(now[f])), key=lambda f: -now[f])[:int(params["funds"])]
    if set(first) == {f for f in data.symbols if state.shares[f] > 0}:
        return None
    return {f: params["weight"] for f in first}
''' % FUND_LIST
FORM = {"title": "t", "description": "d", "rationale": "r"}


@pytest.fixture(scope="module")
def inst(tmp_path_factory) -> Instance:
    rng = np.random.default_rng(4)
    z = rng.normal(size=(BARS, len(STORE)))
    for i in range(1, BARS):                              # it lasts, so an order filled a day late still pays
        z[i] = 0.9 * z[i - 1] + np.sqrt(1 - 0.9 ** 2) * z[i]
    move = 0.004 * rng.normal(size=(BARS, 1)) + 0.004 * rng.normal(size=z.shape)
    move[1:] += 0.003 * z[:-1]
    close = 50 * np.exp(np.cumsum(move, axis=0))
    folder = Instance(init_instance(tmp_path_factory.mktemp("group_strategies") / "inst", "calibration"))
    bars = bars_frame({s: close[:, i] for i, s in enumerate(STORE)}, calendar=False,
                      volumes={s: 1e8 * np.exp(0.3 * z[:, i]) for i, s in enumerate(STORE)})
    bars = bars[~((bars["ticker"] == "F6") & (bars["date"] < FIRST + LATE))]
    real = {f"R{i}": s for i, s in enumerate(STORE)}
    write_store(folder, "disguised", bars, splits_frame(), dividends_frame(), cap=FIRST + DEV - 1, mapping=real,
                finder_unseen_bars=HELD, strategy_funds_from_signals=True, min_independent_windows=30)
    set_config(folder, "universe", tradeable=list(real), non_traded=[], benchmark_fund="R1", inverse_of={"R0": "R4"})
    set_config(folder, "costs", cash_rate_source=None, cash_rate_flat_annual=0.02)
    set_config(folder, "research", bootstrap_samples=200, walk_forward_train_bars=400, walk_forward_test_bars=200,
               walk_forward_gap=2)
    config = folder.load_config("evaluation")
    config["stress"].update(missed_order_seeds=2, resampling_samples=50)
    config["evidence"].update(samples=200)
    set_config(folder, "evaluation", **config)
    return folder


def begin(inst, role, **more) -> str:
    return start_run(inst, open_storage(inst), role, "disguised", **more)["id"]


@pytest.fixture(scope="module")
def developer(inst) -> str:
    finder = begin(inst, "finder")
    for code in (SIGNAL, PEEKS, LATE_PEEK):
        tested = tools.test_signal(inst, finder, {"code": code, "outcome": OUTCOME})
        assert tested["status"] == "ok", tested
        card = tools.register_signal(inst, finder, {"trial_id": tested["trial_id"], "title": "t", "predicts": "p",
                                                    "reason": "r"})
        assert card["status"] == "ok", card
    end_run(inst, finder)
    assert [s["confirmation"]["status"] for s in Ledger(inst.ledger_dir).signals()] == ["confirmed"] * 3
    return begin(inst, "developer")


def ok(reply: dict) -> dict:
    assert reply["status"] == "ok", reply
    return reply["result"]


@needs_sandbox
@pytest.mark.heavy
def test_explore_and_chart_read_one_fund_of_a_group_signal(inst, developer):
    code = ('def explore(data):\n    return pd.DataFrame({f: data.signal(f"sig-0001:{f}").tail(3) - '
            'np.log(data.series(f, "volume")).tail(3) for f in ["F1", "F6"]})\n')
    rows = ok(tools.explore(inst, developer, {"code": code}))["table"]["rows"]
    assert len(rows) == 3 and all(abs(v) < 1e-9 for row in rows for v in row[-2:])
    code = 'def chart(data):\n    return {f: data.signal(f"sig-0001:{f}") for f in ["F1", "F6"]}\n'
    drawn = {s["name"]: s["points"] for s in ok(tools.chart(inst, developer, {"code": code}))["series"]}
    assert drawn == {"F1": DEV, "F6": DEV - LATE}                       # F6 is listed late
    whole = tools.explore(inst, developer, {"code": 'def explore(data):\n    return data.signal("sig-0001").tail(3)\n'})
    assert whole["status"] == "error" and "sig-0001:F1" in whole["error"]["message"]


@needs_sandbox
@pytest.mark.heavy
def test_a_group_signal_goes_from_the_developer_to_the_holdout(inst, developer):
    checked = ok(tools.check_constraints(inst, developer, {"code": STRATEGY}))
    assert checked["permitted"] is True, checked
    result = ok(tools.run_research_backtest(inst, developer, {"code": STRATEGY}))
    # F6 may be held, so the measurement starts when it is listed; the signal itself starts at once
    assert result["measured_from"]["bar"] == LATE and result["measured_from"]["last_to_start"] == ["F6"]
    # the same rule worked out from the data by the strategy itself gives the same result
    own = STRATEGY.replace('state.signal(f"sig-0001:{f}")', 'np.log(data.series(f, "volume"))')
    assert own != STRATEGY
    again = ok(tools.run_research_backtest(inst, developer, {"code": own}))
    for part in ("full_period", "walk_forward", "benchmarks"):
        assert again[part] == result[part]
    done = ok(tools.submit_strategy(inst, developer, dict(FORM, code=STRATEGY)))
    spec = Ledger(inst.ledger_dir).read_strategy(done["strategy_id"])
    assert spec["signals"] == ["sig-0001"]
    # the reviewer is given the card and the code of the signal
    reviewer = begin(inst, "evaluator", strategy_id=done["strategy_id"])
    read = ok(tools.call_tool(inst, reviewer, "read_submission", {"strategy_id": done["strategy_id"]}))
    assert [s["signal_id"] for s in read["signals"]] == ["sig-0001"]
    end_run(inst, reviewer)
    record = evaluate_strategy(inst, done["strategy_id"])
    assert record["holdout_released"] and record["verdict"] == "passed", record.get("failure") or record["verdict"]
    assert record["measured_from"]["bar"] == LATE


@needs_sandbox
@pytest.mark.heavy
def test_one_fund_changing_on_the_longer_history_fails_the_evaluation(inst, developer):
    code = STRATEGY.replace("sig-0001", "sig-0002")
    ok(tools.run_research_backtest(inst, developer, {"code": code}))
    done = ok(tools.submit_strategy(inst, developer, dict(FORM, code=code)))
    record = evaluate_strategy(inst, done["strategy_id"])
    assert record["verdict"] == "rejected" and record["failure_category"] == SIGNAL_CHANGED, record["failure"]


@needs_sandbox
@pytest.mark.heavy
def test_one_fund_looking_ahead_only_during_the_holdout_spends_the_test(inst, developer):
    code = STRATEGY.replace("sig-0001", "sig-0003")
    ok(tools.run_research_backtest(inst, developer, {"code": code}))
    done = ok(tools.submit_strategy(inst, developer, dict(FORM, code=code)))
    record = evaluate_strategy(inst, done["strategy_id"])
    assert record["verdict"] == "rejected" and record["failure_category"] == SIGNAL_CHANGED
    assert record["holdout_released"] and Ledger(inst.ledger_dir).holdout_release(record["checksum"])
    assert record["failure"] == {"gate": "holdout", "checks": ["holdout_signals_unchanged"]}
    changed = record["report"]["gates"][-1]["checks"][0]["numbers"]["changed"]["sig-0003"]
    days = changed["days_differing"]
    assert len(days) == changed["bars_differing"] >= 3
    assert FIRST + DEV <= days[0] == changed["first_day_differing"]
    assert days[-1] == FIRST + BARS - 2


@needs_sandbox
@pytest.mark.heavy
def test_what_a_strategy_may_not_do_with_a_group_signal(inst, developer):
    def one(read, fund):
        return ('PARAMS = {"w": 0.5}\nSIGNALS = ["sig-0001"]\n\n\ndef decide(data, state, params):\n'
                f'    if state.signal("{read}").iloc[-1] > 0:\n        return {{"{fund}": params["w"]}}\n    return {{}}\n')

    # read as a whole, or for a fund outside the group: refused before anything runs
    for read in ("sig-0001", "sig-0001:F0"):
        for tool in ("check_constraints", "run_research_backtest"):
            r = tools.call_tool(inst, developer, tool, {"code": one(read, "F1")})
            assert r["status"] == "rejected" and r["rejection"]["check"] == "signals" and r["trials"] == 0, r
            assert "read one fund at a time" in r["rejection"]["message"] and '"sig-0001:F1"' in r["rejection"]["message"]
    # F0 is the inverse of F4, a fund of the group: allowed
    assert ok(tools.check_constraints(inst, developer, {"code": one("sig-0001:F1", "F0")}))["permitted"] is True
    set_config(inst, "universe", inverse_of={})
    r = ok(tools.check_constraints(inst, begin(inst, "developer"), {"code": one("sig-0001:F1", "F0")}))
    assert r["permitted"] is False and r["breach"]["rule"] == "fund_not_named_by_signals", r


@needs_sandbox
@pytest.mark.heavy
def test_an_unconfirmed_group_signal_is_refused_like_any_other(inst, developer, monkeypatch):
    real = Ledger.read_signal

    def unclear(self, sid):
        card = real(self, sid)
        later = dict(card["unseen"]["measurements"], rank_correlation_range_90=[-0.1, 0.1])
        return dict(card, unseen=dict(card["unseen"], measurements=later))

    monkeypatch.setattr(Ledger, "read_signal", unclear)
    r = tools.check_constraints(inst, developer, {"code": STRATEGY})
    assert r["status"] == "rejected" and r["rejection"]["check"] == "signals" and r["trials"] == 0
    assert "sig-0001 is unconfirmed" in r["rejection"]["message"]
