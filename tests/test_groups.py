"""Signals that rank a group of funds (engine/groups.py): the measurement by hand and on made-up
markets, and one scripted finder run through the tool server with no model.

The tests that submit code need the runner's sandbox and are skipped without it. Those that use
`inst` share one instance and run in order."""
import json

import numpy as np
import pytest

from engine import tools
from engine.cli import main
from engine.config import Instance
from engine.groups import (MIN_FUNDS, compared, daily_correlations, date_range, measure_group, mirrored, most_similar,
                           remainder, usable_days)
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.outcomes import GROUP_KIND, GroupSpec, group_of, outcome_menu, parse_outcome, target_of
from engine.payoff import ADDED
from engine.runs import start_run
from engine.sandbox import lockdown
from engine.storage import open_storage
from tests import study_groups as study
from tests.agentkit import ledger_rows
from tests.stores import set_config, write_store
from tests.synth import bars_frame, dividends_frame, splits_frame
from tests.test_toolserver import call, with_client

SUPPORT = lockdown.support()
needs_sandbox = pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))
nan = np.nan


# ---------- the outcome ----------

FUNDS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]


def test_a_group_outcome_names_its_funds_in_any_order_and_everything_wrong_with_it_is_said_at_once():
    a = parse_outcome({"kind": GROUP_KIND, "symbols": FUNDS[:5][::-1], "horizon": 5}, FUNDS)
    assert a == parse_outcome({"kind": GROUP_KIND, "symbols": FUNDS[:5], "horizon": 5}, FUNDS)
    assert a.key() == '["forward_group_return",["AAA","BBB","CCC","DDD","EEE"],5]'
    assert parse_outcome(a.as_dict(), FUNDS) == a and group_of(a.as_dict()) == tuple(FUNDS[:5])
    assert group_of({"kind": "forward_return", "symbol": "AAA", "horizon": 1}) is None
    with pytest.raises(ValueError) as e:
        parse_outcome({"kind": GROUP_KIND, "symbols": ["AAA", "AAA", "ZZZ"], "symbol": "AAA", "horizon": 0}, FUNDS)
    for part in ("horizon must be", "not in list_universe: ZZZ", "more than once", "5 to 30 funds; it names 3",
                 "does not take outcome field(s): symbol"):
        assert part in str(e.value)
    # it claims the order: naming that changes nothing, and the other claim is refused
    assert parse_outcome(dict(a.as_dict(), claim="order"), FUNDS).key() == a.key() == target_of(a.key())
    for claim in ("payoff", "x", None, ["order"]):
        with pytest.raises(ValueError, match="claim must be order, or left out, for forward_group_return"):
            parse_outcome(dict(a.as_dict(), claim=claim), FUNDS)
    with pytest.raises(ValueError, match="needs outcome.symbols"):
        parse_outcome({"kind": GROUP_KIND, "horizon": 1}, FUNDS)
    with pytest.raises(ValueError, match="daily bars only"):
        parse_outcome({"kind": GROUP_KIND, "symbols": FUNDS, "horizon": 1}, FUNDS, interval="5m")
    assert GROUP_KIND in [k["kind"] for k in outcome_menu()["kinds"]]
    assert GROUP_KIND not in [k["kind"] for k in outcome_menu(interval="5m")["kinds"]]


def test_a_fund_and_its_inverse_are_named_only_when_both_are_in_the_group():
    spec = GroupSpec(tuple(FUNDS[:5]), 1)
    assert mirrored(spec, {"BBB": "AAA", "FFF": "CCC"}) == [("BBB", "AAA")] and mirrored(spec, {}) == []


# ---------- by hand ----------

# Seven days, five funds; E starts on the third day. Ranks are taken among the funds with both.
VALUES = np.array([[1, 2, 3, 4, nan],            # four funds, the same order as the outcomes: 1
                   [nan, 2, 3, 4, nan],          # three funds: too few, the day does not count
                   [1, 2, 3, 4, 5],              # the opposite order: -1
                   [1, 2, 3, 4, 5],              # two neighbours swapped twice: 1 - 6 x 4 / (5 x 24) = 0.8
                   [7, 7, 7, 7, 7],              # no order: the day does not count
                   [4, 3, 2, 1, 9],              # E has no outcome; the other four opposite: -1
                   [1, 1, 2, 3, 4]], dtype=float)     # a tie: ranks 1.5 1.5 3 4 5
OUTCOMES = np.array([[.1, .2, .3, .4, nan], [.1, .2, .3, .4, nan], [.5, .4, .3, .2, .1], [.2, .1, .4, .3, .5],
                     [.1, .2, .3, .4, .5], [.1, .2, .3, .4, nan], [.1, .2, .3, .4, .5]])
TIED = 9.5 / np.sqrt(9.5 * 10)


def by_hand(values=VALUES, outcomes=OUTCOMES, **more):
    flat = {"trailing_return": outcomes[::-1], "trailing_volatility": np.tile(np.arange(5.0), (len(values), 1))}
    return measure_group(values, outcomes, flat, list(range(100, 100 + len(values))), False,
                         GroupSpec(("A", "B", "C", "D", "E"), 1), **more)


def test_each_day_is_ranked_apart_and_the_result_is_the_mean_over_the_days_that_count():
    assert MIN_FUNDS == 4
    np.testing.assert_allclose(daily_correlations(VALUES, OUTCOMES), [1, -1, 0.8, -1, TIED])
    assert usable_days(VALUES, OUTCOMES).tolist() == [0, 2, 3, 5, 6]
    m = by_hand()
    assert m["usable_bars"] == m["independent_observations"] == 5 and m["bars"] == 7      # days, never funds
    assert m["rank_correlation"] == pytest.approx((1 - 1 + 0.8 - 1 + TIED) / 5)
    assert m["rank_correlation_range_90"] is None                                         # five days are too few
    # fund A: centred ranks multiplied, over the day's total: 2.25/5, -4/10, 2/10, -2.25/5, 3/sqrt(95)
    rows = {f["symbol"]: f for f in m["funds"]}
    assert rows["A"]["contribution"] == pytest.approx((0.45 - 0.4 + 0.2 - 0.45 + 3 / np.sqrt(95)) / 5)
    assert sum(f["contribution"] for f in m["funds"]) == pytest.approx(m["rank_correlation"])
    assert rows["A"]["days"] == 5 and rows["E"]["days"] == 3
    c = m["coverage"]
    assert (c["first_usable_bar"], c["days_with_too_few_funds"], c["days_without_an_order"]) == (100, 1, 1)
    assert c["funds_per_usable_day"] == pytest.approx((4 + 5 + 5 + 4 + 5) / 5)
    # without the largest contributor the rest are ranked again; days now short of four funds drop out
    out = m["without_largest_contributor"]
    keep = [i for i, f in enumerate("ABCDE") if f != out["symbol"]]
    assert out["symbol"] == max(rows, key=lambda s: rows[s]["contribution"])
    assert out["rank_correlation"] == pytest.approx(daily_correlations(VALUES[:, keep], OUTCOMES[:, keep]).mean())


def test_a_signal_with_no_usable_day_has_no_result():
    m = by_hand(np.full((7, 5), nan))
    assert m["usable_bars"] == 0 and m["rank_correlation"] is None and m["without_largest_contributor"] is None
    assert m["baseline"]["partial_rank_correlation"] is None and m["coverage"]["first_usable_bar"] is None


def test_the_range_resamples_days_so_copies_of_the_funds_are_no_more_evidence():
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(400, 5)), rng.normal(size=(400, 5))
    one, two = (date_range(daily_correlations(np.hstack([a] * k), np.hstack([b] * k)), 1)
                for k, a, b in ((1, x, y), (4, x, y)))
    assert two == pytest.approx(one, abs=0.01)          # twenty columns, the same five funds: the same range
    day = daily_correlations(x, y)
    low, high = date_range(day, 1)
    assert high - low == pytest.approx(2 * 1.645 * day.std() / 20, rel=0.15)              # the mean of 400 days
    slow = date_range(day, 20)
    assert slow is not None and date_range(day[:79], 20) is None                          # needs two blocks of 40
    # nearly every day at the limit: most resamples miss the one other day, and the range stays a range
    low, high = date_range(np.append(np.ones(199), -1.0), 20)
    assert -1 <= low <= high <= 1


# ---------- made-up markets ----------

def test_the_mean_over_days_is_confirmed_by_chance_about_one_time_in_twenty():
    for horizon in (1, 20):          # the whole table is in tests/study_groups.py
        share = np.mean([study.chance("one fund twice as volatile", "slow noise", horizon, s) for s in range(400)])
        assert 0.02 <= share <= 0.085, horizon


def test_a_faint_effect_in_every_fund_is_confirmed_in_at_least_80_percent_of_markets():
    assert np.mean([study.power(6, 0.6, s) for s in range(200)]) >= 0.8


def test_one_fund_that_supplies_everything_shows_as_such():
    seen = [study.one_fund(s) for s in range(40)]
    share = {k: np.mean([r[k] for r in seen]) for k in seen[0]}
    assert share["looks good"] >= 0.9 and share["names the fund"] >= 0.95 and share["nothing left without it"] >= 0.75


@pytest.mark.parametrize("risks", list(study.RISKS))
def test_the_riskiest_fund_first_in_a_rising_market_adds_nothing_to_the_volatility_baseline(risks):
    seen = [study.riskiest_first(risks, 60, s) for s in range(60)]
    share = {k: np.mean([r[k] for r in seen]) for k in seen[0]}
    assert share["looks good"] >= 0.5 and share["seems to add to the baselines"] <= 0.15


def test_what_a_signal_adds_survives_when_it_is_really_there():
    rng = np.random.default_rng(1)
    risk = np.tile(np.arange(6.0), (1500, 1))
    s = rng.normal(size=risk.shape)
    y = 0.3 * risk + 0.3 * s + rng.normal(size=risk.shape)
    assert date_range(remainder(s + risk, y, [risk]), 1)[0] > 0.1
    assert remainder(risk * 2 + 1, y, [risk]) is None                    # nothing of it is left


# ---------- two groups that differ ----------

def test_groups_are_compared_when_they_share_half_of_the_smaller_one():
    rng = np.random.default_rng(2)
    wide = rng.normal(size=(300, 12))
    names = tuple("ABCDEFGHIJKL")

    def other(first, last, values=wide):
        return {"signal_id": f"{first}-{last}", "group": names[first:last], "values": values[:, first:last],
                "outcome_key": "x"}

    spec = GroupSpec(names[:6], 1)
    each = {e["signal_id"]: e for e in compared(wide[:, :6], spec, [
        other(0, 7), other(3, 9), other(4, 12), other(0, 6, rng.normal(size=(300, 12))), other(0, 12, -wide)])}
    assert each["0-7"]["rank_correlation"] == pytest.approx(1) and each["0-7"]["shared_funds"] == 6
    assert each["0-12"]["rank_correlation"] == pytest.approx(-1)
    assert each["3-9"]["rank_correlation"] == pytest.approx(1)           # three of six: half
    assert each["4-12"] == {"signal_id": "4-12", "title": None, "rank_correlation": None, "same_outcome": False,
                            "shared_funds": 2, "shared_bars": 0, "share_of_this": None, "share_of_other": None}
    assert abs(each["0-6"]["rank_correlation"]) < 0.1
    assert most_similar(list(each.values()))["signal_id"] in ("0-7", "3-9", "0-12")
    assert most_similar([]) is None and most_similar([each["4-12"]]) is None
    # the reply counts only those that could be compared
    y = rng.normal(size=(300, 6))
    m = measure_group(wide[:, :6], y, {"trailing_return": y[::-1]}, list(range(300)), False, spec,
                      [other(0, 7), other(4, 12)])
    assert m["registered"]["compared"] == 1 and len(m["registered"]["rank_correlations"]) == 2
    assert m["registered"]["closest_same_outcome"] is m["registered"]["partial_usable_bars"] is None
    # a ranking every tenth day beside one every fourth: they meet every twentieth, and each has windows of its own
    spaced = [np.where((np.arange(300) % k == 0)[:, None], wide[:, :6], nan) for k in (10, 4)]
    m = measure_group(spaced[0], y, {"trailing_return": y[::-1]}, list(range(300)), False, GroupSpec(names[:6], 5),
                      [{**other(0, 6), "values": spaced[1], "outcome_key": GroupSpec(names[:6], 5).key()}], samples=10)
    beside = m["registered"]["closest_same_outcome"]
    assert (beside["shared_bars"], beside["share_of_this"], beside["share_of_other"]) == (15, 0.5, 0.2) and beside["shared_funds"] == 6
    assert m["registered"]["partial_usable_bars"] == 15 and m["usable_bars"] == m["independent_observations"] == 30


# ---------- the tools, through the server, with no model ----------

STORE = [f"F{i}" for i in range(1, 10)]                   # made-up names of the store
REAL = [f"R{i}" for i in range(1, 10)]
BARS, HELD, LATE = 1100, 400, 150
GROUP = {"kind": GROUP_KIND, "symbols": STORE[:6], "horizon": 1}
SOUND = '''def signal(data):
    v = data.frame("volume", symbols=[%s])
    return np.log(v), {"funds": float(v.shape[1])}
'''
# honest in five funds; the sixth reads the next day
PEEKS_IN_ONE = '''def signal(data):
    v = data.frame("volume", symbols=[%s]).copy()
    v["F6"] = data.series("F6").shift(-1)
    return v
'''


def names(funds) -> str:
    return ", ".join(f'"{f}"' for f in funds)


@pytest.fixture(scope="module")
def inst(tmp_path_factory) -> Instance:
    """Nine funds with a common move. A fund's volume today says a little about its next day
    against the others. F6 starts late; F9 is said to be the inverse of F1."""
    rng = np.random.default_rng(8)
    z = rng.normal(size=(BARS, 9))
    move = 0.008 * rng.normal(size=(BARS, 1)) + 0.006 * rng.normal(size=(BARS, 9))
    move[1:] += 0.002 * z[:-1]
    close = 50 * np.exp(np.cumsum(move, axis=0))
    folder = Instance(init_instance(tmp_path_factory.mktemp("groups") / "inst", "calibration"))
    bars = bars_frame({s: close[:, i] for i, s in enumerate(STORE)}, calendar=False,
                      volumes={s: 1e6 * np.exp(0.3 * z[:, i]) for i, s in enumerate(STORE)})
    bars = bars[~((bars["ticker"] == "F6") & (bars["date"] < bars["date"].min() + LATE))]
    write_store(folder, "disguised", bars, splits_frame(), dividends_frame(), cap=int(bars["date"].max()),
                mapping=dict(zip(REAL, STORE)), finder_unseen_bars=HELD, strategy_funds_from_signals=True,
                min_independent_windows=30)
    set_config(folder, "universe", tradeable=REAL[:8], non_traded=REAL[8:], benchmark_fund="R1", inverse_of={"R9": "R1"})
    set_config(folder, "costs", cash_rate_source=None, cash_rate_flat_annual=0.02)
    set_config(folder, "research", bootstrap_samples=200)
    return folder


def new_run(inst, role="finder") -> str:
    return start_run(inst, open_storage(inst), role, "disguised")["id"]


@pytest.fixture(scope="module")
def finder(inst) -> str:
    return new_run(inst)


CARD = {"title": "Volume order", "predicts": "the next day's order", "reason": "made up"}


@needs_sandbox
def test_a_scripted_finder_lists_tests_and_registers_and_never_sees_the_held_back_result(inst, finder, capsys):
    async def work(client):
        docs = {}
        docs["list"], _ = await call(client, "list_universe")
        docs["test"], _ = await call(client, "test_signal", {"code": SOUND % names(STORE[:6]), "outcome": GROUP})
        docs["register"], _ = await call(client, "register_signal", dict(CARD, trial_id=docs["test"]["trial_id"]))
        docs["ledger"], _ = await call(client, "search_ledger")
        docs["card"], _ = await call(client, "search_ledger", {"id": docs["register"]["result"]["signal_id"]})
        return docs

    docs = with_client(inst, finder, work)
    assert {d["status"] for d in docs.values()} == {"ok"}, docs
    kinds = {k["kind"]: k for k in docs["list"]["result"]["outcome_menu"]["kinds"]}
    assert "one column per fund" in kinds[GROUP_KIND]["what"]
    r = docs["test"]["result"]
    m = r["measurements"]
    assert docs["test"]["trials"] == 2 == r["trials_counted"] and r["free_form"] == {"funds": 6.0}    # one test, one number
    assert r["outcome"] == GROUP and m["rank_correlation_range_90"][0] > 0
    assert set(ADDED) & set(m) == {"delay"} and "trading_cost" not in m    # the rest of the fuller reply is for one fund or pair
    bars = BARS - HELD
    assert m["bars"] == bars and m["usable_bars"] == bars - 2 == r["registration"]["independent_windows"]
    assert {f["symbol"]: f["days"] for f in m["funds"]} == dict.fromkeys(STORE[:5], bars - 2) | {"F6": bars - 2 - LATE}
    # the held-back result is on the card and nowhere in what the finder was sent
    stored = Ledger(inst.ledger_dir).read_signal("sig-0001")
    later = stored["unseen"]["measurements"]
    assert later["bars"] == HELD and stored["confirmation"]["status"] == "confirmed" and stored["outcome"] == GROUP
    # it is judged by the range it was measured with, and the owner's re-check leaves it alone
    assert "judged" not in stored["unseen"]
    assert main(["recheck-signals", "--instance", str(inst.path), "--store", "disguised", "--record"]) == 0
    said = capsys.readouterr().out
    assert "left alone, confirmed. It ranks a group of funds, and the rule for those has not changed." in said
    assert Ledger(inst.ledger_dir).read_signal("sig-0001") == stored
    sent = json.dumps([docs["register"], docs["ledger"], docs["card"]])
    assert "confirm" not in sent and str(later["rank_correlation"]) not in sent
    assert set(docs["register"]["result"]["unseen"]) == {"bars", "note"}
    assert set(docs["card"]["result"]["item"]["unseen"]) == {"note"}
    row = ledger_rows(docs["ledger"]["result"])["sig-0001"]
    assert row["rank_correlation"] == round(m["rank_correlation"], 3) and row["predicts"].startswith(",".join(GROUP["symbols"]))


@needs_sandbox
def test_a_group_signal_works_with_ta_and_its_values_can_be_studied_whole_and_fund_by_fund(inst, finder):
    frame = f'data.frame("volume", symbols=[{names(STORE[:6])}])'
    by_hand = (f"def signal(data):\n    v = {frame}\n    v = v / v.shift(1).rolling(5).mean()\n"
               "    return (v.rank(axis=1) - 1).div(v.notna().sum(axis=1) - 1, axis=0)\n")
    with_ta = f"def signal(data):\n    return ta.rank_across(ta.vs_usual({frame}, 5))\n"
    a, b = (tools.test_signal(inst, finder, {"code": code, "outcome": GROUP}) for code in (by_hand, with_ta))
    assert a["status"] == b["status"] == "ok", (a, b)
    measured = [d["result"]["measurements"] for d in (a, b)]
    assert measured[0]["rank_correlation"] == pytest.approx(measured[1]["rank_correlation"], abs=1e-12)
    assert measured[0]["usable_bars"] == measured[1]["usable_bars"] and measured[0]["funds"] == measured[1]["funds"]

    # `study` reads what came later, so a group signal may not use it either
    refused = tools.test_signal(inst, finder, {"code": f"def signal(data):\n    study.outcome(data, {{}})\n    return {frame}\n",
                                               "outcome": GROUP})
    assert refused["status"] == "rejected" and refused["trials"] == 0 and "'study' works in explore" in json.dumps(refused)

    # in explore the whole group gives the figures of the test, and each fund may be looked at apart
    code = with_ta.replace("def signal(data):\n    return ", "def explore(data):\n    values = ") + "    return study.screen(data, values, %s, same_fund=True)\n"
    whole = tools.explore(inst, finder, {"code": code % GROUP})
    assert whole["status"] == "ok" and whole["trials"] == 1, whole
    row = dict(zip(whole["result"]["table"]["columns"], whole["result"]["table"]["rows"][0]))
    assert row["rank_correlation"] == measured[1]["rank_correlation"] and row["days"] == measured[1]["usable_bars"]
    assert row["independent"] == round(measured[1]["independent_observations"], 1)
    each = tools.explore(inst, finder, {"code": code % {"kind": "forward_return", "symbol": STORE[:6], "horizon": 1}})
    assert each["status"] == "ok" and sorted(each["result"]["table"]["index"]) == STORE[:6], each


@needs_sandbox
def test_reading_later_data_in_one_fund_only_is_caught(inst, finder):
    r = tools.test_signal(inst, finder, {"code": PEEKS_IN_ONE % names(STORE[:6]), "outcome": GROUP})
    assert r["status"] == "rejected" and r["rejection"]["check"] == "look_ahead" and r["trials"] == 1
    # and one that does so only on the bars held back from the finder
    code = PEEKS_IN_ONE.replace("    v[", f"    if len(v) > {BARS - HELD}:\n        v[") % names(STORE[:6])
    t = tools.test_signal(inst, finder, {"code": code, "outcome": GROUP})
    assert t["status"] == "ok"
    r = tools.register_signal(inst, finder, dict(CARD, trial_id=t["trial_id"]))
    assert r["status"] == "rejected" and r["rejection"]["check"] == "read_later_data"


@needs_sandbox
def test_what_the_code_must_return_and_which_groups_are_refused(inst, finder):
    def send(code, **outcome):
        return tools.test_signal(inst, finder, {"code": code, "outcome": dict(GROUP, **outcome)})

    series = send('def signal(data):\n    return data.series("F1")\n')
    assert series["status"] == "error" and "one column per fund" in series["error"]["message"] and series["trials"] == 1
    short = send(SOUND % names(STORE[:5]))
    assert short["status"] == "error" and "missing: F6" in short["error"]["message"]
    inverse = send(SOUND % names(STORE[4:]), symbols=STORE[:1] + STORE[5:])
    assert inverse["rejection"]["check"] == "input" and "F9 is the inverse of F1" in inverse["rejection"]["message"]
    assert inverse["trials"] == 0
    payoff = send(SOUND % names(STORE[:6]), claim="payoff")
    assert payoff["rejection"]["check"] == "input" and "claims an order and nothing else" in payoff["rejection"]["message"]
    assert payoff["trials"] == 0
    assert send(SOUND % names(STORE[5:]), symbols=STORE[4:])["status"] == "error"          # F9 without F1 is no pair


@needs_sandbox
def test_duplicates_and_comparison_between_groups_and_not_with_one_fund_signals(inst, finder):
    def add(code, outcome):
        t = tools.test_signal(inst, finder, {"code": code, "outcome": outcome})
        assert t["status"] == "ok", t
        r = tools.register_signal(inst, finder, dict(CARD, trial_id=t["trial_id"]))
        assert r["status"] == "ok", r
        return t["result"]["measurements"]["registered"], r["result"]

    one = {"kind": "forward_return", "symbol": "F2", "horizon": 1}
    before, single = add('def signal(data):\n    return data.series("F2", "volume")\n', one)
    assert before["compared"] == 0 and single["status"] == "registered" and single["most_similar"] is None
    # one fund more: the same ranking again
    seen, wider = add(SOUND % names(STORE[:7]), dict(GROUP, symbols=STORE[:7]))
    assert seen["compared"] == 1 and seen["most_similar"]["shared_funds"] == 6
    assert wider["status"] == "duplicate" and wider["duplicate_of"] == "sig-0001"
    # the same group with another formula: compared, and not a duplicate
    seen, other = add('def signal(data):\n    return data.frame(symbols=[%s]).pct_change(20)\n' % names(STORE[:6]), GROUP)
    assert seen["same_outcome_signals"] == ["sig-0001"] and seen["partial_rank_correlation"] is not None
    assert other["status"] == "registered" and abs(other["most_similar"]["rank_correlation"]) < 0.5
    # beyond the first one, whose order is the same but for one fund it does not rank, and beyond a formula
    def beyond(*named):
        return tools.test_signal(inst, finder, {"code": SOUND % names(STORE[:7]), "outcome": dict(GROUP, symbols=STORE[:7]), "beyond": list(named)})
    volume = "def signal(data):\n    return data.frame('volume', symbols=[%s])\n" % names(STORE[:7])
    for named in ("sig-0001", volume):
        got = beyond(named)
        assert got["status"] == "ok" and got["trials"] == 2, got
        block = got["result"]["measurements"]["beyond"]
        assert block["usable_bars"] > 0 and block["taken_out"][0] == "baseline"
        left = block["partial_rank_correlation"]                      # the same order: next to nothing is left
        assert left is None or abs(left) < 0.05 < abs(got["result"]["measurements"]["baseline"]["partial_rank_correlation"])
    for named, check, said in ((single["signal_id"], "signals", "gives one value a day"), ("sig-0001:F1", "signals", "gives one value a day")):
        refused = beyond(named)
        assert refused["rejection"]["check"] == check and said in refused["rejection"]["message"], refused
    # one fund of a group signal, for an outcome of one fund
    t = tools.test_signal(inst, finder, {"code": 'def signal(data):\n    return data.series("F2").pct_change(9)\n', "outcome": one,
                                         "beyond": ["sig-0001:F2"]})
    assert t["status"] == "ok" and t["result"]["measurements"]["beyond"]["taken_out"] == ["baseline", "sig-0001:F2"]
    whole = tools.test_signal(inst, finder, {"code": 'def signal(data):\n    return data.series("F2")\n', "outcome": one, "beyond": ["sig-0001"]})
    assert whole["rejection"]["check"] == "signals" and "name one of its funds, such as sig-0001:" in whole["rejection"]["message"]
    # beside group signals, a second claim is still looked for among one-fund signals alone
    t = tools.test_signal(inst, finder, {"code": 'def signal(data):\n    return data.series("F2", "volume")\n',
                                         "outcome": dict(one, claim="payoff")})
    assert t["status"] == "ok" and t["result"]["measurements"]["registered"]["compared"] == 1
    r = tools.register_signal(inst, finder, dict(CARD, trial_id=t["trial_id"]))
    assert r["status"] == "rejected" and r["rejection"]["check"] == "claim"
    assert single["signal_id"] in r["rejection"]["message"]
