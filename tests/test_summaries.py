"""What the summaries of the long replies say (engine/tools/summaries.py), and above all what they may not leave to the report: every word
that speaks against a result. The tests go through whole results of the tools and not through a list of warnings, so that a warning somebody
adds later is asked after too. Who may open a report is in tests/test_reports.py."""
import copy
import json
import re

import pytest

from engine import tools
from engine.agents.toolserver import ToolSession
from engine.runs import end_run, start_run
from engine.sandbox import lockdown
from engine.series import entry
from engine.storage import open_storage
from engine.tools import beside_mix, how_strong, intraday, outlook, overlap, strategies, summaries, sweep, time_shift, what_it_did
from engine.tools.records import GROUPS
from engine.tools.reports import SETTING, TOOL, size
from engine.tools.summaries import MORE, said, summary
from tests.agentkit import ledger_rows
from tests.stores import set_config
from tests.test_evaluation_wiring import FORM, OUTCOME, SIGNAL
from tests.test_intraday_developer import CODE, developer  # noqa: F401
from tests.test_ledger_search import FUNDS, MadeUp, a_thousand, inst  # noqa: F401
from tests.test_registered_check import planted

needs_sandbox = pytest.mark.skipif(not lockdown.support()["ok"], reason="runner isolation is not available here")
LIMIT = 15_000                     # characters: no reply of a tool is longer as it comes
CLAIMS = ("return", "lower_risk", "steady_growth", "falling_markets")
STRATEGY = '''PARAMS = {"weight": 0.8, "low": 0.0, "other": 0.1, "every": 5}
SIGNALS = ["sig-0001"]

def decide(data, state, params):
    value = state.signal("sig-0001").iloc[-1]
    if not value == value:
        return {}
    return {"SC": params["weight"]} if value > params["low"] else {"EQ": params["other"]} if len(data.days) % int(params["every"]) else {}
'''
TWENTY = {"weight": [0.3, 0.4, 0.6, 0.8], "low": [0.0, 0.001, 0.002, 0.003, 0.004]}
# names from the data stand in these, such as years, funds and parameters: a number under a new one of them is a figure like the others
BY_THE_DATA = ("by_year", "params", "parameters", "grid", "mix_weights", "fair_benchmark_weights", "share_of_days_by_funds_held_at_once", "texts")


def nodes(document, at=()):
    if isinstance(document, dict):
        yield at
    if isinstance(document, (dict, list)):
        for key, value in document.items() if isinstance(document, dict) else enumerate(document):
            yield from nodes(value, (*at, key))


def leaves(document, at=()):
    if isinstance(document, (dict, list)) and document:
        for key, value in document.items() if isinstance(document, dict) else enumerate(document):
            yield from leaves(value, (*at, key))
    else:
        yield at, document


def put(document, at, value):
    out = place = copy.deepcopy(document)
    for key in at[:-1]:
        place = place[key]
    place[at[-1]] = value
    return out


def text(document) -> str:
    return json.dumps(document, ensure_ascii=False)


def last_name(at) -> str | None:
    return next((key for key in reversed(at) if isinstance(key, str)), None)


# ---------- results of the tools ----------

def a_call(session, name, **args) -> tuple:
    """(tool, its full result, the order of its rows, the reply that the agent gets, its input)."""
    reply = session.call(name, args).document
    assert reply["status"] == "ok", reply
    short = reply["result"]
    if "report" not in short:
        return name, short, None, short, args
    full = session.call(TOOL, {"report": short["report"]["number"]}).document["result"]["content"]
    return name, full, None, short, args


@pytest.fixture(scope="module")
def market(tmp_path_factory):
    """Daily bars, every feature on."""
    made, cap, last = planted(tmp_path_factory.mktemp("summaries") / "inst", finder_unseen_bars=300, min_independent_windows=0, backtest_details=True,
                              backtest_time_shift=True, strength_shown=True, **{SETTING: True})
    settings = made.load_config("evaluation")
    set_config(made, "evaluation", steady_growth={**settings["steady_growth"], "plain_mix": {"EQ": 0.6, "BD": 0.4}})
    return made


@pytest.fixture(scope="module")
def daily(market):
    """Calls of a finder and a developer on daily bars."""
    made = market
    finder = ToolSession(made, start_run(made, open_storage(made), "finder", "curated")["id"])
    found = {"finder's universe": a_call(finder, "list_universe")}
    for window in (250, 200):
        code = SIGNAL.replace("rolling(250)", f"rolling({window})")
        doc = finder.call("test_signal", {"code": code, "outcome": OUTCOME}).document
        card = finder.call("register_signal", {"trial_id": doc["trial_id"], "title": "t", "predicts": "SC's next day", "reason": "planted"}).document
        assert card["status"] == "ok", card
    found["a test"] = a_call(finder, "test_signal", code=SIGNAL, outcome=OUTCOME)
    end_run(made, finder.run_id)
    session = ToolSession(made, start_run(made, open_storage(made), "developer", "curated")["id"])
    found["developer's universe"] = a_call(session, "list_universe")
    found["a signal's card"] = a_call(session, "search_ledger", id="sig-0001")
    for claim in CLAIMS:
        found[claim] = a_call(session, "run_research_backtest", code=STRATEGY, claim=claim, grid=TWENTY if claim == "return" else {"weight": [0.4, 0.8]},
                                             **({"time_shift": True} if claim == "return" else {}))
    sent = session.call("submit_strategy", dict(FORM, code=STRATEGY)).document
    assert sent["status"] == "ok", sent
    end_run(made, session.run_id)
    session = ToolSession(made, start_run(made, open_storage(made), "developer", "curated")["id"])
    found["a strategy's card"] = a_call(session, "search_ledger", id=sent["result"]["strategy_id"])
    found["beside an earlier strategy"] = a_call(session, "run_research_backtest", code=STRATEGY.replace("0.8", "0.7"))
    end_run(made, session.run_id)
    return found


@pytest.fixture(scope="module")
def five_minutes(developer):  # noqa: F811
    set_config(developer, "research", backtest_details=True, backtest_time_shift=True, strength_shown=True, **{SETTING: True})
    session = ToolSession(developer, start_run(developer, open_storage(developer), "developer", "intraday")["id"])
    found = {"universe": a_call(session, "list_universe"), "a signal's card": a_call(session, "search_ledger", id="sig-0001"),
             "a backtest": a_call(session, "run_research_backtest", code=CODE.replace('"size": 1', '"size": 0.8'), grid={"size": [0.5, 0.8]}, time_shift=True)}
    end_run(developer, session.run_id)
    return found


@pytest.fixture(params=["daily", "five_minutes"])
def results(request):
    return request.getfixturevalue(request.param)


@needs_sandbox
@pytest.mark.heavy
@pytest.mark.parametrize("store", ["curated", "intraday"])
def test_a_report_is_the_reply_without_the_switch_key_by_key(store, market, daily, developer):  # noqa: F811
    """The universe's and the list's are compared in tests/test_reports.py."""
    grid, made = ({"weight": [0.4, 0.8]}, market) if store == "curated" else ({"size": [0.5, 1]}, developer)
    calls = {"developer": [("search_ledger", {"id": "sig-0001"}), ("run_research_backtest", {"code": STRATEGY if store == "curated" else CODE, "grid": grid})]}
    if store == "curated":
        calls["developer"].insert(0, ("search_ledger", {"id": "str-0001"}))
        calls["finder"] = [("test_signal", {"code": SIGNAL, "outcome": OUTCOME})]
    for role, asked in calls.items():
        got = {}
        for on in (True, False):
            set_config(made, "research", **{SETTING: on})
            session = ToolSession(made, start_run(made, open_storage(made), role, store)["id"])
            got[on] = [a_call(session, name, **args) for name, args in asked]
            end_run(made, session.run_id)
        set_config(made, "research", **{SETTING: True})
        for (name, full, _order, short, _args), (_, whole, _, plain, _) in zip(got[True], got[False]):
            assert "report" in short and "report" not in plain and json.loads(text(full)) == json.loads(text(whole)), name


def content(tool, full) -> str:
    return text(summary(tool, full, {}).content)


# ---------- nothing that speaks against a result stands in the report alone ----------

@needs_sandbox
@pytest.mark.heavy
def test_a_warning_that_somebody_adds_anywhere_is_in_the_summary(results):
    """A new name at every place of every result: with a text, a check that was not passed, and a count."""
    for name, (tool, full, _order, _short, _args) in results.items():
        for at in nodes(full):
            for value in ("a made-up warning", False, 3):
                if value == 3 and value is not False and last_name(at) in BY_THE_DATA or last_name(at) == "texts":
                    continue
                got = content(tool, put(full, (*at, "made_up"), value))
                a_name = {"ta", "functions", "kinds"} & set(at) and "made_up" in got           # of a function or a kind of outcome
                assert re.search(r'made_up": ' + re.escape(text(value)), got) or a_name, (name, at, value)


@needs_sandbox
@pytest.mark.heavy
def test_a_check_that_was_not_passed_and_a_count_of_failures_are_in_the_summary(results):
    counts = ("failed", "missed_orders", "flat_breaches", "settings_without_a_row", "signal_non_finite")
    asked = set()
    for name, (tool, full, _order, _short, _args) in results.items():
        before = content(tool, full)
        for at, value in leaves(full):
            if value is True and at not in (("schedule", "flat"),):                # the strategy's own declaration
                assert content(tool, put(full, at, False)) != before, (name, at)
            if at[-1] in counts:
                asked.add(at[-1])
                assert "77123" in content(tool, put(full, at, 77123)), (name, at)
    assert len(asked) > 1


# texts that say what a figure is or how it is measured, whatever the result
EXPLAINS = (strategies.MEASURED_NOTE, strategies.MEASURED_NOTE_SESSIONS, sweep.NOTE, sweep.NOTE_CLAIM, beside_mix.NOTE, beside_mix.NOTE_BY_YEAR, intraday.BESIDE_NOTE,
            intraday.OUTLOOK_NOTE, overlap.NOTE, outlook.NOTE, outlook.FIGURES, outlook.RISK, what_it_did.NOTE, what_it_did.SESSIONS, what_it_did.FALLS,
            time_shift.NOTE, time_shift.SESSIONS_NOTE)
NAMES_A_FIGURE = ("rule", "holdout_bars_needed_is", "kept_of", "baseline", "exit")


@needs_sandbox
@pytest.mark.heavy
def test_every_sentence_of_a_result_is_in_its_summary_unless_it_explains_a_figure(results):
    for name, (tool, full, _order, short, _args) in results.items():
        if tool == "list_universe":
            continue
        got = text(short)
        for at, value in leaves(full):
            if not isinstance(value, str) or len(value.split()) < 4 or text(value)[1:-1] in got:
                continue
            if last_name(at) in NAMES_A_FIGURE:
                assert at[-1] != "rule" or full["outlook"]["screen"]["rules"][at[-2]]["passed"] is True, (name, at)
            elif at[0] == "sweep" and at[1] in ("full_period", "walk_forward"):
                assert at[-1] == 0                                                                     # the name of a row
            else:
                left = said({"note": value}, {"note": summaries.text(*EXPLAINS)}).get("note", "")              # what stands there besides
                assert at[-1] == "note" and text(left)[1:-1] in got, (name, at, value)
        cautions = [c for c in (*sweep.CAUTIONS, intraday.OUTLOOK_NOTE.partition(". ")[2]) if text(c)[1:-1] in text(full)]
        assert all(text(c)[1:-1] in got for c in cautions), name
        assert "all is well" not in got and summary(tool, full, {}).left_out == short["report"]["left_out"] and "report" in short["report"]["left_out"]


# one of each kind that the parts of a backtest can give, and where it stands
REASONS = {
    ("nearby_parameters", 0): {"parameter": "weight", "value": 0.9, "breach": {"rule": "too_many_orders", "day": "2019-01-02", "message": "24 orders in a week"}},
    ("outlook",): {"note": outlook.NOTE, "unavailable": "the evaluator's settings file is missing"},
    ("outlook", "evidence"): {"unavailable": "the holdout after this run's last day has 3 bar(s)"},
    ("outlook", "expected_result"): {"unavailable": "the edge passes the screen, but the evidence check cannot be worked out"},
    ("outlook", "edge"): {"t_unavailable": "too few returns"}, ("sweep",): {"unavailable": "no setting of the grid runs through the full period"},
    ("overlap",): {"unavailable": "the edge is measured as the outlook does, and the outlook is unavailable"},
    ("overlap", "left_out"): "3 recorded strategies could not be read", ("expected_from_here",): {"unavailable": how_strong.NO_FIGURE},
    ("expected_from_here", how_strong.AGAIN, "late_fill"): {"broke_off": "the strategy broke a rule"},
    ("time_shift",): {"unavailable": "the strategy reads no signal"}, ("undeclared_numbers",): [{"line": 7, "number": 0.5}],
    ("what_it_did", "orders_missed"): {"cash": 440}, ("looks_like_a_fault",): "a fund was held on no day", ("walk_forward", "one_block"): "One test block is a small sample",
    ("benchmarks", "moving_average"): {"unavailable": "too short a history"}, ("walk_forward", "blocks", 0, "test", "missed_orders"): 441,
    ("outlook", "maximum_risk", "within_declared"): False, ("outlook", "screen", "passes"): False}


@needs_sandbox
@pytest.mark.heavy
def test_every_reason_why_a_part_of_a_backtest_is_missing_or_bad_is_in_the_summary(daily):
    tool, full, *_ = daily["return"]
    for at, value in REASONS.items():
        got = content(tool, put(full, at, value))
        for path, leaf in leaves(value):
            assert path[-1:] == ("note",) or text(leaf).strip('"') in got, (at, path, leaf)
    for part in ("outlook", "sweep", "overlap", "expected_from_here", "time_shift", "benchmarks", "what_it_did", "walk_forward", "stress"):       # nor does one that is not there
        content(tool, {k: v for k, v in full.items() if k != part})


def test_what_is_said_is_all_but_known_figures():
    words = {"known": None, "count": summaries.if_any, "years": summaries.each, "shown": summaries.shown, "inner": {"own": None}}
    assert said({"known": 1, "count": 0, "years": {"2020": 1.5}, "shown": "x", "inner": {"own": [1, None, True, "2020-01-02"]}}, words) == {}
    assert said({"known": [1, "a word"], "count": 2, "years": {"2020": {"new": 1}}, "inner": {"known": 1, "own": {"own": False}}, "new": 0}, words) == {
        "known[1]": "a word", "count": 2, "years.2020.new": 1, "inner.known": 1, "inner.own.own": False, "new": 0}
    rule = summaries.text("It is {n} bars long.", "More.", but=("More.",))
    assert rule("It is 5 bars long. More.") == "More." and rule("It is 5 bars long.") is None and rule("It is 5 bars long. Less.") == "Less."


# ---------- what each summary holds ----------

@needs_sandbox
@pytest.mark.heavy
def test_a_backtests_summary_has_the_figures_of_the_report(daily):
    for claim in CLAIMS:
        _tool, full, _order, short, _args = daily[claim]
        assert short["claim"] == claim and short["measured"]["first_day"] == full["measured_from"]["day"] and short["trials_counted"] == full["trials_counted"]
        assert short["strategy"]["yearly_return"] == beside_mix.short(full["full_period"]["annualised_return"])
        assert short["fixed_mix"]["worst_fall"] == beside_mix.short(full["benchmarks"]["fixed_mix"]["max_drawdown"])
        assert short["beyond_the_mix"]["t"] == beside_mix.short(full["outlook"]["edge"]["t"], "t")
        rows, each_one = [dict(zip(short["settings"]["columns"], row)) for row in short["settings"]["rows"]], full["sweep"]["each_setting"]
        assert len(rows) == len(each_one["rows"]) == (20 if claim == "return" else 2)
        for row, whole in zip(rows, each_one["rows"]):
            assert row == {k: v for k, v in zip(each_one["columns"], whole) if k in row} and {*summaries.CLAIMED[claim]} - {"annual_edge", "t"} <= set(row)
        nearby, size_of = short["nearby_settings"], summaries.SIZE[claim]
        ran = sorted((n for n in full["nearby_parameters"]), key=lambda n: size_of(n["claim_figures"]))
        for which, row in (("worst", ran[0]), ("middle", ran[(len(ran) - 1) // 2])):
            got = dict(zip(nearby["columns"], nearby[which]))
            assert size_of({**row["claim_figures"], **got}) == size_of(row["claim_figures"]) and str(got["setting"]).startswith(row["parameter"])
        assert short["by_period"]["rows"][-1][0] == beside_mix.CHAINED and len(short["by_period"]["rows"]) == len(full["walk_forward"]["blocks"]) + 1
        costs = short["costs_and_fills"]
        assert costs["dearer_costs"] == full["expected_from_here"][how_strong.AGAIN]["dearer_costs"] and costs["late_fill"]
    assert daily["beside an earlier strategy"][3]["closest_strategies"]["rows"][0][0] == "str-0001"
    assert daily["return"][3][MORE]["time_shift.unavailable"] == daily["return"][1]["time_shift"]["unavailable"]


@needs_sandbox
@pytest.mark.heavy
def test_a_five_minute_backtest_has_its_own_parts(five_minutes):
    _tool, full, _order, short, _args = five_minutes["a backtest"]
    assert short["time_shift"]["answer"] == full["time_shift"]["answer"] and short["measured"]["sessions"] == full["measured_from"]["sessions"]
    for name in ("double_costs", "immediate", "two_bars_later"):
        assert short["costs_and_fills"][name]["t"] == beside_mix.short(full["stress"][name]["edge"]["t"], "t")
    ran = [n["claim_figures"] for n in full["nearby_parameters"] if n["stats"]]
    assert ran and all({"annual_edge", "t"} == set(figures) for figures in ran) and {*short["nearby_settings"]} == {"settings", "columns", "worst", "middle"}
    assert short["nearby_settings"]["worst"][1] == min(figures["annual_edge"] for figures in ran)
    assert short["time_of_day_mix"] and [row[-1] for row in short["by_period"]["rows"][:-1]] == [list(b["params"].values()) for b in full["walk_forward"]["blocks"]]


@needs_sandbox
@pytest.mark.heavy
def test_a_card_from_before_the_claims_figures_is_summed_up_too(daily):
    _tool, full, _order, short, _args = daily["a strategy's card"]
    assert short["item"]["description"] == full["item"]["description"] and short["item"]["development"]["nearby_settings"]["worst"]
    old = copy.deepcopy(full)
    for row in old["item"]["development"]["nearby_parameters"]:
        del row["claim_figures"]
    got = summary("search_ledger", old, {}).content["item"]["development"]["nearby_settings"]
    assert got["columns"][1] == "sharpe" and got["worst"][1] <= got["middle"][1]
    for key in ("nearby_parameters", "walk_forward", "benchmarks", "full_period", "measured_from"):
        summary("search_ledger", {**old, "item": {**old["item"], "development": {k: v for k, v in old["item"]["development"].items() if k != key}}}, {})


@needs_sandbox
@pytest.mark.heavy
def test_a_test_is_as_the_short_reply_was(daily):
    _tool, full, _order, short, _args = daily["a test"]
    measured = {k: v for k, v in short["measurements"].items() if k not in ("move_size", MORE)}
    from engine.payoff import in_short
    assert measured == json.loads(text(in_short(full["measurements"]))) and short["measurements"]["move_size"] == full["measurements"]["move_size"]
    assert "outcome" not in short and short["trials_counted"] == 1 and short["free_form"] == {}


@needs_sandbox
@pytest.mark.heavy
def test_replies_keep_within_the_limits(results):
    for name, (tool, full, _order, short, _args) in results.items():
        most = {"run_research_backtest": 7_500, "list_universe": 12_000, "search_ledger": LIMIT, "test_signal": 4_000}[tool]
        assert size(short) <= most, (name, size(short))
        assert size(short) < 0.75 * size(full), (name, size(short), size(full))


# ---------- the universe ----------

def names_in(written: str) -> set[str]:
    """The names that a family's line stands for."""
    heads, each_with, tails = written.partition(", each with ")
    return {f"{head}{tail}" for head in heads.split(", ") for tail in (tails.split(" and ") if each_with else [""])}


@pytest.mark.parametrize("names", [["VIX", "VIX9D"], ["UST.1M", "UST.1.5M", "TIPS.5Y"], ["A.TO", "A.SINCE", "B.TO", "B.SINCE"], ["A.TO", "A.SINCE", "B.TO"],
                                   ["A"], ["A.TO", "A.SINCE"], ["STRESS", "STRESS.EM"], ["X.Y.TO", "X.Y.SINCE", "X.Z.TO", "X.Z.SINCE"]])
def test_every_name_can_be_read_from_a_familys_line(names):
    assert names_in(summaries.named(names)) == set(names)


@needs_sandbox
@pytest.mark.heavy
def test_everything_there_is_to_work_with_is_named(results):
    """With a large number of series beside what the instances have."""
    for name, (tool, full, _order, short, _args) in results.items():
        if tool != "list_universe":
            continue
        offered = [{"name": f"{family}.{k}.{end}", **entry(f"what {k} is", "points", family, "2017-01-03", "2020-01-02", f"rule {k % 2}: because", None, "a note")}
                   for family in ("rates", "events") for k in range(30) for end in ("TO", "SINCE")]
        offered[3] = {**offered[3], "calculated_afterwards": "before 2018", "published_from": "2018-05-01"}
        full = {**full, "series": {**full["series"], "offered": offered, "texts": {}}}
        made = summary(tool, full, {})
        got = made.content
        families = [part for family in got["series"]["families"] for part in family.get("names_by_when_known", [family])]
        assert set.union(*(names_in(part["names"]) for part in families)) == {e["name"] for e in offered}
        assert {(n, part["known"]) for part in families for n in names_in(part["names"])} == {(e["name"], e["known"].partition(": ")[0]) for e in offered}
        assert got["series"]["families"][0]["published_from"] == {"2018-05-01": offered[3]["name"]}
        assert {s for of in got["symbols"] for s in of["symbols"]} == {s["symbol"] for s in full["symbols"]}
        for s in full["symbols"]:
            of, = (of for of in got["symbols"] if s["symbol"] in of["symbols"])
            assert of.get("first_day_later", {}).get(s["symbol"], of["first_day"]) == s["first_day"]
            assert all(of[k] == v for k, v in s.items() if k not in ("symbol", "first_day", "bars"))
        assert {f for of in got["fields"] for f in of["fields"]} == {f["field"] for f in full["fields"]}
        ta, study = full["interface"]["ta"], full["interface"]["study"]
        assert all({n.partition("(")[0] for n in of} == set(got["interface"]["ta"][group].split(", ")) for group, of in ta.items() if isinstance(of, dict))
        assert {n.partition("(")[0] for n in study["functions"]} == set(got["interface"]["study"]["functions"].split(", "))
        assert set(full["interface"]) == set(got["interface"]) and set(full["interface"]["data"]) == set(got["interface"]["data"])
        for kept in ("limits", "counting", "account", "research", "bars", "blocks", "days", "cap"):
            assert got.get(kept) == full.get(kept)
        assert got["interface"]["not_allowed"] == full["interface"]["not_allowed"] and got["interface"]["measured_from" if "account" in full else "functions"]
        assert {"series.rates", "series.events", "interface.ta", "interface.study", "general"} <= set(made.sections)
        report_ta = made.sections["interface.ta"]
        assert report_ta == [["interface", "ta"]]


# ---------- the ledger's list ----------

def test_a_long_list_is_short_and_goes_on_from_its_own_end(inst):  # noqa: F811
    made = MadeUp(inst)
    a_thousand(made)
    set_config(inst, "research", finder_unseen_bars=100, **{SETTING: True})
    for role in ("finder", "developer"):
        run = start_run(inst, open_storage(inst), role, "disguised")["id"]
        session, seen, args, calls = ToolSession(inst, run), [], {}, 0
        whole, more = [], {}
        while True:
            page = tools.call_tool(inst, run, "search_ledger", more)["result"]
            whole += [i for group in GROUPS.values() for i in ledger_rows(page, group)]
            if not page["left"]:
                break
            more = page["next"]
        while True:
            reply = session.call("search_ledger", args)
            short, calls = reply.document["result"], calls + 1
            assert size(short) <= 12_500 and len(reply.text()) <= LIMIT and "order" not in reply.document
            full = session.call(TOOL, {"report": short["report"]["number"]}).document["result"]["content"] if "report" in short else short
            listed = []
            for group in GROUPS.values():
                if group in short:
                    of_full = ledger_rows(full, group)
                    for ident, row in ledger_rows(short, group).items():
                        assert row == {k: of_full[ident][k] for k in row}
                        assert all(not v for k, v in of_full[ident].items() if k not in row and k not in summaries.NOT_IN_THE_LIST)
                        listed.append(ident)
            assert listed and short["counts"] == full["counts"] and short["rule"] == full["rule"]
            seen += listed
            if not short.get("left"):
                assert "next" not in short
                break
            assert short["left"] == len(whole) - len(seen) and short["next"] == {"after": short["next"]["after"]} and short["next"]["after"] in listed
            args = short["next"]
        assert sorted(seen) == sorted(whole) and len(set(seen)) == len(seen) and calls > 5
        narrow = session.call("search_ledger", {"fund": FUNDS[0].lower(), "group": "signals"}).document["result"]
        if "next" in narrow:
            assert {k: v for k, v in narrow["next"].items() if k != "after"} == {"fund": FUNDS[0].lower(), "group": "signals"}
        end_run(inst, run)
