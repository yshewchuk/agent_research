"""What a developer is told of earlier work with a signal: search_ledger's `versions_of` and `not_used_in`, the declines
that considered it and what was registered `since` an item, on made-up ledgers written straight into the instance. Nothing is measured, so no sandbox is needed."""
from __future__ import annotations

import json

import pytest

from engine.agents.toolserver import tool_definitions
from engine.tools.records import MAX_TRIED, POSITION_DETAILS, TRIED_COLUMNS
from tests.agentkit import ledger_rows
from tests.test_ledger_search import CAP, FINDER_CAP, MadeUp, ask, inst, pages  # noqa: F401 - fixtures

PLANTED = 0.9182736                  # stands for any figure of an evaluation, a holdout or a paper account


def code(window=20, body="return {}", signals=("sig-0001",)) -> str:
    return f'PARAMS = {{"window": {window}, "cap": 0.5}}\nSIGNALS = {list(signals)}\ndef decide(data, state, params):\n    {body}\n'


def backtested(ledger, text, run="old-run", signals=("sig-0001",), edge=0.0312345, t=1.456, status="ok", cap=CAP,
               store="disguised", **more) -> str:
    """One line of a trial log, as run_research_backtest writes it."""
    outlook = {"edge": {"annual_edge": edge, "t": t, "fair_benchmark_weights": {"AAA": 0.4, "BBB": 0.0}},
               "screen": {"t": t, "level": 2.0}, "evidence": {"holdout_bar": PLANTED},
               "family_tests": {"used": 1, "holdout_bar_next_test": PLANTED}}
    entry = {"tool": "run_research_backtest", "status": status, "store": store, "cap": cap, "signals": list(signals),
             "declared": {"window": 20, "cap": 0.5}, "claim": "return", "max_risk": None, "grid": None,
             "funds": {"allowed": ["AAA", "BBB"], "targeted": ["AAA"], "breach": None}, "trials": 1,
             "backtest": {"outlook": outlook, "walk_forward": {"chained": {"sharpe": 0.6789}}}, **more}
    return ledger.append_trial(run, entry, text)["id"]


def tried(ask, sid="sig-0001", **args) -> tuple[dict, list[dict]]:      # noqa: F811
    found = ask("developer", versions_of=sid, **args)["tried"]
    return found, [dict(zip(found["columns"], row)) for row in found["rows"]]


def test_a_version_as_it_was_run(inst, ask):                            # noqa: F811
    made = MadeUp(inst)
    made.add(made.confirmed(0, title="Stretched ratio"), made.confirmed(1))
    stop = code(body="p = state.position('AAA'); return {} if p and (p.return_since_entry < -params['cap'] or p.bars_held > 9) else None",
                signals=("sig-0001", "sig-0002"))
    first = backtested(made.ledger, stop, signals=("sig-0001", "sig-0002"), grid={"window": [10, 20, 40]},
                       tries="Buy the dip, stop at a loss, half the account")
    found, rows = tried(ask)
    assert rows == [{"id": first, "tries": "Buy the dip, stop at a loss, half the account", "claim": "return", "funds": ["AAA"],
                     "params": {"window": [20, 10, 40], "cap": 0.5}, "other_signals": ["sig-0002"],
                     "position_details": ["bars_held", "return_since_entry"], "annual_edge": 0.0312, "t": 1.46,
                     "walk_forward_sharpe": 0.68, "submitted_as": None}]
    assert (found["signal_id"], found["title"], found["versions"], found["left"]) == ("sig-0001", "Stretched ratio", 1, 0)
    assert "rules out only itself" in found["note"] and "next" not in found
    assert tried(ask, "sig-0002")[1][0]["other_signals"] == ["sig-0001"]


def test_an_old_line_that_lacks_the_later_fields_is_still_read(inst, ask):      # noqa: F811
    made = MadeUp(inst)
    made.add(made.signal())
    made.ledger.append_trial("old-run", {
        "tool": "run_research_backtest", "status": "ok", "store": "disguised", "cap": CAP, "trials": 1,
        "backtest": {"signals": ["sig-0001"], "parameters": {"window": 5}, "outlook": {"unavailable": "no settings"}}}, code(5))
    _, (row,) = tried(ask)
    assert row["params"] == {"window": 5} and row["claim"] == "return"
    assert row["annual_edge"] is row["t"] is row["walk_forward_sharpe"] is row["tries"] is None
    assert row["funds"] is None                  # which funds it held is not on record: no list, rather than an empty one


def test_funds_that_were_not_logged_come_from_the_mix_where_there_is_one(inst, ask):   # noqa: F811
    made = MadeUp(inst)
    made.add(made.confirmed())
    backtested(made.ledger, code(20), funds=None)
    assert tried(ask)[1][0]["funds"] == ["AAA"]


def test_each_version_once_newest_first_and_whether_it_was_submitted(inst, ask):        # noqa: F811
    made = MadeUp(inst)
    made.add(made.confirmed())
    a = backtested(made.ledger, code(20))
    b = backtested(made.ledger, code(30), run="other-run")
    again = backtested(made.ledger, code(20), run="z-run")                # the same version, run again
    other_job = backtested(made.ledger, code(20), run="z-run", claim="lower_risk")
    backtested(made.ledger, code(50), status="rejected")                  # no result
    backtested(made.ledger, code(60), store="curated")                    # another store
    made.ledger.append_trial("old-run", {"tool": "explore", "status": "ok", "trials": 1, "signals": ["sig-0001"],
                                         "store": "disguised", "cap": CAP}, code(70))
    kind, spec = made.strategy()
    made.add((kind, {**spec, "code": code(20)}))
    found, rows = tried(ask)
    assert sorted(r["id"] for r in rows) == sorted([again, other_job, b]) and a not in str(found) and found["versions"] == 3
    assert {r["id"]: r["submitted_as"] for r in rows} == {again: "str-0001", other_job: None, b: None}
    times = {t["id"]: (t["time"], t["id"]) for t in made.ledger.backtests()}
    assert [r["id"] for r in rows] == sorted((r["id"] for r in rows), key=times.get, reverse=True)


def test_pages(inst, ask):                                              # noqa: F811
    made = MadeUp(inst)
    made.add(made.confirmed())
    expected = {backtested(made.ledger, code(i), tries=f"version {i} " + "x" * 80) for i in range(40)}
    found, rows = tried(ask)
    seen, replies = [r["id"] for r in rows], 1
    assert 5 < len(rows) < 40 and found["versions"] == 40 and found["left"] == 40 - len(rows)
    while found["left"]:
        assert found["next"] == {"versions_of": "sig-0001", "after": seen[-1]}
        assert len(json.dumps(found["rows"])) < MAX_TRIED + 100
        found, rows = tried(ask, after=found["next"]["after"])
        seen, replies = seen + [r["id"] for r in rows], replies + 1
    assert len(seen) == 40 and set(seen) == expected and replies >= 2


@pytest.mark.parametrize("args, words", [
    ({"versions_of": "sig-0099"}, "sig-0099"), ({"versions_of": "str-0001"}, "str-0001"),
    ({"versions_of": "sig-0001", "after": "nowhere-t0001"}, "nowhere-t0001"),
    ({"versions_of": "sig-0001", "id": "sig-0001"}, "not both"), ({"not_used_in": "declines"}, "must be one of"),
    ({"since": "sig-0099"}, "nothing in this store's ledger has the id 'sig-0099'; send no since"),
])
def test_what_cannot_be_asked(inst, ask, args, words):                  # noqa: F811
    made = MadeUp(inst)
    made.add(made.confirmed(), made.strategy())
    doc = ask("developer", whole=True, **args)
    assert doc["status"] == "rejected" and words in doc["rejection"]["message"]


# ---------- signals nobody has used ----------

def test_the_confirmed_signals_nobody_has_used(inst, ask):              # noqa: F811
    made = MadeUp(inst)
    made.add(*(made.confirmed(i, held=i != 6) for i in range(7)), made.strategy(signals=["sig-0001", "sig-0002"]),
             made.decline(signals=["sig-0003"]))
    for sid in ("sig-0001", "sig-0002", "sig-0004"):
        backtested(made.ledger, code(signals=(sid,)), signals=(sid,))
    backtested(made.ledger, code(signals=("sig-0005",)), signals=("sig-0005",), status="rejected")
    no_strategy = ask("developer", not_used_in="strategies")
    assert ledger_rows(no_strategy, "signals").keys() == {"sig-0003", "sig-0004", "sig-0005", "sig-0006"}
    assert no_strategy["counts"] == {"signals": 4, "nothing_found": 0, "strategies": 0, "declines": 0}
    no_backtest = ask("developer", not_used_in="backtests")
    assert ledger_rows(no_backtest, "signals").keys() == {"sig-0003", "sig-0005", "sig-0006"}
    assert ledger_rows(ask("developer", not_used_in="backtests", fund="CCC"), "signals").keys() == {"sig-0003"}
    for sid in ledger_rows(no_backtest, "signals"):
        assert tried(ask, sid)[0]["versions"] == 0


def test_the_filter_is_kept_from_page_to_page(inst, ask):               # noqa: F811
    made = MadeUp(inst)
    made.add(*(made.confirmed(i) for i in range(400)), made.strategy(signals=["sig-0001"]))
    first = ask("developer", not_used_in="strategies")
    assert first["counts"]["signals"] == 399 and first["next"]["not_used_in"] == "strategies"
    second = ask("developer", **first["next"])
    assert second["counts"]["signals"] == 399 and second["left"] < first["left"]


# ---------- declines, and what is new since an item ----------

def test_the_declines_that_considered_a_signal(inst, ask):              # noqa: F811
    made = MadeUp(inst)
    made.add(*(made.confirmed(i) for i in range(4)), made.decline(signals=["sig-0001", "sig-0002"]), made.decline(signals=["sig-0002"]),
             made.decline(signals=["sig-0003"], seen_through=CAP + 1), made.decline(signals=["sig-0003"], store="curated"),
             made.strategy(signals=["sig-0003"]))
    rows = ledger_rows(ask("developer"), "signals")
    assert {sid: row["declines"] for sid, row in rows.items()} == {
        "sig-0001": ["dc-0001"], "sig-0002": ["dc-0001", "dc-0002"], "sig-0003": [], "sig-0004": []}
    assert rows["sig-0003"]["strategies"] == ["str-0001"] and rows["sig-0001"]["strategies"] == []
    # one is still no use of the signal
    assert "sig-0001" in ledger_rows(ask("developer", not_used_in="strategies"), "signals")
    # a long list has the column too
    made.add(*(made.confirmed(i) for i in range(400)))
    (last,) = [p for p in pages(ask, "developer", group="signals") if "sig-0002" in ledger_rows(p, "signals")]
    assert "strategies" not in last["signals"]["columns"] and ledger_rows(last, "signals")["sig-0002"]["declines"] == ["dc-0001", "dc-0002"]


def test_the_signals_registered_since_an_item(inst, ask):               # noqa: F811
    made = MadeUp(inst)
    made.add(made.confirmed(0), made.confirmed(1), made.decline(signals=["sig-0001"]), made.confirmed(2), made.strategy(signals=["sig-0003"]),
             made.confirmed(3, held=False), made.nothing())
    for item, newer in (("sig-0001", {2, 3, 4}), ("dc-0001", {3, 4}), ("str-0001", {4}), ("nf-0001", set())):
        found = ask("developer", since=item)
        assert ledger_rows(found, "signals").keys() == {f"sig-{n:04d}" for n in newer}
        assert found["counts"] == {"signals": len(newer), "nothing_found": 0, "strategies": 0, "declines": 0}
    # together with the other filters, and from page to page
    assert ledger_rows(ask("developer", since="dc-0001", confirmation="confirmed"), "signals").keys() == {"sig-0003"}
    assert ledger_rows(ask("developer", since="dc-0001", not_used_in="strategies"), "signals").keys() == set()
    made.add(*(made.confirmed(i) for i in range(400)))
    found = pages(ask, "developer", since="nf-0001")
    assert len(found) > 1 and found[0]["next"]["since"] == "nf-0001"
    assert sorted(sid for page in found for sid in ledger_rows(page, "signals")) == [f"sig-{n:04d}" for n in range(5, 405)]


def test_a_signal_of_the_same_second_counts_as_newer(inst, ask):        # noqa: F811
    """Records hold whole seconds, so which of the two came first is not known. Better one too many than one missed."""
    made = MadeUp(inst)
    made.add(made.confirmed(0), *(made.decline(signals=["sig-0001"]) for _ in range(3)))
    made.minute -= 1                                    # the next record gets the last decline's time, and a lower number
    made.add(made.confirmed(1))
    assert ledger_rows(ask("developer", since="dc-0003"), "signals").keys() == {"sig-0002"}
    assert ledger_rows(ask("developer", since="sig-0002"), "signals").keys() == set()


# ---------- who may see what ----------

def test_only_a_developer_is_offered_it(inst, ask):                     # noqa: F811
    made = MadeUp(inst)
    made.add(made.confirmed())
    backtested(made.ledger, code())
    made.add(made.decline(signals=["sig-0001"], seen_through=FINDER_CAP))           # one a finder may see
    for args in ({"versions_of": "sig-0001"}, {"not_used_in": "strategies"}, {"since": "sig-0001"}):
        doc = ask("finder", whole=True, **args)
        assert doc["status"] == "rejected" and "unknown input field" in doc["rejection"]["message"]
    assert "declines" in ask("developer")["signals"]["columns"] and "declines" not in ask("finder")["signals"]["columns"]
    for role, store, offered in (("developer", "disguised", True), ("developer", "intraday", True), ("finder", "disguised", False)):
        (tool,) = [t for t in tool_definitions(role, store) if t.name == "search_ledger"]
        for field in ("versions_of", "not_used_in", "since"):
            assert (field in tool.input_schema["properties"]) == (f"`{field}`" in tool.description) == offered


def test_work_on_later_data_stays_out(inst, ask):                       # noqa: F811
    made = MadeUp(inst)
    made.add(made.confirmed())
    later = backtested(made.ledger, code(77), cap=CAP + 1, tries="made on later days")
    found, rows = tried(ask)
    assert rows == [] and found["versions"] == 0 and later not in json.dumps(found) and FINDER_CAP < CAP
    assert ledger_rows(ask("developer", not_used_in="backtests"), "signals").keys() == {"sig-0001"}


def test_no_figure_of_an_evaluation_a_holdout_or_a_paper_account(inst, ask):    # noqa: F811
    """The replies are the same, to the last character, whether or not the ledger holds evaluations, holdout releases and
    paper accounts, and the holdout's figures that a backtest's own outlook carries are not in them."""
    made = MadeUp(inst)
    kind, spec = made.strategy()
    made.add(made.confirmed(), made.confirmed(1), (kind, {**spec, "code": code(20), "checksum": "c" * 64}))
    backtested(made.ledger, code(20))

    def replies() -> str:
        return json.dumps([ask("developer", **args) for args in (
            {"versions_of": "sig-0001"}, {"not_used_in": "strategies"}, {"not_used_in": "backtests"}, {"since": "sig-0001"})])

    before = replies()
    made.ledger.record_holdout_release({"strategy_id": "str-0001", "checksum": "c" * 64, "signals": ["sig-0001"]})
    made.ledger.write_evaluation({"strategy_id": "str-0001", "checksum": "c" * 64, "verdict": "rejected",
                                  "failure_category": "holdout_edge", "holdout": {"t": PLANTED},
                                  "report": {"gates": [{"name": "holdout", "numbers": {"annual_edge": PLANTED}}]}})
    paper = made.ledger.path / "paper" / "str-0001"
    paper.mkdir(parents=True)
    (paper / "account.json").write_text(json.dumps({"equity": PLANTED}))
    assert replies() == before and str(PLANTED)[:6] not in before and "verdict" not in before


def test_the_names_looked_for_are_those_a_strategy_can_read():
    from engine.sandbox import strategy
    position = getattr(strategy, "Position", None)
    if position is None:
        pytest.skip("this version of the sandbox does not give a strategy its position yet")
    assert set(POSITION_DETAILS) == {*position.__dataclass_fields__, "bars_since_sold"}
    assert callable(strategy.State.bars_since_sold) and "position_details" in TRIED_COLUMNS
