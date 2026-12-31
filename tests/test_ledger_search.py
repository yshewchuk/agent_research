"""search_ledger's list: counts, filters, pages, and who may see what in it.

The ledgers here are made up: the records are written straight into the ledger, some a thousand at
a time, so nothing is measured and no sandbox is needed.
"""
import contextlib
import hashlib
import itertools
import json
from datetime import date, datetime, timedelta, timezone

import pytest

from engine import tools
from engine.agents.toolserver import ToolSession, tool_definitions
from engine.confirmation import LATER_CAP
from engine.intraday_market import Fund, make_market, write_market
from engine.ledger import Ledger
from engine.runs import end_run, start_run
from engine.storage import open_storage
from engine.tools.records import GROUPS, HIDDEN, MAX_LISTING
from tests.agentkit import ledger_rows, make_instance
from tests.stores import set_config
from tests.synth import FIRST_DAY_NUMBER

HELD = 100
CAP = FIRST_DAY_NUMBER + 399                 # a developer's last day
FINDER_CAP = CAP - HELD
FUNDS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH", "JJJ", "KKK", "LLL", "MMM"]
KINDS = ["forward_return", "forward_volatility", "forward_volume", "forward_downside_volatility"]
PLACE = {"signal": ("signals/{}/card.json", "signal_id", "registered"),
         "strategy": ("strategies/{}/spec.json", "strategy_id", "submitted"),
         "nothing_found": ("nothing_found/{}.json", "report_id", "time"),
         "decline": ("declines/{}.json", "decline_id", "time")}
START = datetime(2024, 1, 1, tzinfo=timezone.utc)


class MadeUp:
    """Writes made-up records into an instance's ledger, a minute apart, in one commit for each `add`."""

    def __init__(self, inst, store="disguised", early=FINDER_CAP, late=CAP):
        self.ledger, self.store, self.early, self.late = Ledger(inst.ledger_dir), store, early, late
        self.count, self.minute = {}, 0

    def signal(self, i=0, **more):
        outcome = more.pop("outcome", None) or {"kind": KINDS[i % 4], "symbol": FUNDS[i % 12], "horizon": 1 + i % 20}
        return "signal", {
            "title": f"Made-up signal {i} on {FUNDS[i % 12]}, with a title of about usual length", "outcome": outcome,
            "outcome_key": json.dumps(list(outcome.values())), "status": "duplicate" if i % 9 == 8 else "registered",
            "duplicate_of": "sig-0001" if i % 9 == 8 else None, "seen_through": self.early,
            "code": more.pop("code", f"def signal(data):\n    return data.series('{FUNDS[(i + 1) % 12]}') * {i}\n"),
            "measurements": {"rank_correlation": 0.0312345 + i / 1e5, "usable_bars": 299,
                             "baseline": {"partial_rank_correlation": -0.0212345}}, **more}

    def confirmed(self, i=0, held=True, last_day=None, **more):
        """A signal with a measurement on the bars held back from finders."""
        span = [0.01, 0.2] if held else [-0.1, 0.2]
        return self.signal(i, unseen={"last_day": last_day or self.late, "measurements": {
            "rank_correlation": 0.0777123, "rank_correlation_range_90": span}}, **more)

    def nothing(self, i=0, **more):
        return "nothing_found", {"summary": f"Made-up report {i}: nothing held up on the funds looked at here",
                                 "reasons": f"weak in {FUNDS[i % 12]}", "tried": "several", "seen_through": self.early, **more}

    def strategy(self, i=0, signals=("sig-0001",), **more):
        return "strategy", {"title": f"Made-up strategy {i} with a title of about the usual length", "signals": list(signals),
                            "status": "submitted", "claim": "return", "seen_through": self.late, "development": {
                                "full_period": {"sharpe": 0.8123, "annualised_return": 0.0712, "max_drawdown": -0.1534},
                                "walk_forward": {"chained": {"sharpe": 0.5432}}}, **more}

    def decline(self, i=0, signals=("sig-0002",), **more):
        return "decline", {"signal_ids": list(signals), "reasons": "r", "tried": "t", "seen_through": self.late, **more}

    def add(self, *records) -> list[str]:
        ids, prefix = [], {"signal": "sig", "strategy": "str", "nothing_found": "nf", "decline": "dc"}
        with self.ledger._writing("made up"):
            for kind, record in records:
                self.count[kind] = self.count.get(kind, 0) + 1
                self.minute += 1
                where, id_key, time_key = PLACE[kind]
                ident = f"{prefix[kind]}-{self.count[kind]:04d}"
                record = {"store": self.store, **record, id_key: ident,
                          time_key: (START + timedelta(minutes=self.minute)).strftime("%Y-%m-%dT%H:%M:%SZ")}
                if "code" in record:
                    code = record.pop("code")
                    record["code_sha256"] = hashlib.sha256(code.encode()).hexdigest()
                    self.ledger.store_code(code)
                file = self.ledger.path / where.format(ident)
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(json.dumps(record))
                ids.append(ident)
        return ids


@pytest.fixture
def inst(tmp_path):
    made = make_instance(tmp_path / "inst")
    set_config(made, "research", finder_unseen_bars=HELD)
    return made


@contextlib.contextmanager
def asking(inst):
    """ask(role, field=value, ...): what one search_ledger call gives. One run for each role and store."""
    runs = {}

    def ask(role, store="disguised", *, whole=False, **args):
        if (role, store) not in runs:
            runs[role, store] = start_run(inst, open_storage(inst), role, store)["id"]
        doc = tools.search_ledger(inst, runs[role, store], args)
        assert doc["trials"] == 0
        if whole:
            return doc
        assert doc["status"] == "ok", doc
        assert len(json.dumps(doc["result"], ensure_ascii=False).encode()) <= MAX_LISTING
        return doc["result"]

    yield ask
    for rid in runs.values():
        end_run(inst, rid)


@pytest.fixture
def ask(inst):
    with asking(inst) as ask:
        yield ask


def ids(result, *groups) -> list[str]:
    """The ids listed, newest first in each group: ids are given in the order of recording."""
    return [i for group in groups or GROUPS.values() for i in sorted(ledger_rows(result, group), reverse=True)]


def pages(ask, role, *args, **filters) -> list[dict]:
    found = [ask(role, *args, **filters)]
    while found[-1]["left"]:
        found.append(ask(role, *args, **found[-1]["next"]))
        assert len(found) < 50
    assert "next" not in found[-1]
    return found


def a_thousand(made) -> dict[str, list[str]]:
    """1,000 items in a mixed order: 800 signals, 120 reports, 60 strategies and 20 declines."""
    records = []
    for i in range(1000):
        if i % 25 < 20:
            records.append(made.confirmed(i, held=i % 3 > 0))
        elif i % 25 < 23:
            records.append(made.nothing(i))
        else:
            records.append(made.strategy(i) if i % 100 < 75 else made.decline(i))
    # the longest titles the tools accept, some with characters that take more than one byte
    for i, letter in ((3, "x"), (4, "\u00e9"), (5, "\U0001f4c8"), (6, "\n")):
        records[i][1]["title"] = letter * 120
    records[7] = made.signal(7, outcome={"kind": "forward_group_return", "symbols": [f"FUND{n}" for n in range(30)],
                                         "horizon": 5})
    return dict(zip(made.add(*records), records))


# ---------- the whole list ----------

def test_a_thousand_items_come_in_whole_pages_with_nothing_lost_or_doubled(inst, ask):
    made = MadeUp(inst)
    records = a_thousand(made)
    kinds = {"sig": "signals", "nf": "nothing_found", "str": "strategies", "dc": "declines"}
    newest = {group: [i for i in reversed(records) if kinds[i.split("-")[0]] == group] for group in kinds.values()}
    for role in ("developer", "finder"):
        seen = pages(ask, role)
        assert [ask(role), ask(role, **seen[0]["next"])] == seen[:2]                       # the same every time
        # of strategies and declines made on later data the finder is told nothing, not even a number
        shown = {g: found if role == "developer" or g in ("signals", "nothing_found") else [] for g, found in newest.items()}
        assert {g: [i for page in seen for i in ids(page, g)] for g in shown} == shown
        total = sum(map(len, shown.values()))
        left = [page["left"] for page in seen]
        assert left == [total - sum(len(ids(p)) for p in seen[:i + 1]) for i in range(len(seen))] and left[-1] == 0
        # each page holds the newest of what was left, whatever the group
        order = [i for i in records if any(i in found for found in shown.values())][::-1]
        for page in seen:
            taken, order = order[:len(ids(page))], order[len(ids(page)):]
            assert set(ids(page)) == set(taken) and page.get("next", {"after": taken[-1]}) == {"after": taken[-1]}
            for found in (*page["signals"]["rows"].values(), *(page[g]["rows"] for g in ("nothing_found", "strategies"))):
                assert [row[0] for row in found] == sorted((row[0] for row in found), reverse=True)
            assert page["counts"] == {g: len(found) for g, found in shown.items()}         # of the whole list, on each page
            assert page["signals_by_fund"] == seen[0]["signals_by_fund"]
        assert all(len(ids(page)) > 150 for page in seen[:-1])


def test_the_server_sends_no_more_than_the_limit_and_a_little(inst):
    made = MadeUp(inst)
    a_thousand(made)
    rid = start_run(inst, open_storage(inst), "developer", "disguised")["id"]
    session = ToolSession(inst, rid)
    text = session.call("search_ledger", {}).text()
    assert MAX_LISTING * 0.95 < len(text.encode()) < MAX_LISTING + 1000
    end_run(inst, rid)


def test_a_ledger_of_todays_size_comes_whole(inst, ask):
    made = MadeUp(inst)
    made.add(*(made.confirmed(i, held=i % 3 > 0) for i in range(175)), *(made.nothing(i) for i in range(35)),
             *(made.strategy(i, signals=("sig-0004", f"sig-{i + 5:04d}")) for i in range(25)))
    for role, total in (("finder", 210), ("developer", 235)):
        listed = ask(role)
        assert listed["left"] == 0 and "next" not in listed and len(ids(listed)) == total
        assert listed["signals"]["columns"][:5] == ["id", "predicts", "title", "rank_correlation", "partial_rank_correlation"]


def test_an_item_recorded_between_two_pages_moves_nothing(inst, ask):
    made = MadeUp(inst)
    made.add(*(made.signal(i) for i in range(400)))
    first = ask("finder")
    made.add(*(made.signal(i) for i in range(400, 450)))
    second = ask("finder", **first["next"])
    assert second["left"] == 0 and sorted(ids(first) + ids(second)) == [f"sig-{n:04d}" for n in range(1, 401)]
    assert second["counts"]["signals"] == 450


def test_no_ledger_makes_a_list_longer_than_the_limit(inst, ask):
    """Many funds and many strategies on one signal: the counts and the long cells are bounded too."""
    made = MadeUp(inst)
    made.add(*(made.signal(i, outcome={"kind": "forward_relative_return", "symbol": f"LONGNAME{i}", "symbol_b": f"OTHER{i}",
                                       "horizon": 5}) for i in range(400)),
             *(made.strategy(i) for i in range(300)))
    seen = pages(ask, "developer")
    assert len({i for page in seen for i in ids(page)}) == 700
    counted = seen[0]["signals_by_fund"]
    assert counted["columns"] == ["fund", "forward_relative_return"]
    assert len(counted["rows"]) == 101 and counted["rows"][-1] == ["700 other funds", 700]
    one = ledger_rows(ask("developer", query="sig-0001", group="signals"))
    assert one == {}                                          # a signal is found by its own id with `id`, not `query`
    row = ledger_rows(ask("developer", fund="LONGNAME0", group="signals"))["sig-0001"]
    assert row["strategies"] == ["280 earlier", *(f"str-{n:04d}" for n in range(281, 301))]


# ---------- what a row shows ----------

def test_a_short_list_shows_what_todays_entries_show(inst, ask):
    made = MadeUp(inst)
    paid = {"kind": "forward_return", "symbol": "AAA", "horizon": 5, "claim": "payoff"}
    made.add(made.confirmed(0, outcome=paid), made.confirmed(8, held=False),
             made.confirmed(1, last_day=CAP + 9), made.strategy(1), made.decline(1, signals=("sig-0002", "sig-0003")))
    card = made.ledger.path / "signals/sig-0001/card.json"
    with made.ledger._writing("made up"):
        kept = json.loads(card.read_text())
        kept["measurements"]["high_low"] = {"mean_difference": 0.00123456}
        card.write_text(json.dumps(kept))
        (made.ledger.path / "evaluations").mkdir()
        for n, verdict, category in ((1, "rejected", "stress"), (2, "passed", None)):
            (made.ledger.path / f"evaluations/ev-000{n}.json").write_text(json.dumps(
                {"evaluation_id": f"ev-000{n}", "strategy_id": "str-0001", "verdict": verdict, "failure_category": category}))
    listed = ask("developer")
    signals = ledger_rows(listed)
    assert signals["sig-0001"] == {
        "id": "sig-0001", "predicts": "AAA 5 payoff", "title": signals["sig-0001"]["title"],
        "rank_correlation": 0.031, "partial_rank_correlation": -0.021, "confirmation": "unconfirmed (measurement unavailable)",
        "usable_bars": 299, "mean_difference": 0.001235, "status": "registered", "duplicate_of": None, "strategies": ["str-0001"],
        "declines": []}
    assert signals["sig-0002"]["confirmation"] == "unconfirmed (range includes zero)"
    assert (signals["sig-0002"]["status"], signals["sig-0002"]["duplicate_of"]) == ("duplicate", "sig-0001")
    assert signals["sig-0003"]["confirmation"] == f"unconfirmed ({LATER_CAP})"
    assert ledger_rows(listed, "strategies")["str-0001"] == {
        "id": "str-0001", "title": "Made-up strategy 1 with a title of about the usual length", "signals": ["sig-0001"],
        "sharpe": 0.812, "walk_forward_sharpe": 0.543, "evaluations": ["ev-0001 rejected (stress)", "ev-0002 tested"],
        "claim": "return", "annualised_return": 0.071, "max_drawdown": -0.153}
    assert listed["declines"] == {"columns": ["id", "signals"], "rows": [["dc-0001", ["sig-0002", "sig-0003"]]]}
    # the finder's columns are the same without the developer's three
    finder = ask("finder")
    assert finder["signals"]["columns"] == [c for c in listed["signals"]["columns"] if c not in ("confirmation", "strategies", "declines")]


def test_the_counts_say_where_work_has_been_done(inst, ask):
    made = MadeUp(inst)
    pair = {"kind": "forward_relative_return", "symbol": "AAA", "symbol_b": "BBB", "horizon": 5}
    group = {"kind": "forward_group_return", "symbols": ["AAA", "BBB", "CCC", "DDD", "EEE"], "horizon": 5}
    made.add(made.signal(0), made.signal(4), made.signal(0), made.signal(0, outcome=pair), made.signal(0, outcome=group),
             made.nothing())
    listed = ask("finder")
    assert listed["counts"] == {"signals": 5, "nothing_found": 1, "strategies": 0, "declines": 0}
    assert listed["signals_by_fund"] == {
        "columns": ["fund", "forward_return", "forward_relative_return", "forward_group_return"],
        "rows": [["AAA", 2, 1, 1], ["BBB", 0, 1, 1], ["EEE", 1, 0, 1], ["CCC", 0, 0, 1], ["DDD", 0, 0, 1]]}
    assert {kind: [row[:2] for row in found] for kind, found in listed["signals"]["rows"].items()} == {
        "forward_return": [["sig-0003", "AAA 1"], ["sig-0002", "EEE 5"], ["sig-0001", "AAA 1"]],
        "forward_relative_return": [["sig-0004", "AAA/BBB 5"]], "forward_group_return": [["sig-0005", "AAA,BBB,CCC,DDD,EEE 5"]]}
    # the counts of a filtered list are of what matches
    assert ask("finder", fund="CCC")["signals_by_fund"] == {
        "columns": ["fund", "forward_group_return"], "rows": [[fund, 1] for fund in ("AAA", "BBB", "CCC", "DDD", "EEE")]}


# ---------- filters ----------

def test_filters_alone_and_combined_give_what_a_plain_count_gives(inst, ask):
    made = MadeUp(inst)
    signals = [made.confirmed(i, held=i % 3 > 0) for i in range(120)]
    others = [make(i, **more) for i in range(12) for make, more in (
        (made.nothing, {}), (made.strategy, {"signals": (f"sig-{i + 1:04d}", f"sig-{i + 6:04d}")}),
        (made.decline, {"signals": (f"sig-{i + 20:04d}",)}))]
    records = dict(zip(made.add(*signals, *others), (record for _, record in signals + others)))

    def matches(ident, group, fund, outcome_kind, confirmation, query) -> bool | None:
        record, own = records[ident], {"sig": "signals", "nf": "nothing_found", "str": "strategies", "dc": "declines"}
        kind, i = own[ident.split("-")[0]], int(ident.split("-")[1]) - 1
        used = [ident] if kind == "signals" else record.get("signals") or record.get("signal_ids") or []
        if group not in (None, kind) or (confirmation and (kind != "signals" or (i % 3 > 0) != (confirmation == "confirmed"))):
            return False
        reads = FUNDS[(i + 1) % 12] if kind == "signals" else ""
        texts = [record.get("title", record.get("summary", "")), *(records[s]["outcome"]["symbol"] for s in used[:kind == "signals"]),
                 *(used if kind != "signals" else [])]
        if query and query.lower() != reads.lower() and not any(query.lower() in t.lower() for t in texts):
            return False
        if kind == "nothing_found":
            return False if fund and fund not in record["reasons"] else None if outcome_kind else True
        return any(fund in (None, o["symbol"]) and outcome_kind in (None, o["kind"]) for o in (records[s]["outcome"] for s in used))

    choices = {"group": [None, "signals", "nothing_found", "strategies"], "fund": [None, "AAA", "ZZZ"],
               "outcome_kind": [None, "forward_return"], "confirmation": [None, "confirmed"], "query": [None, "bbb", "sig-0007"]}
    found_some = 0
    for values in itertools.product(*choices.values()):
        sent = {k: v for k, v in zip(choices, values) if v}
        expected = {i: matches(i, *values) for i in records}
        listed = ask("developer", **sent)
        assert listed["left"] == 0 and set(ids(listed)) == {i for i, yes in expected.items() if yes}, sent
        unknown = list(expected.values()).count(None)
        assert listed.get("left_out", "0").split()[0] == str(unknown), sent
        assert sum(listed["counts"].values()) == len(ids(listed))
        found_some += bool(ids(listed)) and len(sent) > 2
    assert found_some > 5
    assert ids(ask("developer", group="declines", fund="HHH")) == [i for i in reversed(records) if matches(
        i, "declines", "HHH", None, None, None)] != []
    assert ids(ask("developer", confirmation="unconfirmed", outcome_kind="forward_volume")) == [
        i for i in reversed(records) if matches(i, None, None, "forward_volume", "unconfirmed", None)] != []
    assert ids(ask("finder", fund="aaa", outcome_kind="forward_return", group="signals")) == [
        i for i in ids(ask("finder", fund="AAA"), "signals") if (int(i[-4:]) - 1) % 4 == 0]


def test_filters_stay_on_from_page_to_page(inst, ask):
    made = MadeUp(inst)
    made.add(*(made.confirmed(i, held=i % 2 > 0) for i in range(900)))
    seen = pages(ask, "developer", confirmation="confirmed", query="made-up")
    assert len(seen) > 1 and seen[0]["next"].keys() == {"confirmation", "query", "after"}
    assert [i for page in seen for i in ids(page)] == [f"sig-{n:04d}" for n in range(900, 0, -2)]
    assert ids(ask("developer", confirmation="unconfirmed", after="sig-0004")) == ["sig-0003", "sig-0001"]


def test_a_value_that_is_not_a_choice_is_named_and_uses_nothing_up(inst, ask):
    for sent, message in (({"group": "signal"}, "group must be one of: signals, nothing_found, strategies, declines"),
                          ({"outcome_kind": "return"}, "outcome_kind must be one of: forward_return, forward_relative_return, "
                           "forward_volatility, forward_downside_volatility, forward_volume, forward_group_return"),
                          ({"confirmation": "yes"}, "confirmation must be one of: confirmed, unconfirmed")):
        doc = ask("developer", whole=True, **sent)
        assert (doc["rejection"]["check"], doc["rejection"]["message"]) == ("input", message)
        assert doc["run_totals"]["calls"] == 0


# ---------- who may see what ----------

ASKED = [{}, *({"group": g} for g in GROUPS.values()), {"fund": "AAA"}, {"outcome_kind": "forward_volume"}, {"query": "sig-0003"},
         {"query": "made-up strategy"}, {"fund": "CCC", "outcome_kind": "forward_volume", "group": "signals"},
         {"after": "sig-0301"}, {"after": "sig-0005", "query": "BBB"}, {"id": "sig-0002"}, {"id": "nf-0002"},
         {"id": "str-0001"}, {"id": "dc-0001"}, {"after": "str-0001"}, {"after": "dc-0001", "fund": "AAA"},
         {"id": "ev-0001"}, {"confirmation": "confirmed"}]


def test_a_finders_replies_are_the_same_whatever_later_data_showed(inst, ask):
    """Confirmations, re-checks, strategies, declines and evaluations come and go: every reply a
    finder gets, page by page, is the same to the last character, and a developer's is not."""
    made = MadeUp(inst)
    ledger = made.ledger
    made.add(*(made.confirmed(i, held=False) for i in range(320)), *(made.nothing(i) for i in range(20)))

    def replies(role) -> str:
        docs = [ask(role, whole=True, **sent) for sent in (*ASKED, ask(role)["next"])]
        return json.dumps([{k: v for k, v in doc.items() if k not in ("trial_id", "run_totals")} for doc in docs])

    def rewrite(change) -> None:
        with ledger._writing("made up"):
            for file in sorted((ledger.path / "signals").glob("*/card.json")):
                change(file, json.loads(file.read_text()))

    def confirm(file, card):
        card["unseen"]["measurements"]["rank_correlation_range_90"] = [0.01, 0.2]
        file.write_text(json.dumps(card))

    def recheck(file, _card):
        file.with_name("rechecks.jsonl").write_text(json.dumps(
            {"rule": 2, "date": "2024-06-01T00:00:00Z", "judged": {"rule": 2, "range_90": [-0.3, 0.3]}}) + "\n")

    def evaluate():
        with ledger._writing("made up"):
            (ledger.path / "evaluations").mkdir()
            (ledger.path / "evaluations/ev-0001.json").write_text(json.dumps(
                {"evaluation_id": "ev-0001", "strategy_id": "str-0001", "verdict": "passed", "failure_category": None}))

    finder, developer = replies("finder"), replies("developer")
    assert "confirm" not in finder.replace("unknown input field(s): confirmation", "")
    for step in (lambda: rewrite(confirm), lambda: rewrite(recheck),
                 lambda: made.add(*(made.strategy(i, signals=(f"sig-{i + 1:04d}",)) for i in range(40))),
                 lambda: made.add(*(made.decline(i, signals=(f"sig-{i + 50:04d}",)) for i in range(40))), evaluate):
        step()
        assert replies("finder") == finder
        assert developer != (developer := replies("developer"))


def test_a_finder_is_not_offered_the_developers_filter(inst, ask):
    takes = "this tool takes: group, fund, outcome_kind, query, after, id"
    for field in ("confirmation", "strategies", "anything"):
        doc = ask("finder", whole=True, **{field: "confirmed"})
        assert doc["rejection"]["message"] == f"unknown input field(s): {field}; {takes}"
    offered = {(role, store): next(t for t in tool_definitions(role, store) if t.name == "search_ledger")
               for role in ("finder", "developer") for store in ("curated", "disguised", "intraday")}
    for (role, store), tool in offered.items():
        assert ("confirmation" in tool.input_schema["properties"]) == (role == "developer" and store != "intraday")
        assert role == "developer" or "confirm" not in tool.description + json.dumps(tool.input_schema)
        developers = {"versions_of", "not_used_in", "since"} if role == "developer" else set()
        assert set(tool.input_schema["properties"]) - {"confirmation"} == developers | set(takes.removeprefix("this tool takes: ").split(", "))


def test_work_seen_later_is_listed_as_before_and_filters_tell_no_more_of_it(inst, ask):
    made = MadeUp(inst)
    made.add(made.signal(0), made.confirmed(0, seen_through=CAP), made.nothing(0), made.nothing(0, seen_through=CAP),
             made.strategy(0), made.strategy(0, seen_through=CAP + 9), made.decline(0, seen_through=CAP + 9))
    listed = ask("finder")
    assert listed["hidden"] == HIDDEN and listed["signals"]["rows"]["forward_return"][0] == [
        "sig-0002", "AAA 1", "Made-up signal 0 on AAA, with a title of about usual length", "hidden", "hidden", "hidden", "hidden",
        "registered", "hidden"]
    assert ids(ask("finder", fund="AAA"), "signals") == ["sig-0002", "sig-0001"]        # its outcome is shown
    read = ask("finder", query="BBB")                                                   # what its formula reads is not
    assert ids(read) == ["sig-0001"] and read["left_out"].startswith("1 more")
    assert "left_out" not in ask("finder", query="BBB", group="nothing_found")          # a report's title is always shown
    # one report names the fund in its reasons; what the later one says beyond its title is not shown
    reports = ask("finder", fund="AAA", group="nothing_found")
    assert ids(reports) == ["nf-0001"] and reports["left_out"].startswith("1 more items do not say")
    assert "left_out" not in ask("finder", fund="BBB", group="signals")
    # the same for a developer and strategies made on data after its cap
    listed = ask("developer")
    assert ledger_rows(listed, "strategies")["str-0002"]["signals"] == "hidden"
    assert listed["declines"]["rows"] == [["dc-0001", "hidden"]]
    assert ledger_rows(listed)["sig-0001"]["strategies"] == ["str-0001"]
    built = ask("developer", fund="AAA", group="strategies")
    assert ids(built) == ["str-0001"] and built["left_out"].startswith("1 more")
    used = ask("developer", query="sig-0001")
    assert ids(used, "strategies", "declines") == ["str-0001"] and used["left_out"].startswith("2 more")
    # a strategy that also reads a signal which is not listed is on no signal's row
    made.add(made.strategy(1, signals=("sig-0001", "sig-0999")))
    assert ledger_rows(ask("developer"))["sig-0001"]["strategies"] == ["str-0001"]


def test_a_store_that_holds_nothing_back_has_no_confirmation(tmp_path):
    inst = make_instance(tmp_path / "inst")
    made = MadeUp(inst, early=CAP)
    made.add(made.signal(0), made.strategy(0))
    with asking(inst) as ask:
        listed = ask("developer")
        assert not {"confirmed", "confirmation"} & set(listed["signals"]["columns"])
        assert ledger_rows(listed)["sig-0001"]["strategies"] == ["str-0001"]
        assert ask("developer", confirmation="confirmed")["left_out"].startswith("1 more")
        # there a finder sees the whole store, strategies and declines included, as before
        assert ids(ask("finder")) == ["sig-0001", "str-0001"] and "strategies" not in ask("finder")["signals"]["columns"]


def test_a_noise_store_lists_its_own_work_and_is_not_named(tmp_path):
    inst = make_instance(tmp_path / "inst", store="noise")
    made = MadeUp(inst, store="noise", early=CAP)
    made.add(made.signal(0), made.signal(1, store="disguised"), made.nothing(0, store="curated"), made.nothing(1))
    with asking(inst) as ask:
        for role in ("finder", "developer"):
            listed = ask(role, "noise")
            assert ids(listed) == ["sig-0001", "nf-0002"] and "noise" not in json.dumps(listed)
            assert ask(role, "noise", whole=True, after="sig-0002")["rejection"]["check"] == "after"


def test_the_five_minute_track_keeps_its_own_rules(research_instance):
    inst = research_instance
    blocks = dict(discovery_start="2024-01-02", signal_test_start="2024-01-10", strategy_test_start="2024-01-19")
    write_market(inst, *make_market({"A": Fund()}, date(2024, 1, 2), date(2024, 1, 18), 12), blocks=blocks)
    made = MadeUp(inst, "intraday", early="2024-01-09", late="2024-01-18")
    close = {"kind": "forward_return", "symbol": "A", "window": "to_close"}
    bars = {"kind": "forward_return", "symbol": "A", "window": "bars", "horizon": 12, "entry": "next_open"}
    made.add(made.confirmed(0, outcome=close, needs_fast_action=True), made.confirmed(1, outcome=bars, held=False),
             made.confirmed(2, outcome=close, last_day="2024-01-19"), made.confirmed(3, store="curated"), made.nothing(0),
             made.strategy(0))
    with asking(inst) as ask:
        finder = ask("finder", "intraday")
        assert ids(finder) == ["sig-0003", "sig-0002", "sig-0001", "nf-0001"] and "confirm" not in json.dumps(finder)
        assert [r["predicts"] for r in ledger_rows(finder).values()] == ["A to_close", "A bars 12 next_open", "A to_close"]
        assert ledger_rows(finder)["sig-0001"]["needs_fast_action"] is True
        # the developer learns nothing of the two that are not confirmed for it, by any count or filter
        developer = ask("developer", "intraday")
        assert ids(developer) == ["sig-0001", "nf-0001", "str-0001"] and developer["counts"]["signals"] == 1
        assert developer["signals_by_fund"]["rows"] == [["A", 1]] and "left_out" not in developer
        assert ledger_rows(developer)["sig-0001"]["strategies"] == ["str-0001"] and developer["blocks"]
        assert ids(ask("developer", "intraday", fund="A", outcome_kind="forward_return")) == ["sig-0001", "str-0001"]
        for sent, check in (({"after": "sig-0002"}, "after"), ({"confirmation": "unconfirmed"}, "input"),
                            ({"outcome_kind": "forward_group_return"}, "input")):
            assert ask("developer", "intraday", whole=True, **sent)["rejection"]["check"] == check
