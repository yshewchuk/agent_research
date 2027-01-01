"""Assignments put together from building blocks: the shipped sets, the draw, what is refused, and what is written."""
import csv
import hashlib
import itertools
import json
import re
from dataclasses import replace
from datetime import date, timedelta

import pytest
import yaml

from engine import stock_ranking
from engine.agents.launcher import NEEDS_RECORD, NEEDS_WEB, resolve_assignment, without_marks
from engine.assignments import (COLUMNS, FILE, draw, draw_for, drawn_from, enough_sessions, for_instance, load_sets, on_store, report,
                                write_round)
from engine.cli import main
from engine.config import ConfigError, Instance
from engine.curated import save_index
from engine.ingest.market_days import MANIFEST_KEY
from engine.instance import TEMPLATES, init_instance
from engine.outcomes import outcome_menu
from engine.series import entry
from engine.storage import open_storage
from engine.upgrade import apply_upgrade, format_report, inspect_instance
from tests.stores import set_config

NAMES = ("developers_daily", "developers_five_minute", "finders_daily", "finders_five_minute")
STOCKS = {"funds": stock_ranking.BLOCK}
MARKS = {"published": {NEEDS_WEB}, "adds": {NEEDS_RECORD}}          # of the blocks of `begin`
UNIVERSE = yaml.safe_load((TEMPLATES / "config" / "universe.research.yaml").read_text())
FUNDS = {*UNIVERSE["tradeable"], *UNIVERSE["non_traded"]}
# no line without words, no two lines run together, no list without an item, no place left to fill in
GAP = re.compile(r"[{}]|\*\* *(\.|,|$)|^- *$|\n\n\n|search:\n\n(?!- \*\*)|None", re.M)


@pytest.fixture
def inst(tmp_path):
    return Instance(init_instance(tmp_path / "i"))


@pytest.fixture
def quick(monkeypatch):
    """Without the search for how many sessions would be enough, which takes seconds and has a test of its own."""
    monkeypatch.setattr("engine.assignments.enough_sessions", lambda s, r, seed: 99)


def change(inst, alter):
    """Change the instance's sets as its owner would."""
    f = inst.config_dir / FILE
    about = yaml.safe_load(f.read_text())
    alter(about)
    f.write_text(yaml.safe_dump(about, sort_keys=False))


def rows(s):
    """Every assignment the set can give, as {factor: block}."""
    for n in range(s.others[0], s.others[1] + 1):
        for row in s.possible(n):
            yield {f: b for f, b in zip(s.factors, row) if b is not None}


# ---------- the shipped sets ----------

@pytest.mark.parametrize("name", NAMES)
def test_every_text_is_whole_and_names_no_fund(inst, name):
    s = load_sets(inst)[name]
    fixed, texts = {3, 4} if name == "developers_daily" else {3}, set()
    for row in rows(s):
        text, marks = without_marks(marked := s.text(row))
        assert len(row) in fixed and s.always <= set(row)
        assert marks == MARKS.get(row.get("begin"), set())
        assert not GAP.search(text) and text.endswith(".\n") and FUNDS.isdisjoint(re.findall(r"\w+", text))
        assert text.count("\n- **") == len(row) - len(s.always)
        said = s.rewords.get(("funds", row.get("funds")), {})
        for factor, blocks in s.factors.items():         # a factor that is not fixed leaves no trace
            place = "{" + factor + "}"
            for block, words in blocks.items():
                words = said.get((factor, block), words)
                assert (s.lines.get(factor, place).replace(place, words) in marked) == (row.get(factor) == block)
        texts.add(text)
    assert len(texts) == sum(1 for _ in rows(s))


def test_a_text_with_two_factors_fixed(inst):
    assert load_sets(inst)["developers_daily"].text({"job": "lower_risk", "funds": "bonds", "decide": "how_much"}) == """\
Build a strategy from the confirmed signals in `search_ledger`. It should do one job:

`lower_risk`: it loses clearly less than the fixed mix of the same funds at its own average holdings, for little or no lost return.

This is the ground to search:

- **Funds:** bonds, and their inverse funds where the store has them.
- **What the signals decide:** how much to hold, by degrees.

Everything else is yours to choose. Search this ground with curiosity and patience. If the evidence leads you past one of these points, follow it and say why, but keep to the job.

Submit each distinct strategy that holds up, with its rationale. If none does, decline: name the signals you considered, say what you tried and what came closest, so that the next developer can go on from there.
"""


def test_what_the_templates_funds_do_not_allow_is_never_asked(inst):
    """Two funds for international shares, one for each sector and for government bonds, and a ranking needs five."""
    sets = load_sets(inst)
    for row in rows(sets["finders_daily"]):
        assert row.get("predict") != "ranking" or row.get("funds", "together") in ("together", stock_ranking.BLOCK)
        assert row.get("predict") != "relative" or row.get("funds") not in ("sector", "government")
    assert "ranking" not in sets["finders_five_minute"].factors["predict"]               # the menu of that track has none
    for row in rows(sets["finders_five_minute"]):
        assert row.get("predict") != "relative" or row.get("funds") not in ("sector", "government")
    for name in NAMES[:2]:
        for row in rows(sets[name]):
            assert row.get("decide") != "which" or (row.get("how_many") != "one" and row.get("funds") != "sector")
            assert row.get("how_many") not in ("two", "several") or row.get("funds") != "sector"
            assert row.get("how_many") != "several" or row.get("funds") != "intl"


def test_the_five_minute_finders_are_asked_for_what_their_menu_offers(inst):
    """The words of `how_far` and `predict` against the menu of that track."""
    s, menu = load_sets(inst)["finders_five_minute"], outcome_menu(interval="5m")
    assert f"({menu['horizon']['max']} five-minute bars)" in s.factors["how_far"]["hours"] and len(s.factors["how_far"]) == 4
    windows = {k["kind"]: set(k["windows"]) for k in menu["kinds"]}
    for kind in ("forward_return", "forward_relative_return", "forward_downside_volatility"):         # return, relative, falls
        assert windows[kind] == {"bars", "to_close", "overnight"}
    assert "stock_groups" not in s.factors["data"] and "forward_group_return" not in windows
    assert not re.search(r"\d:\d\d|o'clock|morning|afternoon|midday|noon|\blunch|first hour|last hour", " ".join(s.text(row) for row in rows(s)))


def test_with_single_stocks_every_text_is_about_stocks_and_asks_for_what_their_tool_offers(inst):
    s = load_sets(inst)["finders_daily"]
    texts = [s.text(row) for row in rows(s) if STOCKS.items() <= row.items()]
    assert len(texts) > 100 and all("`rank_stocks`" in t and "single stocks instead of funds" in t for t in texts)
    assert not any("fund or funds" in t or "one fund" in t or "a fund will" in t or "the funds relate" in t or "chart funds" in t for t in texts)
    asked = {int(n) for t in texts for n in re.findall(r"\d+", next((x for x in t.splitlines() if "How far ahead" in x), ""))}
    assert asked == set(stock_ranking.HORIZONS)
    for row in rows(s):                                    # and no other text knows of them
        assert STOCKS.items() <= row.items() or not re.search(r"rank_stocks|single stocks instead", s.text(row))


def test_a_block_with_a_share_comes_up_in_that_share_of_the_sessions_and_the_others_stay_even(inst):
    def give(share):
        return lambda about: about["sets"]["finders_daily"]["factors"]["funds"]["blocks"][stock_ranking.BLOCK].update(share=share)
    s = load_sets(inst)["finders_daily"]
    assert s.shares == {("funds", stock_ranking.BLOCK): 0.2} and for_instance(inst, s)[0].shares == {}         # off in a new instance
    for sessions in (5, 24, 60):
        rounds = [draw(s, sessions, seed) for seed in range(8)]
        for r in rounds:
            counts = {b: sum(row.get("funds") == b for row in r.rows) for b in s.factors["funds"]}
            assert abs(counts.pop(stock_ranking.BLOCK) - sessions / 5) < 1 and max(counts.values()) - min(counts.values()) <= 1
            for even in (first := times(s, r))[0], *(x for f, x in zip(s.factors, first[1]) if f != "funds"):
                assert max(even) - min(even) <= 1
    assert draw(s, 24, 3) == draw(s, 24, 3)
    for share, message in ((0.6, "must add up to less than 0.6"), (0, "above 0 and below 1"), ("a fifth", "above 0 and below 1")):
        change(inst, give(share))
        with pytest.raises(ConfigError, match=message):
            load_sets(inst)


def test_shares_hold_over_many_rounds_of_one_session_however_many_blocks_have_one(inst):
    s = load_sets(inst)["finders_daily"]
    for shares in ({"us": 0.2}, {"us": 0.2, "intl": 0.2, "together": 0.1}):
        one = replace(s, shares={("funds", b): x for b, x in shares.items()})
        found = [draw(one, 1, seed).rows[0].get("funds") for seed in range(1500)]
        for block, share in shares.items():
            assert found.count(block) / len(found) == pytest.approx(share, abs=0.035), (shares, block)
        assert found.count(None) / len(found) == pytest.approx(0.4, abs=0.045)
    none = replace(s, others=(0, 1), shares={("funds", "us"): 0.05})             # a session that fixes nothing
    assert draw(none, 1, 1).rows == ({},)


def test_what_is_wrong_with_a_set_is_said_with_the_name_of_its_file(inst):
    f = inst.config_dir / FILE
    assert {s.file for s in load_sets(inst).values()} == {f}

    def never(about):
        about = about["sets"]["finders_daily"]
        about["leave_out"] += [{"funds": stock_ranking.BLOCK, f: list(about["factors"][f]["blocks"])} for f in ("predict", "data", "how_far")]
    change(inst, never)
    with pytest.raises(ConfigError, match=re.escape(f"{f}, set finders_daily: leave_out leaves no assignment with funds: single_stocks")):
        load_sets(inst)


@pytest.mark.parametrize("about, message", [
    ({"rewords": {"data": {"gold": "x"}}}, "names data: gold, and no other factor has such a block"),
    ({"rewords": {"funds": {"us": "x"}}}, "names funds: us, and no other factor"), ({"rewords": {"data": {"rates": " "}}}, "rates of data in rewords"),
    ({"rewords": {"data": {"rates": "{place}"}}}, "has a place to fill in"), ({"rewords": ["data"]}, "must name other factors"),
    ({"need": "orats"}, "must be its words, or have words and needs, share or rewords")])
def test_words_for_other_blocks_must_fit_them(inst, about, message):
    change(inst, lambda sets: sets["sets"]["finders_daily"]["factors"]["funds"]["blocks"].update(us={"words": "US shares", **about}))
    with pytest.raises(ConfigError, match=re.escape(message)):
        load_sets(inst)


def test_single_stocks_go_by_one_name(inst):
    change(inst, lambda sets: sets["sets"]["finders_daily"]["factors"]["funds"]["blocks"].update(shares={"needs": "stock_ranking", "words": "x"}))
    with pytest.raises(ConfigError, match="must be called single_stocks"):
        load_sets(inst)


def test_the_general_finder_texts_name_no_fund_and_carry_only_the_mark_for_the_record():
    marked = set()
    for name in ("adds", "events", "implied_volatility", "rates", "returns"):
        text, marks = without_marks((TEMPLATES / "assignments" / f"finder_{name}.md").read_text())
        assert FUNDS.isdisjoint(re.findall(r"\w+", text)) and "{" not in text and "Register each distinct signal that holds up, with its reason" in text
        if marks:
            assert marks == {NEEDS_RECORD}
            marked.add(name)
    assert marked == {"adds", "returns"}                 # both ask the finder to read what others registered


# ---------- the draw ----------

def times(s, r):
    """How often each factor that takes turns is fixed, and how often each block of each factor comes up that has no share."""
    return ([sum(f in row for row in r.rows) for f in s.factors if f not in s.always],
            [[sum(row.get(f) == b for row in r.rows) for b in blocks if (f, b) not in s.shares] for f, blocks in s.factors.items()])


@pytest.mark.parametrize("name,sessions", [(name, n) for name in NAMES for n in (1, 10, 24)]
                         + [("developers_daily", 88), ("developers_five_minute", 68), ("finders_daily", 165),
                            ("finders_five_minute", 125)])
def test_a_round_is_even_and_every_pair_meets_where_there_are_enough_sessions(inst, name, sessions):
    s = load_sets(inst)[name]                            # with the blocks that need data
    r = draw(s, sessions, seed=sessions)
    assert len(r.rows) == sessions and all(s.goes(row) and s.always <= set(row) for row in r.rows)
    fixed = [len(row) - len(s.always) for row in r.rows]
    counts = [fixed.count(n) for n in range(s.others[0], s.others[1] + 1)]
    assert sum(counts) == sessions and max(counts) - min(counts) <= 1
    for even in (first := times(s, r))[0], *first[1]:
        assert max(even) - min(even) <= 1
    can = {pair for row in rows(s) for pair in itertools.combinations(row.items(), 2)}
    do = {pair for row in r.rows for pair in itertools.combinations(row.items(), 2)}
    assert do <= can and (r.pairs, r.never_met) == (len(can), len(can - do))
    assert r.never_met == 0 if sessions > 50 else r.never_met > 0
    if sessions == 10:                                   # so few that hardly a pair needs to meet twice
        assert len(do) >= 0.9 * sum(len(row) * (len(row) - 1) / 2 for row in r.rows)
    assert len({tuple(row.items()) for row in r.rows}) == sessions


def test_the_same_seed_gives_the_same_round_and_another_seed_another(inst):
    s = load_sets(inst)["developers_five_minute"]
    assert draw(s, 20, 3) == draw(s, 20, 3) != draw(s, 20, 4)
    # and the same in another process and on another machine
    assert draw(s, 3, 1).rows == ({"funds": "bonds", "holding_time": "session", "decide": "leaving"},
                                  {"funds": "us", "holding_time": "sessions", "begin": "published"},
                                  {"begin": "simple", "decide": "how_much", "how_many": "several"})


def test_a_round_with_too_few_sessions_says_what_is_left_out_and_how_many_would_do(inst):
    s = load_sets(inst)["developers_five_minute"]
    r = draw(s, 40, 8)
    enough = enough_sessions(s, r, 8)
    assert r.never_met and 42 < enough < 70 and draw(s, enough, 8).never_met == 0 < draw(s, enough - 1, 8).never_met
    assert list(report(s, r, 8))[-1] == (f"{r.never_met} of 138 pairs of blocks are left out. {enough} sessions from this set "
                                         "with this seed would leave none out.")
    assert list(report(s, draw(s, enough, 8), 8))[-1] == "All 138 pairs of blocks come up at least once."


def small(others, leave_out=(), **sizes):
    """A set of its own: each factor with so many blocks, a, b, c and so on."""
    return {"role": "finder", "store": "curated", "frame": "Look here:\n\n{points}\n", "others": others, "leave_out": list(leave_out),
            "factors": {f: {"line": f"- {f} {{{f}}}", "blocks": {b: f"word {b}" for b in "abcdefghi"[:n]}} for f, n in sizes.items()}}


def test_all_factors_can_be_fixed_and_there_may_be_only_one(inst):
    change(inst, lambda about: about["sets"].update(every=small(3, x=4, y=4, z=3), one=small(1, x=2)))
    sets = load_sets(inst)
    r = draw(sets["every"], 16, 0)                       # as few as can be: four blocks by four
    assert r.never_met == 0 and r.pairs == 40 and times(sets["every"], r)[1][:2] == [[4] * 4] * 2
    r = draw(sets["one"], 5, 0)
    assert sorted(times(sets["one"], r)[1][0]) == [2, 3] and r.pairs == 0
    assert "pairs" not in "\n".join(report(sets["one"], r, 0))


def test_combinations_left_out_never_come_up_even_where_they_stand_in_the_way(inst):
    change(inst, lambda about: about["sets"].update(
        hard=small(2, [{"x": "a", "y": ["b", "c"]}], x=2, y=3), never=small(2, [{"x": ["a", "b"], "y": ["a", "b"]}], x=2, y=2, z=3)))
    sets = load_sets(inst)
    r = draw(sets["hard"], 40, 0)                        # `a` of x goes with one block of y alone
    assert r.pairs == 4 and r.never_met == 0 and all(row["x"] == "b" or row["y"] == "a" for row in r.rows)
    r = draw(sets["never"], 40, 0)                       # x and y never in one assignment
    assert r.pairs == 12 and r.never_met == 0 and all(len(row) == 2 and "z" in row for row in r.rows)


# ---------- the data that an instance offers ----------

def with_data(inst, asked, **ends):
    """A curated index with one series from each source, {source: (first day, last day)}, and a stock table, and the
    calendar that says which days a finder does not see."""
    storage = open_storage(inst)
    save_index(storage, {"files": [{"dataset": "stocks_daily", "partition": "year=2015", "date_min": "2015-01-02", "rows": 9}],
                         "series": {f"X.{k.upper()}": entry("made up", "points", k, *days) for k, days in ends.items()}})
    days = (date(2015, 1, 1) + timedelta(days=n) for n in range(3700))
    storage.put(MANIFEST_KEY, json.dumps({"days": {str(d): {"status": "ok"} for d in days if d.weekday() < 5}}).encode())
    set_config(inst, "universe", series=asked)
    set_config(inst, "data", cap_date="2024-12-31")


def left_out(inst):
    s, without = for_instance(inst, load_sets(inst)["finders_daily"])
    gone = [b for b in load_sets(inst)["finders_daily"].factors["data"] if b not in s.factors["data"]]
    assert without[0] == "single_stocks of funds (stock_ranking)"              # nobody here has the table of stocks
    assert [w.split(" of data (")[0] for w in without[1:]] == gone
    return gone


def test_a_block_is_left_out_where_the_instance_does_not_offer_its_data(inst, capsys, quick):
    everything = ["option_prices", "rates", "events", "stock_groups"]
    assert left_out(inst) == everything                  # a new instance: nothing downloaded
    whole = ("2010-01-04", "2024-12-31")
    with_data(inst, ["treasury", "events"], treasury=whole, orats=whole, events=("2024-06-03", "2024-12-31"))
    # the events begin in the days that a finder does not see, and the instance does not ask for option prices
    assert left_out(inst) == ["option_prices", "events", "stock_groups"]
    with_data(inst, ["treasury", "events", "orats"], treasury=whole, orats=whole, events=whole)
    set_config(inst, "research", stock_groups=True)
    assert left_out(inst) == []
    set_config(inst, "research", stock_groups=False)
    assert main(["draw-assignments", "--instance", str(inst.path), "--set", "finders_daily", "--sessions", "30", "--dry-run"]) == 0
    said = capsys.readouterr().out
    assert ("Left out, because sessions on the curated store are not offered what they need: single_stocks of funds (stock_ranking), "
            "stock_groups of data (stock_groups).") in said
    assert "  rates" in said and "  stock_groups" not in said


@pytest.mark.parametrize("line, share, offered", [(False, None, False), (True, None, True), (False, 1, True), (False, 0.5, False), (True, 0.5, False)])
def test_a_source_for_a_share_of_the_sessions_counts_where_every_session_of_the_role_has_it(inst, line, share, offered):
    """`more_series`, by its line in research.yaml or by the share of the role's own sessions, which goes before that line."""
    with_data(inst, [], treasury=("2010-01-04", "2024-12-31"))
    set_config(inst, "universe", more_series=["treasury"])
    set_config(inst, "research", more_series=line)
    s = load_sets(inst)["finders_daily"]
    for role, other in (("finder", "developer"), ("developer", "finder")):
        set_config(inst, "agents", **{f"{role}_features": None if share is None else {"more_series": share},
                                      f"{other}_features": {"more_series": 1 - (share or 0)}})
        assert ("rates" in for_instance(inst, replace(s, role=role))[0].factors.get("data", {})) is offered, role


def test_where_the_held_back_days_cannot_be_counted_only_finders_are_offered_nothing(inst):
    whole, s = ("2010-01-04", "2024-12-31"), load_sets(inst)["finders_daily"]
    with_data(inst, ["treasury", "events"], treasury=whole, events=whole)
    open_storage(inst).put(MANIFEST_KEY, b'{"days": {}}')
    for role, offered in (("finder", False), ("developer", True), ("evaluator", True)):
        kept = for_instance(inst, replace(s, role=role))[0].factors["data"]
        assert ("rates" in kept, "events" in kept) == (offered, offered) and "option_prices" not in kept, role


def test_a_made_up_market_gets_the_same_set_without_the_kinds_of_funds(inst, capsys, quick):
    sets = load_sets(inst)
    for name, others in (("developers_daily", (2, 3)), ("finders_daily", (3, 3))):
        s, without = for_instance(inst, on_store(sets[name], "disguised"))
        assert [*s.factors] == [f for f in sets[name].factors if f != "funds"] and s.others == others
        assert without[0].startswith("funds (real_market") and s.frame == sets[name].frame and s.always == sets[name].always
        for row in draw(s, 12, 1).rows:
            text, marks = without_marks(s.text(row))
            assert "Funds:" not in text and "calendar" not in text and not GAP.search(text) and NEEDS_WEB not in marks
        assert "published of begin (real_market)" in without and "published" not in s.factors["begin"]
    # five-minute bars are for five-minute strategies, whichever market they come from
    with pytest.raises(ConfigError, match="developers_five_minute is for the intraday store, and disguised has bars of another length"):
        on_store(sets["developers_five_minute"], "disguised")
    assert main(["draw-assignments", "--instance", str(inst.path), "--set", "developers_daily", "--store", "disguised",
                 "--sessions", "6", "--seed", "2"]) == 0
    assert ("Left out, because sessions on the disguised store are not offered what they need: funds (real_market), published of begin "
            "(real_market).") in capsys.readouterr().out
    with open(inst.path / "assignments" / "developers_daily_2.csv", newline="") as f:
        assert {row["store"] for row in csv.DictReader(f)} == {"disguised"}


def test_every_store_of_a_made_up_instance_is_a_made_up_market(tmp_path):
    made_up = Instance(init_instance(tmp_path / "c", "calibration"))
    for name, others in (("developers_five_minute", (3, 3)), ("developers_daily", (2, 3))):
        s, without = for_instance(made_up, load_sets(made_up)[name])
        assert without == ["funds (real_market)", "published of begin (real_market)"] and "funds" not in s.factors and s.others == others
        assert not [row for row in rows(s) if without_marks(s.text(row))[1]]              # so that no session of it asks for the web


def test_a_block_may_hold_the_two_marks_and_the_file_keeps_them(inst):
    change(inst, block("begin", simple="{needs_record}{needs_web}with one signal."))
    s = load_sets(inst)["developers_daily"]
    text = s.text({"job": "open", "begin": "simple", "how_many": "one"})
    assert "- **Where to begin:** {needs_record}{needs_web}with one signal." in text
    assert without_marks(text)[1] == {NEEDS_RECORD, NEEDS_WEB} and "- **Where to begin:** with one signal." in without_marks(text)[0]


def test_a_set_that_needs_what_is_missing_everywhere_is_refused(inst):
    change(inst, lambda about: about["sets"].update(rates={**small(1, x=2), "factors": {
        "x": {"needs": "treasury", "line": "- {x}", "blocks": {"a": "short rates", "b": "long rates"}}}}))
    with pytest.raises(ConfigError, match="no whole assignment is left without x, which needs treasury"):
        for_instance(inst, load_sets(inst)["rates"])


# ---------- a round for a role, on daily and on five-minute bars ----------

def with_five_minute_bars(inst, first="2017-01-03", last="2022-12-30"):
    storage = open_storage(inst)
    save_index(storage, {"files": [{"dataset": "bars_5m", "partition": "month=2017-01", "date_min": first, "date_max": last, "rows": 9}]})


@pytest.mark.parametrize("role", ["finder", "developer"])
def test_a_round_for_a_role_keeps_the_shares_and_spreads_both_kinds_over_it(inst, role):
    with_five_minute_bars(inst)
    sets, daily, five = load_sets(inst), f"{role}s_daily", f"{role}s_five_minute"
    for sessions, seed in ((24, 1), (24, 2), (10, 3), (3, 4), (1, 5)):
        whole = draw_for(inst, role, sessions, seed)
        kinds = [s.name for s, _ in whole.order]
        assert len(kinds) == sessions and set(kinds) <= {daily, five} and abs(kinds.count(five) - sessions / 4) < 1
        for s, r in whole.parts:                         # each set's sessions are those of a round from that set alone
            assert r == draw(for_instance(inst, sets[s.name])[0], kinds.count(s.name), seed)
            assert sorted(map(str, r.rows)) == sorted(str(row) for other, row in whole.order if other.name == s.name)
        assert whole == draw_for(inst, role, sessions, seed)
        if sessions == 24:
            assert kinds.count(five) == 6 and 2 <= kinds[:12].count(five) <= 4 and "five" not in " ".join(whole.notes)
    assert draw_for(inst, role, 24, 1).order != draw_for(inst, role, 24, 2).order
    # rounds of one session keep the shares between them
    assert 35 <= sum(draw_for(inst, role, 1, seed).parts[0][0].name == five for seed in range(200)) <= 65


def test_the_list_of_such_a_round_tells_a_script_and_a_record_all_they_need(inst, capsys, quick):
    with_five_minute_bars(inst)
    command = ["draw-assignments", "--instance", str(inst.path), "--role", "developer", "--sessions", "12", "--seed", "3"]
    assert main([*command, "--dry-run"]) == 0
    shown, before = capsys.readouterr().out, files(inst)
    assert main(command) == 0
    said, folder = capsys.readouterr().out, inst.path / "assignments"
    assert len(files(inst)) == len(before) + 13 and said.split("The first text")[0].split("Written to")[0] == shown.split("The first text")[0]
    assert "12 sessions for the role developer, seed 3, in the order to run: 9 from developers_daily (store curated), 3 from " \
           "developers_five_minute (store intraday)" in said and "\ndevelopers_five_minute, 3 of the 12:\n" in said
    with open(folder / "round_developer_3.csv", newline="") as f:
        listed = list(csv.DictReader(f))
    assert [*listed[0]][:len(COLUMNS)] == [*COLUMNS] and [row["order"] for row in listed] == [str(n) for n in range(1, 13)]
    sets = load_sets(inst)
    for row, (s, fixed) in zip(listed, draw_for(inst, "developer", 12, 3).order, strict=True):
        assert (row["role"], row["store"], row["set"], row["seed"]) == ("developer", s.store, s.name, "3")
        source, text = resolve_assignment(inst, row["file"])
        assert text == s.text(fixed)
        # a factor that the set does not have is not in the record, one that was not fixed is there without a block
        assert drawn_from(source, text) == {"set": s.name, "list": "round_developer_3.csv", "seed": 3,
                                            "factors": {f: fixed.get(f) for f in sets[s.name].factors}}
        assert (row["job"] == "n/a") == (s.name == "developers_five_minute")
    assert main(command) == 2 and "round_developer_3_01.md is there already" in capsys.readouterr().err


def test_a_round_without_five_minute_bars_is_daily_only_and_says_so(inst, tmp_path, capsys, quick):
    def said(instance, *more) -> str:
        assert main(["draw-assignments", "--instance", str(instance.path), "--role", "finder", "--sessions", "8", "--seed", "1", "--dry-run", *more]) == 0
        out = capsys.readouterr().out
        assert "in the order to run: 8 from finders_daily (store " in out and "The whole round is on daily bars." in out
        return out
    nothing = "No session from finders_five_minute: this instance has no five-minute bars from 2017-01-01 to 2020-12-31."
    assert nothing in said(inst)
    with_five_minute_bars(inst, first="2021-01-04")                                 # a finder never sees these
    assert nothing in said(inst)
    assert len(draw_for(inst, "developer", 8, 1).parts) == 2                         # and a developer does
    with_five_minute_bars(inst)
    assert "No session from finders_five_minute: the disguised store has bars of another length." in said(inst, "--store", "disguised")
    made_up = Instance(init_instance(tmp_path / "c", "calibration"))
    with_five_minute_bars(made_up)
    assert "No session from finders_five_minute: a round for a made-up market is on daily bars only." in said(made_up)


def test_a_share_of_nothing_leaves_a_set_out(inst):
    with_five_minute_bars(inst)
    for shares in ({"finders_daily": 1, "finders_five_minute": 0}, {"finders_daily": 1.0}):
        change(inst, lambda about: about["rounds"].update(finder=shares))
        whole = draw_for(inst, "finder", 6, 1)
        assert [(s.name, len(r.rows)) for s, r in whole.parts] == [("finders_daily", 6)] and "bars" not in " ".join(whole.notes)


def test_a_set_that_rests_on_missing_data_leaves_the_round_to_the_others(inst):
    def needs(about):                                    # `job` stands in the frame, so no assignment can do without it
        about["sets"]["developers_daily"]["factors"]["job"]["needs"] = "orats"
    with_five_minute_bars(inst)
    change(inst, needs)
    whole = draw_for(inst, "developer", 8, 1)
    assert [(s.name, len(r.rows)) for s, r in whole.parts] == [("developers_five_minute", 8)]
    assert whole.notes[0].startswith("No session from developers_daily: no whole assignment is left without job, which needs orats. ")
    assert whole.notes[1] == "The whole round is on five-minute bars."

    change(inst, lambda about: (about["sets"].update(more={**about["sets"]["developers_daily"], "factors": {
        **about["sets"]["developers_daily"]["factors"], "job": {"blocks": {"open": "Any."}}}, "leave_out": []}),
        about["rounds"].update(developer={"developers_daily": 0.5, "more": 0.25, "developers_five_minute": 0.25})))
    whole = draw_for(inst, "developer", 8, 1)
    assert [(s.name, len(r.rows)) for s, r in whole.parts] == [("more", 4), ("developers_five_minute", 4)]
    assert whole.notes[1] == "The other sets share the whole round."

    save_index(open_storage(inst), {"files": []})        # nothing is left for five-minute bars either
    change(inst, lambda about: about["rounds"].update(developer={"developers_daily": 0.75, "developers_five_minute": 0.25}))
    with pytest.raises(ConfigError, match="no set is left for a round for the role developer. No session from developers_daily: no whole"):
        draw_for(inst, "developer", 8, 1)
    # what is wrong in the file or the settings is no missing data
    with_five_minute_bars(inst)
    change(inst, lambda about: about["sets"]["developers_daily"]["factors"]["job"].update(needs="tea leaves"))
    with pytest.raises(ConfigError, match="needs 'tea leaves'"):
        draw_for(inst, "developer", 8, 1)
    change(inst, needs)
    set_config(inst, "data", cap_date=None)
    with pytest.raises(ConfigError, match="cap_date is not set"):
        draw_for(inst, "developer", 8, 1)


@pytest.mark.parametrize("shares,message", [
    ({"finders_daily": 0.75, "finders_five_minute": 0.5}, "the shares add up to 1.25, and they must add up to 1"),
    ({"finders_daily": 0, "finders_five_minute": 0}, "the shares add up to 0, and they must add up to 1"),
    ({"finders_daily": 0.75, "finders_five_minute": 0.24}, "the shares add up to 0.99, and they must add up to 1 (thirds, for example, as 0.34"),
    ({"finders_daily": 0.75, "finders_five_minute": 0.2499999}, "the shares add up to 0.9999999, and they must"),
    ({"finders_daily": 75, "finders_five_minute": 25}, "the share of finders_daily must be a number from 0 to 1, such as 0.25, and not 75"),
    ({"finders_daily": 1.25, "finders_five_minute": -0.25}, "the share of finders_daily must be a number from 0 to 1"),
    ({"finders_daily": "most"}, "the share of finders_daily must be a number from 0 to 1, such as 0.25, and not 'most'"),
    ({"finders_daily": True}, "the share of finders_daily must be a number from 0 to 1"),
    ({"finders_weekly": 1}, "there is no set 'finders_weekly'; the sets are developers_daily"),
    ({"developers_daily": 1}, "set developers_daily is for another role, developer"),
    (None, "this must say which sets a round for the role is made of"), (["finders_daily"], "this must say which sets"),
    ({"finders_five_minute": 1}, "no set is left for a round for the role finder. No session from finders_five_minute: this instance has no")])
def test_shares_that_make_no_sense_are_refused_and_one_set_is_still_drawn(inst, capsys, quick, shares, message):
    change(inst, lambda about: about["rounds"].update(finder=shares))
    command = ["draw-assignments", "--instance", str(inst.path), "--sessions", "4", "--seed", "1"]
    assert main([*command, "--role", "finder"]) == 2 and message in capsys.readouterr().err
    assert not list((inst.path / "assignments").glob("round_*"))
    assert main([*command, "--role", "developer", "--dry-run"]) == 0 and main([*command, "--set", "finders_daily"]) == 0


def test_a_file_from_before_the_shares_still_gives_rounds_from_one_set(inst, capsys, quick):
    change(inst, lambda about: about.pop("rounds"))
    command = ["draw-assignments", "--instance", str(inst.path), "--sessions", "4", "--seed", "1"]
    assert main([*command, "--set", "finders_daily"]) == 0 and (inst.path / "assignments" / "finders_daily_1.csv").is_file()
    assert main([*command, "--role", "finder"]) == 2 and "as the template's file does" in capsys.readouterr().err
    assert "rounds: " in format_report(inspect_instance(inst))                       # an upgrade tells the owner of it
    for both in (["--role", "finder", "--set", "finders_daily"], []):                # one or the other
        with pytest.raises(SystemExit):
            main([*command, *both])


# ---------- what is refused ----------

def daily(**changes):
    return lambda about: about["sets"]["developers_daily"].update(changes)


def factor(name, **changes):
    return lambda about: about["sets"]["developers_daily"]["factors"][name].update(changes)


def block(name, **words):
    return lambda about: about["sets"]["developers_daily"]["factors"][name]["blocks"].update(words)


@pytest.mark.parametrize("alter,message", [
    (daily(role="trader"), "there is no role 'trader'; it must be one of finder, developer, evaluator"),
    (daily(store="weekly"), "there is no store 'weekly'; it must be one of curated, disguised, noise, intraday"),
    (daily(frame="Do this:\n{points}"), "the frame has no place {job}, and job has no line"),
    (daily(frame="Do {job}."), "the frame has no place {points} for the lines of funds, holding_time"),
    (daily(frame="Do {job} on {funds}:\n{points}"), "funds has a line, so the frame must not have the place {funds} as well"),
    (daily(frame="Do {job} with {signal_id}:\n{points}"), "the frame has the place {signal_id}, and no factor of that name"),
    (daily(always=[]), "job is not always fixed, so it needs a line"),
    (daily(always=["jobs"]), "always must be a list of factors of this set"),
    (daily(others=[2, 6]), "of the 5 factors that are not always fixed"),
    (daily(others=0), "others may not be 0 here: {points} could stay empty"),
    (factor("begin", line="- **Where to begin:**"), "the line of begin must be a text with the place {begin} and no other"),
    (factor("begin", blocks={}), "factor begin must have blocks"),
    (block("begin", simple="with {funds}"), "block simple of begin has a place to fill in"),
    (block("begin", simple="{needs_web}with {signal_id}"), "block simple of begin has a place to fill in"),
    (block("begin", simple="{needs_luck}with it"), "block simple of begin has a place to fill in"),
    (block("begin", simple=""), "block simple of begin must have words"),
    (factor("funds", needs="luck"), "block us of funds needs 'luck'; it must be one of cboe"),
    (block("begin", simple={"needs": "tea leaves", "words": "with them"}), "block simple of begin needs 'tea leaves'; it must be one of cboe"),
    (block("begin", **{"my way": "as you like"}), "the name 'my way' must be letters, digits"),
    (lambda about: about["sets"]["developers_daily"]["factors"]["begin"]["blocks"].update({True: "at once"}), "the name True must be"),
    (lambda about: about["sets"]["developers_daily"]["factors"].update(file={"blocks": {"a": "b"}}), "a factor cannot be called file"),
    (daily(leaveout=[]), "may have always, others, leave_out, and nothing else"),
    (daily(leave_out=[{"job": "return"}]), "names blocks of two or more factors"),
    (daily(leave_out=[{"job": "return", "funds": ["us", "gold"]}]), "leave_out names funds: gold, and the set has no such block"),
    (daily(others=5, leave_out=[{"job": "return", "holding_time": ["days", "weeks", "months"]}]), "leave_out leaves no assignment with job: return"),
    (lambda about: about.pop("sets"), "must hold `sets`, with at least one set, may hold `rounds`, and nothing else"),
    (lambda about: about.update(funds=["US"]), "must hold `sets`, with at least one set, may hold `rounds`, and nothing else"),
])
def test_a_set_that_cannot_be_used_is_refused(inst, capsys, alter, message):
    change(inst, alter)
    assert main(["draw-assignments", "--instance", str(inst.path), "--set", "developers_daily", "--sessions", "4"]) == 2
    assert message in (said := capsys.readouterr()).err and FILE in said.err and not said.out
    assert not list((inst.path / "assignments").glob("developers_daily*"))


@pytest.mark.parametrize("arguments,message", [
    (["--set", "mine", "--sessions", "4"], f"there is no set 'mine'; the sets are {', '.join(NAMES)}"),
    (["--set", "finders_daily", "--sessions", "0"], "a round has at least 1 session"),
    (["--set", "finders_daily", "--sessions", "4", "--seed", "-1"], "--seed must be at least 0")])
def test_wrong_arguments_are_refused(inst, capsys, arguments, message):
    assert main(["draw-assignments", "--instance", str(inst.path), *arguments]) == 2
    assert message in capsys.readouterr().err


# ---------- what is written ----------

def files(inst):
    return {f.name: f.read_bytes() for f in (inst.path / "assignments").iterdir()}


def test_a_round_is_written_once_and_never_over_a_file(inst, capsys, quick):
    before, command = files(inst), ["draw-assignments", "--instance", str(inst.path), "--set", "developers_daily", "--sessions", "12"]
    assert main([*command, "--seed", "7", "--dry-run"]) == 0
    shown = capsys.readouterr().out
    assert files(inst) == before and "Nothing was written" in shown

    assert main([*command, "--seed", "7"]) == 0
    said, after = capsys.readouterr().out, files(inst)
    assert {name: text for name, text in after.items() if name in before} == before and len(after) == len(before) + 13
    s = load_sets(inst)["developers_daily"]
    with open(inst.path / "assignments" / "developers_daily_7.csv", newline="") as f:
        listed = list(csv.DictReader(f))
    assert list(listed[0]) == ["order", "file", "role", "store", "set", "seed", "sha256", *s.factors]
    assert [row["order"] for row in listed] == [str(n) for n in range(1, 13)]
    for row, fixed in zip(listed, draw(s, 12, 7).rows, strict=True):
        assert (row["role"], row["store"], row["set"], row["seed"]) == ("developer", "curated", "developers_daily", "7")
        assert row["sha256"] == hashlib.sha256((inst.path / "assignments" / row["file"]).read_bytes()).hexdigest()
        assert {f: row[f] for f in s.factors if row[f]} == fixed                    # empty where a factor is not fixed
        # by the name in the list, as `research agent run --assignment` finds it
        assert resolve_assignment(inst, row["file"])[1] == s.text(fixed)
        line = re.search(rf"^  {re.escape(row['file'])} .*$", said, re.M)[0]
        assert line.split()[1:] == [fixed.get(f, "-") for f in s.factors] and line in shown

    (inst.path / "assignments" / "developers_daily_7_01.md").unlink()               # the others are still there
    now = files(inst)
    assert main([*command, "--seed", "7"]) == 2
    assert "developers_daily_7_02.md is there already, and nothing is overwritten" in capsys.readouterr().err
    assert files(inst) == now


def test_a_text_of_a_round_is_known_by_its_list(inst, tmp_path):
    s = load_sets(inst)["developers_daily"]
    r = draw(s, 5, 9)
    folder = write_round(inst, s, r, 9).parent
    (folder / "another.csv").write_text("file,sha256\ndevelopers_daily_9_01.md,x\n")           # some other list of the owner's
    (folder / "a.csv").write_bytes(b"\xff\xfe\x00")
    change(inst, lambda about: about["sets"].pop("developers_daily"))                          # the list knows it all the same
    for n, row in enumerate(r.rows, 1):
        f = folder / f"developers_daily_9_{n:02d}.md"
        found = drawn_from(f, f.read_text())
        assert found == {"set": "developers_daily", "list": "developers_daily_9.csv", "seed": 9, "factors": {x: row.get(x) for x in s.factors}}
        assert None in found["factors"].values()                                               # those it does not fix
    assert drawn_from(f, f.read_text() + "One more thing.\n") is None                          # no longer the drawn text
    assert drawn_from(tmp_path / f.name, f.read_text()) is None
    # a round of the owner's own, written down in the same form
    (folder / "mine.md").write_text("Look here.\n")
    (folder / "mine.csv").write_text(f"{','.join(COLUMNS)},place\n1,mine.md,finder,curated,own,,{hashlib.sha256(b'Look here.' + bytes([10])).hexdigest()},here\n")
    assert drawn_from(folder / "mine.md", "Look here.\n") == {"set": "own", "list": "mine.csv", "seed": None, "factors": {"place": "here"}}


def test_a_seed_is_chosen_and_shown(inst, capsys, quick):
    command = ["draw-assignments", "--instance", str(inst.path), "--set", "developers_five_minute", "--sessions", "3"]
    assert main(command) == 0
    seed = re.search(r", seed (\d+),", first := capsys.readouterr().out)[1]
    assert (inst.path / "assignments" / f"developers_five_minute_{seed}.csv").is_file()
    assert main([*command, "--seed", seed, "--dry-run"]) == 0
    assert capsys.readouterr().out.split("\n\n")[1] == first.split("\n\n")[1]


def test_an_instance_without_the_file_uses_the_template(inst):
    theirs = load_sets(inst)
    (inst.config_dir / FILE).unlink()
    assert {name: s.factors for name, s in load_sets(inst).items()} == {name: s.factors for name, s in theirs.items()}


def test_an_upgrade_keeps_the_owners_sets(inst):
    def mine(about):
        del about["sets"]["finders_daily"], about["sets"]["developers_daily"]["factors"]["funds"]["blocks"]["bonds"]
        about["rounds"]["finder"] = {"finders_five_minute": 1}
        block("funds", gold="gold")(about)
    change(inst, mine)
    before = yaml.safe_load((inst.config_dir / FILE).read_text())
    assert "sets: developers_daily, developers_five_minute, finders_five_minute (too long to show)" in format_report(inspect_instance(inst))
    apply_upgrade(inst)
    assert yaml.safe_load((inst.config_dir / FILE).read_text()) == before
    (inst.config_dir / FILE).unlink()
    assert FILE in apply_upgrade(inst).copied_configs
