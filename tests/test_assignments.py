"""Assignments put together from building blocks: the shipped sets, the draw, what is refused, and what is written."""
import csv
import hashlib
import itertools
import json
import re
from datetime import date, timedelta

import pytest
import yaml

from engine.agents.launcher import NEEDS_RECORD, resolve_assignment, without_marks
from engine.assignments import CAPITALS, FILE, draw, enough_sessions, for_instance, load_sets, report
from engine.cli import main
from engine.config import ConfigError, Instance
from engine.curated import save_index
from engine.ingest.market_days import MANIFEST_KEY
from engine.instance import TEMPLATES, init_instance
from engine.outcomes import MIN_GROUP
from engine.series import entry
from engine.storage import open_storage
from engine.upgrade import apply_upgrade, format_report, inspect_instance
from tests.stores import set_config

NAMES = ("developers_daily", "developers_five_minute", "finders_daily")
FUNDS = {*yaml.safe_load((TEMPLATES / "config" / "universe.research.yaml").read_text())["tradeable"]}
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
def test_every_text_is_whole_and_names_only_the_funds_of_the_template(inst, name):
    s = load_sets(inst)[name]
    for_instance(inst, s)                                # refuses a fund that is not in the universe
    fixed, texts = {"developers_daily": {3, 4}, "developers_five_minute": {3}, "finders_daily": {3}}[name], set()
    for row in rows(s):
        text = s.text(row)
        assert len(row) in fixed and s.always <= set(row)
        assert not GAP.search(text) and text.endswith(".\n") and {*CAPITALS.findall(text)} - {"US"} <= FUNDS
        assert text.count("\n- **") == len(row) - len(s.always)
        for factor, blocks in s.factors.items():         # a factor that is not fixed leaves no trace
            place = "{" + factor + "}"
            for block, words in blocks.items():
                assert (s.lines.get(factor, place).replace(place, words) in text) == (row.get(factor) == block)
        texts.add(text)
    assert len(texts) == sum(1 for _ in rows(s))


def test_the_developer_texts_say_what_those_in_use_say(inst):
    """The blocks, the lines and the frames, word for word. The checksums are over every text of the script that the sets come
    from, with "one of these points" for "one of these three points"; it fixed these factors in all of them."""
    sets = load_sets(inst)
    old = {"developers_daily": ("job", "funds", "holding_time", "begin"), "developers_five_minute": ("funds", "holding_time", "begin")}
    digests = {name: hashlib.sha256("".join(
        sets[name].text(dict(zip(factors, blocks))) for blocks in itertools.product(*(sets[name].factors[f] for f in factors))
        if "open" not in blocks                          # a job of the set's own: the agent chooses
    ).encode()).hexdigest() for name, factors in old.items()}
    assert digests == {"developers_daily": "449dada333e84abd8c87fd40d4c216db349569268fe8d44de2fdeafd6b867994", "developers_five_minute": "e04f0a11f39f912f1c32daebcdc28c8db281ecbada9b2d0a5762d2a84d0dd5f4"}


def test_a_text_with_two_factors_fixed(inst):
    assert load_sets(inst)["developers_daily"].text({"job": "lower_risk", "funds": "bonds", "decide": "how_much"}) == """\
Build a strategy from the confirmed signals in `search_ledger`. It should do one job:

`lower_risk`: it loses clearly less than the fixed mix of the same funds at its own average holdings, for little or no lost return.

This is the ground to search:

- **Funds:** Treasuries and corporate bonds: TLT, LQD and HYG, and their inverse funds where the store has them.
- **What the signals decide:** how much to hold, by degrees.

Everything else is yours to choose: which signals, which rule, how much to hold and when to act. Search this ground with curiosity and patience. If the evidence leads you past one of these points, follow it and say why, but keep to the job.

Submit each distinct strategy that holds up, with its rationale. If none does, decline: name the signals you considered, say what you tried and what came closest, so that the next developer can go on from there.
"""


def test_a_shipped_group_is_large_enough_for_what_is_asked_of_it(inst):
    sets = load_sets(inst)
    size = {name: {b: len(set(CAPITALS.findall(words)) - {"US"}) for b, words in sets[name].factors["funds"].items()} for name in NAMES}
    for row in rows(sets["finders_daily"]):
        if "funds" in row and "predict" in row:
            assert size["finders_daily"][row["funds"]] >= {"ranking": MIN_GROUP, "relative": 2}.get(row["predict"], 1)
    for name in NAMES[:2]:
        for row in rows(sets[name]):
            assert (row.get("decide"), row.get("how_many")) != ("which", "one")
            assert row.get("how_many") != "several" or "funds" not in row or size[name][row["funds"]] >= 3


def test_the_general_finder_texts_carry_only_the_mark_for_the_record():
    marked = set()
    for name in ("adds", "events", "implied_volatility", "rates", "returns"):
        text, marks = without_marks((TEMPLATES / "assignments" / f"finder_{name}.md").read_text())
        assert "{" not in text and "Register each distinct signal that holds up, with its reason" in text
        if marks:
            assert marks == {NEEDS_RECORD}
            marked.add(name)
    assert marked == {"adds", "returns"}                 # both ask the finder to read what others registered


# ---------- the draw ----------

def times(s, r):
    """How often each factor that takes turns is fixed, and how often each block of each factor comes up."""
    return ([sum(f in row for row in r.rows) for f in s.factors if f not in s.always],
            [[sum(row.get(f) == b for row in r.rows) for b in blocks] for f, blocks in s.factors.items()])


@pytest.mark.parametrize("name,sessions", [(name, n) for name in NAMES for n in (1, 10, 24)]
                         + [("developers_daily", 72), ("developers_five_minute", 56), ("finders_daily", 120)])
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
                                  {"funds": "us", "holding_time": "sessions", "begin": "improve"},
                                  {"begin": "simple", "decide": "how_much", "how_many": "several"})


def test_a_round_with_too_few_sessions_says_what_is_left_out_and_how_many_would_do(inst):
    s = load_sets(inst)["developers_five_minute"]
    r = draw(s, 40, 8)
    enough = enough_sessions(s, r, 8)
    assert r.never_met and 42 < enough < 60 and draw(s, enough, 8).never_met == 0 < draw(s, enough - 1, 8).never_met
    assert list(report(s, r, 8))[-1] == (f"{r.never_met} of 126 pairs of blocks are left out. {enough} sessions with this seed "
                                         "would leave none out.")
    assert list(report(s, draw(s, enough, 8), 8))[-1] == "All 126 pairs of blocks come up at least once."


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
    assert [f"{b} of data" for b in load_sets(inst)["finders_daily"].factors["data"] if b not in s.factors["data"]] == [
        w.split(" (")[0] for w in without]
    return [w.split(" ")[0] for w in without]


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
    assert "Not drawn, because sessions of this instance are not offered the data: stock_groups of data (needs stock_groups)." in said
    assert "  rates" in said and "  stock_groups" not in said


def test_a_factor_without_any_block_left_is_refused(inst):
    def only_rates(about):
        about["sets"]["finders_daily"]["factors"]["data"]["blocks"] = {"rates": {"needs": "treasury", "words": "interest rates"}}
    change(inst, only_rates)
    with pytest.raises(ConfigError, match="every block of data needs data that this instance does not offer"):
        for_instance(inst, load_sets(inst)["finders_daily"])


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
    (block("begin", simple=""), "block simple of begin must have words"),
    (block("begin", simple={"needs": "tea leaves", "words": "with them"}), "block simple of begin needs 'tea leaves'; it must be one of cboe"),
    (block("begin", **{"my way": "as you like"}), "the name 'my way' must be letters, digits"),
    (lambda about: about["sets"]["developers_daily"]["factors"]["begin"]["blocks"].update({True: "at once"}), "the name True must be"),
    (lambda about: about["sets"]["developers_daily"]["factors"].update(file={"blocks": {"a": "b"}}), "a factor cannot be called file"),
    (daily(leaveout=[]), "may have always, others, leave_out, and nothing else"),
    (daily(leave_out=[{"job": "return"}]), "names blocks of two or more factors"),
    (daily(leave_out=[{"job": "return", "funds": ["us", "gold"]}]), "leave_out names funds: gold, and the set has no such block"),
    (daily(others=5, leave_out=[{"job": "return", "holding_time": ["days", "weeks", "months"]}]), "leave_out leaves no assignment with job: return"),
    (lambda about: about.pop("sets"), "has no sets"),
    (lambda about: about.update(not_funds="US"), "not_funds must be a list of words"),
])
def test_a_set_that_cannot_be_used_is_refused(inst, capsys, alter, message):
    change(inst, alter)
    assert main(["draw-assignments", "--instance", str(inst.path), "--set", "developers_daily", "--sessions", "4"]) == 2
    assert message in (said := capsys.readouterr()).err and FILE in said.err and not said.out
    assert not list((inst.path / "assignments").glob("developers_daily*"))


def test_a_fund_the_instance_does_not_have_is_refused(inst, capsys, quick):
    f = inst.config_dir / "universe.yaml"
    f.write_text(f.read_text().replace("XLF, GDX", "XLF, BRK.B"))
    command = ["draw-assignments", "--instance", str(inst.path), "--sessions", "2", "--dry-run", "--set"]
    assert main([*command, "developers_daily"]) == 2
    assert "block sectors of funds names GDX, not in this instance's config/universe.yaml" in capsys.readouterr().err
    # an owner with other funds changes the settings and no code
    change(inst, block("funds", sectors="the financial sector and one large holding: XLF and BRK.B (no ETF)"))
    assert main([*command, "developers_daily"]) == 2
    assert "names ETF, not in" in capsys.readouterr().err
    change(inst, lambda about: about["not_funds"].append("ETF"))
    assert main([*command, "developers_daily"]) == 0
    assert main([*command, "finders_daily"]) == 2        # that set still names the old fund
    assert "names GDX" in capsys.readouterr().err


def test_real_funds_are_refused_for_a_store_with_names_of_its_own(inst):
    change(inst, daily(store="disguised"))
    with pytest.raises(ConfigError, match="block us of funds names SPY, QQQ, IWM, and the disguised store has names of its own"):
        for_instance(inst, load_sets(inst)["developers_daily"])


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
    assert list(listed[0]) == ["order", "file", "role", "store", "set", "sha256", *s.factors]
    assert [row["order"] for row in listed] == [str(n) for n in range(1, 13)]
    for row, fixed in zip(listed, draw(s, 12, 7).rows, strict=True):
        assert (row["role"], row["store"], row["set"]) == ("developer", "curated", "developers_daily")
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
        block("funds", us="US shares: XYZ")(about)       # a fund that the upgrade need not know
    change(inst, mine)
    before = yaml.safe_load((inst.config_dir / FILE).read_text())
    assert "sets: developers_daily, developers_five_minute (too long to show)" in format_report(inspect_instance(inst))
    apply_upgrade(inst)
    assert yaml.safe_load((inst.config_dir / FILE).read_text()) == before
    (inst.config_dir / FILE).unlink()
    assert FILE in apply_upgrade(inst).copied_configs
