"""What agents are shown of how strong their work looks (engine/tools/how_strong.py): that it is the owner's figure, that nothing
unseen gets in, and the words. Nothing here needs a sandbox; whole sessions are in tests/test_how_strong_sandboxed.py."""
import dataclasses
import json
import re
from datetime import date
from functools import partial

import numpy as np
import pytest

from engine import tools
from engine.agents.toolserver import tool_definitions
from engine.config import Instance
from engine.gates import FALLING, LOWER_RISK, RETURN, STEADY, cut_inputs, development_edge, evaluate, resolve_settings
from engine.gates.part_of_stress import known_nearby, measured_nearby, part_of_stress, replays, strategy_of
from engine.instance import TEMPLATES, init_instance
from engine.intraday_market import Fund, make_market, write_market
from engine.ledger import Ledger
from engine.outcomes import GROUP_KIND, OUTCOME_KINDS
from engine.ranking import for_developers, for_finders
from engine.ranking.listing import with_strengths
from engine.ranking.model import ACTIVITY
from engine.ranking.strategies import expect, strategy_list
from engine.ranking.strategy_evidence import BUILT, DEAR, LATE, NEAR, development_side, read
from engine.runs import check_settings, end_run, start_run
from engine.sessions import next_session
from engine.sim.accounting import simulate
from engine.sim.walkforward import Pool, nearby_parameters
from engine.storage import open_storage
from engine.tools import how_strong
from tests.agentkit import make_instance
from tests.paperkit import HOLD, HOLDOUT, SEEN, START
from tests.stores import set_config
from tests.study_strategy_jobs import FUNDS, simulated
from tests.test_ledger_search import MadeUp, asking
from tests.test_rank_strategies import SEALED, WEAK, YEARS, add, evaluation, world  # noqa: F401  (world: fixture)
from tests.test_rank_strategies import made as strategy_made
from tests.test_ranking import card, span

FULL_COLUMNS = {"expected", "expected_range_90", "chance_above_zero"}
KINDS = (*OUTCOME_KINDS, GROUP_KIND)


# ---------- the settings and the words ----------

def test_both_are_off_until_their_line_says_so():
    text = (TEMPLATES / "config/research.yaml").read_text()
    plain = check_settings({}, "x")
    for name in ("strength_shown", "held_up_shown"):
        assert f"# {name}: true" in text and f"\n{name}:" not in text
        assert name not in plain and check_settings({name: False}, "x") == plain and check_settings({name: True}, "x") == {**plain, name: True}


def test_the_tools_are_described_with_it_only_where_it_is_on():
    def described(role, store, settings, **more):
        return {t.name: t.model_dump() for t in tool_definitions(role, store, {"store": store, "measured_with": {"settings": settings}, **more})}

    on, bands = check_settings({"strength_shown": True, "held_up_shown": True}, "x"), {"held_up": {}}
    for store in ("curated", "intraday"):
        for role, changes in (("developer", {"run_research_backtest", "search_ledger"}), ("finder", {"test_signal"}), ("evaluator", set())):
            plain, now = described(role, store, {}), described(role, store, on, **(bands if role == "finder" else {}))
            assert {name for name in plain if plain[name] != now[name]} == changes
            assert all(now[name]["description"].startswith(plain[name]["description"]) for name in changes)
        assert described("finder", store, on) == described("finder", store, {})        # a store that holds nothing back has nothing to tell


def test_the_words_give_no_verdict_and_say_nothing_of_how_a_session_was_set_up():
    said = [how_strong.IN_A_BACKTEST, how_strong.ON_RECORD, how_strong.BESIDE_A_TEST, how_strong.TOO_FEW, how_strong.NO_FIGURE, how_strong.NO_ROOM, *how_strong.UNIT.values()]
    for text in said:
        assert not re.search(r"\b(drawn|draw|share of (the )?sessions|benchmark|scored?|score|rank(ed|ing)?|owner|final test|paper|stop|give up|weak|bad|poor|fail(ed)?)\b", text), text
    assert "Trust only the order" in how_strong.IN_A_BACKTEST and "trust only the order" in how_strong.ON_RECORD and "stay curious" in how_strong.IN_A_BACKTEST
    # returns are not set beside the kinds that hold up more often
    assert "For returns a low share is normal and no reason to turn away from them" in how_strong.BESIDE_A_TEST
    assert not re.search(r"volatil|volume", how_strong.BESIDE_A_TEST) and set(how_strong.ABOUT) == set(KINDS)


# ---------- developers: the same runs as the evaluation's ----------

class Paced:
    """Decides once in five days, or every day and then holds a little less every other time."""

    def __init__(self, plain, restless):
        self.plain, self.restless = plain, restless

    def decide(self, bar, holdings):
        if not self.restless and bar % 5:
            return None
        self.plain.last = None                                   # so that it says each time what it wants
        wanted = self.plain.decide(bar, holdings)
        return wanted if wanted is None or not self.restless or bar % 2 else {fund: 0.9 * weight for fund, weight in wanted.items()}


@pytest.mark.parametrize("claim, kind", [(RETURN, "leans"), (LOWER_RISK, "leans"), (STEADY, "leans"), (FALLING, "shelter")])
def test_a_backtest_reads_what_the_evaluation_will_read(claim, kind):
    subject, inputs, cap = simulated(kind, 2, claim=claim)
    plain = subject.make_source

    def make_source(params, market):
        """One nearby setting holds more than the account, and one trades every day, which only a backtest forbids."""
        return Paced(plain({"size": params["size"] * (9 if params["size"] > 1.15 else 1)}, market), restless=params["size"] < 0.85)

    subject = dataclasses.replace(subject, make_source=make_source)
    given = {**FUNDS, "stress": {"missed_order_seeds": 1, "resampling_samples": 100}, "evidence": {"samples": 100}}
    dev, settings, account = cut_inputs(inputs, cap), resolve_settings(given), {"starting_cash": 100_000, "benchmark_fund": "STOCKS"}
    done = evaluate(subject, dev, release_holdout=None, settings=given, holdout_bars=252, constraints={"max_orders_per_week": 20}, **account)
    record = {"claim": claim, "report": done.as_dict(), "figures": done.figures, "thresholds": done.settings, "subject": {"trials": {"total": 7}}}

    def make(params):
        return subject.make_source(params, dev.market)

    run = simulate(dev, make(subject.declared), starting_cash=100_000, start=done.measured_from)
    block = development_edge(run, dev, starting_cash=100_000, settings=settings).block
    strategy = strategy_of(run, block, claim=claim, declared=subject.declared, settings=settings, **account)
    near = nearby_parameters(dev, make, subject.declared, starting_cash=100_000, max_orders_per_week=4, start=run.start, parallel=2,
                             measure=partial(measured_nearby, strategy))
    assert {r["value"]: r.get("breach", {}).get("rule") for r in near.rows} == {0.8: "max_orders_per_week", 0.9: None, 1.1: None, 1.2: "no_margin"}
    have = known_nearby(near.rows)
    assert {value: row["permitted"] for (_, value), row in have.items()} == {0.9: True, 1.1: True, 1.2: False}
    asked = []
    with Pool(dev, make, 2) as pool:
        stress = part_of_stress(strategy, lambda task, *args: asked.append(args[-1]) or pool.submit(task, *args), have)
    # the one that the backtest did not run to its end is run, and nothing twice
    assert asked == [("costs", 2), ("late", 1), ("nearby", ("size", 0.8))] == replays(strategy, have)
    gate = next(g for g in record["report"]["gates"] if g["name"] == "stress")
    theirs, ours = ({c["name"]: c["numbers"] for c in g["checks"]} for g in (gate, stress))
    assert ours["costs"]["runs"] == [row for row in theirs["costs"]["runs"] if row["multiple"] == 2] and ours["late_fills"] == theirs["late_fills"]
    kept = {(r["parameter"], r["value"]): r for r in theirs["nearby_parameters"]["neighbours"]}
    assert [r["permitted"] for r in ours["nearby_parameters"]["neighbours"]].count(False) == 1
    for row in ours["nearby_parameters"]["neighbours"]:
        assert row.items() <= kept.pop((row["parameter"], row["value"])).items()
    assert not kept
    side = development_side(record)
    mine = {**side, "gates": {"audit": {"numbers": {"bars": len(run.equity)}}, "stress": stress}}
    spec = {"claim": claim, "development": {"full_period": {"annualised_volatility": 0.1}}}
    assert read(spec, mine, 2.0) == read(spec, side, 2.0) and set(read(spec, mine, 2.0).versions) == {BUILT, DEAR, LATE, NEAR}


def test_a_nearby_setting_that_cannot_be_measured_counts_as_one_that_broke_off():
    assert measured_nearby(strategy_of(simulate_nothing(), 10, claim=RETURN, declared={}, settings=resolve_settings(), starting_cash=1.0, benchmark_fund="X"),
                           None, None) == {}


def simulate_nothing():
    return dataclasses.make_dataclass("Run", ["start"])(0)


# ---------- developers: what moves the figure most ----------

def moved(world, side, whole=YEARS, tries=1, claim=RETURN, **spec):         # noqa: F811
    """`of_backtest` for a made-up evaluation's side."""
    set_config(world.inst, "data", strategy_ranking={"caution": 10, "development_year": 0.5})
    return for_developers.of_backtest(world.inst, world.ledger, store="curated", cap=str(SEEN), spec={"claim": claim, "signals": [], "development": {}, **spec},
                                      stress=side["gates"]["stress"], figures=side["figures"], days=int(YEARS * 252), of_days=int(whole * 252), tries=tries,
                                      settings={"bars_per_year": 252, "stress": {"cost_pass_multiple": 2}})


def test_one_sentence_names_what_takes_most_off_it(world):         # noqa: F811
    spec = {"strategy_id": "str-0001", "checksum": "x", "claim": RETURN}

    def says(whole=YEARS, tries=1, **found):
        return moved(world, development_side(evaluation(spec, **found)), whole, tries)["moves_it_most"]

    assert says(dear=0.01, late=0.03) == "What takes most off it, a year: costs at 2 times today's (-1.0%)."
    assert says(dear=0.03, late=0.01) == "What takes most off it, a year: orders filled one bar late (-1.0%)."
    assert says(near=(0.0, 0.01, 0.02)) == "What takes most off it, a year: its nearby settings, which do worse than the declared ones (-1.0%)."
    assert says(whole=20.0, dear=0.039) == "What takes most off it, a year: the short time it could be measured, 10.0 of 20.0 years (-0.7%)."
    many = says(tries=300, dear=0.03)
    assert re.fullmatch(r"What takes most off it, a year: the 300 tries behind it and its signals \(-\d\.\d%\), then costs at 2 times today's \(-0\.3%\)\. "
                        r"A few more tries change little\.", many), many
    assert says() == "Nothing takes much off it. What it earned as built moves it most."
    assert says(edge=-0.01, t=-1.0, tries=300) == ("As built it does no better than what it is compared with, so another signal or a different rule "
                                                   "would move this most.")


def test_a_few_more_tries_do_change_little():
    """What the sentence says. Of what 100 tries take off, ten more add about a fiftieth."""
    s = strategy_made(tries=100)
    settings = for_developers.Settings()
    at = {n: expect(dataclasses.replace(s, tries=n), settings).expected for n in (1, 100, 110)}
    assert 0 < at[100] - at[110] < 0.02 * (at[1] - at[100])


# ---------- developers: the strategies on record ----------

def searched(inst, on=True, **args):
    """(the whole reply to one search of a developer, the strategies' rows by id, their columns)."""
    set_config(inst, "research", strength_shown=on)
    run = start_run(inst, open_storage(inst), "developer", "curated")["id"]
    try:
        reply = tools.search_ledger(inst, run, args)
    finally:
        end_run(inst, run)
    assert reply["status"] == "ok", reply
    result = json.loads(json.dumps(reply["result"]).replace(run, "RUN"))
    found = result.get("strategies") or {"columns": [], "rows": []}
    return result, {row[0]: dict(zip(found["columns"], row)) for row in found["rows"]}, found["columns"]


def ledger_with_some(world) -> list[str]:         # noqa: F811
    """A signal and four strategies: a good one on that signal, one with a weakness, one with a fault, and one not checked yet."""
    world.ledger.write_signal({k: v for k, v in card(1).items() if k != "signal_id"}, "def signal(data): return 1")
    ids = [add(world, title="good", signals=["sig-0001"], dear=0.03, near=(0.02, 0.05)), add(world, HOLD.replace("AAA", "BBB"), title="weak", failed=WEAK),
           add(world, HOLD + "# breaks a rule\n", title="broken", failed={"account_fit": {"account_rules": {"breach": "no_margin"}}}),
           world.strategy(HOLD.replace("AAA", "CCC"), title="new", verdict=None, run=world.run)]
    return ids


def test_strategies_on_record_have_the_owners_figure(world):         # noqa: F811
    good, weak, broken, new = ledger_with_some(world)
    listed = {r.strategy.strategy_id: r.expected for r in strategy_list(world.inst, cards_only=True).jobs[RETURN]}
    assert set(listed) == {good, weak}
    _, rows, columns = searched(world.inst)
    assert set(columns) >= FULL_COLUMNS | {"claim"} and columns.count("claim") == 1
    for sid, e in listed.items():
        assert rows[sid]["expected"] == pytest.approx(e.expected, abs=5e-5) and rows[sid]["expected_range_90"] == pytest.approx([e.low, e.high], abs=5e-5)
        assert 0.01 <= rows[sid]["chance_above_zero"] <= 0.99
    assert rows[weak]["expected"] < rows[good]["expected"]
    assert all(rows[sid][c] is None for sid in (broken, new) for c in FULL_COLUMNS)
    item = searched(world.inst, id=good)[0]["item"]
    assert item["expected_from_here"] == {"expected": rows[good]["expected"], "range_90": rows[good]["expected_range_90"],
                                          "chance_above_zero": rows[good]["chance_above_zero"]}
    assert searched(world.inst, id=broken)[0]["item"]["expected_from_here"] is None
    # neither a place nor one of the owner's limits: a strategy beyond them has its figure like any other
    set_config(world.inst, "data", strategy_ranking={"worst_fall": 0.01, "orders_a_year": 1})
    assert searched(world.inst)[1] == rows


def test_without_the_setting_a_search_reads_as_before(world):         # noqa: F811
    good, *_ = ledger_with_some(world)
    (on, with_, columns), (off, without, before) = searched(world.inst), searched(world.inst, on=False)
    assert not FULL_COLUMNS & set(before) and [c for c in columns if c not in FULL_COLUMNS and c != "claim"] == [c for c in before if c != "claim"]
    assert {sid: {k: v for k, v in row.items() if k not in FULL_COLUMNS} for sid, row in with_.items()} == without
    assert {k: v for k, v in on.items() if k != "strategies"} == {k: v for k, v in off.items() if k != "strategies"}
    plain = searched(world.inst, on=False, id=good)[0]["item"]
    assert {k: v for k, v in searched(world.inst, id=good)[0]["item"].items() if k != "expected_from_here"} == plain


@pytest.mark.parametrize("claim", [RETURN, LOWER_RISK, STEADY, FALLING])
def test_nothing_unseen_changes_a_byte_of_what_is_shown(world, claim):         # noqa: F811
    """Good, bad and faulty final tests, one that the machine stopped, one that ended in an error, a paper account, signals' new days and a signal
    measured after the session's last day: the figures stay as they are, and the setting shows no more of any of it than the search did before."""
    for n in (1, 2):
        world.ledger.write_signal({k: v for k, v in card(n, symbol="AB"[n - 1] * 3).items() if k != "signal_id"}, f"def signal(data): return {n}")
    sids = [add(world, HOLD + f"# {n}\n", title=str(n), signals=["sig-0001"], claim=claim, dear=0.03, late=0.02, near=(0.02, 0.05)) for n in range(6)]
    followed = add(world, HOLD.replace("AAA", "BBB"), title="followed", claim=claim)

    def shown() -> str:
        listed, item = searched(world.inst), [searched(world.inst, id=sid)[0]["item"]["expected_from_here"] for sid in (*sids, followed)]
        assert all(item) and [listed[1][sid]["expected"] for sid in (*sids, followed)] == [i["expected"] for i in item]
        tested = moved(world, development_side(world.ledger.evaluations(good)[0]), claim=claim, signals=["sig-0001"],
                       development={"full_period": {"annualised_volatility": 0.1}})
        return json.dumps([tested, listed[2], [[listed[1][sid][c] for c in sorted(FULL_COLUMNS | {"claim"})] for sid in (*sids, followed)], item])

    def added() -> tuple:
        """All that the setting adds to a search."""
        (on, rows, _), (off, plain, _) = searched(world.inst), searched(world.inst, on=False)
        assert {sid: {k: v for k, v in row.items() if k not in FULL_COLUMNS} for sid, row in rows.items()} == plain
        assert {k: v for k, v in on.items() if k != "strategies"} == {k: v for k, v in off.items() if k != "strategies"}
        return json.dumps(rows, sort_keys=True), json.dumps(plain, sort_keys=True)

    more = dict(dear=0.03, late=0.02, near=(0.02, 0.05))
    good, bad, broken, stopped, error, twice = sids
    before, first = shown(), added()

    def open_test(sid, before=0):
        spec = world.ledger.read_strategy(sid)
        world.ledger.record_holdout_release({"checksum": spec["checksum"], "strategy_id": sid, "signals": spec["signals"], "prior_holdout_runs": before})

    for before_it, (sid, sealed) in enumerate(((good, SEALED), (bad, -0.9), (broken, SEALED), (stopped, None), (twice, -0.5))):
        open_test(sid, before_it)
        done = evaluation(world.ledger.read_strategy(sid), sealed=sealed, tries=99 if sid in (good, bad) else 20, **more)
        done.update(verdict="tested", holdout_released=True, failure=None)
        done["report"].update(holdout_released=True, stopped=None)
        if sid == broken:
            done.update(verdict="rejected", failure_category="account_rules", failure={"gate": "holdout", "checks": ["account_rules"]})
            done["report"]["gates"][-1]["checks"] = [{"name": "account_rules", "passed": False, "numbers": {"breach": "no_margin"}}]
        if sid == stopped:
            done.update(verdict="not_finished", stopped="out of memory")
            done["report"]["stopped"] = "out of memory"
        world.ledger.write_evaluation(done)
    open_test(error, 5)
    world.ledger.write_evaluation({**evaluation(world.ledger.read_strategy(error)), "verdict": "error", "holdout_released": True, "report": None, "figures": None,
                                   "error": "ValueError: x"})
    assert shown() == before
    # where the only evaluation held the test as well
    alone = {world.ledger.evaluations(sid)[0]["evaluation_id"] for sid in (broken, stopped, twice)}
    real = Ledger.evaluations
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(Ledger, "evaluations", lambda self, sid=None: [e for e in real(self, sid) if e["evaluation_id"] not in alone])
        assert json.loads(shown())[1:] == json.loads(before)[1:]
    # a paper account, new days, and a signal measured later than any day of this session, on a kind of its own and on the same fund
    if claim == RETURN:
        passed = evaluation(world.ledger.read_strategy(followed), sealed=0.01)
        passed["report"]["gates"][-1]["checks"][0]["numbers"]["fair_benchmark_weights"] = {"AAA": 0.2, "BBB": 0.2}
        world.ledger.write_evaluation(dict(passed, verdict="passed", failure=None, holdout_released=True))
        open_test(followed)
        world.evening(START), world.evening(next_session(START))
        assert world.record(followed).days
    world.ledger.add_new_days([{"signal_id": "sig-0001", "first_day": str(next_session(HOLDOUT)), "average_day": 0.9, "range_90": [0.8, 1.0], "days": 250}])
    later = card(3, 5.0, 6.0, symbol="AAA", run="run-9")
    later["unseen"]["last_day"] = str(HOLDOUT)
    world.ledger.write_signal({k: v for k, v in later.items() if k != "signal_id"}, "def signal(data): return 3")
    assert shown() == before
    # what a search told of a final test before, it still tells, in `evaluations`; the setting adds no difference to that
    now = added()
    assert now[1] != first[1] and now[0] != first[0]
    with_, was = (json.loads(x) for x in (now[0], first[0]))
    assert {sid: {c: row[c] for c in FULL_COLUMNS} for sid, row in with_.items()} == {sid: {c: row[c] for c in FULL_COLUMNS} for sid, row in was.items()}


def test_a_strategy_of_later_days_shows_nothing(world):         # noqa: F811
    add(world)
    spec = {k: v for k, v in world.ledger.read_strategy("str-0001").items() if k not in ("strategy_id", "submitted")}
    world.ledger.write_strategy({**spec, "title": "later", "seen_through": str(HOLDOUT), "checksum": "f" * 64}, HOLD + "# later\n")
    world.ledger.write_evaluation(evaluation(world.ledger.read_strategy("str-0002")))
    rows = searched(world.inst)[1]
    assert rows["str-0001"]["expected"] is not None and {rows["str-0002"][c] for c in FULL_COLUMNS} == {"hidden"}


def test_a_figure_that_cannot_be_worked_out_is_said_and_stops_no_search(world):         # noqa: F811
    add(world)
    set_config(world.inst, "data", strategy_ranking={"nonsense": 1})
    result, rows, _ = searched(world.inst)
    assert result["expected"] == "could not be worked out (ConfigError)" and rows["str-0001"]["expected"] is None


def test_a_long_list_with_the_figures_still_comes_in_pages(tmp_path, monkeypatch):
    inst = make_instance(tmp_path / "inst")
    ids = MadeUp(inst).add(*(MadeUp(inst).strategy(i) for i in range(300)))
    figure = {"expected": -0.0123, "range_90": [-0.0123, -0.0123], "chance_above_zero": 0.99}
    monkeypatch.setattr(for_developers, "on_record", lambda *_: dict.fromkeys(ids, figure))
    set_config(inst, "research", strength_shown=True)
    with asking(inst) as ask:                                    # which looks at the size of each reply
        page = ask("developer", group="strategies")
    shown = page["strategies"]
    assert 20 < len(shown["rows"]) < 300 and all(dict(zip(shown["columns"], row))["expected"] == -0.0123 for row in shown["rows"])


def test_finders_and_evaluators_see_no_strategys_figure(world):         # noqa: F811
    add(world)
    set_config(world.inst, "research", strength_shown=True, held_up_shown=True)
    run = start_run(world.inst, open_storage(world.inst), "finder", "curated")["id"]
    assert "expected" not in json.dumps(tools.search_ledger(world.inst, run, {"group": "strategies"})["result"]["strategies"]["columns"])


# ---------- finders ----------

def cards_of(kind, rows, first=1, **more):
    """Signals of a kind, each with its finder's t and its t on the days held back."""
    out = []
    for number, (t, later) in enumerate(rows, first):
        c = card(number, t, later, kind, run=f"run-{number}", **more)
        if kind in ACTIVITY:
            c["measurements"]["baseline"] = {"partial_rank_correlation": 0.05, "partial_rank_correlation_range_90": span(0.05, t)}
            c["unseen"]["measurements"]["baseline"] = {"partial_rank_correlation": 0.05, "partial_rank_correlation_range_90": span(math_sign(later) * 0.05, later)}
            del c["unseen"]["judged"]
        out.append(c)
    return out


def math_sign(x):
    return 1 if x > 0 else -1


@pytest.fixture
def own(tmp_path):
    return Instance(init_instance(tmp_path / "own", "research"))


def write(inst, cards) -> None:
    ledger = Ledger(inst.ledger_dir)
    with ledger._writing("made up"):
        for c in cards:
            file = ledger.path / f"signals/{c['signal_id']}/card.json"
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(json.dumps(c))


def counted(inst, cards, store="curated", through=SEEN):
    write(inst, cards)
    return for_finders.table(inst, store, str(through))


def test_the_counts_are_by_kind_and_strength_in_bands_that_do_not_overlap(own):
    returns = [(2.5, 0.5)] * 20 + [(3.5, 2.0)] * 12 + [(3.5, 0.3)] * 50 + [(4.5, -2.0)] * 25 + [(6.5, 3.0)] * 10
    found = counted(own, [*cards_of("forward_return", returns), *cards_of("forward_volume", [(3.5, 2.0)] * 29, 500),
                          *cards_of("forward_volatility", [(1.0, 2.0)] * 31, 600)])
    # the last 2 of the 62 and 5 of the 25 wait for their ten. 20 signals below 3 are too few by themselves, and so are those above 4 without the 10 above 6
    assert found == {"forward_return": [{"from": 0, "below": 4, "signals": 80, "held_up": 12}, {"from": 4, "below": None, "signals": 30, "held_up": 10}],
                     "forward_volatility": [{"from": 0, "below": None, "signals": 30, "held_up": 30}]}
    assert for_finders.line(found, "forward_volume", 3.5) is None and for_finders.line(found, "forward_group_return", 3.5) is None


@pytest.mark.parametrize("seed", range(20))
def test_no_band_is_small_and_every_strength_lies_in_one(seed):
    rng = np.random.default_rng(seed)
    found = [(float(t), bool(h)) for t, h in zip(abs(rng.normal(3, 1.5, rng.integers(0, 260))), rng.random(260) < 0.2)]
    bands = for_finders._bands(found)
    cells = [[h for t, h in found if low <= t < high] for low, high in zip((0, *for_finders.EDGES), (*for_finders.EDGES, 99))]
    counted = [h for cell in cells for h in cell[:len(cell) - len(cell) % 10]]
    assert bool(bands) == (len(counted) >= for_finders.LEAST) and sum(b["signals"] for b in bands) == (len(counted) if bands else 0)
    assert all(b["signals"] >= for_finders.LEAST and b["signals"] % 10 == 0 for b in bands) and sum(b["held_up"] for b in bands) == (sum(counted) if bands else 0)
    if bands:
        assert bands[0]["from"] == 0 and bands[-1]["below"] is None and all(a["below"] == b["from"] for a, b in zip(bands, bands[1:]))


@pytest.mark.parametrize("seed", range(5))
def test_two_sessions_are_told_the_same_or_numbers_that_differ_by_whole_tens(own, seed):
    """Signals come in one after another, near-copies of earlier ones among them. Whatever the newest one did, a table never moves by it
    alone, and where it moves, it is by ten signals or more."""
    rng = np.random.default_rng(seed)
    cards, moves = cards_of("forward_return", [(float(t), float(l)) for t, l in zip(rng.uniform(2, 5, 90), rng.normal(1.2, 1.2, 90))]), 0
    copies = {i for i in range(20, 90) if rng.random() < 0.3}
    for i in copies:
        cards[i]["duplicate_of"] = cards[int(rng.integers(0, i))]["signal_id"]
    tables = []
    for n in range(20, 91):
        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(Ledger, "signals", lambda self: cards[:n])
            tables.append((n - 1, for_finders.table(own, "curated", str(SEEN)).get("forward_return", [])))
    for (_, before), (newest, after) in zip(tables, tables[1:]):
        more = sum(b["signals"] for b in after) - sum(b["signals"] for b in before)
        assert after == before if newest in copies else more % 10 == 0 and (after == before) == (more == 0)
        moves += after != before
    assert 1 <= moves <= 6


def test_what_the_newest_signal_did_is_not_told():
    """41 signals of which 7 held up: with one more the share would step from 15% to 20% if it held up, and stay if not."""
    earlier = [(3.5, i < 7) for i in range(41)]
    tables = [for_finders._bands(found) for found in (earlier, [*earlier, (3.5, True)], [*earlier, (3.5, False)])]
    assert tables[0] == tables[1] == tables[2] == [{"from": 0, "below": None, "signals": 40, "held_up": 7}]


def test_near_copies_are_those_that_the_cards_name(own):
    """As in the figures at registration. Two that share all their luck without being named so count as two, which the docs say."""
    cards = cards_of("forward_return", [(3.5, 2.0)] * 40)
    for i in (5, 17, 30):
        cards[i]["duplicate_of"] = cards[i - 1]["signal_id"]
    entries, _ = with_strengths(cards, for_developers.believed(own)[1])
    assert len(entries) == 37 and counted(own, cards)["forward_return"][0]["signals"] == 30


def test_near_copies_count_once_and_a_signal_without_a_result_not_at_all(own):
    rows = cards_of("forward_return", [(3.5, 2.0)] * 30)
    copies = cards_of("forward_return", [(3.6, 2.2)] * 25, 101, duplicate_of="sig-0001")
    unknown = cards_of("forward_return", [(3.5, None)] * 19, 200)
    later = cards_of("forward_return", [(3.5, 2.0)] * 19, 300)
    for c in later:
        c["unseen"]["last_day"] = str(HOLDOUT)                   # after the last day of a developer of today
    elsewhere = [{**c, "store": "intraday"} for c in cards_of("forward_return", [(3.5, 2.0)] * 19, 400)]
    assert counted(own, [*rows, *copies, *unknown, *later, *elsewhere])["forward_return"][0]["signals"] == 30


def test_five_minute_signals_count_by_themselves_and_only_as_measured_in_their_own_block(own):
    write_market(own, *make_market({"A": Fund()}, date(2024, 1, 2), date(2024, 1, 18), 12),
                 blocks=dict(discovery_start="2024-01-02", signal_test_start="2024-01-10", strategy_test_start="2024-01-19"))
    set_config(own, "research", held_up_shown=True)
    rows, later = cards_of("forward_return", [(3.5, 2.0)] * 31), cards_of("forward_return", [(3.5, 2.0)] * 5, 100)
    for c in (*rows, *later):
        c.update(store="intraday", seen_through="2024-01-09")
        c["unseen"]["last_day"] = "2024-01-18" if c in rows else "2024-01-19"
    write(own, [*rows, *later, *cards_of("forward_return", [(3.5, 0.2)] * 40, 200)])
    record = start_run(own, open_storage(own), "finder", "intraday")
    end_run(own, record["id"])
    assert record["held_up"] == {"forward_return": [{"from": 0, "below": None, "signals": 30, "held_up": 30}]}


@pytest.mark.parametrize("held, said", [(0, "about 5% or fewer"), (1, "about 5% or fewer"), (12, "about 15%"), (13, "about 15%"), (41, "about 50%"),
                                        (79, "about 95% or more"), (80, "about 95% or more")])
def test_the_line_is_rounded_and_never_tells_none_from_a_few(held, said):
    bands = {"forward_return": [{"from": 0, "below": 3, "signals": 30, "held_up": 30}, {"from": 3, "below": 4, "signals": 80, "held_up": held},
                                {"from": 4, "below": None, "signals": 30, "held_up": 0}]}
    assert line(bands, 3.4) == {"t": 3.4, "held_up": f"Of about 80 earlier signals on the return of one fund with a t from 3 to 4 here, {said} held up later."}
    assert line(bands, -2.0)["held_up"].startswith("Of about 30 earlier signals on the return of one fund with a t below 3 here,")
    assert line(bands, 9.0)["held_up"].startswith("Of about 30 earlier signals on the return of one fund with a t of 4 or more here,")
    assert line({"forward_return": [{"from": 0, "below": None, "signals": 40, "held_up": 8}]}, 9.0)["held_up"] == (
        "Of about 40 earlier signals on the return of one fund, about 20% held up later.")
    assert line({"forward_volume": bands["forward_return"]}, 3.4) == {
        "t": 3.4, "held_up": "Too few earlier signals on the return of one fund are known to say how many held up."}


def line(bands, t, kind="forward_return"):
    ctx = dataclasses.make_dataclass("Ctx", ["record"])({"held_up": bands})
    return how_strong.earlier(ctx, {"kind": kind, "symbol": "AAA"}, {"rank_correlation": 0.05 * math_sign(t), "rank_correlation_range_90": span(0.05 * math_sign(t), t)})


def test_a_run_without_the_counts_and_a_test_without_a_range_say_nothing():
    ctx = dataclasses.make_dataclass("Ctx", ["record"])
    assert how_strong.earlier(ctx({}), {"kind": "forward_return"}, {"rank_correlation": 0.05, "rank_correlation_range_90": [0.01, 0.09]}) is None
    assert how_strong.earlier(ctx({"held_up": {}}), {"kind": "forward_return"}, {"rank_correlation": 0.05, "rank_correlation_range_90": None}) is None


def test_the_figures_module_is_the_only_way_in():
    """No tool or prompt reads the owner's list or a ranking file but through the two modules made for sessions."""
    root = TEMPLATES.parent
    named = {f.relative_to(root).as_posix(): sorted(set(re.findall(r"from \.\.ranking import (\w+)", f.read_text())))
             for folder in ("engine/tools", "engine/agents", "engine/sandbox") for f in (root / folder).rglob("*.py") if "ranking import" in f.read_text()}
    assert named == {"engine/tools/how_strong.py": ["for_developers", "for_finders"]}
    text = (root / "engine/ranking/for_developers.py").read_text()
    assert not re.search(r"import .*(final_test|add_test|add_paper|new_results|strategy_list)\b|\.new_days\(|unseen=True|paper import", text)
