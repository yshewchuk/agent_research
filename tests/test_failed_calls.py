"""Failed calls on the scorecard of every benchmark: the side figure, the warning, and the check while it runs.

The markets are empty and every session is made up, with counts known beforehand. No model is called.
`tests/test_session_review.py` holds the run of a real session, whose folder is cleared."""
import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from engine.agents import bench, earlier_market, failed_calls
from engine.agents.bench import Setup, run_bench
from engine.agents.failed_calls import CHECKED_AT, KEY, NO_FAILURE, ONE_USE, WHOLE_TOOL, CallWatch, compare_calls, warning_lines
from engine.agents.graded_scorecard import compare_graded, compare_scorecards, format_comparison
from engine.agents.session_survey import ANY_USE
from engine.cli import main
from engine.config import Instance
from engine.instance import init_instance
from tests.agentkit import MODEL
from tests.test_developer_bench import _fake_dev_card
from tests.test_earlier_bench import _card as _earlier_card
from tests.test_graded_bench import _fake_graded_card
from tests.test_session_survey import NOTHING, OUTCOME, UNIVERSE, by_ref, ok, plain, refused, write_session
from tests.test_sources_bench import _fake_sources_card

SUITES = ["basic", "hard", "questions", "graded", "sources", "marketwide", "stocks", "developer", "earlier-work"]
PART = "Failed calls (a side figure, in no score)"
WARNING = "WARNING: a tool, or one way of using it, failed every time or nearly so."
REF = "code with data.ref('[name].[id]')"
NO_HORIZON = refused("test_signal", "the horizon is missing", {"outcome": {"kind": "forward_return"}})
TESTED = ok("test_signal", {"code": "def signal(data):\n    return 1\n", "outcome": {"kind": "forward_return", "symbol": "AAA", "horizon": 5}}, trial_id="t")


def fine(n: int) -> list:
    return [UNIVERSE, plain(n), plain(n + 1), TESTED]


def failing(n: int) -> list:
    """Two of eight calls fail, both in the one use of `explore`."""
    return [UNIVERSE, plain(n), plain(n + 1), plain(n + 2), TESTED, NOTHING, by_ref(n), by_ref(n + 100)]


def names_of(suite: str, count: int, seed: int) -> dict[str, str]:
    """The markets, and the situation of each."""
    if suite in ("developer", "earlier"):
        plan = bench.market_plan if suite == "developer" else earlier_market.market_plan
        return {name: situation for name, situation, _ in plan(seed, count)}
    return dict.fromkeys([*("planted" if i == 0 else f"planted-{i + 1}" for i in range(count)), "none"], "")


def ended_session(folder: Path, n: int, calls: list, role: str = "finder") -> dict:
    """The records of a session in an instance of its own, and its entry in the trial's manifest."""
    entry = {"label": f"{n:02d}", "run": f"run-{n}", "ended": "finished", "detail": "", "instance": str(folder / f"{n:02d}")}
    (folder / f"{n:02d}" / "config").mkdir(parents=True)
    (folder / f"{n:02d}" / "config" / "instance.yaml").write_text("{}\n")
    write_session(Instance(entry["instance"]).reports_dir / "runs" / entry["run"], calls, role)
    return entry


@pytest.fixture
def ran(tmp_path, monkeypatch):
    """Runs a benchmark of any suite on empty markets. `sessions` holds for each set-up a function that
    gives the calls of its n-th session; the figures the scores come from are the session's own."""
    lines: list[str] = []

    def build(out, seed, *args, **counts):
        suite = next((k.removesuffix("_markets") for k, n in counts.items() if k.endswith("_markets") and n), "basic").replace("question", "questions")
        built = {}
        count = counts.get(f"{suite.removesuffix('s') if suite == 'questions' else suite}_markets") or 1
        for name, situation in names_of(suite, count, seed).items():
            built[name] = {"instance": Instance(init_instance(out / "markets" / name, "calibration")), "answers": out / "none.yaml", "plain": None,
                           "planted": [], "traps": [], "market_kind": "core", "situation": situation, "sub_variant": "", "seed": 0,
                           "native_claim": "return"}
        return built

    def run(sessions: dict, suite: str = "basic", runs: int = 4, name: str = "out", keep: bool = True, **more) -> tuple[dict, str]:
        made = dict.fromkeys(sessions, 0)

        def trial(source, out, store, assignment, role, variants, runs, *args, on_end, **kwargs):
            entries = []
            for i in range(1, runs + 1):
                setup, made[out.parent.name] = out.parent.name, made[out.parent.name] + 1
                calls = sessions[setup](made[setup])
                entry = ended_session(out / "instances", i, calls, role)
                entry["summary"] = {"trials": len(calls), "turns": 7, "cost_usd": 0.1 * made[setup]}
                on_end(entry)
                if not kwargs["keep"]:
                    shutil.rmtree(entry["instance"])
                entries.append(entry)
            return {"scorecard": None, "runs": entries}

        def score(manifest, source, answers, **kwargs):
            rows = [{"label": e["label"], "run": e["run"], "ended": "finished", "scored": True, "situation": "tradable", "action": "submitted",
                     "score": e["summary"]["cost_usd"], "claims": ["return"], "gates_passed": True, "refused_calls": 0, "strategies": [], "declines": [],
                     **e["summary"]} for e in manifest["runs"]]
            return {"situation": "tradable", "sub_variant": "", "runs": rows, "started": len(rows), "finished": len(rows), "scored": len(rows)}

        monkeypatch.setattr(bench, "build_markets", build)
        monkeypatch.setattr(bench, "run_trial", trial)
        monkeypatch.setattr(bench, "score_developer_trial", score)
        options = {"series": True} if suite in ("sources", "marketwide") else {}
        card = run_bench(tmp_path / name, [Setup(s, None, **options) for s in sessions], suite=suite, runs=runs, model=MODEL, keep=keep,
                         say=lines.append, **more)
        assert card == json.loads((tmp_path / name / "scorecard.json").read_text())
        return card, (tmp_path / name / "scorecard.txt").read_text()

    run.lines, run.out = lines, tmp_path
    return run


def row(text: str, label: str) -> str:
    return next(line for line in text[text.index(PART):].splitlines() if line.strip().startswith(label))


# ---------- the figures ----------

@pytest.mark.parametrize("suite", SUITES)
def test_every_suite_shows_the_shares_and_the_warning_and_its_scores_stay_as_they_were(ran, monkeypatch, suite):
    sessions = {"old": fine, "new": failing}
    few = {"markets": 1} if suite in ("developer", "earlier-work") else {}       # that is five markets, or two
    card, text = ran(sessions, suite, keep=False, **few)
    calls = card.pop(KEY)
    count = 4 * len(card["markets"])
    old, new = calls["setups"]["old"], calls["setups"]["new"]
    assert old["worked_of_made"] == {"calls": [4 * count, 4 * count],
                                     "tools": {"explore": [2 * count, 2 * count], "list_universe": [count, count], "test_signal": [count, count]}}
    assert (old["sessions"], old["touched"], new["touched"]) == (count, 0, count)
    assert new["worked_of_made"]["calls"] == [6 * count, 8 * count] and new["worked_of_made"]["tools"]["explore"] == [3 * count, 5 * count]
    assert new["mean_share"]["sessions"] == 1.0 and new["mean_share"]["calls"] == 0.25 and new["mean_share"]["tools"]["explore"] == pytest.approx(0.4)
    assert calls["comparison"]["calls"]["difference"] == 0.25 and calls["comparison"]["tools"]["explore"]["verdict"] == "higher"
    line = row(text, "calls, all tools")
    assert f"  0.0% ({4 * count} of {4 * count} worked)  " in line and f"  25.0% ({6 * count} of {8 * count} worked)  " in line
    assert f"  40.0% ({3 * count} of {5 * count} worked, in {count} of {count} sessions)  " in row(text, "explore") and "+40.0 points" in row(text, "explore")
    # the warning stands above everything but the scorecard's first line
    assert text.splitlines()[2].startswith(WARNING) and f"explore, {REF}" in text and "No score was changed" in text
    assert f"new: {2 * count} of {2 * count} calls failed, in {count} of {count} sessions" in text and f"old: {NO_FAILURE}" in text
    # without the figures the same scorecard comes out, to the last digit and the last line
    monkeypatch.setattr(CallWatch, "figures", lambda self, card: None)
    bare, plain_text = ran(sessions, suite, name="bare", keep=False, **few)
    for c in (card, bare):
        c["bench"] = {k: v for k, v in c["bench"].items() if k not in ("started", "finished", "out")}
    assert KEY not in bare and json.dumps(card).replace("/out/", "/bare/") == json.dumps(bare)

    def untimed(t: str) -> str:
        return re.sub(r"\d{4}-\d\d-\d\dT[\d:]+Z", "", t).replace("/out", "/bare")

    head, rest = plain_text.split("\n", 1)
    assert untimed(text).startswith(untimed(head)) and untimed(rest).strip() in untimed(text)
    added = untimed(text).replace(untimed(rest).strip(), "").replace(untimed(head), "")
    assert added.strip().startswith(WARNING) and PART in added


def test_the_shares_weigh_every_market_alike_and_a_tool_nobody_called_has_none(ran):
    def uneven(n):                                      # on the first market one session of four makes six calls more
        return failing(n) if n != 1 else [*failing(n), *[plain(n + i) for i in range(8)]]
    calls = ran({"only": uneven})[0][KEY]
    assert calls["comparison"] is None and calls["setups"]["only"]["worked_of_made"]["calls"] == [56, 72]
    assert calls["setups"]["only"]["mean_share"]["calls"] == pytest.approx(((2 / 16 + 3 * 0.25) / 4 + 0.25) / 2)
    # a tool that one session called on the first market and four on the second
    calls = ran({"only": lambda n: [UNIVERSE, *([by_ref(n)] if n == 1 else [plain(n)] if n > 4 else [])]}, name="two")[0][KEY]["setups"]["only"]
    assert calls["mean_share"]["tools"]["explore"] == 0.5 and calls["worked_of_made"]["tools"]["explore"] == [4, 5]


def test_a_tool_that_was_called_but_hardly_ever_worked_does_not_pass_for_one_that_was_used(ran):
    chart = refused("chart", "no such series", {"code": "def chart(data): ..."})
    card, text = ran({"only": lambda n: [UNIVERSE, *([chart, chart] if n < 8 else []), *([ok("chart", {"code": "def chart(data): ..."})] if n == 3 else [])]})
    assert card[KEY]["setups"]["only"]["worked_in_of_called_in"]["chart"] == [1, 7]
    assert "(1 of 15 worked, in 1 of 7 sessions)" in row(text, "chart") and "0.0% (8 of 8 worked, in 8 of 8 sessions)" in row(text, "list_universe")
    # the tool that failed most comes first, on whichever side it did
    text = ran({"old": lambda n: [UNIVERSE, chart, plain(n), plain(n + 1)], "new": lambda n: [UNIVERSE, plain(n), by_ref(n), ok("chart")]}, name="two")[1]
    assert text.index("\n    chart ") < text.index("\n    explore ") < text.index("\n    list_universe ")


def test_a_call_refused_because_a_budget_was_used_up_counts_but_gives_no_warning(ran):
    spent = refused("test_signal", "the budget of 20 trials is used up", {"outcome": OUTCOME}, check="budget")
    card, text = ran({"only": lambda n: [*fine(n), spent, spent]})
    assert card[KEY]["setups"]["only"]["worked_of_made"]["tools"]["test_signal"] == [8, 24] and "WARNING" not in text
    assert card[KEY]["setups"]["only"]["mean_share"]["tools"]["test_signal"] == pytest.approx(2 / 3)


def test_a_tool_that_one_side_never_called_is_not_compared(ran):
    card, text = ran({"old": fine, "new": lambda n: [UNIVERSE, plain(n), *([refused("chart", "no such series", {"code": "def chart(data): ..."})] if n == 1 else [])]})
    assert "chart" not in card[KEY]["comparison"]["tools"]
    line = row(text, "chart")
    assert "not called" in line and "100.0% (0 of 1 worked, in 0 of 1 sessions)" in line and line.endswith("nothing to compare")


# ---------- the warning ----------

def test_a_use_that_fails_on_both_sides_is_one_entry_and_one_that_fails_on_one_side_says_so(ran):
    card, text = ran({"old": failing, "new": lambda n: [*failing(n)[:4], NOTHING, by_ref(n), NO_HORIZON]})
    head = text[text.index(WARNING):text.index("\n\n", text.index("test_signal, "))]
    assert head.count("explore, ") == 1 and f"explore, {REF}" in head and head.index("explore, ") < head.index("test_signal, ")
    both, alone = head.split("  test_signal, ")
    assert "old: 16 of 16 calls failed, in 8 of 8 sessions; 0 of the tool's 24 other calls failed" in both
    assert "new: 8 of 8 calls failed, in 8 of 8 sessions" in both
    assert "told in 16 of them: error: KeyError. series [name] was not given to this code" in both
    assert re.search(r"for example trials/old/(planted|none)/runs/01, line \d+ of its transcript", both)
    assert alone.startswith("whatever it is sent\n") and f"old: {NO_FAILURE}" in alone and "new: 8 of 8 calls failed, in 8 of 8 sessions" in alone
    assert [x["tool"] for x in card[KEY]["setups"]["old"]["always_failing"]] == ["explore"]
    assert sorted(x["tool"] for x in card[KEY]["setups"]["new"]["always_failing"]) == ["explore", "test_signal"]


def test_a_side_on_which_the_whole_tool_fails_is_not_said_to_be_free_of_the_one_use(ran):
    text = ran({"old": failing, "new": lambda n: [UNIVERSE, by_ref(n)]})[1]
    one, whole = text[text.index(WARNING):text.index("\n\n", text.index("whatever it is sent"))].split("  explore, whatever it is sent\n")
    assert f"explore, {REF}" in one and "old: 16 of 16" in one and f"new: {WHOLE_TOOL}" in one
    assert f"old: {NO_FAILURE}" in whole and "new: 8 of 8 calls failed" in whole


@pytest.mark.parametrize("failures", [{1: 2}, {1: 5}])      # too few calls; enough of them, but all in one session
def test_a_use_with_too_little_to_judge_gives_no_warning_but_counts(ran, failures):
    card, text = ran({"only": lambda n: [*fine(n), *(by_ref(n + i) for i in range(failures.get(n, 0)))]})
    assert card[KEY]["setups"]["only"]["always_failing"] == [] and "WARNING" not in text
    assert card[KEY]["setups"]["only"]["worked_of_made"]["tools"]["explore"] == [16, 16 + failures[1]]
    assert not any("WARNING" in line for line in ran.lines)


def test_the_example_is_masked_as_in_the_survey(ran):
    secret = refused("test_signal", "no series 'QQXXYY' for \"My secret idea\" in sig-0042 at 0.1234567", {"outcome": {"kind": "QQXXYY"}})
    card, text = ran({"only": lambda n: [*fine(n)[:3], secret]})
    told = card[KEY]["setups"]["only"]["always_failing"][0]["told"]
    assert told["calls"] == 8 and told["message"].startswith("no series [name] for ")
    for raw in (text, json.dumps(card), *ran.lines):
        assert not re.search("QQXXYY|My secret idea|sig-0042|0\\.1234567", raw)


def side(*rows: tuple) -> dict:
    """A set-up of which only the warning is looked at: (tool, use, other names of the use)."""
    figures = {"calls": 8, "failed": 8, "sessions": 8, "others": 0, "others_failed": 0, "told": None, "example": None}
    return {"sessions": 8, "always_failing": [{"tool": tool, "use": use, "also": also, **figures} for tool, use, also in rows]}


@pytest.mark.parametrize("old, new, entries", [
    ([("chart", ANY_USE, [])], [("explore", ANY_USE, [])], 2),                            # two tools
    ([("explore", "a", ["b"])], [("explore", "b", [])], 1),                              # one use under two of its names
    ([("explore", "a", [])], [("explore", "b", [])], 2),
    ([("explore", ONE_USE, []), ("explore", ONE_USE, [])], [("explore", ONE_USE, [])], 2),      # two uses of a reserved scorecard stay two
])
def test_an_entry_of_the_warning_is_one_use_of_one_tool(old, new, entries):
    lines = warning_lines({"old": side(*old), "new": side(*new)})
    assert sum(line.startswith("  ") and line[2] != " " and ", " in line and "ordinary" not in line for line in lines) == entries
    assert sum("8 of 8 calls failed" in line for line in lines) == len(old) + len(new)


def test_setups_may_have_any_name(ran):
    text = ran({"use": failing, "also": failing})[1]
    head = text[text.index(WARNING):text.index("transcript", text.rindex("for example"))]
    assert f"  explore, {REF}" in head and "    use: 16 of 16 calls failed" in head and "    also: 16 of 16 calls failed" in head
    assert "  tool: 8 of 8" in "\n".join(warning_lines({"tool": side(("explore", "a", [])), "at": side(("explore", "a", []))}))


# ---------- while it runs ----------

def test_a_running_benchmark_is_checked_after_8_16_and_32_sessions_of_each_setup(ran):
    ran({"old": fine, "new": lambda n: fine(n) if n <= 8 else failing(n)}, runs=20)
    looked = [(i, line) for i, line in enumerate(ran.lines) if re.match("(old|new): (WARNING|no tool)", line)]
    assert [line.split(".")[0] for _, line in looked[:4]] == [f"old: no tool fails every time in its first {n} sessions" for n in CHECKED_AT] + [
        "new: no tool fails every time in its first 8 sessions"]
    assert looked[4][1] == (f"new: WARNING after 16 sessions: explore, {REF}: 16 of 16 calls failed, in 8 sessions. "
                            "The benchmark goes on; Ctrl-C stops it and keeps what has finished.")
    assert "after 32 sessions" in looked[5][1] and "48 of 48 calls failed, in 24 sessions" in looked[5][1] and len(looked) == 6
    # said while the second market of the first set-up still ran, not at its end
    assert looked[0][0] < ran.lines.index("old on the market 'none': 20 finder run(s)")


def sessions_in(root: Path, count: int, calls=failing) -> list[dict]:
    return [ended_session(root, i, calls(i)) for i in range(count)]


def test_sessions_that_end_together_are_checked_once(tmp_path):
    said: list[str] = []
    watch, entries = CallWatch(say=lambda text: said.append(text if watch.lock.locked() else "said without the lock")), sessions_in(tmp_path, 20)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda e: watch.ended("mine", "planted", "finder", e), entries))
    assert [s.split(" sessions")[0] for s in said] == ["mine: WARNING after 8", "mine: WARNING after 16"]
    assert "WARNING after 8 sessions" in said[0] and "16 of 16 calls failed, in 8 sessions" in said[0]


def test_a_session_that_cannot_be_read_does_not_bring_the_last_check_up_again(tmp_path):
    said: list[str] = []
    watch = CallWatch(say=said.append)
    for entry in sessions_in(tmp_path, 10, lambda n: [] if n > 7 else failing(n)):
        watch.ended("mine", "planted", "finder", entry)
    assert len(said) == 1 and said[0].startswith("mine: WARNING after 8 sessions")


def test_a_session_that_cannot_be_read_is_counted_apart_and_a_fault_stops_nothing(ran, tmp_path, monkeypatch):
    card, text = ran({"only": lambda n: failing(n) if n != 2 else []})
    only = card[KEY]["setups"]["only"]
    assert (only["sessions"], only["left_out"], only["touched"]) == (7, 1, 7)
    assert "only: 1 session(s) are in none of these figures" in text
    assert not any("after 8 sessions" in line or "first 8 sessions" in line for line in ran.lines)      # seven were read
    said: list[str] = []
    watch = CallWatch(say=said.append)
    watch.ended("mine", "planted", "finder", {"label": "01"})
    assert said == ["the tool calls of a session of mine could not be looked at: KeyError"]
    monkeypatch.setattr(failed_calls, "_figures", lambda *a: 1 / 0)
    card, text = ran({"only": failing}, name="broken")
    assert KEY not in card and PART not in text and card["bench"]["finished"]
    assert "the scorecard is written without the figures on failed calls: ZeroDivisionError" in ran.lines
    monkeypatch.setattr(failed_calls, "warning_lines", lambda *a: 1 / 0)
    assert failed_calls.with_failed_calls("Title\n\nscore 1\n", {"only": only}, None) == (
        "Title\n\nscore 1\n\nFailed calls: these figures cannot be shown (ZeroDivisionError)\n")


# ---------- reserved ----------

@pytest.mark.parametrize("suite", ["hard", "questions", "graded", "sources", "developer", "earlier-work"])
def test_a_reserved_scorecard_and_its_live_lines_name_the_tool_and_nothing_else(ran, suite):
    card, text = ran({"old": fine, "new": failing}, suite, reserved=True, markets=1)
    assert "RESERVED" in text and WARNING in text and f"explore, {ONE_USE}" in text
    new = card[KEY]["setups"]["new"]["always_failing"]
    assert [(x["tool"], x["use"], x["also"], x["told"], x["example"]) for x in new] == [("explore", ONE_USE, [], None, None)]
    live = [line for line in ran.lines if "WARNING" in line]
    assert live and all(f"explore, {ONE_USE}: " in line for line in live)
    for raw in (text[text.index(WARNING):text.index("An ordinary benchmark, not a reserved one")], text[text.index(PART):], json.dumps(card[KEY]), *live):
        assert not re.search(r"data\.ref|KeyError|given to this code|trials/|transcript|planted|situation|room_to|already_good|\bm\d\d\b", raw)
    assert all(x["use"] == ANY_USE for x in ran({"only": lambda n: [UNIVERSE, by_ref(n)]}, "graded", name="whole", reserved=True, markets=1)[0][KEY]["setups"]["only"]["always_failing"])
    # what `agent compare` needs is kept where such scorecards can be compared at all
    assert all(("shares" in x) is (suite not in ("hard", "questions")) for x in card[KEY]["setups"].values())


def test_a_reserved_scorecard_mixes_the_markets_the_same_way_for_the_same_seeds(ran):
    def by_market(n):                                                    # each market has a share of its own
        return [UNIVERSE, by_ref(n), *[plain(i) for i in range((n - 1) // 2)]]
    plain_card = ran({"only": by_market}, "graded", runs=2, name="plain")[0]
    one, two = (ran({"only": by_market}, "graded", runs=2, name=name, reserved=True)[0] for name in ("one", "two"))
    shares = [c[KEY]["setups"]["only"]["shares"]["calls"] for c in (plain_card, one, two)]
    assert shares[1] == shares[2] != shares[0] and sorted(shares[1]) == sorted(shares[0])
    assert one[KEY]["setups"]["only"]["mean_share"]["calls"] == pytest.approx(plain_card[KEY]["setups"]["only"]["mean_share"]["calls"])


@pytest.mark.parametrize("suite", ["developer", "earlier-work"])
def test_a_reserved_scorecard_keeps_the_shares_in_the_order_of_the_scores(ran, suite):
    """So the shares tell no more of which market is which than the scores do."""
    def by_market(n):
        return [UNIVERSE, by_ref(n), *[plain(i) for i in range((n - 1) // 2)]]
    rows = {}
    for reserved in (False, True):
        card = ran({"only": by_market}, suite, runs=2, name=f"reserved-{reserved}", reserved=reserved, markets=3)[0]
        scores = card["comparison_data"]["only"]["overall"]["score"]
        rows[reserved] = list(zip(scores, card[KEY]["setups"]["only"]["shares"]["calls"], strict=True))
    assert len({str(share) for _, share in rows[False]}) == len(rows[False])            # each market has its own
    assert rows[True] != rows[False] and sorted(rows[True]) == sorted(rows[False])


# ---------- `agent compare` ----------

def recorded(card_path: Path, setup: str, root: Path, calls, reserved: bool = False) -> dict:
    """Put the figures of made-up sessions on a made-up scorecard, two a market."""
    doc = json.loads(card_path.read_text())
    watch = CallWatch(reserved, say=lambda text: None)
    for m, market in enumerate(MARKETS):
        for entry in sessions_in(root / market, 2, lambda i, m=m: calls(10 * m + i)):
            watch.ended(setup, market, "finder", entry)
    doc[KEY] = watch.figures({"markets": dict.fromkeys(MARKETS), "bench": doc["bench"], "setups": [{"name": setup}]})
    card_path.write_text(json.dumps(doc))
    return doc


MARKETS = ["planted", *(f"planted-{i}" for i in range(2, 6)), "none"]
LOW, HIGH = [[0.22, 0.25], [0.20, 0.24], [0.26, 0.28], [0.19, 0.21], [0.23, 0.27]], [[0.42, 0.46], [0.40, 0.43], [0.47, 0.50], [0.39, 0.41], [0.45, 0.48]]
CARDS = {"graded": lambda path, scores, name, reserved: _fake_graded_card(path, scores, setup=name, reserved=reserved),
         "sources": lambda path, scores, name, reserved: _fake_sources_card(path, scores, scores, setup=name, reserved=reserved),
         "developer": lambda path, scores, name, reserved: _fake_dev_card(path, scores, setup=name, reserved=reserved),
         "earlier-work": lambda path, scores, name, reserved: _earlier_card(path, 1 if scores is LOW else 3, markets=3, setup=name, reserved=reserved)
         / "scorecard.json"}


@pytest.mark.parametrize("reserved", [False, True])
@pytest.mark.parametrize("suite", list(CARDS))
def test_two_scorecards_are_compared_and_old_ones_say_not_recorded(tmp_path, capsys, suite, reserved):
    a, b = (CARDS[suite](tmp_path / name, scores, name, reserved) for name, scores in (("v1", LOW), ("v2", HIGH)))
    before = compare_scorecards(a, b)
    old = format_comparison(before)
    assert before.pop(KEY) == {"first": None, "second": None, "comparison": None}
    assert old.rstrip().endswith("not recorded") and PART in old and "WARNING" not in old
    recorded(b, "v2", tmp_path / "sessions-b", failing, reserved)
    half = compare_scorecards(a, b)
    text = format_comparison(half)
    assert half[KEY]["first"] is None and half[KEY]["comparison"] is None and half[KEY]["second"]["mean_share"]["calls"] == 0.25
    assert re.search(r"calls, all tools +not recorded +25\.0% \(72 of 96 worked\) +nothing to compare", text)
    assert text.splitlines()[2].startswith(WARNING) and "first (v1): not recorded" in text and "second (v2): 24 of 24 calls failed" in text
    first = recorded(a, "v1", tmp_path / "sessions-a", fine, reserved)
    both = compare_scorecards(a, b)
    text = format_comparison(both)
    calls = both.pop(KEY)
    assert calls["comparison"]["calls"]["difference"] == 0.25 and calls["comparison"]["calls"]["verdict"] == "higher"
    assert calls["comparison"]["sessions"]["difference"] == 1.0 and "shares" not in calls["first"] and "shares" in first[KEY]["setups"]["v1"]
    assert re.search(r"calls, all tools +0\.0% \(48 of 48 worked\) +25\.0% \(72 of 96 worked\) +\+25\.0 points, ±\d+\.\d SE, 90% \[.*\], higher", text)
    assert f"first (v1): {NO_FAILURE}" in text and ("data.ref" in text) is not reserved
    # the scores and the verdict are what they were, to the last digit, and so is every line on them
    assert both == before and {k: v for k, v in half.items() if k != KEY} == before
    scores = old[:old.index(PART)].split("\n", 1)[1].strip()
    assert scores in text and text.startswith(old.split("\n", 1)[0])
    assert main(["agent", "compare", str(a), str(b), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[KEY]["comparison"]["calls"]["difference"] == 0.25


def test_the_difference_is_dealt_as_the_scores_are():
    a, b = ({"shares": {"sessions": [[0.0, 1.0]] * 3, "calls": x, "tools": {"explore": x, **more}}} for x, more in (
        ([[0.1, 0.2], [0.0, 0.3], [0.2, 0.2]], {"chart": [[0.0]] * 3}), ([[0.4, 0.3], [None, 0.5], [0.6, 0.1]], {})))
    out = compare_calls(a, b)
    assert out["calls"] == out["tools"]["explore"] == compare_graded(list(zip(a["shares"]["calls"], b["shares"]["calls"])), directional=False)
    assert list(out["tools"]) == ["explore"] and out["sessions"]["difference"] == 0
    c, (low, high) = out["calls"], out["calls"]["range_90"]                # shown in percentage points
    assert c["se"] > 0.05 and low < 0.1 < high
    assert failed_calls._difference(c) == f"{100 * c['difference']:+.1f} points, ±{100 * c['se']:.1f} SE, 90% [{100 * low:+.1f}, {100 * high:+.1f}], {c['verdict']}"
    assert compare_calls(a, b, deals=7)["calls"]["deals"] == 7
    assert compare_calls(a, None) is None and compare_calls({**a, "shares": None}, b) is None
