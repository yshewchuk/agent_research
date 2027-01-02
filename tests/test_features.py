"""Features drawn for a share of the developer and finder sessions (engine/agents/features.py): the setting, the draw, what a run
freezes of it, and the owner's pages. Nothing here needs a sandbox. Whole sessions, and what becomes of their strategies, are
in tests/test_features_sandboxed.py."""
import itertools
from datetime import date

import pytest
import yaml

from engine import cli, runs, tools
from engine.agents import AgentError, features, launcher, strength_texts, web_access
from engine.agents.features import choose, counts, for_every_session, had
from engine.agents.settings import FEATURES, FINDER_FEATURES, load_agents_config
from engine.agents.toolserver import tool_definitions
from engine.agents.trial import make_trial_instance
from engine.cli import main
from engine.config import ConfigError, Instance
from engine.instance import TEMPLATES, init_instance
from engine.intraday_market import Fund, make_market, write_market
from engine.ledger import Ledger
from engine.runs import RunError, end_run, open_run, research_settings, start_run
from engine.storage import open_storage
from tests.agentkit import MODEL, ledger_rows, use_stub
from tests.stores import set_config
from tests.test_fresh_eyes import write
from tests.test_ledger_search import MadeUp, asking, ids
from tests.test_stock_group_tool import instance
from tests.test_strength_select import signal

DETAILS, SHIFT, STRENGTH, FIGURE, MORE, REPORTS = FEATURES
HELD_UP, *_ = FINDER_FEATURES
LINES = {DETAILS: True, SHIFT: True, STRENGTH: "strength", FIGURE: True, MORE: True, REPORTS: True}               # in research.yaml
BY_ROLE = {"developer": FEATURES, "finder": FINDER_FEATURES}
FIVE = dict(discovery_start="2024-01-02", signal_test_start="2024-01-10", strategy_test_start="2024-01-19")


def shares(inst, **share) -> None:
    set_config(inst, "agents", developer_features=share)


def every(inst, share) -> None:
    """All features of both roles."""
    set_config(inst, "agents", **{f"{role}_features": dict.fromkeys(names, share) for role, names in BY_ROLE.items()})


def own(tmp_path, kind="research"):
    return Instance(init_instance(tmp_path / kind, kind))


# ---------- the setting and the draw ----------

def test_without_the_block_nothing_is_drawn_and_nothing_is_recorded(tmp_path):
    template = (TEMPLATES / "config/agents.yaml").read_text()
    assert "# developer_features:" in template and "# finder_features:" in template
    assert all(f"#   {name}: 0.5" in template for name in (*FEATURES, *FINDER_FEATURES))
    inst = instance(tmp_path / "inst", enabled=False, table=False)
    for block in ({}, None):
        set_config(inst, "agents", developer_features=block, finder_features=block)
        assert load_agents_config(inst).developer_features == load_agents_config(inst).finder_features == {}
        assert choose(inst, "developer", "curated") is choose(inst, "finder", "curated") is None
    set_config(inst, "research", **LINES)
    record = start_run(inst, open_storage(inst), "developer", "curated", features=None)
    assert "features" not in record and record["measured_with"]["settings"] == research_settings(inst)
    assert record["measured_with"]["settings"].items() >= {**LINES, "least_strength": 0.25}.items()
    assert not list(counts(inst)) and len(list(web_access.report(inst))) == 5           # as before there was such a line


def test_each_feature_is_drawn_by_itself(tmp_path):
    inst = own(tmp_path)
    shares(inst, backtest_details=0.5, strategy_signals=0.3)
    drawn = [choose(inst, "developer", "curated") for _ in range(400)]
    assert all(set(d) == {DETAILS, STRENGTH} for d in drawn)
    assert all(d[name]["chosen"] == "drawn" and d[name]["share"] == share for d in drawn for name, share in ((DETAILS, 0.5), (STRENGTH, 0.3)))
    sides = [tuple(had(d).values()) for d in drawn]
    assert 150 < sum(a for a, _ in sides) < 250 and 80 < sum(b for _, b in sides) < 160
    assert all(sides.count(both) > 30 for both in itertools.product((True, False), repeat=2))              # not one draw for both
    shares(inst, backtest_details=0, backtest_time_shift=1, strategy_signals=1)
    assert choose(inst, "developer", "curated") == {DETAILS: {"setting": False, "chosen": "drawn", "share": 0.0},
                                                    SHIFT: {"setting": True, "chosen": "drawn", "share": 1.0},
                                                    STRENGTH: {"setting": "strength", "chosen": "drawn", "share": 1.0}}
    shares(inst, strategy_signals=0)
    assert choose(inst, "developer", "curated") == {STRENGTH: {"setting": "confirmed", "chosen": "drawn", "share": 0.0}}


def test_every_feature_is_drawn_on_five_minute_bars_too(tmp_path):
    inst = own(tmp_path)
    every(inst, 1)
    for role, names in BY_ROLE.items():
        assert choose(inst, role, "intraday") == choose(inst, role, "curated") and set(choose(inst, role, "intraday")) == set(names)


@pytest.mark.parametrize("kind, role, store", [
    ("research", "evaluator", "curated"), ("research", "developer", "disguised"), ("research", "finder", "disguised"),
    ("research", "developer", "noise"), ("calibration", "developer", "curated"), ("calibration", "developer", "intraday"), ("calibration", "finder", "curated")])
def test_only_finders_and_developers_on_the_owners_own_store_are_drawn(tmp_path, kind, role, store):
    inst = own(tmp_path, kind)
    every(inst, 1)
    assert choose(inst, role, store) is None
    drawn = {DETAILS: {"setting": True, "chosen": "drawn", "share": 1.0}}
    with pytest.raises(RunError, match="drawn for finders and developers on the owner's own store"):
        start_run(inst, open_storage(inst), role, store, features=drawn)
    assert not Ledger(inst.ledger_dir).runs()


@pytest.mark.parametrize("role", BY_ROLE)
def test_a_trial_goes_by_the_files_alone(tmp_path, role):
    """`research agent trial` and the benchmarks start sessions with `run_agent`, which draws nothing."""
    inst = instance(tmp_path / "inst", enabled=False, table=False)
    every(inst, 1)
    copy = make_trial_instance(inst, tmp_path / "copy")
    use_stub(copy, tmp_path / "stub", {"mode": "tools", "calls": []}, tmp_path / "work")
    summary = launcher.run_agent(copy, role, "curated", f"{role}_open.md", model=MODEL)
    (run,) = Ledger(copy.ledger_dir).runs()
    assert summary["ended"] == "finished" and "features" not in summary and "features" not in run
    assert not {*FEATURES, *FINDER_FEATURES} & set(run["measured_with"]["settings"]) and "held_up" not in run


@pytest.mark.parametrize("bad", [0.5, [DETAILS], {"fresh_eyes": 0.5}, *({DETAILS: v} for v in (True, 1.5, -0.1, "half", float("nan")))])
def test_a_wrong_block_is_named(tmp_path, bad):
    inst = own(tmp_path)
    for block in ("developer_features", "finder_features"):                # DETAILS is no feature of a finder either
        set_config(inst, "agents", **{"developer_features": None, block: bad})
        with pytest.raises(ConfigError, match=block):
            load_agents_config(inst)


# ---------- what a run freezes, and what follows from it ----------

@pytest.mark.parametrize("on", [True, False])
@pytest.mark.parametrize("role, name", [(role, name) for role, names in BY_ROLE.items() for name in names])
def test_a_draw_makes_the_run_that_the_line_in_the_file_makes(tmp_path, role, name, on):
    """Settings, texts, tools and schemas. The file says the other thing throughout."""
    inst = instance(tmp_path / "inst", enabled=False, table=False)
    rules, task = ((TEMPLATES / f).read_text() for f in (f"roles/{role}.md", f"assignments/{role}_open.md"))

    def looks(record, drew=None) -> list:
        texts = strength_texts.filled(inst, role, rules, f"roles/{role}.md", task, drew)
        view = tools.list_universe(inst, record["id"])["result"]
        return [record["measured_with"]["settings"], record.get("signal_rule"), record.get("held_up"), *texts,
                [t.model_dump() for t in tool_definitions(role, "curated", record)], view]

    def by_file(value) -> list:
        set_config(inst, "research", least_strength=0.4, **{name: value})
        return looks(start_run(inst, open_storage(inst), role, "curated"))

    with_, without = (by_file(value) for value in BY_ROLE[role][name])
    assert with_ != without
    set_config(inst, "research", **{name: BY_ROLE[role][name][on]})                     # the other
    set_config(inst, "agents", **{f"{role}_features": {name: int(on)}})
    drew = choose(inst, role, "curated")
    record = start_run(inst, open_storage(inst), role, "curated", features=drew)
    assert looks(record, drew) == (with_ if on else without)
    assert record["features"] == Ledger(inst.ledger_dir).read_run(record["id"])["features"] == drew
    # an open run keeps it, whatever the files say by then
    set_config(inst, "agents", **{f"{role}_features": None})
    set_config(inst, "research", least_strength=0.1)
    assert open_run(inst, record["id"]).settings == record["measured_with"]["settings"]


def test_a_text_that_does_not_go_with_the_draw_starts_no_session(tmp_path):
    inst = own(tmp_path)
    shares(inst, strategy_signals=1)
    drew = choose(inst, "developer", "curated")
    text = "Read only our confirmed signals."
    assert strength_texts.filled(inst, "developer", text, "roles/developer.md") == (text, "")
    with pytest.raises(AgentError, match="still tells the developer to use 'confirmed signals', and this session chooses signals by strength"):
        strength_texts.filled(inst, "developer", text, "roles/developer.md", features=drew)


# ---------- a later developer on five-minute bars ----------

def test_a_five_minute_developer_is_told_of_work_on_a_signal_that_only_strength_allowed(tmp_path):
    """The track lists only what a strategy may read. A strategy of a session that chose by strength still counts as one."""
    inst = own(tmp_path)
    write_market(inst, *make_market({"A": Fund()}, date(2024, 1, 2), date(2024, 1, 18), 12), blocks=FIVE)
    made = MadeUp(inst, "intraday", early="2024-01-09", late="2024-01-18")
    close = {"kind": "forward_return", "symbol": "A", "window": "to_close"}
    held, faded = made.add(signal(made, 0, 3.0, 3.0, outcome=close), signal(made, 0, 4.4, 1.5, outcome=close))

    def session(share) -> str:
        shares(inst, strategy_signals=share)
        return start_run(inst, open_storage(inst), "developer", "intraday", features=choose(inst, "developer", "intraday"))["id"]

    strong, plain = session(1), session(0)
    ledger, code = made.ledger, "PARAMS = {}"
    for run in (plain, strong):                                  # the first as before: how it came to read the other is not known
        ledger.append_trial(run, {"tool": "run_research_backtest", "status": "ok", "store": "intraday", "cap": "2024-01-18", "signals": [held, faded],
                                  "trials": 1, "declared": {}}, code)
        made.add(made.strategy(signals=(held, faded), run=run), made.decline(signals=(held, faded), run=run))
    set_config(inst, "agents", developer_features=None)          # confirmed signals only
    with asking(inst) as ask:
        listed = ask("developer", "intraday")
        assert ids(listed, "signals") == [held] and set(ledger_rows(listed, "strategies")) == {"str-0001", "str-0002"}
        row = ledger_rows(listed)[held]
        assert row["strategies"] == ["str-0002"] and row["declines"] == ["dc-0002"]
        assert [ids(ask("developer", "intraday", not_used_in=where), "signals") for where in ("strategies", "backtests")] == [[], []]
        tried = ask("developer", "intraday", versions_of=held)["tried"]
        assert tried["versions"] == 1 and tried["rows"][0][tried["columns"].index("other_signals")] == [faded]


# ---------- the owner's pages ----------

def test_the_finders_page_offers_what_every_session_may_read(tmp_path, monkeypatch):
    inst = instance(tmp_path / "inst", enabled=False, table=False)
    made = MadeUp(inst, "curated", early="2020-01-01", late="2020-06-01")
    finder = start_run(inst, open_storage(inst), "finder", "curated")["id"]
    end_run(inst, finder)
    kind, card = signal(made, 2, 4.4, 1.5)                       # unconfirmed, and strong enough
    weak, held, strong = made.add(made.confirmed(0, held=False, run=finder), made.confirmed(1, run=finder), (kind, {**card, "run": finder}))
    more = "A session that draws `strategy_signals` may read others too, for their expected strength."

    def page() -> str:
        assert main(["handoff", "--instance", str(inst.path), "--run", finder]) == 0
        return (inst.reports_dir / f"handoffs/{finder}.md").read_text().split("What comes next")[1]

    for module in (cli, runs):                                   # with the shares set, the page still needs no data
        monkeypatch.setattr(module, "open_storage", lambda *_: pytest.fail("the page reached the data"))
    before = page()
    assert f"--signal {held}" in before and not any(f"--signal {sid}" in before for sid in (weak, strong)) and more not in before
    for line in ("confirmed", "strength"):                       # a part of the sessions: only what the others may read as well
        set_config(inst, "research", strategy_signals=line, least_strength=0)
        shares(inst, strategy_signals=0.5)
        assert more in (now := page()) and now.replace(f" {more}", "") == before
        shares(inst, strategy_signals=0)
        assert page() == before
    set_config(inst, "agents", developer_features=None)
    by_file = page()
    assert "at least 0 t a year" in by_file and f"--signal {strong}" in by_file and more not in by_file
    set_config(inst, "research", strategy_signals="confirmed")
    shares(inst, strategy_signals=1)
    assert page() == by_file
    assert for_every_session(inst, "disguised") == {} and not features.may_draw_strength(inst, "disguised")
    # with a mistake in agents.yaml, which the start of a session reports, only what a session without any feature may read
    shares(inst, strategy_signals=0.5)
    good = (inst.config_dir / "agents.yaml").read_text()
    for error, bad in ((AgentError, {"provider": "nobody"}), (ConfigError, {"work_dir": "not/absolute"}), (ValueError, {"web_pages": float("nan")}),
                       (yaml.YAMLError, None)):
        if bad:
            set_config(inst, "agents", **bad)
        else:
            (inst.config_dir / "agents.yaml").write_text("developer_features: [")
        with pytest.raises(error):
            choose(inst, "developer", "curated")
        for line in ("confirmed", "strength"):
            set_config(inst, "research", strategy_signals=line)
            assert page() == before
        assert for_every_session(inst, "disguised") == {}                          # there research.yaml alone decides
        (inst.config_dir / "agents.yaml").write_text(good)


def test_the_web_command_counts_the_sessions_of_each_draw(tmp_path, capsys):
    inst = own(tmp_path)

    def run(i, role="developer", **drew):
        return {f"runs/run-{i:04d}.json": {"id": f"run-{i:04d}", "role": role, "store": "curated", "status": "closed", "features": {
            name: {"setting": BY_ROLE[role][name][not has], "chosen": "drawn", "share": share} for name, (has, share) in drew.items()}}}

    write(inst, run(1, backtest_details=(True, 0.5), strategy_signals=(False, 0.5)) | run(2, backtest_details=(True, 0.5))
          | run(3, backtest_details=(False, 0.5), backtest_time_shift=(True, 1.0), more_series=(False, 0.5))
          | run(4, "finder", held_up_shown=(True, 0.5), more_series=(True, 0.5)))
    assert main(["agent", "web-access", "--instance", str(inst.path)]) == 0
    assert capsys.readouterr().out.splitlines()[-2:] == [
        "Developer sessions that drew other features (docs/simulator.md): backtest_details 2 with, 1 without; strategy_signals 0 with, 1 without; "
        "more_series 0 with, 1 without",
        "Finder sessions that drew other features (docs/simulator.md): held_up_shown 1 with, 0 without; more_series 1 with, 0 without"]
