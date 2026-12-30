"""Developers choosing signals by expected strength (`strategy_signals: strength`): the rule, what they are shown, and
that nothing after the session's last day enters a strength.

The ledgers are made up, as in tests/test_ledger_search.py, so nothing here needs a sandbox. The whole path through the
strategy tools and the evaluation is in tests/test_strength_select_sandboxed.py.
"""
import json
import random
import shutil
from datetime import date

import pytest

from engine import confirmation, tools
from engine.agents import AgentError, launcher, strength_texts
from engine.agents.bench import Setup, apply_setup
from engine.agents.toolserver import tool_definitions
from engine.config import ConfigError
from engine.evaluation import unconfirmed_signals
from engine.instance import TEMPLATES
from engine.intraday_market import Fund, make_market, write_market
from engine.ledger import Ledger
from engine.ranking.evidence import new_results
from engine.ranking.for_sessions import since_submitted
from engine.runs import RunError, check_settings, end_run, open_run, research_settings, start_run
from engine.storage import open_storage
from engine.trace import trace
from tests.agentkit import MODEL, ledger_rows, use_stub
from tests.stores import set_config
from tests.test_ledger_search import CAP, FINDER_CAP, HELD, KINDS, MadeUp, asking, ids, inst, pages  # noqa: F401  (inst: fixture)

ON = {"strategy_signals": "strength"}


def span(result, t):
    """A 90% range that gives this result this t."""
    half = 1.6449 * abs(result / t)
    return [result - half, result + half]


def signal(made, i, finder_t, later_t, **more):
    """A made-up card of a finder's 10 years and 3 unseen ones, with results of these sizes."""
    unseen = {"last_day": more.pop("last_day", made.late), "measurements": {"usable_bars": 756, "rank_correlation": 0.03,
              "rank_correlation_range_90": [0.01, 0.05]}, "judged": {"rule": 3 if "vol" in KINDS[i % 4] else 2,
              "result_less_lean": 0.03 if later_t > 0 else -0.03, "range_90": span(0.03 if later_t > 0 else -0.03, later_t)}}
    if "vol" in KINDS[i % 4]:
        unseen["judged"].update(statistic="baseline.partial_rank_correlation", finder_result=0.05)
    beyond = {"partial_rank_correlation": 0.05, "partial_rank_correlation_range_90": span(0.05, finder_t)}
    return made.signal(i, status="registered", duplicate_of=None, run=f"run-{9000 + i // 3}", unseen=unseen, measurements={
        "usable_bars": 2520, "rank_correlation": 0.05, "rank_correlation_range_90": span(0.05, finder_t), "baseline": beyond}, **more)


def many(made, n=60, seed=4):
    rng = random.Random(seed)
    return made.add(*(signal(made, i, rng.uniform(1.7, 4.5), rng.gauss(1.2, 1.2) or 0.1) for i in range(n)))


def developer(inst, store="disguised", **more) -> str:
    return start_run(inst, open_storage(inst), "developer", store, **more)["id"]


def rewrite(made, sid, change):
    file = made.ledger.path / f"signals/{sid}/card.json"
    with made.ledger._writing("made up"):
        card = json.loads(file.read_text())
        change(card)
        file.write_text(json.dumps(card))


# ---------- the setting and the rule ----------

def test_the_setting_is_off_and_leaves_no_trace_until_it_is_on(inst):
    template = (TEMPLATES / "config/research.yaml").read_text()
    assert "# strategy_signals: strength" in template and "# least_strength: 0.25" in template
    plain = check_settings({}, "x")
    assert check_settings({"strategy_signals": "confirmed", "least_strength": 0.4}, "x") == plain
    assert not {"strategy_signals", "least_strength"} & set(plain)
    assert check_settings(ON, "x") == {**plain, "strategy_signals": "strength", "least_strength": 0.25}
    for wrong in ({"strategy_signals": "any"}, {"strategy_signals": True}, *({**ON, "least_strength": v} for v in (
            "0.25", True, -0.1, float("nan"), float("inf"), None))):
        with pytest.raises(ConfigError, match="strategy_signals must be|least_strength must be"):
            check_settings(wrong, "x")
    many(MadeUp(inst), 12)
    rid = developer(inst)
    assert "signal_rule" not in Ledger(inst.ledger_dir).read_run(rid)
    end_run(inst, rid)


def test_one_function_decides_by_the_status_or_the_strength():
    settings = {"finder_unseen_bars": 100}
    held, faded = ({"signal_id": sid, "measurements": {"rank_correlation": 0.1}, "unseen": {"measurements": {
        "rank_correlation_range_90": r}}} for sid, r in (("sig-0001", [0.01, 0.2]), ("sig-0002", [-0.1, 0.2])))

    def rule(**strengths):
        return {"rule": "strength", "least_strength": 0.25, "signals": {
            f"sig-000{k[1]}": {"strength": v, "range_90": [v - 0.3, v + 0.3]} for k, v in strengths.items()}}

    for strengths, usable in (({}, (True, False)), ({"s1": -1.0, "s2": 0.249}, (True, False)), ({"s2": 0.25}, (True, True))):
        assert (confirmation.usable(held, settings, rule=rule(**strengths)), confirmation.usable(faded, settings, rule=rule(**strengths))) == usable
    assert not confirmation.usable(faded, settings) and confirmation.usable(faded, {})
    assert confirmation.refusal("sig-0002", confirmation.required(faded, settings), rule(s2=0.1)) == (
        "sig-0002 is unconfirmed (range includes zero), with expected strength 0.1 t a year, 90% range -0.2 to 0.4 when this session "
        "began, and a strategy may read only signals that are confirmed or have an expected strength of at least 0.25 t a year")


# ---------- nothing after the session's last day ----------

def seen_by_a_developer(inst) -> tuple[dict, dict]:
    rid = developer(inst)
    rows, sent = {}, {"group": "signals", "order": "strength"}
    while sent:
        listed = tools.search_ledger(inst, rid, sent)["result"]
        rows.update(ledger_rows(listed))
        sent = listed.get("next")
    rule = Ledger(inst.ledger_dir).read_run(rid)["signal_rule"]
    end_run(inst, rid)
    return rule, {sid: (row["strength"], row["strength_range_90"]) for sid, row in rows.items()}


def test_no_later_record_moves_a_strength_by_its_last_digit(inst):
    set_config(inst, "research", **ON)
    made = MadeUp(inst)
    known = many(made)
    before, shown = seen_by_a_developer(inst)
    assert set(before["signals"]) == set(known) == set(shown)
    path, kinds = made.ledger.path, {c["signal_id"]: c["outcome"]["kind"] for c in made.ledger.signals()}

    def later(change: int):
        """Everything the owner's side can learn after the cap, with other figures each time."""
        made.ledger.add_new_days([{
            "signal_id": sid, "outcome": kinds[sid], "first_day": "2027-01-04", "last_day": "2027-10-29", "days": 200,
            "average_day": 0.5 * change, "range_90": sorted((0.4 * change, 0.6 * change)), "ranked": None} for sid in known])
        # the owner's list would count them, and heavily
        assert {sid: r.t * change > 5 for sid, r in new_results(made.ledger.new_days()).items()} == dict.fromkeys(known, True)
        with made.ledger._writing("made up"):
            for folder in ("evaluations", "holdouts", "paper"):
                (path / folder).mkdir(exist_ok=True)
            for n in range(1, 6):
                (path / f"evaluations/ev-000{n}.json").write_text(json.dumps(
                    {"evaluation_id": f"ev-000{n}", "strategy_id": f"str-000{n}", "verdict": "passed" if change > 0 else "rejected",
                     "failure_category": None, "holdout": {"last_day": CAP + 500}}))
                (path / f"holdouts/{'ab'[change > 0] * 63}{n}.json").write_text(json.dumps(
                    {"checksum": "c", "strategy_id": f"str-000{n}", "holdout_last_day": CAP + 500, "signals": known[:3]}))
            (path / "paper/account.json").write_text(json.dumps({"strategy_id": "str-0001", "returns": [0.01 * change] * 50}))

    made.add(*(made.strategy(i, signals=known[i:i + 2]) for i in range(5)), *(made.decline(i, signals=known[i:i + 2]) for i in range(3)))
    late = made.add(*(signal(made, i, 4.4, 6.0, last_day=CAP + 1) for i in range(20)),
                    *(signal(made, i, 4.4, 6.0, seen_through=CAP + 1) for i in range(20)))
    for step in (1, -1):
        later(step)
        for sid in late:
            rewrite(made, sid, lambda card, step=step: card["unseen"]["judged"].update(
                result_less_lean=0.03 * step, range_90=span(0.03 * step, 8.0)))
        rule, now = seen_by_a_developer(inst)
        assert json.dumps(rule) == json.dumps(before)
        assert {sid: now[sid] for sid in known} == shown and all(now[sid] in ((None, None), ("hidden", "hidden")) for sid in late)
    # and what is known by the cap does move them, its own strength and through the store's settings the others
    rewrite(made, known[0], lambda card: card["unseen"]["judged"].update(result_less_lean=-0.03, range_90=span(-0.03, 5.0)))
    rule, _ = seen_by_a_developer(inst)
    assert rule["signals"][known[0]]["strength"] < before["signals"][known[0]]["strength"]
    assert sum(rule["signals"][sid] != before["signals"][sid] for sid in known[1:]) > 5


def test_a_store_without_signals_starts_a_session_all_the_same(inst):
    set_config(inst, "research", **ON)
    rule, shown = seen_by_a_developer(inst)
    assert rule == {"rule": "strength", "least_strength": 0.25, "signals": {}} and shown == {}


# ---------- what a developer is shown ----------

def test_the_list_shows_each_strength_as_frozen_and_the_strongest_first_within_a_kind(inst):
    set_config(inst, "research", least_strength=0.3, **ON)
    made = MadeUp(inst)
    known = many(made, 400)
    made.add(made.strategy(0, signals=known[:2]))
    kinds = {c["signal_id"]: c["outcome"]["kind"] for c in made.ledger.signals()}
    with asking(inst) as ask:
        first = ask("developer", order="strength")
        rule = made.ledger.runs()[-1]["signal_rule"]["signals"]
        # what is learned while the session runs changes nothing in it
        rewrite(made, known[0], lambda card: card["unseen"]["judged"].update(range_90=span(0.03, 9.0)))
        new, = made.add(signal(made, 1, 4.4, 5.0))
        seen = pages(ask, "developer", order="strength")
        assert len(seen) > 1 and ids(seen[0]) == ids(first) and seen[0]["next"].keys() == {"order", "after"}
        rows = {sid: row for page in seen for sid, row in ledger_rows(page).items()}
        assert set(rows) == {*known, new} and rows[new]["strength"] is None
        assert {sid: {"strength": row["strength"], "range_90": row["strength_range_90"]} for sid, row in rows.items() if sid != new} == rule
        for kind in KINDS:
            inside = [rows[sid]["strength"] for sid in rows if kinds.get(sid) == kind]
            assert inside == sorted(inside, reverse=True) and any(kinds.get(sid) == kind for sid in ids(first))
        assert {row["confirmed"] for row in rows.values()} == {True, False}                # the note beside it
        full = ask("developer", id=known[3])["item"]
        assert full["expected_strength"] == rule[known[3]] and full["confirmation"]["status"] in ("confirmed", "unconfirmed")
        # nobody has used: every signal a strategy may read, and no other
        may = {sid for sid in known if rule[sid]["strength"] >= 0.3 or rows[sid]["confirmed"]}
        unused = {i for page in pages(ask, "developer", not_used_in="strategies") for i in ids(page, "signals")}
        assert unused - {new} == may - set(known[:2]) and 0 < len(may) < len(known)
        assert not all(rows[sid]["confirmed"] for sid in may)
        # the plain list is the newest first, as ever, with the two columns more
        assert ask("developer")["next"].keys() == {"after"}
        assert ask("developer", whole=True, order="newest")["rejection"]["message"] == "order must be one of: strength"


def test_finders_and_evaluators_get_the_same_under_either_setting(inst):
    many(MadeUp(inst), 30)
    ledger, found = Ledger(inst.ledger_dir), []
    for setting in ("confirmed", "strength"):
        set_config(inst, "research", strategy_signals=setting)
        with asking(inst) as ask:
            docs = [ask("finder", whole=True, **sent) for sent in ({}, {"id": "sig-0002"}, {"order": "strength"})]
            docs.insert(0, tools.list_universe(inst, docs[0]["run"]))
        record = ledger.read_run(docs[0]["run"])
        assert "signal_rule" not in record and docs[-1]["rejection"]["message"].startswith("unknown input field(s): order")
        found.append(json.dumps([{k: v for k, v in d.items() if k not in ("run", "trial_id", "run_totals")} for d in docs]))
    assert found[0] == found[1]
    rule = {"signal_rule": {"rule": "strength", "least_strength": 0.25, "signals": {}}}
    for role in ("finder", "evaluator"):
        assert tool_definitions(role, "curated", {"store": "curated", **rule}) == tool_definitions(role, "curated", {"store": "curated"})


# ---------- the texts ----------

def test_every_passage_is_in_a_default_text_and_none_is_left_under_the_other_rule():
    texts = {f.name: f.read_text() for folder in ("roles", "assignments") for f in (TEMPLATES / folder).glob("developer*.md")}
    texts["assignment_sets.yaml"] = (TEMPLATES / "config" / "assignment_sets.yaml").read_text()
    for store in ("curated", "intraday"):
        for tool in tool_definitions("developer", store, {"store": store}):
            texts[f"{store} {tool.name}"] = tool.description + json.dumps(tool.input_schema, ensure_ascii=False)
    for old, _ in strength_texts.PASSAGES:
        assert any(old in text for text in texts.values()), old
    assert sum(strength_texts.still_the_default(text) is not None for text in texts.values()) > 6
    for name, text in texts.items():
        now = strength_texts.by_strength(text, 0.3)
        assert strength_texts.still_the_default(now) is None and "{least}" not in now, name
        assert ("0.3 t a year" in now) == (name in ("developer.md", "developer_intraday.md") or "search_ledger" in name
                                           or "check_constraints" in name or "run_research_backtest" in name), name
        assert not any(word in now.lower() for word in ("benchmark market", "shuffle", "chance that it is real", "useless"))


def test_the_tool_descriptions_follow_the_run_and_only_search_ledger_gets_a_field(inst):
    for store in ("curated", "intraday"):
        plain = {t.name: t for t in tool_definitions("developer", store, {"store": store})}
        ruled = {t.name: t for t in tool_definitions("developer", store, {"store": store, "signal_rule": {"least_strength": 0.25}})}
        assert plain == {t.name: t for t in tool_definitions("developer", store, {"store": store})}     # nothing was changed in place
        for name in plain:
            fields = [set(t[name].input_schema["properties"]) for t in (plain, ruled)]
            assert fields[1] - fields[0] == ({"order"} if name == "search_ledger" else set())


def test_a_role_text_that_still_tells_the_other_rule_starts_no_session(inst):
    role = (TEMPLATES / "roles/developer.md").read_text()
    assert strength_texts.filled(inst, "developer", role, "roles/developer.md", "a") == (role, "a")
    set_config(inst, "research", **ON)
    text, _ = strength_texts.filled(inst, "developer", role, "roles/developer.md", "a")
    assert text != role and "at least 0.25 t a year" in text
    assert strength_texts.filled(inst, "finder", "Use confirmed signals.", "x", "a") == ("Use confirmed signals.", "a")
    with pytest.raises(AgentError, match="roles/developer.md still tells the developer to use 'confirmed signals'"):
        strength_texts.filled(inst, "developer", "Read only our confirmed signals.", "roles/developer.md", "a")


def test_a_method_text_follows_the_rule_like_the_role_text(inst, tmp_path, monkeypatch):
    """An instance's own developer method, which is appended to the assignment (`--variant`)."""
    prompts = []

    def stop(inst, storage, role, store, assignment, **_):
        prompts.append(assignment.read_text())
        raise RunError("far enough")

    use_stub(inst, tmp_path / "stub", {}, tmp_path / "work")
    monkeypatch.setattr(launcher, "start_run", stop)
    set_config(inst, "research", **ON)
    method = inst.path / "assignments/developer_method_a.md"
    method.write_text("Most confirmed signals will not make a strategy worth trading, so combine.\n")
    with pytest.raises(AgentError, match="far enough"):
        launcher.run_agent(inst, "developer", "disguised", "developer_open.md", variant="a", model=MODEL)
    assert prompts[0].rstrip().endswith("\nMost signals will not make a strategy worth trading by themselves, so combine.")
    method.write_text("Begin with our three best confirmed signals.\n")
    with pytest.raises(AgentError, match="assignments/developer_method_a.md still tells the developer to use 'confirmed signals'"):
        launcher.run_agent(inst, "developer", "disguised", "developer_open.md", variant="a", model=MODEL)
    assert len(prompts) == 1


# ---------- the other places ----------

def test_a_named_signal_starts_a_run_only_if_a_strategy_may_read_it(inst):
    made = MadeUp(inst)
    known = many(made)
    weak, = made.add(signal(made, 0, 1.7, -4.0))
    assert developer(inst, signal_id=weak)                        # as before: the setting is off
    set_config(inst, "research", **ON)
    runs = len(made.ledger.runs())
    with pytest.raises(RunError, match=f"{weak} is unconfirmed .opposite sign., with expected strength"):
        developer(inst, signal_id=weak)
    assert len(made.ledger.runs()) == runs
    rule = made.ledger.read_run(developer(inst))["signal_rule"]["signals"]
    unconfirmed = [sid for sid in known if confirmation.confirmation(made.ledger.read_signal(sid))["status"] != "confirmed"]
    best = max(unconfirmed, key=lambda sid: rule[sid]["strength"])
    assert rule[best]["strength"] >= 0.25 and developer(inst, signal_id=best)


def test_a_named_signal_from_after_the_cap_is_refused_for_that_alone(inst):
    """Whatever its held-back block holds. A block without measurements names no last day."""
    made = MadeUp(inst)
    set_config(inst, "research", **ON)
    beyond = made.add(signal(made, 0, 3.0, 3.0, seen_through=CAP + 1, last_day=CAP + 9), signal(made, 0, 3.0, -4.0, seen_through=CAP + 1, last_day=CAP + 9),
                      made.signal(0, seen_through=CAP + 1, unseen={"unavailable": "the code did not run"}), made.signal(0, seen_through=CAP + 1))
    said = set()
    for sid in beyond:
        with pytest.raises(RunError) as refused:
            developer(inst, signal_id=sid)
        said.add(str(refused.value).replace(sid, "it"))
    assert len(said) == 1 and confirmation.LATER_CAP in said.pop()
    known, = made.add(made.signal(0, unseen={"unavailable": "the code did not run"}))
    with pytest.raises(RunError, match="measurement unavailable"):
        developer(inst, signal_id=known)


def by_strength(made, *signals) -> dict:
    """A submitted strategy that reads these, each confirmed and strong enough when it was submitted."""
    mine = {"strength": 0.5, "range_90": [0.1, 0.9], "confirmation": {"status": "confirmed", "reason": None}}
    sid, = made.add(made.strategy(1, signals=signals, signal_rule={"rule": "strength", "least_strength": 0.25, "signals": dict.fromkeys(signals, mine)}))
    return made.ledger.read_strategy(sid)


def test_the_owners_page_judges_today_by_what_a_session_of_today_could_know(inst):
    made = MadeUp(inst)
    sid, = made.add(signal(made, 0, 3.0, 3.0, last_day=CAP + 9))
    spec = by_strength(made, sid)
    _, text = since_submitted(inst, made.ledger, spec, CAP)
    assert f"Now: unconfirmed ({confirmation.LATER_CAP}), no expected strength. By that rule it could not be read today." in text
    _, text = since_submitted(inst, made.ledger, spec, CAP + 9)
    assert "Now: confirmed, expected strength" in text and "could not be read today" not in text


def test_a_signal_that_is_gone_does_not_stop_the_trace(inst):
    made = MadeUp(inst)
    gone, sid = made.add(signal(made, 0, 3.0, 3.0), signal(made, 1, 3.0, 3.0))
    ident = by_strength(made, gone, sid)["strategy_id"]
    with made.ledger._writing("made up"):
        shutil.rmtree(made.ledger.path / f"signals/{gone}")
    assert trace(inst, None, ident, None) == 1
    page = (inst.reports_dir / f"traces/{ident}.md").read_text()
    assert f"- `{gone}`: its card could not be read." in page and f"- `{sid}` when submitted: confirmed" in page
    assert f"Signal {gone} exists" in page and "The trial count" in page


def test_the_evaluation_accepts_what_the_strategys_own_rule_allowed_and_nothing_else(inst):
    made = MadeUp(inst)
    faded, held = made.add(made.confirmed(0, held=False), made.confirmed(1))
    ledger, settings = made.ledger, research_settings(inst)
    spec = {"signals": [faded, held], "seen_through": CAP}
    assert list(unconfirmed_signals(ledger, spec, settings)) == [faded]
    assert list(unconfirmed_signals(ledger, spec, {**settings, **ON, "least_strength": 0.0})) == [faded]     # not in its own rule
    status = {sid: confirmation.confirmation(ledger.read_signal(sid)) for sid in (faded, held)}

    def kept(strength):
        return confirmation.kept_rule({"rule": "strength", "least_strength": 0.25, "signals": {
            faded: {"strength": strength, "range_90": [0, 1]}, "sig-0099": {"strength": 1, "range_90": [0, 1]}}}, status)

    assert set(kept(0.3)["signals"]) == {faded, held}
    assert unconfirmed_signals(ledger, {**spec, "signal_rule": kept(0.3)}, settings) == {}
    assert list(unconfirmed_signals(ledger, {**spec, "signal_rule": kept(0.2)}, settings)) == [faded]
    # a signal that loses its confirmation later does not undo the strategy
    rewrite(made, held, lambda card: card["unseen"]["measurements"].update(rank_correlation_range_90=[-0.1, 0.2]))
    assert unconfirmed_signals(ledger, {**spec, "signal_rule": kept(0.3)}, settings) == {}


def test_a_benchmark_set_up_can_switch_it(inst, tmp_path):
    other = type(inst)(shutil.copytree(inst.path, tmp_path / "other", symlinks=True))
    apply_setup(other, Setup("by strength", None, research={**ON, "least_strength": 0.4}))
    assert "strategy_signals" not in research_settings(inst)
    assert {k: research_settings(other)[k] for k in ("strategy_signals", "least_strength")} == {**ON, "least_strength": 0.4}


def test_the_five_minute_track_follows_the_same_rule(research_instance):
    inst = research_instance
    blocks = dict(discovery_start="2024-01-02", signal_test_start="2024-01-10", strategy_test_start="2024-01-19")
    write_market(inst, *make_market({"A": Fund()}, date(2024, 1, 2), date(2024, 1, 18), 12), blocks=blocks)
    made = MadeUp(inst, "intraday", early="2024-01-09", late="2024-01-18")
    close = {"kind": "forward_return", "symbol": "A", "window": "to_close"}
    held, faded, weak, late = made.add(signal(made, 0, 3.0, 3.0, outcome=close), signal(made, 0, 4.4, 1.5, outcome=close),
                                       signal(made, 0, 1.7, -4.0, outcome=close), signal(made, 0, 4.4, 5.0, outcome=close, last_day="2024-01-19"))
    with asking(inst) as ask:
        assert ids(ask("developer", "intraday")) == [held]
    set_config(inst, "research", **ON)
    with asking(inst) as ask:
        listed = ask("developer", "intraday", order="strength")
        assert ids(listed) == [faded, held] and listed["counts"]["signals"] == 2 and "confirmed" not in listed["rule"]
        record = made.ledger.read_run(ask("developer", "intraday", whole=True)["run"])
        rule = record["signal_rule"]["signals"]
        assert late not in rule and rule[weak]["strength"] < 0.25 <= rule[faded]["strength"]
        assert ledger_rows(listed)[faded]["strength"] == rule[faded]["strength"]
        assert ask("developer", "intraday", whole=True, id=weak)["status"] == "rejected"
        view = tools.list_universe(inst, record["id"])["result"]
        assert view["research"]["signals_a_strategy_may_read"].startswith("only signals that are confirmed or have an expected strength")
        assert "confirmed signal" not in json.dumps(view)
