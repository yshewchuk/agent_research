"""The texts an agent is given (role instructions, assignments, tool descriptions) and the
agent settings an instance starts with. These texts are public, and an agent must be able to
read them without learning what it is being tested on."""
import re

import pytest

from engine.agents import AgentError, agent_tool_names
from engine.agents.settings import AgentsConfig, Budget, load_agents_config, load_budget, model_for
from engine.agents.toolserver import TOOL_SPECS
from engine.config import ConfigError, Instance
from engine.instance import TEMPLATES, init_instance
from tests.stores import set_config

# what would tell an agent which test it is in, or what the answer is
GIVEAWAYS = re.compile(r"\b(gold|silver|calibration|control|controls|noise|planted|known answer|mean.reversion|"
                       r"SPY|QQQ|IWM|EEM|EFA|HYG|LQD|TLT|XLF|GDX|GLD|SLV|BIL|VXX|TBF)\b", re.IGNORECASE)
TEXTS = sorted((TEMPLATES / "roles").glob("*.md")) + sorted((TEMPLATES / "assignments").glob("*.md"))


def test_the_texts_exist():
    assert [f.name for f in TEXTS] == ["developer.md", "developer_intraday.md", "evaluator.md",
                                       "finder.md", "finder_intraday.md", "session_reviewer.md", "session_sorter.md",
                                       "developer_intraday_open.md", "developer_one.md", "developer_open.md",
                                       "evaluator_one.md", "evaluator_open.md", "finder_adds.md", "finder_events.md",
                                       "finder_implied_volatility.md", "finder_intraday_method_a.md",
                                       "finder_intraday_method_b.md", "finder_intraday_method_c.md",
                                       "finder_intraday_open.md", "finder_intraday_published_ideas.md", "finder_method_a.md",
                                       "finder_method_b.md", "finder_method_c.md", "finder_open.md", "finder_published_ideas.md",
                                       "finder_rates.md", "finder_returns.md"]


# the session reviewer does no research and is told what the markets are; no other agent gets its text
@pytest.mark.parametrize("file", [f for f in TEXTS if f.name != "session_reviewer.md"], ids=lambda f: f.name)
def test_role_and_assignment_texts_give_nothing_away(file):
    text = file.read_text()
    assert GIVEAWAYS.search(text) is None, GIVEAWAYS.search(text)
    # The names a strategy declares are the only capitals allowed.
    if file.name == "developer_intraday.md":
        text = text.replace("DECISIONS", "").replace("FLAT", "")
    assert not re.search(r"\b(?!PARAMS\b|SIGNALS\b)[A-Z]{4,}\b", text), "no capital-letter commands"
    assert "http" not in text and not re.search(r"(^|\s)/\w", text), "no links and no file paths"


@pytest.mark.parametrize("name", sorted(TOOL_SPECS))
def test_tool_descriptions_give_nothing_away(name):
    text = TOOL_SPECS[name]["description"]
    assert GIVEAWAYS.search(text) is None, GIVEAWAYS.search(text)
    assert "/root" not in text and "instance" not in text.lower() and "reports/" not in text


def test_the_role_text_covers_what_a_finder_has_to_know():
    text = (TEMPLATES / "roles" / "finder.md").read_text()
    for name in agent_tool_names("finder"):
        assert f"`{name.split('__')[-1]}`" in text
    for phrase in ("You work alone", "nobody will answer", "counted as a trial", "baseline",
                   "propose what predicts what", "measures it once", "You are not told the result", "sub-periods", "near-copy", "Finding nothing is a valid and useful result", "disguised",
                   "final report", "looked familiar", "someone else's job"):
        assert phrase in text, phrase
    assignment = (TEMPLATES / "assignments" / "finder_open.md").read_text()
    assert "1 to 20 bars" in assignment and "No candidate is given" in assignment


def test_the_role_text_covers_what_a_developer_has_to_know():
    text = (TEMPLATES / "roles" / "developer.md").read_text()
    for name in agent_tool_names("developer"):
        assert f"`{name.split('__')[-1]}`" in text
    for phrase in ("You work alone", "nobody will answer", "counted as a trial", "fixed mix",
                   "Build only on confirmed signals", "only the funds named", "hand it back as an idea",
                   "bars you never see", "three in all",
                   "invested, on average, as much as the strategy", "long only", "whole shares", "orders per week",
                   "walk-forward", "moved a little either way", "Declining is a normal and useful result", "Submitting a strategy spends nothing",
                   "disguised", "final report", "how many backtests", "looked familiar", "data.signal(\"sig-0001\")"):
        assert phrase in text, phrase
    # nothing about how the system is built or how the agent is tested
    for word in ("repository", "sandbox", "evaluator agent", "test the agent", "scor"):
        assert word not in text.lower(), word
    assignment = (TEMPLATES / "assignments" / "developer_open.md").read_text()
    assert "search_ledger" in assignment and "decline" in assignment


def test_the_evaluator_text_covers_evidence_and_fixed_gates():
    text = (TEMPLATES / "roles" / "evaluator.md").read_text()
    for name in agent_tool_names("evaluator"):
        assert f"`{name.split('__')[-1]}`" in text
    for phrase in ("You work alone", "nobody will answer", "frozen strategy", "fixed gates", "holdout",
                   "warm-up", "false rejection", "neighbouring values", "whole lines", "final report",
                   "failure category", "disguised", "looked familiar", "screen its development result",
                   "`unconfirmed_signal`", "`fund_outside_signals`", "`over_declared_risk`", "recorded as a weakness"):
        assert phrase in text
    assert "{strategy_id}" in (TEMPLATES / "assignments" / "evaluator_one.md").read_text()
    assert "nothing_to_evaluate" in (TEMPLATES / "assignments" / "evaluator_open.md").read_text()


def test_the_session_reviewers_text_carries_the_rules_on_what_it_may_propose():
    text = (TEMPLATES / "roles" / "session_reviewer.md").read_text()
    for phrase in ("You have no tools", "changes anything by itself", "part of a long search", "curiosity", "the smallest that could work",
                   "\"No change\" is a full answer", "help on any market", "Never name a pattern, an indicator, a filter, a formula or a kind of planted effect",
                   "how made-up markets are built", "hinting at the answers is worthless", "Never ask agents to count, report or discount",
                   "less persistent or less optimistic", "evidence gate would park", "5. The agent, only when none of these explains it",
                   "how many sessions a cause rests on", "unproven whenever chance could explain it", "word for word"):
        assert phrase in text, phrase


COUNTS = {"finder": "nine", "developer": "nine", "evaluator": "seven"}     # the five-minute texts give no count


@pytest.mark.parametrize("name", ["finder", "finder_intraday", "developer", "developer_intraday", "evaluator"])
def test_every_role_is_invited_to_ask_for_better_tools(name):
    def invitation_of(role):
        return (TEMPLATES / "roles" / f"{role}.md").read_text().split("## Asking for better tools\n")[1].split("## ")[0]

    text, invitation = (TEMPLATES / "roles" / f"{name}.md").read_text(), invitation_of(name)
    assert invitation == invitation_of("finder")
    for phrase in ("`request_tool`", "Be specific", "be ambitious", "in your last minutes", "carry on with what you have",
                   "A request is not a result and does not close the assignment"):
        assert phrase in invitation, phrase
    if name in COUNTS:
        assert f"{COUNTS[name]} tools" in text
        assert {"seven": 7, "eight": 8, "nine": 9}[COUNTS[name]] == len(agent_tool_names(name))


def test_the_example_strategy_in_the_role_text_passes_every_check():
    from engine.sim.declared import read_declarations, undeclared_numbers
    from engine.staticcheck import check_code
    code = re.search(r"```python\n(.*?)```", (TEMPLATES / "roles" / "developer.md").read_text(), re.S).group(1)
    assert read_declarations(code) == ({"threshold": 0.5, "weight": 0.9}, ["sig-0001"])
    assert undeclared_numbers(code) == [] and check_code(code, None) == []


def test_init_gives_an_instance_its_texts_and_agent_settings(tmp_path):
    inst = Instance(init_instance(tmp_path / "cal", "calibration"))
    assert (inst.path / "roles" / "finder.md").read_text() == (TEMPLATES / "roles" / "finder.md").read_text()
    assert sorted(f.name for f in (inst.path / "assignments").iterdir()) == [
        "developer_intraday_open.md", "developer_one.md", "developer_open.md", "evaluator_one.md", "evaluator_open.md",
        "finder_adds.md", "finder_events.md", "finder_implied_volatility.md",
        "finder_intraday_method_a.md", "finder_intraday_method_b.md", "finder_intraday_method_c.md",
        "finder_intraday_open.md", "finder_intraday_published_ideas.md", "finder_method_a.md", "finder_method_b.md", "finder_method_c.md",
        "finder_open.md", "finder_published_ideas.md", "finder_rates.md", "finder_returns.md"]
    assert (inst.path / "roles" / "evaluator.md").read_text() == (TEMPLATES / "roles" / "evaluator.md").read_text()
    with pytest.raises(AgentError, match="models.strategy_evaluator"):
        model_for(inst, "evaluator")
    assert (inst.path / "roles" / "developer.md").read_text() == (TEMPLATES / "roles" / "developer.md").read_text()
    assert (inst.config_dir / "known_answers.example.yaml").is_file()
    assert load_agents_config(inst) == AgentsConfig() and str(AgentsConfig().work_dir) == "/var/tmp/agent-work"
    assert load_budget(inst) == Budget(max_tool_calls=400, max_trials=300, max_turns=150, max_minutes=90.0, max_usd=None)
    with pytest.raises(AgentError, match=r"set models.signal_finder in .*budgets.yaml or pass --model"):
        model_for(inst, "finder")
    assert model_for(inst, "finder", "some-model") == "some-model"
    with pytest.raises(AgentError, match=r"set models.strategy_developer in .*budgets.yaml or pass --model"):
        model_for(inst, "developer")
    research = Instance(init_instance(tmp_path / "res", "research"))
    assert not (research.config_dir / "known_answers.example.yaml").exists() and (research.path / "roles").is_dir()


def test_an_instance_made_before_these_settings_existed_gets_the_defaults(tmp_path):
    inst = Instance(init_instance(tmp_path / "old", "research"))
    (inst.config_dir / "agents.yaml").unlink()
    (inst.config_dir / "budgets.yaml").write_text("per_run:\n  max_tool_calls: 40\nmodels:\n  signal_finder: m\n")
    assert load_agents_config(inst) == AgentsConfig()
    assert load_budget(inst) == Budget(max_tool_calls=40)
    assert model_for(inst, "finder") == "m"


@pytest.mark.parametrize("name, values, message", [
    ("agents", {"auth": "password"}, "auth must be one of"),
    ("agents", {"work_dir": "relative/folder"}, "work_dir must be an absolute path"),
    ("agents", {"parallel": 0}, "parallel must be a number of at least 1"),
    ("budgets", {"per_run": {"max_trials": 0}}, "max_trials must be a number of at least 1"),
    ("budgets", {"per_run": {"max_minutes": "long"}}, "max_minutes must be a number"),
    ("budgets", {"per_run": ["not", "a", "mapping"]}, "must hold a mapping"),
])
def test_bad_agent_settings_are_refused(tmp_path, name, values, message):
    inst = Instance(init_instance(tmp_path / "inst", "research"))
    set_config(inst, name, **values)
    with pytest.raises(ConfigError, match=message):
        load_agents_config(inst) if name == "agents" else load_budget(inst)


def test_the_developer_is_told_what_the_outlook_means_and_what_to_do_with_it():
    text = (TEMPLATES / "roles" / "developer.md").read_text()
    for phrase in ("ends with an outlook", "The screen is a fixed level", "no count of trials enters it",
                   "evidence share", "Do not submit it", "A fault keeps a strategy out", "but the strategy is kept",
                   "followed on paper", "worth one of the family's tests", "does not replace the walk-forward test",
                   "checks the strategy's parameters, not the signal", "passes the screen in the outlook",
                   "carry different information can be combined", "signals that say the same thing add little",
                   "act on a signal's negative predictions", "Sizing positions down when volatility is high",
                   "Holding for about the horizon the signal predicts", "Keeping the best one because it is the best does not",
                   "The best of fifty looks good even when nothing is there",
                   "may be submitted even when the outlook says the holdout is unlikely to show it"):
        assert phrase in text, phrase
    assert "worth a test" not in text       # it would tell a developer to hold back a sound, modest strategy
    for retired in ("trial-adjusted", "discount", "raises the bar"):
        assert retired not in text and retired not in (TEMPLATES / "roles" / "finder.md").read_text(), retired
    for untrue in ("parked", "insufficient evidence", "will reject the strategy"):          # a weakness keeps nothing out
        assert untrue not in text and untrue not in (TEMPLATES / "roles" / "evaluator.md").read_text(), untrue
    description = TOOL_SPECS["run_research_backtest"]["description"]
    for phrase in ("`outlook`", "`edge`", "`screen`", "`evidence`", "`family_tests`", "`expected_result`",
                   "counts no trial"):
        assert phrase in description, phrase
    assert "trial_adjustment" not in description
