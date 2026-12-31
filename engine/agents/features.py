"""Developer features that a share of the sessions has: the draw as a session starts, each feature by itself.

`developer_features` in config/agents.yaml names the features (FEATURES in settings.py) and the share of the developer
sessions with each. Every one is a line of config/research.yaml, and what a session drew takes the place of that line in the
settings its run keeps (engine/runs.py). So its texts, tools and replies are those of a run started with that line in the
file. A feature that is not named stays as the file says. Only `research agent run` on the owner's own store draws: trials,
benchmarks and made-up markets go by their files alone. What was drawn is in the run record, the summary and the strategies
handed in, under `features`. It is for the owner: no tool shows it, and the session is not told.
"""
from __future__ import annotations

from collections import Counter

import yaml

from ..config import ConfigError, Instance
from ..intraday import TRACK
from ..ledger import Ledger
from ..sources import real_store
from . import AgentError
from .drawn import by_share
from .settings import FEATURES, load_agents_config

DAILY_ONLY = ("backtest_time_shift",)          # not offered on five-minute bars, so it is not drawn there


def _shares(inst: Instance, role: str, store: str) -> dict[str, float]:
    shares = load_agents_config(inst).developer_features if role == "developer" else {}
    if not shares or not real_store(inst, store):
        return {}
    return {name: share for name, share in shares.items() if store != TRACK or name not in DAILY_ONLY}


def _on_a_page(inst: Instance, store: str) -> dict[str, float]:
    """`_shares` for an owner's page. A mistake in agents.yaml is left for the start of a session to report. The page cannot
    tell the shares until then, so it goes by what a session has that draws none of the features."""
    try:
        return _shares(inst, "developer", store)
    except (AgentError, ConfigError, ValueError, yaml.YAMLError):
        return dict.fromkeys(FEATURES, 0.0) if real_store(inst, store) else {}


def choose(inst: Instance, role: str, store: str) -> dict | None:
    """What the records of the session about to start say of it: {feature: {"setting": its line in research.yaml, "chosen",
    "share"}}. None, and they say nothing, where nothing is drawn."""
    return {name: by_share("setting", share, FEATURES[name]) for name, share in _shares(inst, role, store).items()} or None


def for_every_session(inst: Instance, store: str) -> dict:
    """The features as each developer session on the store has them at the least, whatever it draws."""
    return {name: {"setting": FEATURES[name][share < 1]} for name, share in _on_a_page(inst, store).items()}


def may_draw_strength(inst: Instance, store: str) -> bool:
    """Whether some developer sessions on the store choose signals by strength, and others do not."""
    return 0 < _on_a_page(inst, store).get("strategy_signals", 0) < 1


def had(features: dict) -> dict[str, bool]:
    """{feature: whether the session has it}, of what its record says."""
    return {name: about["setting"] == FEATURES[name][0] for name, about in features.items()}


def counts(inst: Instance) -> str | None:
    """How many developer sessions drew each feature, on one line, or None before the first."""
    found = Counter((name, has) for run in Ledger(inst.ledger_dir).runs() if (about := run.get("features"))
                    for name, has in had(about).items() if 0 < about[name]["share"] < 1)
    if not found:
        return None
    return "Developer sessions that drew other features (docs/simulator.md): " + "; ".join(
        f"{name} {found[name, True]} with, {found[name, False]} without" for name in FEATURES if found[name, True] + found[name, False])
