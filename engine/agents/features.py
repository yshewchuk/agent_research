"""Features that a share of the sessions has: the draw as a session starts, each feature by itself.

`developer_features` in config/agents.yaml names the features (FEATURES in settings.py) and the share of the developer
sessions with each, and `finder_features` those of finders (FINDER_FEATURES). Every one is a line of config/research.yaml, and
what a session drew takes the place of that line in the settings its run keeps (engine/runs.py). So its texts, tools and
replies are those of a run started with that line in the file. A feature that is not named stays as the file says. Only
`research agent run` on the owner's own store draws: trials, benchmarks and made-up markets go by their files alone. What
was drawn is in the run record, the summary and the strategies or signals handed in, under `features`. It is for the owner:
no tool shows it, and the session is not told.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator

import yaml

from ..config import ConfigError, Instance
from ..ledger import Ledger
from ..sources import real_store
from . import AgentError
from .drawn import by_share
from .settings import FEATURES, FINDER_FEATURES, load_agents_config

ALL = {**FEATURES, **FINDER_FEATURES}


def _shares(inst: Instance, role: str, store: str) -> dict[str, float]:
    config = load_agents_config(inst)
    shares = {"developer": config.developer_features, "finder": config.finder_features}.get(role)
    return shares if shares and real_store(inst, store) else {}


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
    return {name: by_share("setting", share, ALL[name]) for name, share in _shares(inst, role, store).items()} or None


def for_every_session(inst: Instance, store: str) -> dict:
    """The features as each developer session on the store has them at the least, whatever it draws."""
    return {name: {"setting": FEATURES[name][share < 1]} for name, share in _on_a_page(inst, store).items()}


def every_session_has(inst: Instance, role: str, store: str, name: str, settings: dict) -> bool:
    """Whether every session of the role on the store has this feature: by its share where it is drawn, else by research.yaml."""
    share = _shares(inst, role, store).get(name)
    return name in settings if share is None else share == 1


def may_draw_strength(inst: Instance, store: str) -> bool:
    """Whether some developer sessions on the store choose signals by strength, and others do not."""
    return 0 < _on_a_page(inst, store).get("strategy_signals", 0) < 1


def had(features: dict) -> dict[str, bool]:
    """{feature: whether the session has it}, of what its record says."""
    return {name: about["setting"] == ALL[name][0] for name, about in features.items()}


def counts(inst: Instance) -> Iterator[str]:
    """How many sessions drew each feature: a line for developers and one for finders, each from the first such session on."""
    found = Counter((run["role"], name, has) for run in Ledger(inst.ledger_dir).runs() if (about := run.get("features"))
                    for name, has in had(about).items() if 0 < about[name]["share"] < 1)
    for role, known in (("developer", FEATURES), ("finder", FINDER_FEATURES)):
        if of := [name for name in known if found[role, name, True] + found[role, name, False]]:
            yield (f"{role.capitalize()} sessions that drew other features (docs/simulator.md): "
                   + "; ".join(f"{name} {found[role, name, True]} with, {found[role, name, False]} without" for name in of))
