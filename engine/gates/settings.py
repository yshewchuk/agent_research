"""The evaluator's thresholds: defaults from templates/config/evaluation.yaml, with overrides."""
from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from functools import lru_cache

import yaml

from engine.instance import TEMPLATES


# Keys of evaluation.yaml that the wiring (engine/evaluation.py) reads, not the gates.
NOT_THRESHOLDS = ("holdout_last_day", "agent_may_release_holdout")
# The section with the five-minute track's own settings, under the names of the daily ones. A bar there is a
# session. What it does not hold (the yearly count, the audit's tolerance, the tests a family gets) is shared.
SESSIONS = "intraday"
# Settings that no longer exist. An instance made before they were retired still has them in its
# evaluation.yaml; they are ignored, so it keeps starting. `trials` held the alpha of the trial
# adjustment, which the screen replaced.
RETIRED = ("trials",)
# Settings that map names the owner chooses to values. One that is given replaces the template's whole.
NAME_MAPS = ("steady_growth.plain_mix", "maximum_risk.terrible_day", "maximum_risk.kind_of_fund")


@lru_cache(maxsize=1)
def _defaults() -> dict:
    settings = yaml.safe_load((TEMPLATES / "config" / "evaluation.yaml").read_text())
    for key in NOT_THRESHOLDS:
        settings.pop(key, None)
        settings[SESSIONS].pop(key, None)
    return settings


def default_settings() -> dict:
    return copy.deepcopy(_defaults())


def resolve_settings(overrides: Mapping | None = None) -> dict:
    """The defaults with any overrides applied. An unknown key is an error, not a silent default;
    a retired one (RETIRED) is ignored. A setting left out takes the template's value."""
    def merge(base, extra, path):
        for key, value in extra.items():
            if key not in base:
                raise ValueError(f"unknown evaluation setting {path + str(key)!r}")
            if path + str(key) in NAME_MAPS:
                if not isinstance(value, Mapping):
                    raise ValueError(f"evaluation setting {path + str(key)!r} must be a mapping")
                base[key] = dict(value)
            elif isinstance(base[key], dict):
                if not isinstance(value, Mapping):
                    raise ValueError(f"evaluation setting {path + str(key)!r} must be a mapping")
                merge(base[key], value, f"{path}{key}.")
            else:
                base[key] = copy.deepcopy(value)

    settings = default_settings()
    merge(settings, {k: v for k, v in (overrides or {}).items() if k not in RETIRED}, "")
    _check(settings)
    return settings


def for_sessions(settings: Mapping) -> dict:
    """Resolved settings as the gates use them for a five-minute strategy: its own section in place of the
    daily one."""
    return {**{k: v for k, v in settings.items() if k != SESSIONS}, **settings[SESSIONS]}


def in_store(settings: Mapping, names: Mapping[str, str]) -> dict:
    """The settings with every fund named as the store names it (`names`: configured fund -> the store's name).
    A fund the store does not hold is left out. A plain mix that needs one is left empty, so that a
    claim compared with it is refused and never judged against part of a mix."""
    steady, risk = settings["steady_growth"], settings["maximum_risk"]
    plain = {k: v for k, v in steady["plain_mix"].items() if v > 0}
    return {**settings,
            "steady_growth": {**steady, "plain_mix": {names[k]: v for k, v in plain.items()} if set(plain) <= set(names) else {}},
            "maximum_risk": {**risk, "kind_of_fund": {names[k]: v for k, v in risk["kind_of_fund"].items() if k in names}}}


def _check(s: dict) -> None:
    def fraction(value, name, low=0.0, high=1.0):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
            raise ValueError(f"evaluation setting {name} must be a number in [{low}, {high}]")

    def count(value, name, low=1):
        if type(value) is not int or value < low:
            raise ValueError(f"evaluation setting {name} must be a whole number of at least {low}")

    def gates(s, at=""):
        """What each track has settings of its own for."""
        count(s["edge"]["min_block_bars"], f"{at}edge.min_block_bars")
        low, high = s["edge"]["holding_period_bars"]
        if not 1 <= low <= high:
            raise ValueError(f"evaluation setting {at}edge.holding_period_bars must be [low, high] with 1 <= low <= high")
        st = s["stress"]
        if not st["cost_multiples"] or st["cost_pass_multiple"] not in st["cost_multiples"]:
            raise ValueError(f"evaluation setting {at}stress.cost_pass_multiple must be one of {at}stress.cost_multiples")
        fraction(st["missed_order_probability"], f"{at}stress.missed_order_probability")
        count(st["missed_order_seeds"], f"{at}stress.missed_order_seeds")
        fraction(st["missed_order_pass_share"], f"{at}stress.missed_order_pass_share")
        count(st["resampling_samples"], f"{at}stress.resampling_samples")
        if not set(st["nearby_positive_steps"]) <= set(st["nearby_steps"]):
            raise ValueError(f"evaluation setting {at}stress.nearby_positive_steps must be among {at}stress.nearby_steps")
        for step in st["nearby_steps"]:
            fraction(step, f"{at}stress.nearby_steps", 0.0, 0.99)
        fraction(st["nearby_median_share"], f"{at}stress.nearby_median_share", 0.0, 10.0)
        screen = s["screen"]["min_t"]
        if isinstance(screen, bool) or not isinstance(screen, (int, float)) or not math.isfinite(screen):
            raise ValueError(f"evaluation setting {at}screen.min_t must be a number")
        ev = s["evidence"]
        fraction(ev["alpha_holdout"], f"{at}evidence.alpha_holdout", 1e-12, 0.5)
        fraction(ev["edge_share"], f"{at}evidence.edge_share")
        fraction(ev["threshold"], f"{at}evidence.threshold")
        count(ev["min_position_changes"], f"{at}evidence.min_position_changes", 0)
        count(ev["samples"], f"{at}evidence.samples")
        count(ev["max_holdout_bars"], f"{at}evidence.max_holdout_bars", 2)

    count(s["bars_per_year"], "bars_per_year")
    count(s["edge"]["fixed_mix_every_bars"], "edge.fixed_mix_every_bars")
    fraction(s["audit"]["tolerance"], "audit.tolerance")
    gates(s)
    count(s["stress"]["fill_delay_bars"], "stress.fill_delay_bars")
    gates(s[SESSIONS], f"{SESSIONS}.")
    delays = s[SESSIONS]["stress"]["fill_delay_bars"]
    if not isinstance(delays, list) or not delays:
        raise ValueError(f"evaluation setting {SESSIONS}.stress.fill_delay_bars must be a list of whole numbers")
    for delay in delays:
        count(delay, f"{SESSIONS}.stress.fill_delay_bars")
    count(s["holdout"]["max_tests_per_family"], "holdout.max_tests_per_family")
    risk = s["lower_risk"]
    fraction(risk["min_reduction"], "lower_risk.min_reduction", 0.0, 0.99)
    fraction(risk["min_t"], "lower_risk.min_t", 0.0, 100.0)
    fraction(risk["return_weight"], "lower_risk.return_weight", 0.1, 100.0)
    fraction(risk["return_slack_errors"], "lower_risk.return_slack_errors", 0.0, 3.0)
    fraction(risk["max_return_slack"], "lower_risk.max_return_slack")
    fraction(risk["max_behind_holding_less"], "lower_risk.max_behind_holding_less")
    fraction(risk["reduction_share"], "lower_risk.reduction_share")
    count(risk["min_block_bars"], "lower_risk.min_block_bars")
    steady = s["steady_growth"]
    plain = steady["plain_mix"]
    for fund, weight in plain.items():
        fraction(weight, f"steady_growth.plain_mix.{fund}")
    if sum(plain.values()) > 1 + 1e-9 or (plain and not any(plain.values())):
        raise ValueError("evaluation setting steady_growth.plain_mix must hold weights that add up to more than 0 and at most 1")
    fraction(steady["min_share"], "steady_growth.min_share")
    fraction(steady["min_gain"], "steady_growth.min_gain", 0.0, 100.0)
    fraction(steady["min_t"], "steady_growth.min_t", 0.0, 100.0)
    count(steady["min_block_bars"], "steady_growth.min_block_bars")
    count(steady["samples"], "steady_growth.samples", 100)
    fraction(steady["carried_share"], "steady_growth.carried_share")
    fall = s["falling_markets"]
    fraction(fall["min_fall"], "falling_markets.min_fall", 0.01, 0.9)
    fraction(fall["rise_to_end"], "falling_markets.rise_to_end", 0.01, 100.0)
    count(fall["min_declines"], "falling_markets.min_declines", 2)
    count(fall["min_declines_in_test"], "falling_markets.min_declines_in_test", 2)
    for name in ("min_share", "min_edge_share", "carried_share"):
        fraction(fall[name], f"falling_markets.{name}")
    fraction(fall["max_given_back"], "falling_markets.max_given_back", 0.0, 100.0)
    fraction(fall["min_t"], "falling_markets.min_t", 0.0, 100.0)
    count(fall["min_block_bars"], "falling_markets.min_block_bars")
    risk = s["maximum_risk"]
    for kind, loss in risk["terrible_day"].items():
        fraction(loss, f"maximum_risk.terrible_day.{kind}")
    fraction(risk["otherwise"], "maximum_risk.otherwise")
    for fund, kind in risk["kind_of_fund"].items():
        if kind not in risk["terrible_day"]:
            raise ValueError(f"evaluation setting maximum_risk.kind_of_fund.{fund} must be one of the kinds under "
                             f"maximum_risk.terrible_day, not {kind!r}")
