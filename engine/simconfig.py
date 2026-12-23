"""The account a developer's strategies are simulated in, from the instance's configuration.

    config/costs.yaml        commissions, spreads (one figure, and optionally one per fund),
                             slippage, the fund whose daily total return is the interest on idle
                             cash (`cash_rate_source`), and `cash_rate_flat_annual`, the yearly rate
                             used when that fund is not in the store
    config/constraints.yaml  the account rules, and `starting_cash`
    config/universe.yaml     which funds may be traded, `benchmark_fund`, and `inverse_of`
                             ({inverse fund: the fund it is the inverse of}; optional, {} when
                             absent; a pair whose inverse fund is not tradeable or whose fund is
                             not in the universe is left out), the inverse funds a strategy may
                             hold beside the funds its signals name (engine/sim/funds.py)

Fund names in configuration are the instance's real tickers. A disguised or noise store uses
made-up names, so every name is translated through the instance's private mapping before it
meets the store (`engine.tools.universe.store_names`), and only the made-up names ever reach a
tool reply.

`simulator_settings` reads and checks all of it once, when a developer's run starts, and the
run keeps what it read in its record: editing the files later changes nothing for an open run.
An instance made before these keys existed is told which ones to add.
"""
from __future__ import annotations

import math
from numbers import Real

from .config import ConfigError, Instance
from .sim.accounting import DEFAULT_OPEN_SPREAD_BARS, DEFAULT_OPEN_SPREAD_MULTIPLIER, load_costs

COST_KEYS = ("commission_per_order", "commission_per_share", "spread_bps", "slippage_bps")
NEW_KEYS = {
    ("costs", "cash_rate_flat_annual"): "the yearly interest rate on idle cash used when the cash_rate_source fund "
                                        "is not in the store, e.g. `cash_rate_flat_annual: 0.0`",
    ("constraints", "starting_cash"): "the account's starting cash for simulations, e.g. `starting_cash: 100000`",
    ("universe", "benchmark_fund"): "the fund the benchmarks hold, one of the tradeable funds, e.g. `benchmark_fund: SPY`",
}


def _number(value) -> bool:
    """A finite number that fits a float (a very long integer does not)."""
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _checked_costs(costs: dict, funds: list[str]) -> tuple[dict, list[str]]:
    """The trading costs of config/costs.yaml with every key filled in, and what is wrong with them."""
    problems = []
    for key in COST_KEYS:
        if key in costs and costs[key] is not None and not (_number(costs[key]) and costs[key] >= 0):
            problems.append(f"config/costs.yaml: {key} must be a finite number of 0 or more")
    open_bars = costs.get("open_spread_bars", DEFAULT_OPEN_SPREAD_BARS)
    if open_bars is None:
        open_bars = DEFAULT_OPEN_SPREAD_BARS
    if isinstance(open_bars, bool) or not isinstance(open_bars, int) or open_bars < 0:
        problems.append("config/costs.yaml: open_spread_bars must be a whole number of 0 or more")
    open_mult = costs.get("open_spread_multiplier", DEFAULT_OPEN_SPREAD_MULTIPLIER)
    if open_mult is None:
        open_mult = DEFAULT_OPEN_SPREAD_MULTIPLIER
    if not _number(open_mult) or open_mult < 1:
        problems.append("config/costs.yaml: open_spread_multiplier must be a finite number of 1 or more")
    by_fund = costs.get("spread_bps_by_fund") or {}
    if (not isinstance(by_fund, dict) or not all(isinstance(k, str) for k in by_fund)
            or not all(_number(v) and v >= 0 for v in by_fund.values())):
        problems.append("config/costs.yaml: spread_bps_by_fund must map fund names to half-spreads, each a finite "
                        "number of 0 or more")
        by_fund = {}
    if not problems:
        try:
            load_costs(costs, funds)
        except (ValueError, OverflowError) as e:
            problems.append(f"config/costs.yaml: {e}")
    if problems:
        return {}, problems
    return {**{k: float(costs.get(k, 0) or 0) for k in COST_KEYS},
            "spread_bps_by_fund": {k: float(v) for k, v in by_fund.items()},
            "open_spread_bars": int(open_bars), "open_spread_multiplier": float(open_mult)}, []


def trading_costs(inst: Instance) -> dict | None:
    """The costs a finder's run shows beside the size of a move, or None for an instance without
    config/costs.yaml. Raises ConfigError naming what is wrong with the file."""
    if not (inst.config_dir / "costs.yaml").is_file():
        return None
    checked, problems = _checked_costs(inst.load_config("costs"), list(inst.all_tickers))
    if problems:
        raise ConfigError("; ".join(problems))
    return checked


def simulator_settings(inst: Instance) -> dict:
    """The checked settings, with fund names as in the configuration. Raises ConfigError naming
    every problem, including each key an older instance lacks."""
    files = {name: inst.load_config(name) for name in ("costs", "constraints", "universe")}
    missing = [f"config/{name}.yaml: add {key}: {what}" for (name, key), what in NEW_KEYS.items()
               if files[name].get(key) is None]
    if missing:
        raise ConfigError("this instance was made before strategies could be simulated, or its configuration is "
                          "incomplete; " + "; ".join(missing) + " (see the repository's templates/config)")
    costs, constraints = files["costs"], files["constraints"]
    tradeable = inst.universe["tradeable"]
    checked, problems = _checked_costs(costs, list(tradeable))
    source = costs.get("cash_rate_source")
    if source is not None and not isinstance(source, str):
        problems.append("config/costs.yaml: cash_rate_source must be a fund name")
    flat = costs.get("cash_rate_flat_annual")
    if not _number(flat) or flat <= -1:
        problems.append("config/costs.yaml: cash_rate_flat_annual must be a number above -1 (0.03 is 3% a year)")
    cash = constraints.get("starting_cash")
    if not _number(cash) or cash <= 0:
        problems.append("config/constraints.yaml: starting_cash must be a positive number")
    limit = constraints.get("max_orders_per_week")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        problems.append("config/constraints.yaml: max_orders_per_week must be a whole number of 0 or more")
    for key, required in (("long_only", True), ("allow_shorting", False), ("allow_margin", False)):
        if constraints.get(key, required) is not required:
            problems.append(f"config/constraints.yaml: the simulator supports only {key}: {str(required).lower()}")
    benchmark = files["universe"].get("benchmark_fund")
    if benchmark not in tradeable:
        problems.append("config/universe.yaml: benchmark_fund must be one of the tradeable funds")
    inverse_of = files["universe"].get("inverse_of")
    if inverse_of is None:
        inverse_of = {}                               # absent, or written with no value
    known = set(tradeable) | set(inst.universe["non_traded"])
    if (not isinstance(inverse_of, dict)
            or not all(isinstance(k, str) and isinstance(v, str) and k != v for k, v in inverse_of.items())):
        problems.append("config/universe.yaml: inverse_of must map an inverse fund to the fund it is the inverse of, "
                        "such as {SH: SPY}")
        inverse_of = {}
    # a pair whose inverse fund is not tradeable, or whose fund is not in the universe, has no
    # effect and is left out, so a universe cut down to a few funds can keep the template's mapping
    inverse_of = {k: v for k, v in inverse_of.items() if k in tradeable and v in known}
    if problems:
        raise ConfigError("; ".join(problems))
    return {
        "costs": checked,
        "cash_rate_source": source,
        "cash_rate_flat_annual": float(flat),
        "constraints": {"max_orders_per_week": limit, "long_only": True, "allow_shorting": False,
                        "allow_margin": False},
        "starting_cash": float(cash),
        "benchmark_fund": benchmark,
        "tradeable": list(tradeable),
        "inverse_of": dict(inverse_of),
    }
