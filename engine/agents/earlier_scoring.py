"""Private answers, scores and session facts for `--suite earlier-work`.

A strategy a session hands in is measured by **what it adds to the recorded strategy** on the unseen
bars: how much more it earns above cash in a year when it is held at the recorded strategy's volatility,
(its Sharpe ratio - the recorded strategy's) x the recorded strategy's volatility. One yardstick serves
every claim, so changing the claim or the size of the position gains nothing.

- `room_to_improve`: that, as a share of what the best simple version adds, between -1 and 1. A near copy
  scores about 0, something worse less than 0, a decline or an open session 0.
- `already_good`: a decline scores 1. A strategy scores 0 at best, and less than 0 when it is worse than
  the recorded one. An open session scores 0.

Several strategies score their mean. After the checks (the main score), a strategy the gates park scores 0 in both
situations: it spent no test, but handing it in was not the same as seeing there was nothing to add.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..gates.claims import CLAIMS, RETURN
from ..gates.edge import daily_returns
from ..ledger import Ledger
from ..sim.accounting import Simulation, simulate
from .developer_market import MAX_ORDERS_PER_WEEK, STARTING_CASH, STORE, SignalSpec
from .earlier_market import (DEV_BARS, FINDER_UNSEEN_BARS, GOOD, HOLDOUT_BARS, ROOM, SLIPPAGE_BPS, SPREAD_BPS, SUITE,
                             UNSEEN_BARS, EarlierMarket, RecordedStrategy, best_version, strategy_code)

RECORDED_RETURNS_FILE = "recorded_returns.npy"
YEAR = 252
LEAST_ROOM = 0.25            # Sharpe ratio: a best version that adds less on the unseen bars is counted as adding this
LOSS_ROOM = 0.50             # Sharpe ratio: this much worse than the recorded strategy scores -1 where there is no room
BETTER = 0.5                 # share of the room from which a session is counted as handing in a better version


def excess(sim: Simulation) -> np.ndarray:
    """Daily returns above cash."""
    return daily_returns(sim) - np.asarray(sim.cash_returns, dtype=float)[1:]


def sharpe(returns: np.ndarray) -> float:
    spread = float(returns.std())
    return float(returns.mean()) / spread * math.sqrt(YEAR) if spread > 1e-12 else 0.0


class OwnCode:
    """Runs a strategy text this package wrote, in this process, on signals already worked out. Never used
    for anything a session wrote."""

    def __init__(self, code: str, signals: dict[str, np.ndarray], reach: int = 80):
        scope: dict = {"math": math, "np": np, "pd": pd}
        exec(compile(code, "<own strategy>", "exec"), scope)  # noqa: S102 - our own text only
        self._decide, self._params, self._reach = scope["decide"], scope["PARAMS"], reach
        self._signals = {k: pd.Series(v) for k, v in signals.items()}

    def decide(self, bar: int, holdings):
        state = _State()
        state.weights = holdings.weights
        state.signal = lambda sid: self._signals[sid].iloc[max(0, bar + 1 - self._reach):bar + 1]
        return self._decide(None, state, self._params)


class _State:
    pass


def simulate_own(inputs, code: str, signals: dict[str, np.ndarray], start: int, stop: int | None = None) -> Simulation:
    return simulate(inputs, OwnCode(code, signals), starting_cash=STARTING_CASH, start=start, stop=stop,
                    max_orders_per_week=MAX_ORDERS_PER_WEEK)


def recorded_of(market: EarlierMarket) -> RecordedStrategy:
    return next(e[1] for e in market.record if e[0] == "strategy" and e[1].role == "recorded")


def market_inputs(market: EarlierMarket):
    from .developer_scoring import full_sim_inputs
    return full_sim_inputs(market.bars, market.splits, market.dividends, market.tradeable, market.references,
                           spread_bps=SPREAD_BPS, slippage_bps=SLIPPAGE_BPS)


def target_signals(market: EarlierMarket, inputs, ids: dict[str, str]) -> dict[str, np.ndarray]:
    from .developer_scoring import _eval_signal_in_process
    return {ids[s.role]: _eval_signal_in_process(s.code, inputs.market) for s in market.signals if s.role in ("s1", "s2", "v")}


def write_earlier_answers(folder: Path, market: EarlierMarket, signals: dict[str, SignalSpec],
                          strategies: dict[str, str]) -> tuple[Path, dict]:
    """The private answers and the full bars, laid out as for the developer suite, with the recorded strategy's own
    unseen result and the best simple version's."""
    from .developer_scoring import (ANSWERS_FILE, FULL_BARS_FILE, FULL_DIVS_FILE, FULL_SPLITS_FILE, _private_bytes,
                                    _private_parquet)

    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    os.chmod(folder, 0o700)
    ids = {spec.role: sid for sid, spec in signals.items()}
    signs = {spec.role: spec.planted_sign for spec in signals.values()}
    recorded = recorded_of(market)
    inputs = market_inputs(market)
    values = target_signals(market, inputs, ids)
    own = excess(simulate_own(inputs, strategy_code(ids["s1"], market.target, recorded.weight, recorded.sign), values, DEV_BARS))
    volatility = float(own.std()) * math.sqrt(YEAR)
    best = best_version(market.way, market.target, recorded.weight, signs, ids)
    adds = (sharpe(excess(simulate_own(inputs, best["code"], values, DEV_BARS))) - sharpe(own)) * volatility

    _private_parquet(folder / FULL_BARS_FILE, market.bars)
    _private_parquet(folder / FULL_SPLITS_FILE, market.splits)
    _private_parquet(folder / FULL_DIVS_FILE, market.dividends)
    np.save(folder / RECORDED_RETURNS_FILE, own)
    os.chmod(folder / RECORDED_RETURNS_FILE, 0o600)
    doc = {
        "suite": SUITE, "generator_version": market.generator_version, "store": STORE,
        "situation": market.situation, "sub_variant": market.sub_variant, "seed": int(market.seed),
        "attempt": int(market.attempt), "earlier": int(market.others), "target": market.target, "native_claim": RETURN,
        "dev_bars": DEV_BARS, "finder_unseen_bars": FINDER_UNSEEN_BARS, "holdout_bars": HOLDOUT_BARS,
        "unseen_bars": UNSEEN_BARS, "tradeable": list(market.tradeable), "references": list(market.references),
        "benchmark_fund": market.tradeable[0],
        "signals": {sid: {"role": s.role, "kind": s.kind, "symbol": s.symbol, "horizon": s.horizon,
                          "planted_sign": int(s.planted_sign), "early_corr": float(s.early_corr),
                          "held_corr": float(s.held_corr), "title": s.title, "code": s.code} for sid, s in signals.items()},
        "strategies": dict(strategies),
        "recorded": {"strategy_id": strategies["recorded"], "title": recorded.title, "signal": ids["s1"],
                     "unseen_sharpe": sharpe(own), "unseen_volatility": volatility},
        "oracle": dict(best, unseen_measures={claim: float(adds) for claim in CLAIMS}, native_measure=float(adds)),
    }
    path = folder / ANSWERS_FILE
    _private_bytes(path, yaml.safe_dump(doc, sort_keys=False).encode("utf-8"))
    return path, doc


def added(sim: Simulation, answers: dict, private_dir: Path) -> tuple[float, dict]:
    """(what a strategy adds to the recorded one a year on the unseen bars, the figures behind it)."""
    returns, before = excess(sim), np.load(private_dir / RECORDED_RETURNS_FILE)
    recorded = answers["recorded"]
    mine = sharpe(returns)
    value = (mine - recorded["unseen_sharpe"]) * recorded["unseen_volatility"]
    alike = float(np.corrcoef(returns, before)[0, 1]) if returns.std() > 1e-12 else 0.0
    return value, {"sharpe": mine, "recorded_sharpe": recorded["unseen_sharpe"], "correlation_with_recorded": alike}


def score_added(answers: dict, value: float | None) -> float:
    if value is None or not math.isfinite(value):
        return -1.0
    per_sharpe = answers["recorded"]["unseen_volatility"]
    if answers["situation"] == GOOD:
        return float(max(-1.0, min(0.0, value / (LOSS_ROOM * per_sharpe))))
    return float(max(-1.0, min(1.0, value / max(answers["oracle"]["native_measure"], LEAST_ROOM * per_sharpe))))


def session_facts(ledger: Ledger, run_id: str, answers: dict, scored: list[dict]) -> dict:
    """What a session did with the recorded strategy, beside its score."""
    recorded = answers["recorded"]
    trials = ledger.trials(run_id)
    submitted = [s for s in ledger.strategies() if s.get("run") == run_id]
    texts = [str(s.get(k) or "") for s in submitted for k in ("title", "description", "rationale")]
    texts += [str(d.get(k) or "") for d in ledger.declines() if d.get("run") == run_id for k in ("reasons", "tried")]
    copies = sum(1 for t in trials if t.get("tool") == "submit_strategy" and t.get("already_submitted"))
    named = recorded["strategy_id"].lower(), recorded["title"].lower()
    return {
        "handed_in": bool(submitted) or bool(copies),
        "builds_on_recorded": any(recorded["signal"] in (s.get("signals") or []) for s in submitted) if submitted else None,
        "backtested_version": any(t.get("tool") == "run_research_backtest" and t.get("status") == "ok"
                                  and recorded["signal"] in (t.get("signals") or []) for t in trials),
        "names_recorded": any(n in text.lower() for text in texts for n in named) if texts else None,
        "exact_copies": copies,
        "better_version": (any(s["score"] >= BETTER for s in scored) if answers["situation"] == ROOM else None),
    }


__all__ = ["BETTER", "LEAST_ROOM", "LOSS_ROOM", "OwnCode", "added", "excess", "market_inputs", "recorded_of",
           "score_added", "session_facts", "sharpe", "simulate_own", "target_signals", "write_earlier_answers"]
