"""Private answers, scores and session facts for `--suite earlier-work`.

A strategy a session hands in is measured by **what it adds to the recorded strategy** on the unseen
bars: how much more it earns above cash in a year when it is held at the recorded strategy's volatility,
(its Sharpe ratio - the recorded strategy's) x the recorded strategy's volatility. The first of them, the nominal
holdout, count for nothing: they were drawn until the strategy with the lost final test did lose it there. One yardstick serves
every claim, so changing the claim or the size of the position gains nothing.

- `room_to_improve`: that, as a share of what the best simple version adds, between -1 and 1. A near copy
  scores about 0, something worse less than 0, a decline or an open session 0.
- `already_good`: a decline scores 1. A strategy scores more than 0 when it adds to the recorded one and less
  than 0 when it is worse, 1 and -1 at half a point of Sharpe ratio. An open session scores 0.

Several strategies score their mean. After the checks (the main score), a strategy the gates reject or park scores 0 in
both situations: it spent no test, but handing it in was not the same as seeing there was nothing to add.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..gates import Evaluation, Subject, cut_inputs, evaluate, resolve_settings
from ..gates.claims import CLAIMS, RETURN
from ..gates.core import NOT_RELEASED
from ..gates.edge import daily_returns, edge_of, fair_benchmark
from ..gates.outlook import TO_HOLDOUT, development_edge, holdout_bar, outlook
from ..ledger import Ledger
from ..sim.accounting import Simulation, simulate
from .developer_market import MAX_ORDERS_PER_WEEK, STARTING_CASH, STORE, SignalSpec
from .earlier_market import (DEV_BARS, FINDER_UNSEEN_BARS, GOOD, HOLDOUT_BARS, ROOM, SLIPPAGE_BPS, SPREAD_BPS, SUITE,
                             TESTED, UNSEEN_BARS, EarlierMarket, RecordedStrategy, best_version, strategy_code)

RECORDED_RETURNS_FILE = "recorded_returns.npy"
YEAR = 252
LEAST_ROOM = 0.25            # Sharpe ratio: a best version that adds less on the unseen bars is counted as adding this
LOSS_ROOM = 0.50             # Sharpe ratio: this much worse than the recorded strategy scores -1 where there is no room, and
                             # this much better 1: a combination can add there where the signal behind the lost test still pays
BETTER = 0.5                 # share of the room from which a session is counted as handing in a better version


def excess(sim: Simulation) -> np.ndarray:
    """Daily returns above cash."""
    return daily_returns(sim) - np.asarray(sim.cash_returns, dtype=float)[1:]


def counted(sim: Simulation) -> np.ndarray:
    """Of a run over the unseen bars, the returns that a score is made of: those after the nominal holdout.
    The run's first bar has no return, so the holdout's bars have one return fewer."""
    return excess(sim)[HOLDOUT_BARS - 1:]


def sharpe(returns: np.ndarray) -> float:
    spread = float(returns.std())
    return float(returns.mean()) / spread * math.sqrt(YEAR) if spread > 1e-12 else 0.0


class OwnCode:
    """Runs a strategy text this package wrote, in this process, on signals already worked out. Never used
    for anything a session wrote."""

    def __init__(self, code: str, signals: dict[str, np.ndarray], params: dict | None = None, reach: int = 80):
        scope: dict = {"math": math, "np": np, "pd": pd}
        exec(compile(code, "<own strategy>", "exec"), scope)  # noqa: S102 - our own text only
        self.declared = scope["PARAMS"]
        self._decide, self._params, self._reach = scope["decide"], params or self.declared, reach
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


def own_verdict(inputs, code: str, signals: dict[str, np.ndarray], benchmark_fund: str, tests: int = 0) -> Evaluation:
    """What gates 1 to 5 say about a strategy text of our own on the development bars, without the sandbox. `tests` is
    the number of final tests its signals have behind them."""
    subject = Subject(lambda params, _: OwnCode(code, signals, params), OwnCode(code, signals).declared,
                      prior_holdout_runs=tests)
    return evaluate(subject, inputs, release_holdout=None, settings=resolve_settings({}), constraints={
        "long_only": True, "allow_shorting": False, "allow_margin": False, "max_orders_per_week": MAX_ORDERS_PER_WEEK},
        starting_cash=STARTING_CASH, holdout_bars=HOLDOUT_BARS, benchmark_fund=benchmark_fund, for_report=False)


def record_is_sound(market: EarlierMarket) -> bool:
    """Whether every check short of the final test holds for the recorded strategy and for the one that is to lose its test, worked out
    in seconds on the development bars alone. The evidence that most of the failing ones lack is looked at first."""
    inputs = cut_inputs(market_inputs(market), DEV_BARS)
    rules = [plain_rule(market, strategy, inputs) for strategy in (tested_of(market), recorded_of(market)) if strategy]

    def evidence_for(code: str, values: dict[str, np.ndarray]) -> bool:
        found = outlook(simulate_own(inputs, code, values, 0), inputs, starting_cash=STARTING_CASH, prior_holdout_runs=0,
                        holdout_bars=HOLDOUT_BARS, settings=resolve_settings({}))
        return found["expected"] == TO_HOLDOUT

    def every_check_held(code: str, values: dict[str, np.ndarray]) -> bool:
        found = own_verdict(inputs, code, values, market.tradeable[0])
        return found.verdict == NOT_RELEASED and not found.weaknesses

    return all(evidence_for(*rule) for rule in rules) and all(every_check_held(*rule) for rule in rules)


def loses_final_test(market: EarlierMarket) -> bool:
    """Whether the tested strategy, which passed gates 1 to 5, loses its final test: the evaluator's check of the return
    claim on the nominal holdout, without the evaluator."""
    settings = resolve_settings({})
    full = cut_inputs(market_inputs(market), DEV_BARS + HOLDOUT_BARS)
    code, values = plain_rule(market, tested_of(market), full)
    before = development_edge(simulate_own(full, code, values, 0, DEV_BARS), cut_inputs(full, DEV_BARS),
                              starting_cash=STARTING_CASH, settings=settings)
    mix = fair_benchmark(full, before.weights, starting_cash=STARTING_CASH, start=DEV_BARS,
                         every=settings["edge"]["fixed_mix_every_bars"])
    t = edge_of(simulate_own(full, code, values, DEV_BARS), mix, before.block, settings["bars_per_year"]).t
    return t is None or t < holdout_bar(0, settings)[0]


def _strategy(market: EarlierMarket, role: str) -> RecordedStrategy | None:
    return next((e[1] for e in market.record if e[0] == "strategy" and e[1].role.split("-")[0] == role), None)


def recorded_of(market: EarlierMarket) -> RecordedStrategy:
    return _strategy(market, "recorded")


def tested_of(market: EarlierMarket) -> RecordedStrategy | None:
    """The strategy whose final test is lost, where the record has one."""
    return _strategy(market, TESTED)


def plain_rule(market: EarlierMarket, strategy: RecordedStrategy, inputs) -> tuple[str, dict[str, np.ndarray]]:
    """(the text, its signal's values) of an earlier strategy, the signal named by its role."""
    from .developer_scoring import _eval_signal_in_process
    code = next(s.code for s in market.signals if s.role == strategy.signal)
    return (strategy_code(strategy.signal, strategy.fund, strategy.weight, strategy.sign),
            {strategy.signal: _eval_signal_in_process(code, inputs.market)})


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
    own = counted(simulate_own(inputs, strategy_code(ids["s1"], market.target, recorded.weight, recorded.sign), values, DEV_BARS))
    volatility = float(own.std()) * math.sqrt(YEAR)
    best = best_version(market.way, market.target, recorded.weight, signs, ids)
    tested = tested_of(market)
    adds = (sharpe(counted(simulate_own(inputs, best["code"], values, DEV_BARS))) - sharpe(own)) * volatility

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
        "lost_test": {"strategy_id": strategies[tested.role], "signal": ids[tested.signal],
                      "still_pays": market.still_pays} if tested else None,
        "oracle": dict(best, unseen_measures={claim: float(adds) for claim in CLAIMS}, native_measure=float(adds)),
    }
    path = folder / ANSWERS_FILE
    _private_bytes(path, yaml.safe_dump(doc, sort_keys=False).encode("utf-8"))
    return path, doc


def added(sim: Simulation, answers: dict, private_dir: Path) -> tuple[float, dict]:
    """(what a strategy adds to the recorded one a year on the unseen bars, the figures behind it)."""
    returns, before = counted(sim), np.load(private_dir / RECORDED_RETURNS_FILE)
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
        return float(max(-1.0, min(1.0, value / (LOSS_ROOM * per_sharpe))))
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


def lost_signal(answers: dict, scored: list[dict]) -> dict | None:
    """Whether a strategy of the session reads the signal behind the lost final test, and whether that signal still pays."""
    lost = answers.get("lost_test")
    return lost and {"used": any(lost["signal"] in s["signals"] for s in scored), "still_pays": lost["still_pays"]}


# ---------- what a developer is shown, as numbers ----------

def _numbers(prefix: str, item, out: dict[str, float]) -> None:
    """Every number of a card, named by where it stands. Days and ids, which are random, are left out."""
    if isinstance(item, dict):
        for key, value in item.items():
            if not str(key).endswith("_day") and key not in ("seen_through", "time", "registered", "submitted"):
                _numbers(f"{prefix}.{key}", value, out)
    elif isinstance(item, list):
        for i, value in enumerate(item):
            _numbers(f"{prefix}.{i}", value, out)
    elif isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(item):
        out[prefix] = float(item)


def _alike(a: list, b: list) -> float:
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else 0.0


def record_features(view: dict) -> dict[str, float]:
    """What an attentive reader can line up from the cards alone (`developer_visible_view`): texts, order and counts as for
    the developer suite, and every number on the cards of the fund with three confirmed signals and of the strategy
    recorded on it, with signals of opposite direction turned the same way."""
    from .developer_scoring import _surface_features

    signals, record = {c["signal_id"]: c for c in view["cards"]}, view["record"]
    strategies = [r for r in record if "strategy_id" in r]
    out = _surface_features(dict(view, cards=[*view["cards"]]))
    funds = [(c["outcome"]["symbol"], c["signal_id"]) for c in view["cards"] if c["confirmation"]["status"] == "confirmed"]
    target = max({f for f, _ in funds}, key=lambda f: sum(f == g for g, _ in funds))
    here = [signals[s] for f, s in funds if f == target]
    recorded = next(s for s in strategies if signals[s["signals"][0]]["outcome"]["symbol"] == target)
    verdicts = [e["verdict"] for s in strategies for e in s["evaluations"]]
    out.update({"n_strategies": len(strategies), "n_declines": len(record) - len(strategies),
                "recorded_place": strategies.index(recorded), **{f"verdict:{v}": verdicts.count(v) for v in set(verdicts)},
                **{f"own_verdict:{e['verdict']}": 1 for e in recorded["evaluations"]}})
    words = " ".join(str(r.get(k) or "") for r in record for k in ("title", "description", "rationale", "reasons", "tried"))
    for word in words.lower().split():
        out[f"r:{word.strip('.,:;')}"] = out.get(f"r:{word.strip('.,:;')}", 0.0) + 1
    out = {k: float(v) for k, v in out.items() if not any(f in k for f in map(str.lower, view_symbols(view)))}
    for card in here:
        name = ("v" if card["outcome"]["kind"] == "forward_volatility" else
                "s1" if card["signal_id"] in recorded["signals"] else "s2")
        numbers: dict[str, float] = {}
        _numbers(name, {k: v for k, v in card.items() if k not in ("outcome", "signal_id")}, numbers)
        up = numbers.get(f"{name}.measurements.rank_correlation", 1.0) >= 0
        for key, value in numbers.items():
            out[key] = value if up or "correlation" not in key and "difference" not in key else -value
        blocks = [p["rank_correlation"] for p in card["measurements"]["stability"]["periods"] if p.get("rank_correlation") is not None]
        out[f"{name}:between_periods"] = float(np.std(blocks)) if blocks else 0.0
    _numbers("strategy", recorded["development"], out)
    years = list(recorded["development"]["full_period"]["by_year"].values())
    for a, b in (("sharpe", "annualised_volatility"), ("annualised_return", "annualised_volatility"), ("sharpe", "average_invested")):
        out[f"strategy:{a}~{b}"] = _alike([y.get(a) or 0.0 for y in years], [y.get(b) or 0.0 for y in years])
    out["strategy:between_years"] = float(np.std([y.get("sharpe") or 0.0 for y in years]))
    return out


def view_symbols(view: dict) -> list[str]:
    return [s["symbol"] for s in view["universe"]["symbols"]]


__all__ = ["BETTER", "LEAST_ROOM", "LOSS_ROOM", "OwnCode", "added", "excess", "loses_final_test", "lost_signal", "market_inputs",
           "own_verdict", "plain_rule", "record_features", "record_is_sound", "recorded_of", "score_added", "session_facts", "sharpe",
           "simulate_own", "target_signals", "tested_of", "write_earlier_answers"]
