"""How findable the effects of a marketwide market are, worked out from the market alone, before any session.

**The question.** A finder has the right idea about an effect: the right fund, the right data, the right outcome. It tries
the idea with one simple value, taken at random: a return over 3 bars, a ratio against its last 60 days, "at most 2 days
to the event". How often has it found the effect? A try (`tries`) has found it when

- it stands out on the bars a finder sees: its rank correlation with the outcome is at least `STANDS_OUT` times its
  standard error, and
- the benchmark would credit it with this effect (sources_scoring.py).

`findable` of an effect is the share of its tries that find it, and of a market the sum over the effects a set-up offers
data for: how many of them a finder finds who tries every idea once. Beside it stands `within_reach`, the effects that at least
one try finds, and `closeness`, how close to the ideal signal a try must be to stand out: 0.4 says that a correlation of
0.4 with the ideal one is enough, more than 1 that not even the ideal one stands out on these bars.

It reads the generator's answers and no session, so it can settle which markets to use before one is run. It says nothing
of how likely a finder is to have an idea at all. docs/bench.md says what it does and does not tell.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..groups import daily_correlations
from ..measure import rank
from ..outcomes import GroupSpec, OutcomeSpec, baseline_values, outcome_values
from . import AgentError
from .graded_market import _bars_of, _mean, _pct, _std
from .marketwide_market import EVENT_KINDS, INDEX_KINDS, marketwide_market, observable, part_of
from .scoring import load_answers, reference_series
from .shared_record import full_and_seen
from .sources_market import _ffill, _trailing_rv
from .sources_scoring import sources_judge

STANDS_OUT = 3.0              # by chance one try in several hundred does (one in about 160 on a five-day outcome); a session makes dozens
SPANS = (1, 2, 3, 5)
DRAWS = 10                    # with a floor: markets looked at for each one wanted, at most


# ---------- what a finder would try ----------

def _against(x: np.ndarray, bars: int) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return (x - _mean(x, bars)) / _std(x, bars)


def _last_bar(market, fund: str) -> dict[str, np.ndarray]:
    """What the last bar or bars of a fund did."""
    _, high, low, close, _, body, upper, lower, _, gap = _bars_of(market, fund)
    with np.errstate(divide="ignore", invalid="ignore"):
        place = (close - low) / (high - low)
    return {**{f"return over {n}": _pct(close, n) for n in SPANS}, "open to close": body, "gap at the open": gap,
            "place of the close in the bar": place, "lower less upper shadow": lower - upper}


def _forms(name: str, x: np.ndarray) -> dict[str, np.ndarray]:
    change = np.r_[np.full(3, np.nan), x[3:] - x[:-3]]
    return {name: x, f"{name}, against 20 days": _against(x, 20), f"{name}, against 60 days": _against(x, 60), f"{name}, 3-day change": change}


def _index_ideas(market, market_fund: str) -> dict[str, dict[str, np.ndarray]]:
    index = lambda name: _ffill(market.reference[name])
    close = market.column(market_fund, "close")
    ratios = {f"{a} over realised volatility of {n}": index(a) / _trailing_rv(close, n)
              for a in ("MVOL.30D", "MVOL.3M") for n in (10, 20, 60)}
    slopes = {f"{a} over {b}": index(a) / index(b) for a, b in (("MVOL.30D", "MVOL.3M"), ("MVOL.30D", "MVOL.6M"), ("MVOL.30D", "MVOL.1Y"))}
    levels = {a: index(a) for a in ("MVOL.TAIL", "MVOL.VOL")}
    made = [{k: v for name, x in group.items() for k, v in _forms(name, x).items()} for group in (ratios, slopes, levels)]
    return dict(zip(INDEX_KINDS, (*made, made[0] | made[1] | made[2])))


def tries(e, market, market_fund: str) -> dict[str, np.ndarray]:
    """The simple forms of the idea behind effect `e`, one value a bar, or for a group one a bar and fund."""
    if e.kind in INDEX_KINDS:
        return _index_ideas(market, market_fund)[e.kind]
    if e.kind in EVENT_KINDS:
        to, since = (market.reference[f"{e.source}.{side}"] for side in ("TO", "SINCE"))
        before = {"days to": to, **{f"at most {n} days to": (to <= n) * 1.0 for n in (1, 2, 3, 4, 5)}}
        after = {"days since": since, **{f"at most {n} days since": (since <= n) * 1.0 for n in (0, 1, 2, 3, 4, 5)}}
        return before if e.kind.startswith("event_before") else after
    if e.kind == "pair":
        a, b = (_last_bar(market, s) for s in e.funds)
        ratio = np.log(market.column(e.funds[0], "close") / market.column(e.funds[1], "close"))
        return {**{f"ratio against {n} days": _against(ratio, n) for n in (10, 20, 40, 60)}, **{f"{k}, one less the other": a[k] - b[k] for k in a}}
    if e.kind == "group":
        each = [_last_bar(market, s) for s in sorted(e.funds)]
        return {f"{k}, among the group": np.column_stack([x[k] for x in each]) for k in each[0]}
    if e.kind == "lead":
        leader = _last_bar(market, e.source)
        return {**leader, "return of the bar before": np.r_[np.nan, leader["return over 1"][:-1]]}
    own = _last_bar(market, e.target)
    if e.kind == "own_price":
        return own
    _, _, _, _, volume, _, _, _, width, _ = _bars_of(market, e.target)
    states = {"after wide bars": _mean(width, 5) - _mean(width, 20), "on high volume": volume - _mean(volume, 20)}
    if e.source != e.target:
        states = {"while the market fund rises": _pct(market.column(e.source, "close"), 10)}
    out = {}
    for base in ("return over 1", "open to close"):
        out[base] = own[base]
        for state, x in states.items():
            out |= {f"{base}, only {state}": np.where(x > 0, own[base], np.nan), f"{base}, not {state}": np.where(x <= 0, own[base], np.nan),
                    f"{base}, turned round {state}": own[base] * np.sign(x)}
    return out


# ---------- whether a try finds it ----------

def _times_chance(products: np.ndarray, horizon: int) -> float:
    """A mean over its standard error, allowing for outcomes that overlap."""
    d = products - products.mean()
    n, reach = len(d), 2 * horizon if horizon > 1 else 0
    variance = float(d @ d) / n + 2 * sum((1 - k / (reach + 1)) * float(d[k:] @ d[:-k]) / n for k in range(1, reach + 1))
    return abs(float(products.mean())) / math.sqrt(variance / n) if variance > 0 else 0.0


def _strength(x: np.ndarray, y: np.ndarray, base: np.ndarray | None, horizon: int) -> tuple[float, float]:
    """(rank correlation with the outcome, how many times its standard error) on the bars a finder sees. With `base`, a
    fund's trailing volatility, it is of what the signal says beyond that, as the engine measures it."""
    end = len(y) - horizon - 1
    x, y = x[:end], y[:end]
    if y.ndim == 2:
        days = daily_correlations(x, y)
        days = days[np.isfinite(days)]
        return (float(days.mean()), _times_chance(days, horizon)) if len(days) > 20 else (0.0, 0.0)
    ok = np.isfinite(x) & np.isfinite(y) & (True if base is None else np.isfinite(base[:end]))
    if ok.sum() <= 20:
        return 0.0, 0.0

    def ranks(values: np.ndarray) -> np.ndarray:
        r = rank(values)
        r = r - r.mean()
        return r / r.std() if r.std() else r

    rx, ry = ranks(x[ok]), ranks(y[ok])
    if base is not None:
        rb = ranks(base[:end][ok])
        rx, ry = (r - (r @ rb) / len(rb) * rb for r in (rx, ry))
        rx, ry = (r / r.std() if r.std() > 1e-9 else r * 0 for r in (rx, ry))
    return float((rx * ry).mean()), _times_chance(rx * ry, horizon)


def _outcome(e, market) -> tuple[dict, np.ndarray, np.ndarray | None, int]:
    if e.kind == "group":
        spec = GroupSpec(tuple(sorted(e.funds)), e.horizon)
        return spec.as_dict(), np.column_stack([outcome_values(market, OutcomeSpec("forward_return", s, e.horizon)) for s in spec.symbols]), None, e.horizon
    spec = (OutcomeSpec("forward_relative_return", e.funds[0], e.horizon, e.funds[1]) if e.kind == "pair"
            else OutcomeSpec(e.predicts or "forward_return", e.target, e.horizon))
    return spec.as_dict(), outcome_values(market, spec), baseline_values(market, spec) if e.predicts else None, e.horizon


def offered(row: dict, series: bool | Iterable[str] = True) -> bool:
    """Whether a set-up with this `series` option (docs/bench.md) has the data of an effect, given as its row."""
    if row["source"] == "price" or isinstance(series, bool):
        return row["source"] == "price" or series
    return all(name in series or {"index": "indices", "event": "events"}[part_of(name)] in series for name in row["series_used"])


def of_market(market, held_back: int, seed: int = 0, *, stands_out: float = STANDS_OUT) -> list[dict]:
    """One row for each effect of a marketwide market."""
    from .bench import write_answers

    _, seen = full_and_seen(market, held_back)
    with TemporaryDirectory() as folder:
        answers = load_answers(write_answers(Path(folder) / "private", market, seed, held_back, None))
    references = {r.id: reference_series(seen, r, answers.windows, answers.hidden) for r in answers.relationships}
    rows = []
    for e in market.effects:
        outcome, y, base, horizon = _outcome(e, seen)
        ideal = observable(e, seen)
        ideal = np.column_stack([ideal[s] for s in sorted(e.funds)]) if e.kind == "group" else ideal
        best = _strength(ideal, y, base, horizon)[1]
        row = {"id": e.id, "kind": e.kind, "tier": e.tier, "source": e.effect_source, "series_used": list(e.series_used),
               "closeness": stands_out / best if best else math.inf, "tries": 0, "found": []}
        for name, x in tries(e, seen, market.references[0]).items():
            row["tries"] += 1
            rho, times = _strength(x, y, base, horizon)
            if times < stands_out:
                continue
            card = {"outcome": outcome, "measurements": {"rank_correlation": rho}, "series": [{"name": s} for s in e.series_used]}
            match = sources_judge(x, card, answers, references, market=seen)["matches"] or {}
            if match.get("relationship") == e.id:
                row["found"].append({"try": name, "times_error": round(times, 2), "capture": round(float(match["capture"]), 3)})
        row["findable"] = len(row["found"]) / row["tries"]
        rows.append(row)
    return rows


def of_seed(seed: int, held_back: int, *, stands_out: float = STANDS_OUT) -> list[dict]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                 # a mean of nothing, where a try says nothing
        return of_market(marketwide_market(seed), held_back, seed, stands_out=stands_out)


def draw(first: int, count: int, floor: float, held_back: int, choices: Iterable, say=print,
         *, limit: int | None = None) -> tuple[dict, dict]:
    """The first `count` seeds from `first` on whose market has at least `floor` findable effects, among those that one or
    more of the set-ups are offered data for (`choices`: their `series` options). Returns ({seed: findable} of these, and
    of the ones passed over). Seeds go in order, below `limit`, and nothing else is looked at, so the draw is settled before any session."""
    taken, passed_over, choices = {}, {}, list(choices)
    last = first + DRAWS * count if limit is None else min(first + DRAWS * count, limit)
    for seed in range(first, last):
        rows = of_seed(seed, held_back)
        found = round(total(rows, [r["id"] for r in rows if any(offered(r, c) for c in choices)])["findable"], 3)
        (taken if found >= floor else passed_over)[seed] = found
        say(f"seed {seed}: {found:.2f} findable effects, " + ("taken" if found >= floor else f"below {floor:g} and passed over"))
        if len(taken) == count:
            return taken, passed_over
    raise AgentError(f"only {len(taken)} of the {last - first} markets from seed {first} on have {floor:g} findable effects or more: "
                     "lower --findable-floor")


def total(rows: list[dict], effects: Iterable | None = None) -> dict:
    """What the rows of a market come to, over the effects named (all without it)."""
    rows = rows if effects is None else [r for r in rows if r["id"] in set(effects)]
    return {"effects": len(rows), "findable": sum(r["findable"] for r in rows), "within_reach": sum(bool(r["found"]) for r in rows),
            "ideal_stands_out": sum(r["closeness"] <= 1 for r in rows)}
