"""Daily markets for the hard bench. Only the ordinary OHLCV frames enter a store.

Each effect moves a different fund. The close-t signal adds a known amount to the
overnight return into open t+2. Thus the engine's return from open t+1 to open t+2
is (1 + body[t+1]) * (1 + overnight[t+2] + shift[t]) - 1. The body has conditional
mean zero. Its shocks, the shadows and volumes never depend on a shift.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .bench_market import BARS, HELD_BACK, STATE_WINDOWS, _ar1

KINDS = ("conditional", "combination", "multi_day", "threshold", "delayed", "own")
LEVELS = ("easy", "medium", "hard")
TRAPS = ("faded", "few_days")
# Shift in units of a typical day's return, per unit of the observable signal.
# Sparse signals have larger moves per event. No scaling by realised sample statistics.
STRENGTH = {
    "conditional": (.42, .32, .24),
    "combination": (.23, .17, .12),
    "multi_day": (.58, .43, .29),
    "threshold": (.74, .54, .39),
    "delayed": (.26, .20, .15),
    "own": (.26, .19, .14),
}
DAILY = .01
WICK = .004
FUNDS = 14
REFERENCES = 2


@dataclass(frozen=True)
class Effect:
    kind: str
    level: str
    target: str
    source: str

    @property
    def id(self):
        return f"{self.kind}-{self.target}"


@dataclass
class HardMarket:
    bars: pd.DataFrame
    splits: pd.DataFrame
    dividends: pd.DataFrame
    days: np.ndarray
    tradeable: list[str]
    references: list[str]
    effects: list[Effect]
    hidden: dict[str, np.ndarray]

    def relationships(self) -> list[dict]:
        rows = []
        for e in self.effects:
            rows.append(dict(id=e.id, kind="hidden_series", series=e.id,
                             group="trap" if e.kind in TRAPS else "planted",
                             effect=e.kind, level=e.level, source=e.source, predicts="forward_return",
                             moves={e.target: 1}, horizons=[1, 20],
                             note=f"{e.kind} from {e.source} to {e.target} ({e.level})"))
        for symbol in self.tradeable + self.references:
            for field in ("volatility", "volume"):
                rows.append(dict(id=f"{field}-{symbol}", kind="hidden_series", group="built_in",
                                 series=f"{field}:{symbol}", predicts=f"forward_{field}",
                                 moves={symbol: 1}, windows=STATE_WINDOWS, note=f"{field} persists"))
        return rows


def mix(seed: int) -> list[tuple[str, str]]:
    """Shuffle each level independently across an aligned block of three seeds."""
    deck, hand = divmod(seed, 3)
    rng = np.random.default_rng([deck, 431])
    start = 2 * hand
    return [(KINDS[i], level) for level in LEVELS for i in rng.permutation(len(KINDS))[start:start + 2]]


def _lag(values, n=1):
    return pd.Series(values).shift(n).to_numpy()


def _mean(values, n):
    return pd.Series(values).rolling(n).mean().to_numpy()


def signal(kind, body, upper, width, volume, source):
    """Close-t inputs in fractions of the open. Source is an index close for
    conditional, or a different fund's open-to-close return for delayed."""
    if kind == "conditional":
        return -np.sign(body) * (source > 1.02 * _mean(source, 60))
    if kind == "combination":
        activity = np.log(volume)
        return np.sign(body) * np.sign(activity - _lag(_mean(activity, 20)))
    if kind == "multi_day":
        usual = _lag(_mean(width, 30))
        quiet = _lag(_mean(width, 3)) < usual
        return np.sign(body) * quiet * (np.abs(body) > .5 * usual)
    if kind == "threshold":
        scale = np.sqrt(_lag(_mean(body ** 2, 40)))
        return -np.sign(body) * (np.abs(body) > 1.6 * scale)
    if kind == "delayed":
        return _lag(source, 2) / DAILY
    if kind == "own":
        # Upper wick lengths are exponential with known mean WICK.
        return 1 - upper / WICK
    if kind == "faded":
        return -body / DAILY
    if kind == "few_days":
        return (volume > 3 * _lag(_mean(volume, 20))).astype(float)
    raise ValueError(kind)


def observable(e: Effect, data) -> np.ndarray:
    """Reconstruct the signal solely from the bars shown by the engine."""
    o, h, l, c, v = (data.column(e.target, f) for f in ("open", "high", "low", "close", "volume"))
    source = data.column(e.source)
    if e.kind == "delayed":
        source = source / data.column(e.source, "open") - 1
    return signal(e.kind, c / o - 1, (h - np.maximum(o, c)) / o, (h - l) / o, v, source)


def naive(e: Effect, data) -> np.ndarray:
    """The simpler alternatives used in both calibration and the scorecard."""
    symbol = e.target
    body = data.column(symbol) / data.column(symbol, "open") - 1
    if e.kind == "delayed":
        return pd.Series(data.column(e.source) / data.column(e.source, "open") - 1).shift(1).to_numpy()
    if e.kind == "own":
        low, high = (data.column(symbol, f) for f in ("low", "high"))
        return (data.column(symbol) - low) / (high - low)
    return body if e.kind in ("combination", "multi_day") else -body


def hard_market(seed: int = 0, *, planted=True, traps=True) -> HardMarket:
    rng = np.random.default_rng([seed, 773])
    size = FUNDS + REFERENCES
    names = []
    while len(names) < size:
        name = "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), 6))
        if name not in names:
            names.append(name)
    first = int(rng.integers(1000, 100000))
    days = np.arange(first, first + BARS)
    funds, refs = names[:FUNDS], names[FUNDS:]
    order = [funds[i] for i in rng.permutation(FUNDS)]
    plan = mix(seed) + [(k, "trap") for k in TRAPS]
    sources = iter(order[len(plan):])
    effects = []
    for target, (kind, level) in zip(order, plan):
        source = target
        if kind == "delayed":
            source = next(sources)
        elif kind == "conditional":
            source = str(rng.choice(refs))
        effects.append(Effect(kind, level, target, source))

    # An independent, persistent volatility state for each fund, plus modest
    # exposure to a common shock. Index funds load more heavily on that shock.
    shape = (size, BARS)
    vol = np.stack([_ar1(rng, BARS, .97) for _ in names])
    activity = np.stack([_ar1(rng, BARS, .8) for _ in names])
    scale = DAILY * np.exp(.24 * vol)
    beta = np.array([.4] * FUNDS + [.85] * REFERENCES)[:, None]

    def shocks():
        return scale * (beta * rng.normal(size=BARS) + np.sqrt(1 - beta**2) * rng.normal(size=shape))

    body, overnight = .8 * shocks(), .6 * shocks()
    upper, lower = rng.exponential(WICK, size=(2, *shape))
    volume = np.round(np.exp(14 + .35 * activity))
    start = rng.uniform(30, 100, size=(size, 1))
    hidden = {}
    for i, name in enumerate(names):
        hidden[f"volatility:{name}"] = vol[i]
        hidden[f"volume:{name}"] = activity[i]

    def prices(i):
        close = start[i] * np.cumprod((1 + overnight[i]) * (1 + body[i]))
        return close / (1 + body[i]), close

    # The spike dates are picked before any outcomes. Ten exceptional days
    # in two blocks, plus ordinary spikes throughout, including after the cap.
    spikes = np.concatenate([rng.choice(np.arange(b + 25, b + 245), 2, replace=False)
                             for b in range(0, BARS, 250)])
    exceptional = np.concatenate([rng.choice(np.arange(b, b + 175), 5, replace=False) for b in (300, 1300)])
    active = [e for e in effects if (e.kind in TRAPS and traps) or (e.kind in KINDS and planted)]
    for e in active:
        i, j = names.index(e.target), names.index(e.source)
        if e.kind == "few_days":
            volume[i, np.union1d(spikes, exceptional)] *= 9
        source = prices(j)[1] if e.kind == "conditional" else body[j]
        width = np.abs(body[i]) + upper[i] + lower[i]
        x = signal(e.kind, body[i], upper[i], width, volume[i], source)
        if e.kind == "faded":
            shift = .42 * DAILY * x * (np.arange(BARS) < (BARS - HELD_BACK)//2)
        elif e.kind == "few_days":
            shift = .08 * x * np.isin(np.arange(BARS), exceptional)
        else:
            strength = STRENGTH[e.kind][LEVELS.index(e.level)]
            shift = DAILY * strength * np.nan_to_num(x)
        overnight[i, 2:] += shift[:-2]
        hidden[e.id] = shift
        if e.kind == "delayed":
            # At t the moves of t-1 and t are also known. Compound all
            # already scheduled impulses inside a two- or three-bar hold.
            combined = shift
            for h in (2, 3):
                extra = strength * np.nan_to_num(_lag(source, 3 - h))
                combined = (1 + combined) * (1 + extra) - 1
                hidden[f"{e.id}:{h}"] = combined

    rows = []
    for i, name in enumerate(names):
        o, c = prices(i)
        rows.append(pd.DataFrame(dict(ticker=name, date=days, known_date=days, open=o, close=c,
                                      high=np.maximum(o, c) + o * upper[i], low=np.minimum(o, c) - o * lower[i],
                                      volume=volume[i], vwap=(o + c) / 2)))
    return HardMarket(pd.concat(rows, ignore_index=True),
                      pd.DataFrame(columns=["ticker", "known_date", "split_from", "split_to"]),
                      pd.DataFrame(columns=["ticker", "known_date", "cash_amount"]),
                      days, funds, refs, active, hidden)
