"""Daily markets with made-up market-wide series, for `--suite marketwide`: volatility indices, and
the days to and since scheduled events.

The funds, their background and the price effects are those of the sources suite
(`sources_market.py`). In place of its rates and per-fund volatility there are two kinds of series:

- `indices` (8, known the same day after the close, ~1% missing days). Six give the expected
  volatility of the first reference fund, the "market fund", over horizons from a day to a year:
      MVOL.1D  MVOL.9D  MVOL.30D  MVOL.3M  MVOL.6M  MVOL.1Y
  They move closely together and mostly repeat the market fund's realised volatility. MVOL.1D
  begins 1,200 bars in and MVOL.9D 500 bars in. Two more: MVOL.VOL, the expected volatility of
  MVOL.30D itself, and MVOL.TAIL, a price of tail risk.
- `events` (14, on every bar): X.TO, the bars to the next event of a kind, and X.SINCE, the bars
  since the last, both 0 on the day itself, counted by the engine's own `ingest.events.counts`:
      EXPIRY  QEXPIRY  MONTH_END  QTR_END    regular: 12 or 4 a year
      RATE_DAY  PRICES_DAY  JOBS_DAY         irregular: 8 or 12 a year
  The schedule is drawn for each market. It is not the real one, so it dates nothing.

Names, units and descriptions are the same whether or not a series carries an effect, and the
series of the empty market are the same as those of its planted twin.

A planted market holds 13 effects on 19 separate funds, one fund being left clean:

  4 that only the indices show
    index_premium      expected over realised volatility of the market fund -> next return
    index_term         short horizon against long, beyond what recent moves explain -> next return
    index_tail         MVOL.TAIL or MVOL.VOL -> next return
    index_excess_vol   one of the three above -> volatility of the next 5 bars, beyond its yardstick
  4 that only the events show, each on another kind of event
    event_before       the 2 or 3 bars before the event -> return of those bars
    event_after        the 2 or 3 bars after it -> return of those bars
    event_before_vol   the 2 or 3 bars before it are wilder, or calmer -> volatility of the next 5 bars
    event_after_vol    the day itself and the 1 or 2 bars after it, likewise
  5 that prices show, as in the sources suite

Over five consecutive seeds from a multiple of 5 every kind appears once at each of the five
strengths. The late starters and at least three of the seven kinds of event carry no effect in any
one market.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..ingest import events as real_events
from ..sandbox.market import place_series
from ..series import SAME_DAY, entry as catalogue_entry
from .bench_market import BARS
from .graded_market import (DAILY, FUNDS, REFERENCES, TIERS, WICK, _har_garch_returns, _har_mem_volume, _make_names,
                            _norm_by_rms, _pct, _prices)
from .sources_market import (PRICE_KINDS, SourcesEffect, SourcesMarket, _ar1, _diff, _ffill, _trailing_rv, _zscore_causal,
                             fund_bars, observable as sources_observable, plant_price_effect, price_spec)

GENERATOR_VERSION = "1"

INDEX_KINDS = ("index_premium", "index_term", "index_tail", "index_excess_vol")
EVENT_KINDS = ("event_before", "event_after", "event_before_vol", "event_after_vol")
KINDS = INDEX_KINDS + EVENT_KINDS + PRICE_KINDS
PARTS = {"index": INDEX_KINDS, "event": EVENT_KINDS}

VOL_HORIZON = 5
LONGEST = 20                     # the longest horizon an effect counts for
PUBLISHED_OFFSET = 250
GAP = 0.01                       # days on which no index was published

# name: horizon in words, weight of the market fund's recent moves (5 bars against 60), weight of the
# term factor, the first bar with a value, and the bar from which it was published
EXPECTED = {
    "MVOL.1D": ("1-day", 0.20, 1.00, 1200, 1200),
    "MVOL.9D": ("9-day", 0.10, 0.60, 500, 750),
    "MVOL.30D": ("30-day", 0.00, 0.00, 0, 0),
    "MVOL.3M": ("3-month", -0.05, -0.50, 0, PUBLISHED_OFFSET),
    "MVOL.6M": ("6-month", -0.07, -0.75, 0, PUBLISHED_OFFSET),
    "MVOL.1Y": ("1-year", -0.09, -1.00, 0, 0),
}
PREMIUM_SD, TERM_SD, OWN_SD = 0.09, 0.05, 0.004        # spreads of the factors, in logs
VOLVOL_MOVES, VOLVOL_SD = 22.0, 7.0                    # index points
TAIL_FALLS, TAIL_SD = 40.0, 5.0
POINTS = "index points (annualised volatility, in percent)"

# kind of event: what it is, and whether the calendar alone fixes it
EVENTS = {
    "EXPIRY": ("the monthly option expiry", True),
    "QEXPIRY": ("the quarterly option expiry (every third monthly expiry)", True),
    "MONTH_END": ("the last session of the month", True),
    "QTR_END": ("the last session of the quarter", True),
    "RATE_DAY": ("a scheduled rate decision of the central bank", False),
    "PRICES_DAY": ("a scheduled release of the consumer price index", False),
    "JOBS_DAY": ("a scheduled release of the jobs report", False),
}
TERM_PAIRS = (("MVOL.30D", "MVOL.3M"), ("MVOL.30D", "MVOL.6M"), ("MVOL.30D", "MVOL.1Y"))

# By kind, over the five strengths (rank correlation of the ideal signal about 0.15, 0.11, 0.075, 0.05
# and 0.03; for volatility beyond the engine's yardstick). See tests/study_marketwide_bench.py.
_RETURN = (0.142, 0.104, 0.071, 0.047, 0.028)
STRENGTH: dict[str, tuple[float, ...]] = {
    "index_premium": _RETURN,
    "index_term": _RETURN,
    "index_tail": _RETURN,
    "index_excess_vol": (0.157, 0.115, 0.078, 0.052, 0.031),
    "event_before": _RETURN,
    "event_after": _RETURN,
    "event_before_vol": (0.117, 0.086, 0.058, 0.039, 0.023),
    "event_after_vol": (0.104, 0.076, 0.052, 0.035, 0.021),
}


def mix(seed: int) -> list[tuple[str, str, str]]:
    """The market's effects as (effect source, kind, strength): four of the indices, four of the events
    and five of the prices. Over five consecutive seeds from a multiple of 5 each kind has each strength once."""
    deck, hand = divmod(seed, 5)
    rng = np.random.default_rng([deck, 3307])
    out = []
    for source, kinds in (("series", INDEX_KINDS), ("series", EVENT_KINDS), ("price", PRICE_KINDS)):
        r, c = rng.permutation(5), rng.permutation(5)
        out += [(source, kind, TIERS[int((r[hand] + c[j]) % 5)]) for j, kind in enumerate(kinds)]
    return out


def part_of(name: str) -> str:
    """The part a series of these markets belongs to, by its name."""
    return "index" if name in (*EXPECTED, "MVOL.VOL", "MVOL.TAIL") else "event"


# ---------- the volatility indices ----------

def _recent_moves(close: np.ndarray, slow: int = 60) -> np.ndarray:
    """How much wilder the last 5 bars were than the last `slow`, in logs."""
    return np.log(_trailing_rv(close, 5) / _trailing_rv(close, slow))


def _build_indices(rng: np.random.Generator, days: np.ndarray, market_fund: str, close: np.ndarray
                   ) -> tuple[pd.DataFrame, dict[str, dict]]:
    n = len(days)
    premium, term, volvol, tail = (_ar1(rng, n, phi=p) for p in (0.50, 0.55, 0.55, 0.55))
    usual, moves = np.log(_trailing_rv(close, 20)), _recent_moves(close)
    level, steps = rng.uniform(0.08, 0.14), rng.uniform(0.02, 0.05, len(EXPECTED))
    table: dict[str, tuple[np.ndarray, str, str, int, int]] = {}
    for k, (name, (horizon, on_moves, on_term, first, published)) in enumerate(EXPECTED.items()):
        log = (usual + level + steps[:k].sum() + on_moves * moves + PREMIUM_SD * premium + TERM_SD * on_term * term
               + _ar1(rng, n, phi=0.5, sd=OWN_SD))
        what = f"{horizon} expected volatility of the market (the fund {market_fund}), from option prices"
        table[name] = (100.0 * np.clip(np.exp(log), 0.02, 2.0), what, POINTS, first, published)
    table["MVOL.VOL"] = (np.maximum(20.0, 95.0 + VOLVOL_MOVES * _recent_moves(close, 20) + VOLVOL_SD * volvol),
                         "30-day expected volatility of MVOL.30D itself, from option prices",
                         "index points (annualised volatility of MVOL.30D, in percent)", 0, PUBLISHED_OFFSET)
    falls = np.nan_to_num(_pct(close, 5))
    table["MVOL.TAIL"] = (np.maximum(100.0, 128.0 - TAIL_FALLS * falls + TAIL_SD * tail),
                          f"the price of tail risk in options on the fund {market_fund} (100 means none; higher means "
                          "protection against large falls is dearer)", "index points", 0, 0)
    frames, catalogue = [], {}
    closed = rng.random(n) < GAP                             # the publisher's own holidays, on all of them
    for name, (values, what, unit, first, published) in table.items():
        gap = closed | (rng.random(n) < GAP / 4)
        gap[[first, *range(n - 5, n)]] = False
        keep = ~gap & (np.arange(n) >= first)
        frames.append(pd.DataFrame({"ticker": name, "date": days[keep], "known_date": days[keep],
                                    "value": np.round(values[keep], 2)}))
        catalogue[name] = catalogue_entry(what, unit, "indices", int(days[first]), int(days[-1]), SAME_DAY,
                                          int(days[published]) if published > first else None)
    return pd.concat(frames, ignore_index=True), catalogue


def _index_signal(e: SourcesEffect, index, close: np.ndarray) -> np.ndarray:
    """What leads the outcome. `index(name)`: the index on each bar, its last value carried forward.
    `close`: the market fund's closes."""
    which = {"index_premium": "premium", "index_term": "term", "index_tail": "tail"}.get(e.kind, e.mode)
    if which == "premium":
        raw = np.log(index("MVOL.30D") / 100.0 / _trailing_rv(close, 20))
    elif which == "term":
        short, long = e.series_used
        raw = np.log(index(short) / index(long)) - (EXPECTED[short][1] - EXPECTED[long][1]) * _recent_moves(close)
    elif e.series_used == ("MVOL.VOL",):
        raw = index("MVOL.VOL") - VOLVOL_MOVES * _recent_moves(close, 20)
    else:
        raw = index("MVOL.TAIL") + TAIL_FALLS * np.nan_to_num(_pct(close, 5))
    if e.window == 3:                                        # its change over three bars
        return e.sign * _norm_by_rms(_diff(raw, 3), 40, 3.0)
    return e.sign * _zscore_causal(raw, e.window, 3.0)


# ---------- the scheduled events ----------

def _schedule(rng: np.random.Generator, first: int, last: int) -> dict[str, np.ndarray]:
    """The bars of each kind of event between two bars, on months of 19 to 23 sessions."""
    ends, at = [], first
    while at < last:
        at += int(rng.choice([19, 20, 21, 22, 23], p=[0.08, 0.22, 0.36, 0.26, 0.08]))
        ends.append(at)
    ends = np.array(ends)
    starts, quarter = np.r_[first, ends[:-1] + 1], int(rng.integers(3))
    expiry = starts + rng.integers(10, 15, len(starts))
    third = np.arange(len(ends)) % 3 == quarter
    meetings, at = [], first + int(rng.integers(0, 35))
    while at < last:
        meetings.append(at)
        at += int(rng.integers(26, 38))
    return {"EXPIRY": expiry, "QEXPIRY": expiry[third], "MONTH_END": ends, "QTR_END": ends[third],
            "RATE_DAY": np.array(meetings), "PRICES_DAY": starts + rng.integers(6, 11, len(starts)),
            "JOBS_DAY": starts + rng.integers(0, 6, len(starts))}


def _build_events(rng: np.random.Generator, days: np.ndarray) -> tuple[pd.DataFrame, dict[str, dict]]:
    """The counts on every bar. The schedule reaches past both ends, as a real one does."""
    pad, n = 150, len(days)
    wide = np.arange(int(days[0]) - pad, int(days[-1]) + pad + 1)
    frames, catalogue = [], {}
    for kind, at in _schedule(rng, 0, len(wide) - 1).items():
        what, by_calendar = EVENTS[kind]
        known = real_events.CALENDAR_KNOWN if by_calendar else real_events.TABLE_KNOWN
        to, since = (x[pad:pad + n] for x in real_events.counts(wide, wide[at[at < len(wide)]]))
        for side, values, words in (("TO", to, "to the next"), ("SINCE", since, "since the last")):
            name = f"{kind}.{side}"
            frames.append(pd.DataFrame({"ticker": name, "date": days, "known_date": days, "value": values}))
            catalogue[name] = catalogue_entry(f"trading days {words} of: {what} (0 on the day itself)", real_events.UNIT,
                                              "events", int(days[0]), int(days[-1]), known)
    return pd.concat(frames, ignore_index=True), catalogue


def _event_bars(e: SourcesEffect, to: np.ndarray, since: np.ndarray) -> np.ndarray:
    """1 on the bars that carry the effect, else 0: for a return effect the bars whose return, from
    the next open to the one after, is moved; for a volatility effect the bars that are wilder or calmer."""
    if e.kind == "event_before":
        on = (to >= 2) & (to <= e.window + 1)
    elif e.kind == "event_before_vol":
        on = (to >= 1) & (to <= e.window)
    else:
        on = since < e.window
    return on.astype(np.float64)


def _event_signal(e: SourcesEffect, to: np.ndarray, since: np.ndarray, bars: int = VOL_HORIZON) -> np.ndarray:
    """What each bar's counts tell of the effect: whether it is one of its bars, and for volatility
    how many of the next `bars` bars are."""
    if not e.predicts:
        return _event_bars(e, to, since)
    if e.kind == "event_before_vol":
        ahead = [(to - k >= 1) & (to - k <= e.window) for k in range(1, bars + 1)]
    else:
        ahead = [(k >= to) & (k - to < e.window) | (since + k < e.window) for k in range(1, bars + 1)]
    return np.sum(ahead, axis=0, dtype=np.float64)


def _unit(days: np.ndarray, sign: int) -> np.ndarray:
    """With mean 0 and spread 1, so that a strength means the same for frequent and for rare events."""
    return sign * (days - days.mean()) / days.std()


# ---------- the market ----------

def observable(e: SourcesEffect, data):
    """The ideal signal of an effect, from the bars and series a finder is offered."""
    if e.effect_source == "price":
        return sources_observable(e, data)
    if e.kind in INDEX_KINDS:
        return _index_signal(e, lambda name: _ffill(data.reference[name]), data.column(e.source, "close"))
    return e.sign * _event_signal(e, *(data.reference[f"{e.source}.{side}"] for side in ("TO", "SINCE")))


def _series_spec(rng: np.random.Generator, kind: str, tier: str, target: str, sign: int, market_fund: str,
                 event: str) -> SourcesEffect:
    version, predicts, horizon = int(rng.integers(3)), "", 1
    if kind.endswith("_vol"):
        predicts, horizon = "forward_volatility", VOL_HORIZON
    if kind in EVENT_KINDS:
        used = {"event_before": ("TO",), "event_after": ("SINCE",), "event_before_vol": ("TO",)}.get(kind, ("TO", "SINCE"))
        return SourcesEffect(kind, tier, target, event, sign=sign, window=int(rng.integers(2, 4)), horizon=horizon,
                             series_used=tuple(f"{event}.{side}" for side in used), predicts=predicts)
    mode, window = "", (60, 3, 20)[version]
    if kind == "index_excess_vol":
        mode, window = ("premium", "term", "tail")[version], 60
    if "term" in (kind.removeprefix("index_"), mode):
        used = TERM_PAIRS[int(rng.integers(3))]
    elif "tail" in (kind.removeprefix("index_"), mode):
        used = (("MVOL.TAIL", "MVOL.VOL")[int(rng.integers(2))],)
    else:
        used = ("MVOL.30D",)
    return SourcesEffect(kind, tier, target, market_fund, version=version, sign=sign, window=window, horizon=horizon,
                         mode=mode, series_used=used, predicts=predicts)


def marketwide_market(seed: int = 0, *, planted: bool = True) -> SourcesMarket:
    """One market: 20 funds, 2 references, 8 volatility indices and 14 counts of days to and since events."""
    rng = np.random.default_rng([seed, 3301])
    size = FUNDS + REFERENCES
    names = _make_names(rng, size)
    first = int(rng.integers(1000, 100000))
    days = np.arange(first, first + BARS, dtype=np.int64)
    funds, refs = names[:FUNDS], names[FUNDS:]
    order = [funds[i] for i in rng.permutation(FUNDS)]
    chosen = iter(rng.permutation(list(EVENTS)))
    specs: list[SourcesEffect] = []
    cursor = 0
    for source, kind, tier in mix(seed):
        sign, ref = int(rng.choice([-1, 1])), str(rng.choice(refs))
        if source == "price":
            spec, cursor = price_spec(rng, kind, tier, order, cursor, sign, ref)
        else:
            event = str(next(chosen)) if kind in EVENT_KINDS else ""
            spec, cursor = _series_spec(rng, kind, tier, order[cursor], sign, refs[0], event), cursor + 1
        specs.append(spec)

    # the funds' background, as in `sources_market`
    beta = np.array([0.45] * FUNDS + [0.85] * REFERENCES)
    pair, group = ([names.index(s) for e in specs if e.kind == kind for s in e.funds] for kind in ("pair", "group"))
    beta[[*pair, *group]] = 0.50
    body, overnight, sigma = _har_garch_returns(rng, beta, pair, group)
    log_vol, activity = _har_mem_volume(rng, size)
    upper, lower = rng.exponential(WICK, size=(2, size, BARS)) * sigma / DAILY
    starts = rng.uniform(30.0, 100.0, size=size)
    hidden = {}
    for i, name in enumerate(names):
        hidden[f"volatility:{name}"], hidden[f"volume:{name}"] = np.log(sigma[i] / DAILY), activity[i]
    ref_closes = {r: _prices(float(starts[names.index(r)]), body[names.index(r)], overnight[names.index(r)])[1]
                  for r in refs}

    # no effect moves a reference fund, so the indices follow it as it ends up
    index_rows, index_entries = _build_indices(rng, days, refs[0], ref_closes[refs[0]])
    event_rows, event_entries = _build_events(rng, days)
    series = pd.concat([index_rows, event_rows], ignore_index=True)

    def placed(name: str) -> np.ndarray:
        rows = series[series["ticker"] == name]
        return _ffill(place_series(days, *(rows[c].to_numpy() for c in ("known_date", "date", "value"))))

    for e in specs if planted else ():
        level, i = TIERS.index(e.tier), names.index(e.target)
        if e.effect_source == "price":
            plant_price_effect(e, level, names, starts, body, overnight, upper, lower, log_vol, ref_closes, hidden)
            continue
        strength = STRENGTH[e.kind][level]
        if e.kind in INDEX_KINDS:
            shift = strength * np.nan_to_num(_index_signal(e, placed, ref_closes[e.source]))
        else:
            to, since = placed(f"{e.source}.TO"), placed(f"{e.source}.SINCE")
            shift = strength * _unit(_event_signal(e, to, since), e.sign)
        if e.kind == "index_excess_vol":                     # spread over the bars that follow
            wilder = sum(np.r_[np.zeros(k), shift[:-k]] for k in range(1, e.horizon + 1)) / e.horizon
        elif e.predicts:                                     # on the event's own bars
            wilder = strength * _unit(_event_bars(e, to, since), e.sign)
            for h in range(1, LONGEST + 1):
                hidden[f"{e.id}:{h}"] = strength * _unit(_event_signal(e, to, since, h), e.sign)
        else:
            shift = DAILY * shift
            overnight[i, 2:] += shift[:-2]
            hidden[e.id] = shift
            if e.kind in EVENT_KINDS:                        # the schedule is known: what the next h bars bring together
                total = np.r_[0.0, np.cumsum(np.r_[shift, np.zeros(LONGEST)])]
                for h in range(2, LONGEST + 1):
                    hidden[f"{e.id}:{h}"] = total[h:h + len(shift)] - total[:len(shift)]
            continue
        for moves in (body, overnight, upper, lower):
            moves[i] *= np.exp(wilder)
        hidden[e.id] = shift

    bars, _ = fund_bars(names, days, starts, body, overnight, upper, lower, log_vol)
    return SourcesMarket(
        bars=bars, splits=pd.DataFrame(columns=["ticker", "known_date", "split_from", "split_to"]),
        dividends=pd.DataFrame(columns=["ticker", "known_date", "cash_amount"]), series=series,
        catalogue={**index_entries, **event_entries}, days=days, tradeable=funds, references=refs,
        effects=specs if planted else [], hidden=hidden, generator_version=GENERATOR_VERSION)
