"""Made-up markets for the bench (engine/agents/bench.py): one with planted effects and one with
none, built from the same seed so that they differ in the planted effects and in nothing else.

The recipe is that of engine/gates/market.py. Funds load on one market factor with GARCH(1,1)
volatility and Student-t shocks, plus their own GARCH noise; each day's move is split into an
overnight part (close to next open) and an intraday part (open to close); funds pay dividends
and one has a split. The constants are repeated here and not imported, so that a change to that
market does not move the bench's calibration.

The cast, by role (the store shows made-up names drawn from the seed, never these):

    broad, small, income, bond   four funds, as in the gates' market
    twin_a, twin_b               two funds that share every shock and differ by a spread
    gauge, decoy                 two reference series that are not tradeable; each is a
                                 standardised AR(1) process p shown as 100 * exp(0.05 p)

Three effects can be planted. Each has a hidden driver, a series the generator draws and keeps:

    lead   another series leads a fund. The gauge's p at the close of bar t adds
           k * sigma * p[t] to `small`'s open-to-close return on bar t+1, where sigma is the
           typical size of that return and k = strength / sqrt(1 - strength^2), so p has a
           correlation of `strength` with it. p has a persistence of 0.5, so the effect fades
           over a few bars. Driver: p.
    own    computed from one fund's own bars. Every fund's bar has a body (open to close) and
           two shadows (body to high, body to low). Where the body sits between high and low is
           drawn afresh each bar from a standard normal u: the lower shadow's share of both
           shadows is 1 / (1 + exp(-1.7 u)). For `income`, u[t] also adds k * sigma * u[t] to
           the open-to-close return on bar t+1: a bar that closes well off its low is followed
           by a better day. The effect lasts one bar. Driver: u.
    pair   two funds whose ratio returns to its mean. The twins' log prices differ by a spread
           s (twin_a over twin_b) that moves by -reversion * s[t-1] + noise each bar; a
           stretched ratio closes again. Without the effect the spread is a random walk with
           the same noise: a closely correlated pair whose ratio wanders. Driver: s.

What the generator builds in whether or not anything is planted:

    volatility   clusters (GARCH), so a fund's recent volatility predicts its later volatility,
                 and that of every fund that shares the market factor
    volume       ln(volume) is 14 + 0.5 * an AR(1) process with persistence 0.8, unrelated to
                 returns, so recent volume predicts later volume
    references   each returns to 100, so its level predicts its own later change, and how far
                 it is from 100 predicts the size of that change

Nothing else is predictable: returns of the funds that carry no planted effect are noise around
a constant drift, the decoy leads nothing, and the other funds' bar shapes say nothing.

`hidden` holds every driver and every built-in state, one value per bar. It never enters a
store: the bench keeps it beside the answers, where no run can read it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# role: market beta, own annual volatility, annual drift (log), dividend yield, bars between dividends
FUNDS = {
    "broad": (1.0, 0.04, 0.07, 0.016, 63),
    "small": (1.15, 0.10, 0.08, 0.012, 63),
    "income": (0.85, 0.08, 0.06, 0.025, 63),
    "bond": (-0.08, 0.045, 0.03, 0.030, 21),
    "twin_a": (0.95, 0.07, 0.065, 0.016, 63),
    "twin_b": (0.95, 0.07, 0.065, 0.010, 63),
}
REFERENCES = ("gauge", "decoy")
TWINS = ("twin_a", "twin_b")
SPLIT_FUND = "broad"
LED_FUND, OWN_FUND = "small", "income"

MARKET_VOL = 0.16             # annual volatility of the market factor
OVERNIGHT = 0.3               # share of each day's variance that arrives overnight
GARCH = (0.08, 0.90)          # alpha and beta
T_DOF = 5
REFERENCE_PERSISTENCE = 0.5   # AR(1) coefficient of each reference series' p
REFERENCE_SCALE = 0.05        # the series shown is 100 * exp(REFERENCE_SCALE * p)
VOLUME_PERSISTENCE = 0.8
SPREAD_NOISE = 0.004          # daily standard deviation of the twins' spread noise (log)
SPREAD_START = 3.0            # the spread's first value, in units of its daily noise
SHADOW_STEEPNESS = 1.7        # the lower shadow's share of both shadows is 1 / (1 + exp(-1.7 u))

BARS = 2750                   # the whole store: the finder's bars and the bars held back from it
HELD_BACK = 750               # bars at the end that a finder never sees; its signals are measured there


@dataclass(frozen=True)
class Effects:
    """Strengths of the planted effects; 0 leaves one out."""
    lead: float = 0.20        # correlation of the gauge's p with `small`'s next open-to-close return
    own: float = 0.14         # correlation of `income`'s u with its next open-to-close return
    pair: float = 0.10        # share of the twins' spread that closes each bar

    def planted(self) -> tuple[str, ...]:
        return tuple(name for name in ("lead", "own", "pair") if getattr(self, name) > 0)


PLANTED, NONE = Effects(), Effects(0.0, 0.0, 0.0)


@dataclass(frozen=True)
class BenchMarket:
    bars: pd.DataFrame            # ticker, date, known_date (day numbers), open, high, low, close, volume, vwap
    splits: pd.DataFrame
    dividends: pd.DataFrame
    names: dict[str, str]         # role -> the made-up name the store shows
    days: np.ndarray              # the day number of each bar
    effects: Effects
    hidden: dict[str, np.ndarray] = field(repr=False)     # drivers and built-in states, one value per bar

    @property
    def tradeable(self) -> list[str]:
        return [self.names[role] for role in FUNDS]

    @property
    def references(self) -> list[str]:
        return [self.names[role] for role in REFERENCES]


def _garch(rng: np.random.Generator, n: int, daily_vol: float) -> tuple[np.ndarray, np.ndarray]:
    """Shocks with clustered volatility (GARCH(1,1) variance on Student-t draws of unit variance),
    and for each bar the variance of the NEXT bar's shock, which is known once the bar has ended."""
    alpha, beta = GARCH
    omega = daily_vol ** 2 * (1 - alpha - beta)
    draws = rng.standard_t(T_DOF, size=n) / np.sqrt(T_DOF / (T_DOF - 2))
    shocks, following = np.empty(n), np.empty(n)
    variance = daily_vol ** 2
    for t in range(n):
        shocks[t] = np.sqrt(variance) * draws[t]
        variance = omega + alpha * shocks[t] ** 2 + beta * variance
        following[t] = variance
    return shocks, following


def _ar1(rng: np.random.Generator, n: int, persistence: float) -> np.ndarray:
    """A standardised AR(1) series."""
    noise = rng.standard_normal(n) * np.sqrt(1 - persistence ** 2)
    out = np.empty(n)
    out[0] = rng.standard_normal()
    for t in range(1, n):
        out[t] = persistence * out[t - 1] + noise[t]
    return out


def _names(seed: int) -> tuple[dict[str, str], int]:
    """A made-up name for every role and the first day number, from the seed alone: the two
    markets of one seed show the same names and days."""
    rng = np.random.default_rng([seed, 99])
    names: dict[str, str] = {}
    for role in (*FUNDS, *REFERENCES):
        while True:
            name = "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), 6))
            if name not in names.values():
                break
        names[role] = name
    return names, int(rng.integers(1000, 100000))


def bench_market(seed: int = 0, effects: Effects = PLANTED, bars: int = BARS) -> BenchMarket:
    """The market of `seed` with `effects` planted. Every random draw is made whatever the
    effects are, in the same order, so two markets of one seed share every shock."""
    if bars < 100:
        raise ValueError("expected at least 100 bars")
    if not (0 <= effects.lead < 1 and 0 <= effects.own < 1 and 0 <= effects.pair < 1):
        raise ValueError("a strength is a number from 0 up to, not including, 1")
    n = bars
    rng = np.random.default_rng([seed, 2718])
    names, first_day = _names(seed)
    days = np.arange(first_day, first_day + n, dtype=np.int64)
    daily = MARKET_VOL / np.sqrt(252)
    hidden: dict[str, np.ndarray] = {}

    market_on, market_on_next = _garch(rng, n, daily * np.sqrt(OVERNIGHT))
    market_id, market_id_next = _garch(rng, n, daily * np.sqrt(1 - OVERNIGHT))
    level = {role: _ar1(rng, n, REFERENCE_PERSISTENCE) for role in REFERENCES}
    hidden["lead"] = level["gauge"]

    # the twins' spread: the same noise either way; with the effect a share of it closes each bar
    noise = rng.standard_normal(n) * SPREAD_NOISE
    spread = np.empty(n)
    spread[0] = noise[0] * SPREAD_START
    for t in range(1, n):
        spread[t] = (1 - effects.pair) * spread[t - 1] + noise[t]
    hidden["pair"] = spread
    step = np.concatenate(([0.0], np.diff(spread)))
    shared: dict[str, tuple[np.ndarray, np.ndarray]] = {}      # the twins' own noise, drawn once for both

    rows, dividends, splits = [], [], []
    split_bar = n // 3
    for role, (beta, own, drift, yield_, every) in FUNDS.items():
        own_daily = own / np.sqrt(252)
        if role in TWINS and shared:
            (own_on, own_on_next), (own_id, own_id_next) = shared["on"], shared["id"]
        else:
            own_on, own_on_next = _garch(rng, n, own_daily * np.sqrt(OVERNIGHT))
            own_id, own_id_next = _garch(rng, n, own_daily * np.sqrt(1 - OVERNIGHT))
            if role in TWINS:
                shared = {"on": (own_on, own_on_next), "id": (own_id, own_id_next)}
        overnight = beta * market_on + own_on
        intraday = drift / 252 + beta * market_id + own_id
        hidden[f"volatility:{names[role]}"] = np.sqrt(beta ** 2 * (market_on_next + market_id_next)
                                                      + own_on_next + own_id_next)
        pressure = rng.standard_normal(n)             # where the body sits in the day's range
        sigma = np.sqrt((beta ** 2 * daily ** 2 + own_daily ** 2) * (1 - OVERNIGHT))
        if role == LED_FUND:
            intraday[1:] += effects.lead / np.sqrt(1 - effects.lead ** 2) * sigma * level["gauge"][:-1]
        if role == OWN_FUND:
            hidden["own"] = pressure
            intraday[1:] += effects.own / np.sqrt(1 - effects.own ** 2) * sigma * pressure[:-1]
        if role in TWINS:
            intraday = intraday + (0.5 if role == "twin_a" else -0.5) * step

        close, open_, cash = np.empty(n), np.empty(n), np.zeros(n)
        previous = 20.0 + 80.0 * rng.random()
        offset = int(rng.integers(0, every))
        for t in range(n):
            gross_open = previous * np.exp(overnight[t])
            if t > 0 and (t + offset) % every == 0:
                cash[t] = round(yield_ * every / 252 * previous, 4)
            open_[t] = gross_open - cash[t]
            close[t] = gross_open * np.exp(intraday[t]) - cash[t]
            previous = close[t]
        scale = np.ones(n)
        if role == SPLIT_FUND:
            scale[split_bar:] = 0.5
            splits.append((names[role], int(days[split_bar]), 1, 2))
        open_, close, cash = open_ * scale, close * scale, cash * scale
        wiggle = np.abs(rng.standard_normal((2, n))) * own_daily * 0.5 + daily * 0.3
        shadows = wiggle[0] + wiggle[1]
        lower_share = 1.0 / (1.0 + np.exp(-SHADOW_STEEPNESS * pressure))
        high = np.maximum(open_, close) * (1 + shadows * (1 - lower_share))
        low = np.minimum(open_, close) * (1 - np.minimum(shadows * lower_share, 0.5))
        activity = _ar1(rng, n, VOLUME_PERSISTENCE)
        hidden[f"volume:{names[role]}"] = activity
        volume = np.round(np.exp(14 + 0.5 * activity) / scale)
        for t in np.flatnonzero(cash):
            dividends.append((names[role], int(days[t]), float(cash[t])))
        rows.append(pd.DataFrame({"ticker": names[role], "date": days, "known_date": days, "open": open_,
                                  "high": high, "low": low, "close": close, "volume": volume,
                                  "vwap": (open_ + close) / 2}))

    for role in REFERENCES:
        shown = 100.0 * np.exp(REFERENCE_SCALE * level[role])
        previous = np.concatenate(([shown[0]], shown[:-1]))
        hidden[f"level:{names[role]}"] = level[role]
        hidden[f"swing:{names[role]}"] = np.abs(level[role])
        rows.append(pd.DataFrame({"ticker": names[role], "date": days, "known_date": days, "open": previous,
                                  "high": np.maximum(previous, shown), "low": np.minimum(previous, shown),
                                  "close": shown, "volume": 1_000_000.0, "vwap": (previous + shown) / 2}))
    return BenchMarket(
        bars=pd.concat(rows, ignore_index=True),
        splits=pd.DataFrame(splits, columns=["ticker", "known_date", "split_from", "split_to"]),
        dividends=pd.DataFrame(dividends, columns=["ticker", "known_date", "cash_amount"]),
        names=names, days=days, effects=effects, hidden=hidden)


# ---------- the answers: what the market contains ----------

MATCH_THRESHOLD = 0.3                 # smallest rank correlation with a hidden series that counts as a match
STATE_WINDOWS = [1, 5, 20, 60]        # a built-in state is compared as it is and averaged over these bars
# the horizons over which each planted effect keeps at least about half its strength
HORIZONS = {"lead": [1, 20], "own": [1, 5], "pair": [1, 20]}


def relationships(market: BenchMarket) -> list[dict]:
    """Everything the market contains, as the relationships of a complete answers file
    (engine/agents/scoring.py): the planted effects, then what the generator builds in anyway.
    Each names its hidden series, the kind of outcome it moves, for which symbols and with
    which sign, and over which horizons."""
    n, e = market.names, market.effects
    out = []

    def add(rid, group, series, predicts, moves, note, horizons=None, windows=(1,)):
        out.append({"id": rid, "kind": "hidden_series", "group": group, "series": series, "predicts": predicts,
                    "moves": moves, "horizons": horizons, "windows": list(windows), "note": note})

    if e.lead > 0:
        add("lead", "planted", "lead", "forward_return", {n[LED_FUND]: 1},
            f"a high level of {n['gauge']} is followed by a higher return of {n[LED_FUND]}; strength {e.lead:g}, "
            "fading over a few bars", HORIZONS["lead"])
    if e.own > 0:
        add("own", "planted", "own", "forward_return", {n[OWN_FUND]: 1},
            f"a bar of {n[OWN_FUND]} whose body sits high in its range (long lower shadow, short upper one) is "
            f"followed by a higher return of {n[OWN_FUND]}; strength {e.own:g}, on the next bar only", HORIZONS["own"])
    if e.pair > 0:
        add("pair", "planted", "pair", "forward_return", {n["twin_a"]: -1, n["twin_b"]: 1},
            f"a high ratio of {n['twin_a']} to {n['twin_b']} is followed by a lower return of {n['twin_a']} and a "
            f"higher one of {n['twin_b']}; {e.pair:.0%} of the gap closes each bar", HORIZONS["pair"])
    for role in FUNDS:
        add(f"volatility-{n[role]}", "built_in", f"volatility:{n[role]}", "forward_volatility", {n[role]: 1},
            "volatility clusters", windows=STATE_WINDOWS)
        add(f"volume-{n[role]}", "built_in", f"volume:{n[role]}", "forward_volume", {n[role]: 1},
            "volume persists", windows=STATE_WINDOWS)
    for role in REFERENCES:
        add(f"reversion-{n[role]}", "built_in", f"level:{n[role]}", "forward_return", {n[role]: -1},
            "the reference series returns to its mean")
        add(f"swing-{n[role]}", "built_in", f"swing:{n[role]}", "forward_volatility", {n[role]: 1},
            "far from its mean, the reference series moves more")
    return out


# ---------- a plain search: the plainest signal that carries each effect ----------

PLAIN = {
    "lead": "the level of the leading series, against the led fund's return over the next bar",
    "own": "(lower shadow - upper shadow) / (high - low) of the fund's last bar, against its return over the next bar",
    "pair": "minus the 20-bar z-score of the log ratio of the two funds, against their relative return over 5 bars",
}


def plain_signals(market: BenchMarket, data) -> dict[str, tuple[np.ndarray, dict]]:
    """For each effect, the plainest signal that carries it on `data` (the market's bars as the
    engine holds them, engine.sandbox.build_market) and the outcome to test it against:
    {effect: (one value per bar, outcome)}. The same signals exist in a market without the
    effects, where they predict nothing."""
    n = market.names
    o, h, l, c = (data.column(n[OWN_FUND], f) for f in ("open", "high", "low", "close"))
    ratio = pd.Series(np.log(data.column(n["twin_a"]) / data.column(n["twin_b"])))
    spread = ratio.rolling(20)
    return {
        "lead": (data.column(n["gauge"]), {"kind": "forward_return", "symbol": n[LED_FUND], "horizon": 1}),
        "own": (((np.minimum(o, c) - l) - (h - np.maximum(o, c))) / (h - l),
                {"kind": "forward_return", "symbol": n[OWN_FUND], "horizon": 1}),
        "pair": (-((ratio - spread.mean()) / spread.std()).to_numpy(),
                 {"kind": "forward_relative_return", "symbol": n["twin_a"], "symbol_b": n["twin_b"], "horizon": 5}),
    }


def plain_search(market: BenchMarket, held_back: int = HELD_BACK, *, samples: int | None = None) -> dict:
    """What the plain signal of each effect measures in this market: its rank correlation on
    the finder's bars, the same on the bars held back, and whether the engine's rule would
    confirm it (engine/confirmation.py). Measured as registration measures a signal: on the
    finder's bars from data that ends at its cap, and on the held-back bars with values and
    outcomes from the whole history."""
    from ..confirmation import CONFIRMED, confirmation
    from ..measure import BOOTSTRAP_SAMPLES, measure_signal
    from ..outcomes import OutcomeSpec, baseline_values, outcome_values
    from ..sandbox import build_market

    samples = BOOTSTRAP_SAMPLES if samples is None else samples
    seen = len(market.days) - held_back
    if seen < 1 or held_back < 1:
        raise ValueError("a plain search needs bars to search and bars held back")
    cap = int(market.days[seen - 1])
    whole = build_market(market.bars, market.splits, market.dividends, "disguised")
    finder = build_market(market.bars[market.bars["date"] <= cap], market.splits[market.splits["known_date"] <= cap],
                          market.dividends[market.dividends["known_date"] <= cap], "disguised")
    later, own = plain_signals(market, whole), plain_signals(market, finder)
    out = {}
    for effect, (values, outcome) in own.items():
        spec = OutcomeSpec(outcome["kind"], outcome["symbol"], outcome["horizon"], outcome.get("symbol_b"))
        found = measure_signal(values, outcome_values(finder, spec), baseline_values(finder, spec), finder.labels(),
                               False, spec.horizon, samples=samples)
        held = measure_signal(later[effect][0][seen:], outcome_values(whole, spec)[seen:],
                              baseline_values(whole, spec)[seen:], whole.labels()[seen:], False, spec.horizon,
                              samples=samples)
        status = confirmation({"measurements": found, "unseen": {"measurements": held}})
        out[effect] = {"signal": PLAIN[effect], "outcome": outcome, "planted": effect in market.effects.planted(),
                       "rank_correlation": found["rank_correlation"],
                       "held_back_rank_correlation": held["rank_correlation"],
                       "held_back_range_90": held["rank_correlation_range_90"],
                       "confirmed": status["status"] == CONFIRMED}
    return out
