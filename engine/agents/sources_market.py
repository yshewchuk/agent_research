"""Daily markets with made-up series for the sources benchmark (`--suite sources`).

Reuses the HAR-GARCH / HAR-MEM fund background and price-only effects from
`graded_market.py`, and adds made-up series entering through the normal
`series_daily` + catalogue door (`engine/series.py`):

- `rates` (8 closely related maturities, known the next trading day, ~2.5% bond
  holidays, one late-starting maturity `RATE.2M`, and one real rate `REAL.10Y`
  with an explicit `published_from` date):
      RATE.3M, RATE.1Y, RATE.2Y, RATE.5Y, RATE.10Y, RATE.30Y, RATE.2M, REAL.10Y
- `vol` (3 per-fund implied-volatility series for each of the 20 tradeable
  funds, known the same day after the close, ~1.5% missing quote days):
      <FUND>.IV30    mostly repeats that fund's 20-bar realised volatility
      <FUND>.IVTERM  90-day minus 30-day term slope (inverts in vol spikes)
      <FUND>.IVSKEW  30-day downside minus upside skew

Every series has neutral names, units and descriptions that are identical
whether or not it carries a planted effect (and identical on the paired empty
market).

Each planted market holds 10 independent effects on 16 disjoint tradeable funds
(leaving 4 clean decoy funds):

  5 series-only effects (1 at each of the 5 strength tiers, 4 on later returns):
    rate_move      5-bar change in a maturity, curve slope, or breakeven -> return
    rate_spread    20-bar z-score of curve slope, butterfly, or breakeven -> return
    iv_vrp         fund's IV30 relative to realised volatility (VRP) -> return
    iv_surface     fund's independent IVSKEW or IVTERM component -> return
    iv_excess_vol  fund's independent IV component -> excess 5-bar volatility

  5 price-only effects (1 at each of the 5 strength tiers, reused from `graded`):
    own_price, lead, pair, group, part_time

No effect is planted on the other series (unused maturities including the late
starter, and all `vol` series on unplanted funds). They can still carry
information beyond prices: unused maturities share the level, slope and
curvature factors with the planted rates. What the study measured
(`tests/study_sources_bench.py`, on empty markets) is that formulas on such
series confirm at about the chance rate. Across every aligned 5-seed block,
each of the 10 kinds appears once at every strength tier.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..sandbox.market import place_series
from ..series import SAME_DAY, entry as catalogue_entry
from .bench_market import BARS, HELD_BACK, STATE_WINDOWS
from .graded_market import (
    DAILY,
    FUNDS,
    GROUP_SIZE,
    REFERENCES,
    STRENGTH as GRADED_STRENGTH,
    TARGET_CORR,
    TIERS,
    WICK,
    GradedEffect,
    _BURN,
    _bars_of,
    _clip,
    _gap_causal_single,
    _group_gap_causal,
    _har_garch_returns,
    _har_mem_volume,
    _lag,
    _make_names,
    _mean,
    _norm_by_rms,
    _pair_gap_causal,
    _pair_z_causal,
    _part_time_state,
    _pct,
    _prices,
    _safe_div,
    _shadow_balance,
    _std,
    observable as graded_observable,
)

GENERATOR_VERSION = "1"

SERIES_KINDS = ("rate_move", "rate_spread", "iv_vrp", "iv_surface", "iv_excess_vol")
PRICE_KINDS = ("own_price", "lead", "pair", "group", "part_time")
KINDS = SERIES_KINDS + PRICE_KINDS

# Realistic series timing and missingness parameters.
LATE_START = 1200             # RATE.2M starts late (~800 visible + 750 held-back bars)
PUBLISHED_OFFSET = 250        # REAL.10Y publication begins one year after first_day
RATE_HOLIDAY_PROB = 0.025     # bond-market holidays across the whole curve
RATE_SINGLE_GAP_PROB = 0.005  # occasional single-maturity missing days
VOL_GAP_PROB = 0.015          # per-fund missing option-quote days

# Implied-volatility surface coupling parameters (strictly causal).
_ALPHA_VRP = 0.09             # log(IV30 / RV20) SD -> corr(IV30, RV20) ~ 0.94-0.95
_TERM_RV_COEF = 0.22          # IVTERM loading on (RV60 - RV5)
_TERM_IDIO_SD = 0.014         # IVTERM independent component SD
_SKEW_RET_COEF = 0.12         # IVSKEW loading on -5-bar return
_SKEW_IDIO_SD = 0.014         # IVSKEW independent component SD

RATES_KNOWN = "the next trading day: values are published after the close"
RATES_UNIT = "percent a year"
VOL_UNIT = "annualised volatility, as a fraction (0.15 is 15 percent)"

# (name, maturity_years, kind, description, starts_late, published_offset)
RATES_SPECS: tuple[tuple[str, float, str, str, bool, int | None], ...] = (
    ("RATE.2M",  2.0 / 12.0, "nominal", "par rate at a constant maturity of 2 months", True,  None),
    ("RATE.3M",  0.25,       "nominal", "par rate at a constant maturity of 3 months", False, None),
    ("RATE.1Y",  1.0,        "nominal", "par rate at a constant maturity of 1 year",   False, None),
    ("RATE.2Y",  2.0,        "nominal", "par rate at a constant maturity of 2 years",  False, None),
    ("RATE.5Y",  5.0,        "nominal", "par rate at a constant maturity of 5 years",  False, None),
    ("RATE.10Y", 10.0,       "nominal", "par rate at a constant maturity of 10 years", False, None),
    ("RATE.30Y", 30.0,       "nominal", "par rate at a constant maturity of 30 years", False, None),
    ("REAL.10Y", 10.0,       "real",    "par real rate at a constant maturity of 10 years", False, PUBLISHED_OFFSET),
)

VOL_MEASURES: dict[str, tuple[str, str]] = {
    "IV30":   ("30-day implied volatility of {fund}", VOL_UNIT),
    "IVTERM": ("term-structure slope of {fund} implied volatility: 90-day minus 30-day",
               "annualised volatility, as a fraction"),
    "IVSKEW": ("30-day implied volatility skew of {fund}: downside minus upside delta",
               "annualised volatility, as a fraction"),
}

# Strength tables per series kind across the five tiers (strong ~0.15, clear ~0.11,
# moderate ~0.075, faint ~0.05, weak ~0.03). Calibrated offline over 200 seeds.
SERIES_STRENGTH: dict[str, tuple[float, ...]] = {
    "rate_move":     (0.150, 0.109, 0.074, 0.050, 0.030),
    "rate_spread":   (0.150, 0.109, 0.074, 0.050, 0.030),
    "iv_vrp":        (0.145, 0.106, 0.072, 0.048, 0.029),
    "iv_surface":    (0.148, 0.108, 0.073, 0.049, 0.029),
    "iv_excess_vol": (0.142, 0.104, 0.071, 0.047, 0.028),
}


@dataclass(frozen=True)
class SourcesEffect:
    kind: str
    tier: str
    target: str
    source: str
    effect_source: str = "series"       # "series" or "price", or "stocks" (stocks_market.py)
    version: int = 0
    sign: int = 1
    window: int = 20
    horizon: int = 1
    mode: str = ""
    state_sign: int = 1
    funds: tuple[str, ...] = ()
    series_used: tuple[str, ...] = ()
    predicts: str = ""                  # the outcome of a "stocks" effect, which its kind does not say

    @property
    def id(self) -> str:
        return f"planted-{self.kind}-{self.target}"

    def as_graded(self) -> GradedEffect:
        return GradedEffect(
            kind=self.kind, tier=self.tier, target=self.target, source=self.source,
            version=self.version, sign=self.sign, window=self.window, horizon=self.horizon,
            mode=self.mode, state_sign=self.state_sign, funds=self.funds,
        )

    def meta(self) -> dict:
        doc = {
            "effect": self.kind,
            "tier": self.tier,
            "effect_source": self.effect_source,
            "source": self.source,
            "version": self.version,
            "sign": self.sign,
            "window": self.window,
            "horizon": self.horizon,
            "mode": self.mode,
            "state_sign": self.state_sign,
        }
        if self.funds:
            doc["funds"] = list(self.funds)
        if self.series_used:
            doc["series_used"] = list(self.series_used)
        if self.predicts:
            doc["outcome"] = self.predicts
        return doc


@dataclass
class SourcesMarket:
    bars: pd.DataFrame
    splits: pd.DataFrame
    dividends: pd.DataFrame
    series: pd.DataFrame
    catalogue: dict[str, dict]
    days: np.ndarray
    tradeable: list[str]
    references: list[str]
    effects: list[SourcesEffect]
    hidden: dict[str, np.ndarray]
    generator_version: str = GENERATOR_VERSION

    def relationships(self) -> list[dict]:
        rows = []
        for e in self.effects:
            if e.kind == "iv_excess_vol":
                predicts = "forward_volatility"
                moves = {e.target: 1}
            elif e.predicts in ("forward_volatility", "forward_volume"):
                predicts = e.predicts
                moves = {e.target: 1}
            elif e.kind == "pair" or e.predicts == "forward_relative_return":
                predicts = "forward_return"
                moves = {e.funds[0]: 1, e.funds[1]: -1}
            elif e.kind == "group":
                predicts = "forward_return"
                moves = {s: 1 for s in e.funds}
            elif e.predicts not in ("", "forward_return"):
                raise ValueError(f"{e.id}: no relationship is written for an effect on {e.predicts!r}")
            else:
                predicts = "forward_return"
                moves = {e.target: 1}
            rows.append({
                "id": e.id,
                "kind": "hidden_series",
                "series": e.id,
                "group": "planted",
                "predicts": predicts,
                "moves": moves,
                "horizons": [1, 20],
                "note": f"{e.kind} v{e.version} on {e.target} ({e.tier}, {e.effect_source})",
                **e.meta(),
            })
        for symbol in self.tradeable + self.references:
            for fld in ("volatility", "volume"):
                rows.append({
                    "id": f"{fld}-{symbol}",
                    "kind": "hidden_series",
                    "group": "built_in",
                    "series": f"{fld}:{symbol}",
                    "predicts": f"forward_{fld}",
                    "moves": {symbol: 1},
                    "windows": list(STATE_WINDOWS),
                    "note": f"{fld} persists",
                })
        return rows


def mix(seed: int) -> list[tuple[str, str, str]]:
    """Assign strength tiers across an aligned block of five seeds.

    Returns 10 (effect_source, kind, tier) tuples: 5 series effects (one per
    tier) and 5 price effects (one per tier). Across five consecutive seeds
    starting at a multiple of 5, each kind appears once at every strength tier.
    """
    deck, hand = divmod(seed, 5)
    rng = np.random.default_rng([deck, 2029])
    out: list[tuple[str, str, str]] = []
    for eff_src, kinds in (("series", SERIES_KINDS), ("price", PRICE_KINDS)):
        r = rng.permutation(5)
        c = rng.permutation(5)
        for j, kind in enumerate(kinds):
            out.append((eff_src, kind, TIERS[int((r[hand] + c[j]) % 5)]))
    return out


# ---------- causal helpers ----------

def _ar1(rng: np.random.Generator, n: int, phi: float, sd: float = 1.0, mean: float = 0.0,
         burn: int = _BURN, init: float | None = None) -> np.ndarray:
    """Stationary AR(1) with marginal SD `sd` (when `init` is None) or step SD `sd`."""
    total = n + burn
    eps = rng.normal(size=total)
    step = sd * np.sqrt(max(1e-12, 1.0 - phi * phi)) if init is None else sd
    x = np.empty(total, dtype=np.float64)
    val = (0.0 if init is None else float(init - mean))
    for t in range(total):
        val = phi * val + step * eps[t]
        x[t] = mean + val
    return x[burn:]


def _trailing_rv(close: np.ndarray, window: int) -> np.ndarray:
    """Strictly causal annualised trailing realised volatility from closes alone."""
    lr = np.r_[np.nan, np.log(close[1:] / close[:-1])]
    s = pd.Series(lr)
    rv = s.rolling(window, min_periods=window).std().to_numpy(dtype=np.float64) * np.sqrt(252.0)
    warm = s.expanding(min_periods=5).std().to_numpy(dtype=np.float64) * np.sqrt(252.0)
    rv = np.where(np.isfinite(rv) & (rv > 1e-6), rv, warm)
    rv = np.where(np.isfinite(rv) & (rv > 1e-6), rv, DAILY * np.sqrt(252.0))
    return np.clip(rv, 0.05, 1.50)


def _ffill(values: np.ndarray) -> np.ndarray:
    return pd.Series(values, dtype=np.float64).ffill().to_numpy(dtype=np.float64)


def _zscore_causal(values: np.ndarray, window: int, limit: float = 3.0) -> np.ndarray:
    m = _mean(values, window)
    sd = _std(values, window)
    return _clip(_safe_div(values - m, sd), limit)


def _diff(values: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(values, dtype=np.float64).diff(n).to_numpy(dtype=np.float64)


def _ref_ffill(data, name: str) -> np.ndarray:
    if name not in data.reference:
        return np.full(len(data), np.nan, dtype=np.float64)
    return _ffill(data.reference[name])


def _iv_vrp_raw(data, sym: str) -> np.ndarray:
    iv30 = data.reference.get(f"{sym}.IV30")
    if iv30 is None:
        return np.full(len(data), np.nan, dtype=np.float64)
    rv20 = _trailing_rv(data.column(sym, "close"), 20)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(np.isfinite(iv30) & (iv30 > 0) & np.isfinite(rv20) & (rv20 > 0),
                         np.log(iv30 / rv20), np.nan)
    return _ffill(ratio)


def _iv_term_raw(data, sym: str) -> np.ndarray:
    term = data.reference.get(f"{sym}.IVTERM")
    if term is None:
        return np.full(len(data), np.nan, dtype=np.float64)
    c = data.column(sym, "close")
    rv5, rv60 = _trailing_rv(c, 5), _trailing_rv(c, 60)
    adj = np.where(np.isfinite(term), term - _TERM_RV_COEF * (rv60 - rv5), np.nan)
    return _ffill(adj)


def _iv_skew_raw(data, sym: str) -> np.ndarray:
    skew = data.reference.get(f"{sym}.IVSKEW")
    if skew is None:
        return np.full(len(data), np.nan, dtype=np.float64)
    c = data.column(sym, "close")
    r5 = np.nan_to_num(_pct(c, 5), nan=0.0)
    adj = np.where(np.isfinite(skew), skew + _SKEW_RET_COEF * r5, np.nan)
    return _ffill(adj)


def _rate_move_feature(version: int, r2: np.ndarray, r10: np.ndarray, real10: np.ndarray,
                       window: int) -> np.ndarray:
    if version == 0:
        base = r2
    elif version == 1:
        base = r10 - r2
    else:
        base = r10 - real10
    return _norm_by_rms(_diff(base, window), 40, 3.0)


def _rate_spread_feature(version: int, r3m: np.ndarray, r2: np.ndarray, r5: np.ndarray,
                         r10: np.ndarray, real10: np.ndarray, window: int) -> np.ndarray:
    """Short-horizon curve shape deviation across closely related maturities.

    Detrending the multi-maturity spread against its own `window`-bar moving
    average keeps autocorrelation low so the planted return shift does not
    leak into target-fund momentum, while still requiring multiple maturities.
    """
    if version == 0:
        base = r10 - r3m
    elif version == 1:
        base = 2.0 * r5 - r2 - r10
    else:
        base = r10 - real10
    return _norm_by_rms(base - _mean(base, window), 40, 3.0)


def observable(e: SourcesEffect, data):
    """Reconstruct the ideal observable signal solely from bars and offered series."""
    if e.effect_source == "price":
        return graded_observable(e.as_graded(), data)

    if e.kind == "rate_move":
        r2 = _ref_ffill(data, "RATE.2Y")
        r10 = _ref_ffill(data, "RATE.10Y")
        real10 = _ref_ffill(data, "REAL.10Y")
        return e.sign * _rate_move_feature(e.version, r2, r10, real10, e.window)

    if e.kind == "rate_spread":
        r3m = _ref_ffill(data, "RATE.3M")
        r2 = _ref_ffill(data, "RATE.2Y")
        r5 = _ref_ffill(data, "RATE.5Y")
        r10 = _ref_ffill(data, "RATE.10Y")
        real10 = _ref_ffill(data, "REAL.10Y")
        return e.sign * _rate_spread_feature(e.version, r3m, r2, r5, r10, real10, e.window)

    if e.kind == "iv_vrp":
        raw = _iv_vrp_raw(data, e.target)
        if e.version == 0:
            return e.sign * _zscore_causal(raw, e.window, 3.0)
        if e.version == 1:
            return e.sign * _norm_by_rms(_diff(raw, 3), 40, 3.0)
        return e.sign * _zscore_causal(raw, e.window, 3.0)

    if e.kind == "iv_surface":
        if e.version == 0:
            return e.sign * _zscore_causal(_iv_skew_raw(data, e.target), e.window, 3.0)
        if e.version == 1:
            return e.sign * _zscore_causal(_iv_term_raw(data, e.target), e.window, 3.0)
        return e.sign * _norm_by_rms(_diff(_iv_skew_raw(data, e.target), 3), 40, 3.0)

    if e.kind == "iv_excess_vol":
        if e.version == 0:
            raw = _iv_vrp_raw(data, e.target)
        elif e.version == 1:
            raw = _iv_term_raw(data, e.target)
        else:
            raw = _iv_skew_raw(data, e.target)
        return e.sign * _zscore_causal(raw, e.window, 2.5)

    raise ValueError(f"unknown sources effect kind {e.kind!r}")


# ---------- series builders ----------

def _build_rates(rng: np.random.Generator, days: np.ndarray) -> tuple[pd.DataFrame, dict[str, dict], dict[str, np.ndarray]]:
    """Generate the 8-maturity synthetic yield curve with bond holidays, a late starter,
    and next-day known dates. Returns (rows_df, catalogue, placed_ffilled)."""
    n = len(days)
    # Slow Nelson-Siegel curve factors (level, slope, curvature) + breakeven inflation.
    level = _ar1(rng, n, phi=0.997, sd=0.045, mean=3.6, init=3.6)
    slope = _ar1(rng, n, phi=0.992, sd=0.040, mean=-1.1, init=-1.1)
    curv = _ar1(rng, n, phi=0.985, sd=0.045, mean=0.0, init=0.0)
    breakeven = _ar1(rng, n, phi=0.993, sd=0.030, mean=2.1, init=2.1)

    lam = 0.55
    # Bond-market holidays shared across the curve; never drop the first day, late start, or last 5 days.
    holiday = rng.random(n) < RATE_HOLIDAY_PROB
    holiday[0] = False
    holiday[LATE_START] = False
    holiday[-5:] = False

    frames: list[pd.DataFrame] = []
    cat: dict[str, dict] = {}
    placed_ff: dict[str, np.ndarray] = {}
    raw_nominal: dict[str, np.ndarray] = {}

    for name, tau, kind, what, starts_late, pub_offset in RATES_SPECS:
        idio = _ar1(rng, n, phi=0.92, sd=0.012, mean=0.0, init=0.0)
        if kind == "nominal":
            x = lam * tau
            f1 = (1.0 - np.exp(-x)) / x
            f2 = f1 - np.exp(-x)
            vals = np.clip(level + f1 * slope + f2 * curv + idio, 0.05, 12.0)
            raw_nominal[name] = vals
        else:
            vals = np.clip(raw_nominal["RATE.10Y"] - breakeven + idio, -3.0, 8.0)

        gap = holiday | (rng.random(n) < RATE_SINGLE_GAP_PROB)
        first_idx = LATE_START if starts_late else 0
        gap[first_idx] = False
        gap[-5:] = False
        keep = (~gap) & (np.arange(n) >= first_idx)

        d_keep = days[keep]
        k_keep = d_keep + 1            # known the next trading day, after the close
        v_keep = np.round(vals[keep], 4)

        frames.append(pd.DataFrame({
            "ticker": name,
            "date": d_keep,
            "known_date": k_keep,
            "value": v_keep,
        }))
        pub_from = int(days[first_idx + pub_offset]) if pub_offset is not None else None
        cat[name] = catalogue_entry(
            what=what, unit=RATES_UNIT, source="rates",
            first_day=int(d_keep[0]), last_day=int(d_keep[-1]),
            known=RATES_KNOWN, published_from=pub_from,
        )
        placed = place_series(days, k_keep, d_keep, v_keep)
        placed_ff[name] = _ffill(placed)

    return pd.concat(frames, ignore_index=True), cat, placed_ff


def _build_vol_series(
    days: np.ndarray,
    funds: list[str],
    closes: dict[str, np.ndarray],
    mu_vrp: np.ndarray,
    u_vrp: np.ndarray,
    u_term: np.ndarray,
    u_skew: np.ndarray,
    vol_missing: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Build per-fund IV30, IVTERM and IVSKEW strictly causally from final closes and
    exogenous surface factors, omitting missing quote days."""
    frames: list[pd.DataFrame] = []
    cat: dict[str, dict] = {}
    for i, sym in enumerate(funds):
        c = closes[sym]
        rv5 = _trailing_rv(c, 5)
        rv20 = _trailing_rv(c, 20)
        rv60 = _trailing_rv(c, 60)
        r5 = np.nan_to_num(_pct(c, 5), nan=0.0)

        iv30 = np.clip(rv20 * np.exp(mu_vrp[i] + _ALPHA_VRP * u_vrp[i]), 0.03, 2.00)
        ivterm = np.clip(0.012 + _TERM_RV_COEF * (rv60 - rv5) + _TERM_IDIO_SD * u_term[i], -0.40, 0.40)
        ivskew = np.clip(0.035 - _SKEW_RET_COEF * r5 + _SKEW_IDIO_SD * u_skew[i], -0.25, 0.50)

        keep = ~vol_missing[i]
        d_keep = days[keep]
        for measure, vals in (("IV30", iv30), ("IVTERM", ivterm), ("IVSKEW", ivskew)):
            name = f"{sym}.{measure}"
            what_tpl, unit = VOL_MEASURES[measure]
            frames.append(pd.DataFrame({
                "ticker": name,
                "date": d_keep,
                "known_date": d_keep,
                "value": vals[keep],
            }))
            cat[name] = catalogue_entry(
                what=what_tpl.format(fund=sym), unit=unit, source="vol",
                first_day=int(d_keep[0]), last_day=int(d_keep[-1]),
                known=SAME_DAY, published_from=None, fund=sym,
            )

    return pd.concat(frames, ignore_index=True), cat


# ---------- market builder ----------

def price_spec(rng: np.random.Generator, kind: str, tier: str, order: list[str], cursor: int,
               sgn: int, ref: str) -> tuple[SourcesEffect, int]:
    """Draw one price-only effect on the next free funds of `order`: the effect, and where the free ones begin."""
    if kind == "own_price":
        target = order[cursor]
        cursor += 1
        ver = int(rng.integers(0, 3))
        effect = SourcesEffect(kind, tier, target, target, effect_source="price",
                               version=ver, sign=sgn, window=40, horizon=1)
    elif kind == "lead":
        leader, target = order[cursor], order[cursor + 1]
        cursor += 2
        ver = int(rng.integers(0, 3))
        effect = SourcesEffect(kind, tier, target, leader, effect_source="price",
                               version=ver, sign=sgn, window=40, horizon=1)
    elif kind == "pair":
        a, b = order[cursor], order[cursor + 1]
        cursor += 2
        ver = int(rng.integers(0, 3))
        win = int(rng.choice([15, 20, 30])) if ver == 0 else 40
        h = 5 if ver == 0 else 1
        effect = SourcesEffect(kind, tier, a, b, effect_source="price",
                               version=ver, sign=sgn, window=win, horizon=h, funds=(a, b))
    elif kind == "group":
        gfunds = tuple(order[cursor:cursor + GROUP_SIZE])
        cursor += GROUP_SIZE
        ver = int(rng.integers(0, 3))
        effect = SourcesEffect(kind, tier, gfunds[0], gfunds[0], effect_source="price",
                               version=ver, sign=sgn, window=40, horizon=1, funds=gfunds)
    elif kind == "part_time":
        target = order[cursor]
        cursor += 1
        ver = int(rng.integers(0, 3))
        mode = str(rng.choice(["gate", "reverse"]))
        state_sign = int(rng.choice([-1, 1]))
        win = int([rng.choice([20, 30]), rng.choice([5, 10, 15]), rng.choice([15, 20])][ver])
        src = ref if ver == 1 else target
        effect = SourcesEffect(kind, tier, target, src, effect_source="price",
                               version=ver, sign=sgn, window=win, horizon=1,
                               mode=mode, state_sign=state_sign)
    else:
        raise ValueError(kind)
    return effect, cursor


def plant_price_effect(e: SourcesEffect, t_idx: int, names: list[str], starts: np.ndarray, body: np.ndarray,
                       overnight: np.ndarray, upper: np.ndarray, lower: np.ndarray, log_vol: np.ndarray,
                       ref_closes: dict[str, np.ndarray], hidden: dict[str, np.ndarray]) -> None:
    """Plant one price-only effect in the background draws, with `graded_market`'s mechanics and strengths,
    and keep its shift in `hidden`."""
    if e.kind == "own_price":
        i = names.index(e.target)
        if e.version == 0:
            x = np.nan_to_num(e.sign * _norm_by_rms(body[i], 40, 3.0))
            shift = DAILY * GRADED_STRENGTH["own_price_body"][t_idx] * x
            overnight[i, 2:] += shift[:-2]
        elif e.version == 1:
            x = np.nan_to_num(e.sign * _clip(_shadow_balance(upper[i], lower[i]), 3.0))
            shift = DAILY * GRADED_STRENGTH["own_price_shadow"][t_idx] * x
            overnight[i, 2:] += shift[:-2]
        else:
            overnight[i], shift = _gap_causal_single(
                float(starts[i]), body[i], overnight[i], e.sign, GRADED_STRENGTH["own_price_gap"][t_idx],
            )
        hidden[e.id] = shift

    elif e.kind == "lead":
        i, j = names.index(e.target), names.index(e.source)
        _, cj = _prices(float(starts[j]), body[j], overnight[j])
        rj = _pct(cj, 1)
        strength = GRADED_STRENGTH["lead"][t_idx]
        if e.version == 0:
            x = np.nan_to_num(e.sign * _norm_by_rms(rj, 40, 3.0))
            shift = DAILY * strength * x
            overnight[i, 2:] += shift[:-2]
            hidden[e.id] = shift
        elif e.version == 1:
            base = np.nan_to_num(e.sign * _norm_by_rms(rj, 40, 3.0))
            x = np.nan_to_num(_lag(base, 1))
            shift = DAILY * strength * x
            overnight[i, 2:] += shift[:-2]
            hidden[e.id] = shift
            extra = DAILY * strength * base
            hidden[f"{e.id}:2"] = (1.0 + shift) * (1.0 + extra) - 1.0
        else:
            x = np.nan_to_num(e.sign * _norm_by_rms(body[j], 40, 3.0))
            shift = DAILY * strength * x
            overnight[i, 2:] += shift[:-2]
            hidden[e.id] = shift

    elif e.kind == "pair":
        ia, ib = names.index(e.funds[0]), names.index(e.funds[1])
        if e.version == 0:
            overnight[ia], overnight[ib], shift = _pair_z_causal(
                float(starts[ia]), float(starts[ib]), body[ia], body[ib],
                overnight[ia], overnight[ib], e.window, e.sign, GRADED_STRENGTH["pair_z"][t_idx],
            )
        elif e.version == 1:
            x = np.nan_to_num(e.sign * _norm_by_rms(body[ia] - body[ib], 40, 3.0))
            shift = DAILY * GRADED_STRENGTH["pair_fast"][t_idx] * x
            overnight[ia, 2:] += 0.5 * shift[:-2]
            overnight[ib, 2:] -= 0.5 * shift[:-2]
        else:
            overnight[ia], overnight[ib], shift = _pair_gap_causal(
                overnight[ia], overnight[ib], e.sign, GRADED_STRENGTH["pair_fast"][t_idx],
            )
        hidden[e.id] = shift

    elif e.kind == "group":
        idxs = [names.index(s) for s in e.funds]
        strength = GRADED_STRENGTH["group_shadow" if e.version == 1 else "group_ret"][t_idx]
        if e.version in (0, 1):
            if e.version == 0:
                mat = np.stack([_norm_by_rms(body[idx], 40, 3.0) for idx in idxs], axis=0)
            else:
                mat = np.stack([_clip(_shadow_balance(upper[idx], lower[idx]), 3.0) for idx in idxs], axis=0)
            any_ok = np.any(np.isfinite(mat), axis=0)
            mean = np.full((1, mat.shape[1]), np.nan, dtype=np.float64)
            if np.any(any_ok):
                mean[0, any_ok] = np.nanmean(mat[:, any_ok], axis=0)
            centered = np.nan_to_num(_clip(e.sign * (mat - mean), 3.0))
            shifts = DAILY * strength * centered
            for k, idx in enumerate(idxs):
                overnight[idx, 2:] += shifts[k, :-2]
        else:
            ons_sub, shifts = _group_gap_causal(overnight[idxs], e.sign, strength)
            for k, idx in enumerate(idxs):
                overnight[idx] = ons_sub[k]
        hidden[e.id] = shifts[0]
        for k, sym in enumerate(e.funds):
            hidden[f"{e.id}:{sym}"] = shifts[k]

    elif e.kind == "part_time":
        i = names.index(e.target)
        ref_c = ref_closes[e.source] if e.source in ref_closes else _prices(float(starts[i]), body[i], overnight[i])[1]
        width = np.abs(body[i]) + upper[i] + lower[i]
        v_cur = np.round(np.exp(log_vol[i]))
        st = _part_time_state(e.as_graded(), width, v_cur, ref_c)
        base = e.sign * _norm_by_rms(body[i], 40, 3.0)
        if e.mode == "reverse":
            x = np.where(np.isfinite(st) & np.isfinite(base), base * np.where(st > 0.5, 1.0, -1.0), 0.0)
            strength = GRADED_STRENGTH["part_time_reverse"][t_idx]
        else:
            x = np.where(np.isfinite(st) & np.isfinite(base) & (st > 0.5), base, 0.0)
            strength = GRADED_STRENGTH["part_time_gate"][t_idx]
        shift = DAILY * strength * x
        overnight[i, 2:] += shift[:-2]
        hidden[e.id] = shift


def fund_bars(names: list[str], days: np.ndarray, starts: np.ndarray, body: np.ndarray, overnight: np.ndarray,
              upper: np.ndarray, lower: np.ndarray, log_vol: np.ndarray) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """The funds' daily bars, and each one's closes."""
    volume = np.round(np.exp(log_vol))
    rows = []
    final_closes: dict[str, np.ndarray] = {}
    for i, name in enumerate(names):
        o, c = _prices(float(starts[i]), body[i], overnight[i])
        final_closes[name] = c
        hi = np.maximum(o, c) + o * upper[i]
        lo = np.maximum(1e-6, np.minimum(o, c) - o * np.minimum(lower[i], 0.45))
        rows.append(pd.DataFrame({
            "ticker": name, "date": days, "known_date": days,
            "open": o, "high": hi, "low": lo, "close": c,
            "volume": volume[i], "vwap": (o + c) / 2.0,
        }))
    return pd.concat(rows, ignore_index=True), final_closes


def sources_market(seed: int = 0, *, planted: bool = True) -> SourcesMarket:
    """Build one sources benchmark market (20 funds, 2 refs, 8 rates + 60 vol series)."""
    rng = np.random.default_rng([seed, 2411])
    size = FUNDS + REFERENCES
    names = _make_names(rng, size)
    first = int(rng.integers(1000, 100000))
    days = np.arange(first, first + BARS, dtype=np.int64)
    funds, refs = names[:FUNDS], names[FUNDS:]
    order = [funds[i] for i in rng.permutation(FUNDS)]

    plan = mix(seed)
    cursor = 0
    specs: list[SourcesEffect] = []

    for eff_src, kind, tier in plan:
        sgn = int(rng.choice([-1, 1]))
        ref = str(rng.choice(refs))
        if kind == "rate_move":
            target = order[cursor]
            cursor += 1
            ver = int(rng.integers(0, 3))
            win = int(rng.choice([3, 5]))
            used = (("RATE.2Y",) if ver == 0 else ("RATE.10Y", "RATE.2Y") if ver == 1
                    else ("RATE.10Y", "REAL.10Y"))
            specs.append(SourcesEffect(kind, tier, target, used[0], effect_source="series",
                                       version=ver, sign=sgn, window=win, horizon=1, series_used=used))
        elif kind == "rate_spread":
            target = order[cursor]
            cursor += 1
            ver = int(rng.integers(0, 3))
            win = int(rng.choice([5, 8]))
            used = (("RATE.10Y", "RATE.3M") if ver == 0 else ("RATE.2Y", "RATE.5Y", "RATE.10Y") if ver == 1
                    else ("RATE.10Y", "REAL.10Y"))
            specs.append(SourcesEffect(kind, tier, target, used[0], effect_source="series",
                                       version=ver, sign=sgn, window=win, horizon=1, series_used=used))
        elif kind == "iv_vrp":
            target = order[cursor]
            cursor += 1
            ver = int(rng.integers(0, 3))
            win = 60 if ver == 0 else (3 if ver == 1 else 20)
            specs.append(SourcesEffect(kind, tier, target, f"{target}.IV30", effect_source="series",
                                       version=ver, sign=sgn, window=win, horizon=1,
                                       series_used=(f"{target}.IV30",)))
        elif kind == "iv_surface":
            target = order[cursor]
            cursor += 1
            ver = int(rng.integers(0, 3))
            win = 60 if ver in (0, 1) else 3
            sname = f"{target}.IVTERM" if ver == 1 else f"{target}.IVSKEW"
            specs.append(SourcesEffect(kind, tier, target, sname, effect_source="series",
                                       version=ver, sign=sgn, window=win, horizon=1, series_used=(sname,)))
        elif kind == "iv_excess_vol":
            target = order[cursor]
            cursor += 1
            ver = int(rng.integers(0, 3))
            win = 60
            sname = f"{target}.{('IV30', 'IVTERM', 'IVSKEW')[ver]}"
            specs.append(SourcesEffect(kind, tier, target, sname, effect_source="series",
                                       version=ver, sign=sgn, window=win, horizon=5, series_used=(sname,)))
        elif kind in PRICE_KINDS:
            spec, cursor = price_spec(rng, kind, tier, order, cursor, sgn, ref)
            specs.append(spec)
        else:
            raise ValueError(kind)

    assert cursor == 16  # 16 active tradeable funds + 4 clean decoy funds = 20

    # Background factor model (reused directly from graded_market, identical for planted/empty).
    shape = (size, BARS)
    beta = np.array([0.45] * FUNDS + [0.85] * REFERENCES, dtype=np.float64)
    pair_spec = next(e for e in specs if e.kind == "pair")
    group_spec = next(e for e in specs if e.kind == "group")
    pair_idx = [names.index(s) for s in pair_spec.funds]
    group_idx = [names.index(s) for s in group_spec.funds]
    for idx in (*pair_idx, *group_idx):
        beta[idx] = 0.50

    body, overnight, sigma = _har_garch_returns(rng, beta, pair_idx, group_idx)
    vol = np.log(sigma / DAILY)
    log_vol, act = _har_mem_volume(rng, size)
    wick_scale = sigma / DAILY
    upper, lower = rng.exponential(WICK, size=(2, *shape)) * wick_scale
    starts = rng.uniform(30.0, 100.0, size=size)

    # Made-up series draws (identical draws whether `planted` is True or False).
    rates_df, rates_cat, rates_ff = _build_rates(rng, days)
    mu_vrp = rng.uniform(0.10, 0.18, size=FUNDS)
    u_vrp = np.stack([_ar1(rng, BARS, phi=0.50, sd=1.0) for _ in range(FUNDS)], axis=0)
    u_term = np.stack([_ar1(rng, BARS, phi=0.55, sd=1.0) for _ in range(FUNDS)], axis=0)
    u_skew = np.stack([_ar1(rng, BARS, phi=0.55, sd=1.0) for _ in range(FUNDS)], axis=0)
    vol_missing = rng.random((FUNDS, BARS)) < VOL_GAP_PROB
    vol_missing[:, 0] = False
    vol_missing[:, -5:] = False

    def _masked_ffill(arr: np.ndarray, miss: np.ndarray) -> np.ndarray:
        masked = np.where(miss, np.nan, arr)
        return _ffill(masked)

    u_vrp_obs = np.stack([_masked_ffill(u_vrp[i], vol_missing[i]) for i in range(FUNDS)], axis=0)
    u_term_obs = np.stack([_masked_ffill(u_term[i], vol_missing[i]) for i in range(FUNDS)], axis=0)
    u_skew_obs = np.stack([_masked_ffill(u_skew[i], vol_missing[i]) for i in range(FUNDS)], axis=0)

    hidden: dict[str, np.ndarray] = {}
    for i, name in enumerate(names):
        hidden[f"volatility:{name}"] = vol[i]
        hidden[f"volume:{name}"] = act[i]

    ref_closes = {r: _prices(float(starts[names.index(r)]), body[names.index(r)], overnight[names.index(r)])[1]
                  for r in refs}

    active = specs if planted else []
    for e in active:
        t_idx = TIERS.index(e.tier)

        # ---- series-only effects ----
        if e.kind == "rate_move":
            i = names.index(e.target)
            feat = _rate_move_feature(e.version, rates_ff["RATE.2Y"], rates_ff["RATE.10Y"],
                                      rates_ff["REAL.10Y"], e.window)
            x = np.nan_to_num(e.sign * feat)
            shift = DAILY * SERIES_STRENGTH["rate_move"][t_idx] * x
            overnight[i, 2:] += shift[:-2]
            hidden[e.id] = shift

        elif e.kind == "rate_spread":
            i = names.index(e.target)
            feat = _rate_spread_feature(e.version, rates_ff["RATE.3M"], rates_ff["RATE.2Y"],
                                        rates_ff["RATE.5Y"], rates_ff["RATE.10Y"],
                                        rates_ff["REAL.10Y"], e.window)
            x = np.nan_to_num(e.sign * feat)
            shift = DAILY * SERIES_STRENGTH["rate_spread"][t_idx] * x
            overnight[i, 2:] += shift[:-2]
            hidden[e.id] = shift

        elif e.kind == "iv_vrp":
            i = names.index(e.target)
            if e.version == 0:
                feat = _zscore_causal(u_vrp_obs[i], e.window, 3.0)
            elif e.version == 1:
                feat = _norm_by_rms(_diff(u_vrp_obs[i], 3), 40, 3.0)
            else:
                feat = _zscore_causal(u_vrp_obs[i], e.window, 3.0)
            x = np.nan_to_num(e.sign * feat)
            shift = DAILY * SERIES_STRENGTH["iv_vrp"][t_idx] * x
            overnight[i, 2:] += shift[:-2]
            hidden[e.id] = shift

        elif e.kind == "iv_surface":
            i = names.index(e.target)
            if e.version == 0:
                feat = _zscore_causal(u_skew_obs[i], e.window, 3.0)
            elif e.version == 1:
                feat = _zscore_causal(u_term_obs[i], e.window, 3.0)
            else:
                feat = _norm_by_rms(_diff(u_skew_obs[i], 3), 40, 3.0)
            x = np.nan_to_num(e.sign * feat)
            shift = DAILY * SERIES_STRENGTH["iv_surface"][t_idx] * x
            overnight[i, 2:] += shift[:-2]
            hidden[e.id] = shift

        elif e.kind == "iv_excess_vol":
            i = names.index(e.target)
            src_arr = (u_vrp_obs[i], u_term_obs[i], u_skew_obs[i])[e.version]
            raw = np.nan_to_num(e.sign * _zscore_causal(src_arr, e.window, 2.5))
            exposure = np.zeros(BARS, dtype=np.float64)
            for k in range(1, e.horizon + 1):
                exposure[k:] += raw[:-k]
            exposure /= float(e.horizon)
            strength = SERIES_STRENGTH["iv_excess_vol"][t_idx]
            mult = np.exp(strength * exposure)
            body[i] *= mult
            overnight[i] *= mult
            upper[i] *= mult
            lower[i] *= mult
            hidden[e.id] = strength * raw

        else:
            plant_price_effect(e, t_idx, names, starts, body, overnight, upper, lower, log_vol, ref_closes, hidden)

    bars, final_closes = fund_bars(names, days, starts, body, overnight, upper, lower, log_vol)
    vol_df, vol_cat = _build_vol_series(days, funds, final_closes, mu_vrp, u_vrp, u_term, u_skew, vol_missing)
    series_df = pd.concat([rates_df, vol_df], ignore_index=True)
    catalogue = {**rates_cat, **vol_cat}

    return SourcesMarket(
        bars=bars,
        splits=pd.DataFrame(columns=["ticker", "known_date", "split_from", "split_to"]),
        dividends=pd.DataFrame(columns=["ticker", "known_date", "cash_amount"]),
        series=series_df,
        catalogue=catalogue,
        days=days,
        tradeable=funds,
        references=refs,
        effects=active,
        hidden=hidden,
        generator_version=GENERATOR_VERSION,
    )
