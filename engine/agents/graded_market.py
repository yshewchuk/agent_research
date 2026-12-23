"""Daily markets for the graded benchmark (`--suite graded`).

Only ordinary OHLCV frames enter a store. Every effect is planted strictly
causally on a disjoint set of funds so finding one neither gives away nor hides
another. Strength is the main dial: five tiers spanning rank correlations from
about 0.15 down to 0.03.

Each planted market holds 20 tradeable funds, 2 non-traded reference indices,
and 10 independent planted effects across 7 generic kinds (2 at each of the 5
strength tiers):

    own_price  (2/market, 1 fund each)       price alone: body, shadow balance, or gap
    lead       (2/market, 2 funds each)      price alone: one tradeable fund leads another
    pair       (1/market, 2 funds)           price alone: relative return of a linked pair
    group      (1/market, 5 funds)           price alone: cross-sectional ranking of 5 funds
    volatility (1/market, 1 fund)            forward volatility beyond trailing volatility
    volume     (1/market, 1 fund)            price alone: forward volume beyond trailing volume
    part_time  (2/market, 1 fund each)       holds only part of the time (range, index, or volume state)

Three clean tradeable funds carry no planted effect. Across every aligned block
of five seeds (0-4, 5-9, ..., and the reserved block), each single-slot kind
appears once at every strength tier and each double-slot kind appears twice at
every tier (always at two different tiers and variants within a market). The
paired empty market (`planted=False`) shares the same names, days and random
draws with zero planted effects.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .bench_market import BARS, HELD_BACK, STATE_WINDOWS

GENERATOR_VERSION = "2"

# Multi-scale observation-driven background parameters (HAR-GARCH for volatility,
# HAR-MEM for volume). Weights sum to 0.80 with 0.20 mean reversion toward the
# unconditional level so bars cluster realistically while plain trailing formulas
# (last bar, SMAs, EWMs, split overnight/intraday, high-low range) stay below a
# faint effect (< 0.05 mean partial rank correlation) beyond the engine yardstick.
_BURN = 300
_OVERNIGHT_SHARE = 0.25
_VOL_SPANS = (5, 20, 60)
_VOL_WEIGHTS = (0.30, 0.15, 0.35)
_VOLM_SPANS = (3, 10, 40)
_VOLM_WEIGHTS = (0.28, 0.14, 0.33)
_VOLM_EPS_SD = 0.30

KINDS = ("own_price", "lead", "pair", "group", "volatility", "volume", "part_time")
TIERS = ("strong", "clear", "moderate", "faint", "weak")
TARGET_CORR = {
    "strong": 0.15,
    "clear": 0.11,
    "moderate": 0.075,
    "faint": 0.05,
    "weak": 0.03,
}

# Ten effect slots per market: two 5-slot halves paired by Latin squares across 5-seed blocks.
SLOTS = (
    "own_price", "own_price", "lead", "lead", "part_time",
    "part_time", "pair", "group", "volatility", "volume",
)

DAILY = 0.01
WICK = 0.004
FUNDS = 20
REFERENCES = 2
GROUP_SIZE = 5

# Initial strength parameters per (kind / sub-mode) across the five tiers
# (strong ~0.15, clear ~0.11, moderate ~0.075, faint ~0.05, weak ~0.03).
# Calibrated offline over 200 seeds per tier (no scaling by realised sample statistics).
STRENGTH = {
    "own_price_body": (0.152, 0.110, 0.075, 0.050, 0.030),
    "own_price_shadow": (0.148, 0.108, 0.073, 0.049, 0.029),
    "own_price_gap": (0.149, 0.108, 0.074, 0.049, 0.029),
    "lead": (0.144, 0.105, 0.072, 0.048, 0.029),
    "pair_z": (0.039, 0.028, 0.019, 0.013, 0.008),
    "pair_fast": (0.095, 0.070, 0.047, 0.032, 0.019),
    "group_ret": (0.176, 0.128, 0.087, 0.058, 0.035),
    "group_shadow": (0.105, 0.077, 0.052, 0.035, 0.021),
    "volatility_v0": (0.220, 0.160, 0.109, 0.073, 0.044),
    "volatility_v1": (0.125, 0.091, 0.062, 0.041, 0.025),
    "volatility_v2": (0.092, 0.067, 0.046, 0.031, 0.019),
    "volume_v0": (0.130, 0.095, 0.065, 0.043, 0.026),
    "volume_v1": (0.108, 0.079, 0.054, 0.036, 0.022),
    "volume_v2": (0.146, 0.107, 0.073, 0.049, 0.029),
    "part_time_gate": (0.235, 0.170, 0.115, 0.076, 0.045),
    "part_time_reverse": (0.151, 0.110, 0.075, 0.050, 0.030),
}


@dataclass(frozen=True)
class GradedEffect:
    kind: str
    tier: str
    target: str
    source: str
    version: int = 0
    sign: int = 1
    window: int = 20
    horizon: int = 1
    mode: str = ""
    state_sign: int = 1
    funds: tuple[str, ...] = ()

    @property
    def id(self) -> str:
        return f"planted-{self.kind}-{self.target}"

    def meta(self) -> dict:
        doc = {
            "effect": self.kind,
            "tier": self.tier,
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
        return doc


@dataclass
class GradedMarket:
    bars: pd.DataFrame
    splits: pd.DataFrame
    dividends: pd.DataFrame
    days: np.ndarray
    tradeable: list[str]
    references: list[str]
    effects: list[GradedEffect]
    hidden: dict[str, np.ndarray]
    generator_version: str = GENERATOR_VERSION

    def relationships(self) -> list[dict]:
        rows = []
        for e in self.effects:
            if e.kind == "volatility":
                predicts = "forward_volatility"
                moves = {e.target: 1}
            elif e.kind == "volume":
                predicts = "forward_volume"
                moves = {e.target: 1}
            elif e.kind == "pair":
                predicts = "forward_return"
                moves = {e.funds[0]: 1, e.funds[1]: -1}
            elif e.kind == "group":
                predicts = "forward_return"
                moves = {s: 1 for s in e.funds}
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
                "note": f"{e.kind} v{e.version} on {e.target} ({e.tier})",
                **e.meta(),
            })
        for symbol in self.tradeable + self.references:
            for field in ("volatility", "volume"):
                rows.append({
                    "id": f"{field}-{symbol}",
                    "kind": "hidden_series",
                    "group": "built_in",
                    "series": f"{field}:{symbol}",
                    "predicts": f"forward_{field}",
                    "moves": {symbol: 1},
                    "windows": list(STATE_WINDOWS),
                    "note": f"{field} persists",
                })
        return rows


def mix(seed: int) -> list[tuple[str, str]]:
    """Assign strength tiers across an aligned block of five seeds.

    Every market gets all 10 slots with exactly two effects per tier. Across
    five consecutive seeds starting at a multiple of 5, each single-slot kind
    occurs once at each tier and each double-slot kind occurs twice at each
    tier, with its two instances in a market always at distinct tiers.
    """
    deck, hand = divmod(seed, 5)
    rng = np.random.default_rng([deck, 1009])
    r = rng.permutation(5)
    c1 = rng.permutation(5)
    shift = int(rng.integers(1, 5))
    c2_rest = rng.permutation([1, 2, 3, 4])
    c2 = np.concatenate(([0], c2_rest))
    first_half = [int((r[hand] + c1[j]) % 5) for j in range(5)]
    second_half = [int((r[hand] + c1[4] + shift + c2[j]) % 5) for j in range(5)]
    tiers = first_half + second_half
    return [(SLOTS[j], TIERS[tiers[j]]) for j in range(len(SLOTS))]


# ---------- causal series helpers ----------

def _lag(values: np.ndarray, n: int = 1) -> np.ndarray:
    return pd.Series(values).shift(n).to_numpy(dtype=np.float64)


def _mean(values: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(values).rolling(n).mean().to_numpy(dtype=np.float64)


def _std(values: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(values).rolling(n).std().to_numpy(dtype=np.float64)


def _rms(values: np.ndarray, n: int) -> np.ndarray:
    return np.sqrt(pd.Series(values * values).rolling(n).mean().to_numpy(dtype=np.float64))


def _pct(values: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(values).pct_change(n).to_numpy(dtype=np.float64)


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(den) & (np.abs(den) > 1e-12), num / den, np.nan)


def _clip(values: np.ndarray, limit: float = 3.0) -> np.ndarray:
    return np.where(np.isfinite(values), np.clip(values, -limit, limit), np.nan)


def _norm_by_rms(values: np.ndarray, w: int = 40, limit: float = 3.0) -> np.ndarray:
    return _clip(_safe_div(values, _lag(_rms(values, w))), limit)


def _shadow_balance(upper: np.ndarray, lower: np.ndarray) -> np.ndarray:
    return _safe_div(lower - upper, upper + lower) * np.sqrt(3.0)


def _gap(open_: np.ndarray, close: np.ndarray) -> np.ndarray:
    out = np.full(len(open_), np.nan, dtype=np.float64)
    out[1:] = open_[1:] / close[:-1] - 1.0
    return out


def _bars_of(data, symbol: str):
    o = data.column(symbol, "open")
    h = data.column(symbol, "high")
    l = data.column(symbol, "low")
    c = data.column(symbol, "close")
    v = data.column(symbol, "volume")
    body = c / o - 1.0
    upper = (h - np.maximum(o, c)) / o
    lower = (np.minimum(o, c) - l) / o
    width = (h - l) / o
    gap = _gap(o, c)
    return o, h, l, c, v, body, upper, lower, width, gap


# ---------- observable reconstructions (strictly causal, from bars alone) ----------

def _part_time_state(e: GradedEffect, width: np.ndarray, v: np.ndarray, ref_c: np.ndarray) -> np.ndarray:
    if e.version == 0:
        diff = _lag(_mean(width, 5)) - _lag(_mean(width, e.window))
        return np.where(np.isfinite(diff), (e.state_sign * diff < 0.0).astype(float), np.nan)
    if e.version == 1:
        r = _pct(ref_c, e.window)
        return np.where(np.isfinite(r), (e.state_sign * r > 0.0).astype(float), np.nan)
    lv = np.log(v)
    diff = lv - _lag(_mean(lv, e.window))
    return np.where(np.isfinite(diff), (e.state_sign * diff > 0.0).astype(float), np.nan)


def _vol_raw(e: GradedEffect, v: np.ndarray, upper: np.ndarray, lower: np.ndarray, ref_c: np.ndarray) -> np.ndarray:
    if e.version == 0:
        lv = np.log(v)
        z = _safe_div(lv - _lag(_mean(lv, e.window)), _lag(_std(lv, e.window)))
        return _clip(e.sign * z, 2.5)
    if e.version == 1:
        sr = _safe_div(upper - lower, upper + lower)
        m = _mean(sr, e.window) * np.sqrt(3.0 * e.window)
        return _clip(e.sign * m, 2.5)
    r = _pct(ref_c, e.window)
    z = _safe_div(r, _lag(_rms(r, 60)))
    return _clip(e.sign * z, 2.5)


def _volume_raw(e: GradedEffect, body: np.ndarray, width: np.ndarray) -> np.ndarray:
    if e.version == 0:
        z = _safe_div(np.abs(body), _lag(_rms(body, e.window))) - 0.80
        return _clip(e.sign * z / 0.60, 2.5)
    if e.version == 1:
        z = _safe_div(width, _lag(_mean(width, e.window))) - 1.0
        return _clip(e.sign * z / 0.45, 2.5)
    z = _safe_div(body, _lag(_rms(body, 40)))
    return _clip(e.sign * z, 2.5)


def _group_feature(e: GradedEffect, body: np.ndarray, upper: np.ndarray, lower: np.ndarray, gap: np.ndarray) -> np.ndarray:
    if e.version == 0:
        return _norm_by_rms(body, 40, 3.0)
    if e.version == 1:
        return _clip(_shadow_balance(upper, lower), 3.0)
    return _norm_by_rms(gap, 40, 3.0)


def observable(e: GradedEffect, data):
    """Reconstruct the ideal observable signal solely from bars shown by the engine.

    Returns a 1D array for single-fund/pair effects, or {symbol: array} for group effects.
    """
    if e.kind == "group":
        raw = {}
        for sym in e.funds:
            _, _, _, _, _, body, upper, lower, _, gap = _bars_of(data, sym)
            raw[sym] = _group_feature(e, body, upper, lower, gap)
        mat = np.stack([raw[s] for s in e.funds], axis=0)
        any_ok = np.any(np.isfinite(mat), axis=0)
        mean = np.full((1, mat.shape[1]), np.nan, dtype=np.float64)
        if np.any(any_ok):
            mean[0, any_ok] = np.nanmean(mat[:, any_ok], axis=0)
        centered = _clip(e.sign * (mat - mean), 3.0)
        return {s: centered[k] for k, s in enumerate(e.funds)}

    if e.kind == "pair":
        a, b = e.funds
        _, _, _, ca, _, ba, _, _, _, ga = _bars_of(data, a)
        _, _, _, cb, _, bb, _, _, _, gb = _bars_of(data, b)
        if e.version == 0:
            ratio = np.log(ca / cb)
            z = _safe_div(ratio - _mean(ratio, e.window), _std(ratio, e.window))
            return _clip(e.sign * z, 3.0)
        if e.version == 1:
            return e.sign * _norm_by_rms(ba - bb, 40, 3.0)
        return e.sign * _norm_by_rms(ga - gb, 40, 3.0)

    _, _, _, _, v, body, upper, lower, width, gap = _bars_of(data, e.target)
    if e.kind == "own_price":
        if e.version == 0:
            return e.sign * _norm_by_rms(body, 40, 3.0)
        if e.version == 1:
            return e.sign * _clip(_shadow_balance(upper, lower), 3.0)
        return e.sign * _norm_by_rms(gap, 40, 3.0)

    if e.kind == "lead":
        _, _, _, cs, _, bs, _, _, _, _ = _bars_of(data, e.source)
        rs = _pct(cs, 1)
        if e.version == 0:
            return e.sign * _norm_by_rms(rs, 40, 3.0)
        if e.version == 1:
            return e.sign * _lag(_norm_by_rms(rs, 40, 3.0), 1)
        return e.sign * _norm_by_rms(bs, 40, 3.0)

    if e.kind == "volatility":
        ref_c = data.column(e.source, "close")
        return _vol_raw(e, v, upper, lower, ref_c)

    if e.kind == "volume":
        return _volume_raw(e, body, width)

    if e.kind == "part_time":
        ref_c = data.column(e.source, "close")
        st = _part_time_state(e, width, v, ref_c)
        base = e.sign * _norm_by_rms(body, 40, 3.0)
        if e.mode == "reverse":
            return np.where(np.isfinite(st) & np.isfinite(base), base * np.where(st > 0.5, 1.0, -1.0), np.nan)
        return np.where(np.isfinite(st) & np.isfinite(base) & (st > 0.5), base, np.nan)

    raise ValueError(f"unknown graded effect kind {e.kind!r}")


# ---------- market builder ----------

def _make_names(rng: np.random.Generator, count: int) -> list[str]:
    names: list[str] = []
    while len(names) < count:
        name = "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), 6))
        if name not in names:
            names.append(name)
    return names


def _prices(start: float, body: np.ndarray, overnight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b = np.clip(body, -0.45, 0.85)
    on = np.clip(overnight, -0.45, 0.85)
    close = start * np.cumprod((1.0 + on) * (1.0 + b))
    return close / (1.0 + b), close


def _gap_causal_single(start: float, body: np.ndarray, overnight: np.ndarray,
                       sign: int, strength: float) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal bar-by-bar overnight gap effect (zero feedback mismatch)."""
    n = len(body)
    on = overnight.copy()
    shift = np.zeros(n, dtype=np.float64)
    gaps = np.full(n, np.nan, dtype=np.float64)
    sq_sum = 0.0
    for t in range(n):
        on_c = float(np.clip(on[t], -0.45, 0.85))
        if t >= 1:
            gaps[t] = on_c
            sq_sum += on_c * on_c
        if t >= 42:
            g_old = gaps[t - 41]
            sq_sum -= g_old * g_old
        if t >= 41:
            # Lagged 40-bar RMS over gaps[t-40 .. t-1]
            rms_prev = np.sqrt(max(0.0, (sq_sum - on_c * on_c) / 40.0))
            if rms_prev > 1e-12:
                z = float(np.clip(on_c / rms_prev, -3.0, 3.0))
                sh = DAILY * strength * sign * z
                shift[t] = sh
                if t + 2 < n:
                    on[t + 2] += sh
    return on, shift


def _pair_z_causal(start_a: float, start_b: float, body_a: np.ndarray, body_b: np.ndarray,
                   on_a: np.ndarray, on_b: np.ndarray, window: int, sign: int,
                   strength: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal bar-by-bar log-ratio z-score effect on a pair."""
    n = len(body_a)
    oa, ob = on_a.copy(), on_b.copy()
    shift = np.zeros(n, dtype=np.float64)
    ratios = np.empty(n, dtype=np.float64)
    log_ca = np.log(start_a)
    log_cb = np.log(start_b)
    for t in range(n):
        ba = float(np.clip(body_a[t], -0.45, 0.85))
        bb = float(np.clip(body_b[t], -0.45, 0.85))
        ona = float(np.clip(oa[t], -0.45, 0.85))
        onb = float(np.clip(ob[t], -0.45, 0.85))
        log_ca += np.log1p(ona) + np.log1p(ba)
        log_cb += np.log1p(onb) + np.log1p(bb)
        ratios[t] = log_ca - log_cb
        if t >= window - 1:
            win = ratios[t - window + 1:t + 1]
            sd = float(win.std(ddof=1))
            if sd > 1e-12:
                z = float(np.clip((ratios[t] - float(win.mean())) / sd, -3.0, 3.0))
                sh = DAILY * strength * sign * z
                shift[t] = sh
                if t + 2 < n:
                    oa[t + 2] += 0.5 * sh
                    ob[t + 2] -= 0.5 * sh
    return oa, ob, shift


def _pair_gap_causal(on_a: np.ndarray, on_b: np.ndarray, sign: int,
                     strength: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal bar-by-bar relative overnight gap effect on a pair."""
    n = len(on_a)
    oa, ob = on_a.copy(), on_b.copy()
    shift = np.zeros(n, dtype=np.float64)
    diffs = np.full(n, np.nan, dtype=np.float64)
    sq_sum = 0.0
    for t in range(n):
        d = float(np.clip(oa[t], -0.45, 0.85) - np.clip(ob[t], -0.45, 0.85))
        if t >= 1:
            diffs[t] = d
            sq_sum += d * d
        if t >= 42:
            d_old = diffs[t - 41]
            sq_sum -= d_old * d_old
        if t >= 41:
            rms_prev = np.sqrt(max(0.0, (sq_sum - d * d) / 40.0))
            if rms_prev > 1e-12:
                z = float(np.clip(d / rms_prev, -3.0, 3.0))
                sh = DAILY * strength * sign * z
                shift[t] = sh
                if t + 2 < n:
                    oa[t + 2] += 0.5 * sh
                    ob[t + 2] -= 0.5 * sh
    return oa, ob, shift


def _group_gap_causal(ons: np.ndarray, sign: int, strength: float) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal bar-by-bar cross-sectional overnight gap effect on a group."""
    k, n = ons.shape
    out = ons.copy()
    shifts = np.zeros((k, n), dtype=np.float64)
    gaps = np.full((k, n), np.nan, dtype=np.float64)
    sq_sum = np.zeros(k, dtype=np.float64)
    for t in range(n):
        g = np.clip(out[:, t], -0.45, 0.85)
        if t >= 1:
            gaps[:, t] = g
            sq_sum += g * g
        if t >= 42:
            g_old = gaps[:, t - 41]
            sq_sum -= g_old * g_old
        if t >= 41:
            rms_prev = np.sqrt(np.maximum(0.0, (sq_sum - g * g) / 40.0))
            ok = rms_prev > 1e-12
            z = np.where(ok, np.clip(np.where(ok, g / np.where(ok, rms_prev, 1.0), 0.0), -3.0, 3.0), np.nan)
            if np.any(np.isfinite(z)):
                zc = np.clip(sign * (z - np.nanmean(z)), -3.0, 3.0)
                sh = np.where(np.isfinite(zc), DAILY * strength * zc, 0.0)
                shifts[:, t] = sh
                if t + 2 < n:
                    out[:, t + 2] += sh
    return out, shifts


def _har_garch_returns(rng: np.random.Generator, beta: np.ndarray,
                       pair_idx: list[int], group_idx: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate correlated overnight/body returns with per-fund multi-scale close-to-close
    HAR-GARCH volatility. Returns (body, overnight, sigma) of shape (size, BARS)."""
    size = len(beta)
    total = BARS + _BURN
    b = beta[:, None]
    b_idio = np.sqrt(1.0 - b * b)

    def draw_unit_shocks() -> np.ndarray:
        mkt = rng.normal(size=total)
        idio = rng.normal(size=(size, total))
        pair_common = rng.normal(size=total)
        for idx in pair_idx:
            idio[idx] = np.sqrt(0.75) * pair_common + np.sqrt(0.25) * idio[idx]
        group_common = rng.normal(size=total)
        for idx in group_idx:
            idio[idx] = np.sqrt(0.50) * group_common + np.sqrt(0.50) * idio[idx]
        return b * mkt + b_idio * idio

    z_body = draw_unit_shocks()
    z_on = draw_unit_shocks()

    w0 = 1.0 - sum(_VOL_WEIGHTS)
    alphas = [2.0 / (s + 1.0) for s in _VOL_SPANS]
    from_size = float(np.sqrt(np.pi / 2.0))
    sqrt_b = float(np.sqrt(1.0 - _OVERNIGHT_SHARE))
    sqrt_o = float(np.sqrt(_OVERNIGHT_SHARE))

    ea = [np.full(size, DAILY, dtype=np.float64) for _ in _VOL_SPANS]
    es = [np.full(size, DAILY * DAILY, dtype=np.float64) for _ in _VOL_SPANS]
    body = np.empty((size, total), dtype=np.float64)
    overnight = np.empty((size, total), dtype=np.float64)
    sigma = np.empty((size, total), dtype=np.float64)

    for t in range(total):
        sa = w0 * DAILY + sum(w * e for w, e in zip(_VOL_WEIGHTS, ea))
        ss = w0 * DAILY + sum(w * np.sqrt(np.maximum(e, 1e-12)) for w, e in zip(_VOL_WEIGHTS, es))
        s = np.clip(0.5 * sa + 0.5 * ss, 0.002, 0.06)
        sigma[:, t] = s
        bt = np.clip(sqrt_b * s * z_body[:, t], -0.45, 0.85)
        ot = np.clip(sqrt_o * s * z_on[:, t], -0.45, 0.85)
        body[:, t] = bt
        overnight[:, t] = ot
        rt = np.log1p(ot) + np.log1p(bt)
        ar = from_size * np.abs(rt)
        r2 = rt * rt
        for k, a in enumerate(alphas):
            ea[k] = (1.0 - a) * ea[k] + a * ar
            es[k] = (1.0 - a) * es[k] + a * r2

    return body[:, _BURN:].copy(), overnight[:, _BURN:].copy(), sigma[:, _BURN:].copy()


def _har_mem_volume(rng: np.random.Generator, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate multi-scale Multiplicative Error Model daily volume (V_t = mu_t * eps_t).

    Returns (log_vol, log_mu) of shape (size, BARS), where log_mu is the persistent
    latent activity level and log_vol includes day-to-day multiplicative noise.
    """
    total = BARS + _BURN
    half_var = 0.5 * _VOLM_EPS_SD * _VOLM_EPS_SD
    eps = np.exp(_VOLM_EPS_SD * rng.normal(size=(size, total)) - half_var)
    w0 = 1.0 - sum(_VOLM_WEIGHTS)
    alphas = [2.0 / (s + 1.0) for s in _VOLM_SPANS]

    ea = [np.ones(size, dtype=np.float64) for _ in _VOLM_SPANS]
    eg = [np.zeros(size, dtype=np.float64) for _ in _VOLM_SPANS]
    v = np.empty((size, total), dtype=np.float64)
    mu = np.empty((size, total), dtype=np.float64)

    for t in range(total):
        ma = w0 + sum(w * e for w, e in zip(_VOLM_WEIGHTS, ea))
        mg = w0 + sum(w * np.exp(e + half_var) for w, e in zip(_VOLM_WEIGHTS, eg))
        m = np.clip(0.5 * ma + 0.5 * mg, 0.15, 8.0)
        mu[:, t] = m
        vt = m * eps[:, t]
        v[:, t] = vt
        lvt = np.log(np.maximum(vt, 1e-6))
        for k, a in enumerate(alphas):
            ea[k] = (1.0 - a) * ea[k] + a * vt
            eg[k] = (1.0 - a) * eg[k] + a * lvt

    return 14.0 + np.log(v[:, _BURN:]), np.log(mu[:, _BURN:])


def graded_market(seed: int = 0, *, planted: bool = True) -> GradedMarket:
    """Build one graded benchmark market (20 tradeable funds, 2 references, 10 effects)."""
    rng = np.random.default_rng([seed, 1619])
    size = FUNDS + REFERENCES
    names = _make_names(rng, size)
    first = int(rng.integers(1000, 100000))
    days = np.arange(first, first + BARS, dtype=np.int64)
    funds, refs = names[:FUNDS], names[FUNDS:]
    order = [funds[i] for i in rng.permutation(FUNDS)]

    plan = mix(seed)
    # Assign disjoint funds to each of the 10 effect slots.
    cursor = 0
    seen_versions: dict[str, set[int]] = {"own_price": set(), "lead": set(), "part_time": set()}
    specs: list[GradedEffect] = []

    for kind, tier in plan:
        sgn = int(rng.choice([-1, 1]))
        ref = str(rng.choice(refs))
        if kind == "own_price":
            target = order[cursor]
            cursor += 1
            avail = [v for v in (0, 1, 2) if v not in seen_versions[kind]]
            ver = int(rng.choice(avail))
            seen_versions[kind].add(ver)
            specs.append(GradedEffect(kind, tier, target, target, version=ver, sign=sgn, window=40, horizon=1))
        elif kind == "lead":
            leader, target = order[cursor], order[cursor + 1]
            cursor += 2
            avail = [v for v in (0, 1, 2) if v not in seen_versions[kind]]
            ver = int(rng.choice(avail))
            seen_versions[kind].add(ver)
            specs.append(GradedEffect(kind, tier, target, leader, version=ver, sign=sgn, window=40, horizon=1))
        elif kind == "pair":
            a, b = order[cursor], order[cursor + 1]
            cursor += 2
            ver = int(rng.integers(0, 3))
            win = int(rng.choice([15, 20, 30])) if ver == 0 else 40
            h = 5 if ver == 0 else 1
            specs.append(GradedEffect(kind, tier, a, b, version=ver, sign=sgn, window=win, horizon=h, funds=(a, b)))
        elif kind == "group":
            gfunds = tuple(order[cursor:cursor + GROUP_SIZE])
            cursor += GROUP_SIZE
            ver = int(rng.integers(0, 3))
            specs.append(GradedEffect(kind, tier, gfunds[0], gfunds[0], version=ver, sign=sgn, window=40, horizon=1,
                                      funds=gfunds))
        elif kind == "volatility":
            target = order[cursor]
            cursor += 1
            ver = int(rng.integers(0, 3))
            win = int([rng.choice([15, 20]), rng.choice([3, 5]), rng.choice([5, 10])][ver])
            src = ref if ver == 2 else target
            specs.append(GradedEffect(kind, tier, target, src, version=ver, sign=sgn, window=win, horizon=5))
        elif kind == "volume":
            target = order[cursor]
            cursor += 1
            ver = int(rng.integers(0, 3))
            win = int([rng.choice([20, 30]), rng.choice([15, 20]), 40][ver])
            specs.append(GradedEffect(kind, tier, target, target, version=ver, sign=sgn, window=win, horizon=5))
        elif kind == "part_time":
            target = order[cursor]
            cursor += 1
            avail = [v for v in (0, 1, 2) if v not in seen_versions[kind]]
            ver = int(rng.choice(avail))
            seen_versions[kind].add(ver)
            mode = str(rng.choice(["gate", "reverse"]))
            state_sign = int(rng.choice([-1, 1]))
            win = int([rng.choice([20, 30]), rng.choice([5, 10, 15]), rng.choice([15, 20])][ver])
            src = ref if ver == 1 else target
            specs.append(GradedEffect(kind, tier, target, src, version=ver, sign=sgn, window=win, horizon=1,
                                      mode=mode, state_sign=state_sign))
        else:
            raise ValueError(kind)

    assert cursor == 17  # 17 active tradeable funds + 3 clean decoy funds = 20

    # Base factor model: identical draws whether `planted` is True or False.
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

    hidden: dict[str, np.ndarray] = {}
    for i, name in enumerate(names):
        hidden[f"volatility:{name}"] = vol[i]
        hidden[f"volume:{name}"] = act[i]

    ref_closes = {r: _prices(float(starts[names.index(r)]), body[names.index(r)], overnight[names.index(r)])[1]
                  for r in refs}

    active = specs if planted else []
    for e in active:
        t_idx = TIERS.index(e.tier)
        if e.kind == "own_price":
            i = names.index(e.target)
            if e.version == 0:
                x = np.nan_to_num(e.sign * _norm_by_rms(body[i], 40, 3.0))
                shift = DAILY * STRENGTH["own_price_body"][t_idx] * x
                overnight[i, 2:] += shift[:-2]
            elif e.version == 1:
                x = np.nan_to_num(e.sign * _clip(_shadow_balance(upper[i], lower[i]), 3.0))
                shift = DAILY * STRENGTH["own_price_shadow"][t_idx] * x
                overnight[i, 2:] += shift[:-2]
            else:
                overnight[i], shift = _gap_causal_single(
                    float(starts[i]), body[i], overnight[i], e.sign, STRENGTH["own_price_gap"][t_idx],
                )
            hidden[e.id] = shift

        elif e.kind == "lead":
            i, j = names.index(e.target), names.index(e.source)
            _, cj = _prices(float(starts[j]), body[j], overnight[j])
            rj = _pct(cj, 1)
            strength = STRENGTH["lead"][t_idx]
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
                # At horizon >= 2, both lag-1 and current leader returns are already known at bar t.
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
                    overnight[ia], overnight[ib], e.window, e.sign, STRENGTH["pair_z"][t_idx],
                )
            elif e.version == 1:
                x = np.nan_to_num(e.sign * _norm_by_rms(body[ia] - body[ib], 40, 3.0))
                shift = DAILY * STRENGTH["pair_fast"][t_idx] * x
                overnight[ia, 2:] += 0.5 * shift[:-2]
                overnight[ib, 2:] -= 0.5 * shift[:-2]
            else:
                overnight[ia], overnight[ib], shift = _pair_gap_causal(
                    overnight[ia], overnight[ib], e.sign, STRENGTH["pair_fast"][t_idx],
                )
            hidden[e.id] = shift

        elif e.kind == "group":
            idxs = [names.index(s) for s in e.funds]
            strength = STRENGTH["group_shadow" if e.version == 1 else "group_ret"][t_idx]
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

        elif e.kind == "volatility":
            i = names.index(e.target)
            ref_c = ref_closes[e.source] if e.source in ref_closes else _prices(float(starts[i]), body[i], overnight[i])[1]
            v_cur = np.round(np.exp(log_vol[i]))
            raw = np.nan_to_num(_vol_raw(e, v_cur, upper[i], lower[i], ref_c))
            exposure = np.zeros(BARS, dtype=np.float64)
            for k in range(1, e.horizon + 1):
                exposure[k:] += raw[:-k]
            exposure /= float(e.horizon)
            strength = STRENGTH[f"volatility_v{e.version}"][t_idx]
            mult = np.exp(strength * exposure)
            body[i] *= mult
            overnight[i] *= mult
            upper[i] *= mult
            lower[i] *= mult
            hidden[e.id] = strength * raw

        elif e.kind == "volume":
            i = names.index(e.target)
            width = np.abs(body[i]) + upper[i] + lower[i]
            raw = np.nan_to_num(_volume_raw(e, body[i], width))
            exposure = np.zeros(BARS, dtype=np.float64)
            for k in range(1, e.horizon + 1):
                exposure[k:] += raw[:-k]
            exposure /= float(e.horizon)
            strength = STRENGTH[f"volume_v{e.version}"][t_idx]
            log_vol[i] += strength * exposure
            hidden[e.id] = strength * raw

        elif e.kind == "part_time":
            i = names.index(e.target)
            ref_c = ref_closes[e.source] if e.source in ref_closes else _prices(float(starts[i]), body[i], overnight[i])[1]
            width = np.abs(body[i]) + upper[i] + lower[i]
            v_cur = np.round(np.exp(log_vol[i]))
            st = _part_time_state(e, width, v_cur, ref_c)
            base = e.sign * _norm_by_rms(body[i], 40, 3.0)
            if e.mode == "reverse":
                x = np.where(np.isfinite(st) & np.isfinite(base), base * np.where(st > 0.5, 1.0, -1.0), 0.0)
                strength = STRENGTH["part_time_reverse"][t_idx]
            else:
                x = np.where(np.isfinite(st) & np.isfinite(base) & (st > 0.5), base, 0.0)
                strength = STRENGTH["part_time_gate"][t_idx]
            shift = DAILY * strength * x
            overnight[i, 2:] += shift[:-2]
            hidden[e.id] = shift

    volume = np.round(np.exp(log_vol))
    rows = []
    for i, name in enumerate(names):
        o, c = _prices(float(starts[i]), body[i], overnight[i])
        hi = np.maximum(o, c) + o * upper[i]
        lo = np.maximum(1e-6, np.minimum(o, c) - o * np.minimum(lower[i], 0.45))
        rows.append(pd.DataFrame({
            "ticker": name, "date": days, "known_date": days,
            "open": o, "high": hi, "low": lo, "close": c,
            "volume": volume[i], "vwap": (o + c) / 2.0,
        }))

    return GradedMarket(
        bars=pd.concat(rows, ignore_index=True),
        splits=pd.DataFrame(columns=["ticker", "known_date", "split_from", "split_to"]),
        dividends=pd.DataFrame(columns=["ticker", "known_date", "cash_amount"]),
        days=days,
        tradeable=funds,
        references=refs,
        effects=active,
        hidden=hidden,
        generator_version=GENERATOR_VERSION,
    )
