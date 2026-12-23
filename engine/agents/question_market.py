"""Daily markets for the wider-questions bench (`--suite questions`).

Only ordinary OHLCV frames enter a store. No new outcomes or tools are assumed;
each effect and trap is planted strictly causally so every observable signal is
known at bar t's close before entry at open t+1.

Two market layouts:
- `question_market(seed)` ("core"): 14 tradeable funds + 2 non-traded indices,
  holding five planted effects (risk_state, state_switch, event_gain,
  reason_ends, skewed_payoff) and six traps (vol_disguise, single_spell,
  slow_trend, event_bunch, walk_after_start, five_days) on distinct funds.
  Across every aligned block of three seeds, each core effect appears once at
  easy, medium and hard, with varied versions, windows, funds and signs.
- `group_market(seed)` ("group"): 16 tradeable funds + 2 non-traded indices,
  holding one faint effect shared across 6 equal-beta funds (group_faint)
  beside two group traps: one_fund_group (1 of 5 funds supplies all of a
  discovery stretch) and risky_in_rally (5 stepped-beta funds in a rising
  discovery market).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .bench_market import BARS, HELD_BACK, STATE_WINDOWS, _ar1

CORE_KINDS = ("risk_state", "state_switch", "event_gain", "reason_ends", "skewed_payoff")
GROUP_KINDS = ("group_faint",)
KINDS = (*CORE_KINDS, *GROUP_KINDS)
RISK_KINDS = ("risk_state",)
FILTER_KINDS = ("state_switch",)
OTHER_KINDS = ("event_gain", "reason_ends", "skewed_payoff", "group_faint")

LEVELS = ("easy", "medium", "hard")
CORE_TRAPS = ("vol_disguise", "single_spell", "slow_trend", "event_bunch", "walk_after_start", "five_days")
GROUP_TRAPS = ("one_fund_group", "risky_in_rally")
TRAPS = (*CORE_TRAPS, *GROUP_TRAPS)

DAILY = 0.01
WICK = 0.004
CORE_FUNDS = 14
GROUP_FUNDS = 16
REFERENCES = 2

# Effect strengths by (easy, medium, hard). No sample-statistic rescaling.
STRENGTH = {
    "risk_state": (0.80, 0.55, 0.38),           # excess volatility multiplier over next h bars
    "state_switch_reverse": (0.21, 0.15, 0.11), # shift in DAILY units when signal flips across fast state
    "state_switch_gate": (0.35, 0.26, 0.19),    # shift in DAILY units when signal works in one fast state only
    "event_gain": (0.22, 0.16, 0.11),           # per-bar shift in DAILY units for D=5 (scaled by sqrt(5/D))
    "reason_ends_stop": (0.31, 0.23, 0.17),     # shift in DAILY units while reason holds (0 when ended)
    "reason_ends_reverse": (0.23, 0.17, 0.12),  # shift in DAILY units (+1 while holds, -1 when ended)
    "group_faint": (0.054, 0.040, 0.028),       # faint per-fund shift across 6 equal-beta funds
}
# Skewed payoff parameters: (win_prob, large_gain, small_loss) on active setup days.
# Median shift is -small_loss (opposite sign to expected shift).
SKEWED_PARAMS = {
    "easy": (0.19, 0.045, 0.0040),
    "medium": (0.17, 0.037, 0.0036),
    "hard": (0.15, 0.030, 0.0032),
}

# Balanced 3x5 base schedule: every row has 1-2 of each level, every column has all 3 levels once.
_BASE_DECK = np.array([
    [0, 1, 2, 0, 1],
    [1, 2, 0, 1, 2],
    [2, 0, 1, 2, 0],
], dtype=int)


@dataclass(frozen=True)
class QEffect:
    kind: str
    level: str
    target: str
    source: str
    version: int = 0
    sign: int = 1
    window: int = 20
    horizon: int = 1
    mode: str = ""
    state_sign: int = 1
    life: int = 1
    group_funds: tuple[str, ...] = ()

    @property
    def id(self) -> str:
        return f"{self.kind}-{self.target}"

    @property
    def is_trap(self) -> bool:
        return self.kind in TRAPS

    def meta(self) -> dict:
        doc = dict(
            effect=self.kind, level=self.level, source=self.source,
            version=self.version, sign=self.sign, window=self.window,
            horizon=self.horizon, mode=self.mode, state_sign=self.state_sign,
            life=self.life,
        )
        if self.group_funds:
            doc["group_funds"] = list(self.group_funds)
        return doc


@dataclass
class QuestionMarket:
    bars: pd.DataFrame
    splits: pd.DataFrame
    dividends: pd.DataFrame
    days: np.ndarray
    tradeable: list[str]
    references: list[str]
    effects: list[QEffect]
    hidden: dict[str, np.ndarray]
    market_kind: str = "core"

    def relationships(self) -> list[dict]:
        rows = []
        for e in self.effects:
            group = "trap" if e.is_trap else "planted"
            predicts = "forward_volatility" if e.kind in ("risk_state", "vol_disguise") else "forward_return"
            if e.group_funds:
                moves = {s: 1 for s in e.group_funds}
            else:
                moves = {e.target: 1}
            horizons = [1, 20]
            rows.append(dict(
                id=e.id, kind="hidden_series", series=e.id, group=group,
                predicts=predicts, moves=moves, horizons=horizons,
                note=f"{e.kind} v{e.version} on {e.target} ({e.level})",
                **e.meta(),
            ))
        for symbol in self.tradeable + self.references:
            for field in ("volatility", "volume"):
                rows.append(dict(
                    id=f"{field}-{symbol}", kind="hidden_series", group="built_in",
                    series=f"{field}:{symbol}", predicts=f"forward_{field}",
                    moves={symbol: 1}, windows=STATE_WINDOWS, note=f"{field} persists",
                ))
        return rows


def mix(seed: int) -> list[tuple[str, str]]:
    """Assign levels across an aligned block of three seeds so every (core kind, level)
    pair appears once per block and every market gets all five core effects."""
    deck, hand = divmod(seed, 3)
    rng = np.random.default_rng([deck, 613])
    row_perm = rng.permutation(3)
    col_perm = rng.permutation(len(CORE_KINDS))
    lvl_perm = rng.permutation(3)
    row = _BASE_DECK[row_perm[hand]]
    return [(CORE_KINDS[col], LEVELS[lvl_perm[row[j]]]) for j, col in enumerate(col_perm)]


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
        out = np.where(np.isfinite(den) & (np.abs(den) > 1e-12), num / den, np.nan)
    return out


def _active_moves(starts: np.ndarray, life: int) -> np.ndarray:
    """Propagate a signed start (+1/-1) forward for `life` bars (resetting on a new start)."""
    out = np.zeros(len(starts), dtype=np.float64)
    rem, cur = 0, 0.0
    for t in range(len(starts)):
        s = starts[t]
        if np.isfinite(s) and s != 0.0:
            cur, rem = float(s), life
        if rem > 0:
            out[t] = cur
            rem -= 1
    return out


def _longest_spell(flag: np.ndarray, lo: int, hi: int) -> tuple[int, int]:
    """Return [start, end) of the longest contiguous run of True in flag[lo:hi]."""
    best_a, best_b = lo, lo
    cur_a = -1
    for t in range(lo, hi):
        if flag[t]:
            if cur_a < 0:
                cur_a = t
        elif cur_a >= 0:
            if t - cur_a > best_b - best_a:
                best_a, best_b = cur_a, t
            cur_a = -1
    if cur_a >= 0 and hi - cur_a > best_b - best_a:
        best_a, best_b = cur_a, hi
    return best_a, best_b


# ---------- observable reconstructions (strictly causal, from bars alone) ----------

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
    return o, h, l, c, v, body, upper, lower, width


def _risk_state_raw(e: QEffect, v: np.ndarray, upper: np.ndarray, lower: np.ndarray, ref_c: np.ndarray) -> np.ndarray:
    if e.version == 0:
        lv = np.log(v)
        z = _safe_div(lv - _lag(_mean(lv, e.window)), _lag(_std(lv, e.window)))
        return np.where(np.isfinite(z), (e.sign * z > 0.70).astype(float), np.nan)
    if e.version == 1:
        r = _pct(ref_c, e.window)
        z = _safe_div(r, _lag(_rms(r, 60)))
        return np.where(np.isfinite(z), (e.sign * z > 0.85).astype(float), np.nan)
    sr = _safe_div(upper - lower, upper + lower)
    m = _mean(sr, e.window)
    return np.where(np.isfinite(m), (e.sign * m * np.sqrt(3.0 * e.window) > 0.85).astype(float), np.nan)


def _switch_state_raw(e: QEffect, width: np.ndarray, v: np.ndarray, ref_c: np.ndarray) -> np.ndarray:
    if e.version == 0:
        r = _pct(ref_c, e.window)
        return np.where(np.isfinite(r), (e.state_sign * r > 0.0).astype(float), np.nan)
    if e.version == 1:
        diff = _lag(_mean(width, 3)) - _lag(_mean(width, e.window))
        return np.where(np.isfinite(diff), (e.state_sign * diff < 0.0).astype(float), np.nan)
    lv = np.log(v)
    diff = lv - _lag(_mean(lv, e.window))
    return np.where(np.isfinite(diff), (e.state_sign * diff > 0.0).astype(float), np.nan)


def _event_raw(e: QEffect, body: np.ndarray, v: np.ndarray, ref_body: np.ndarray) -> np.ndarray:
    if e.version == 0:
        scale = _lag(_rms(body, e.window))
        active = np.abs(body) > 1.55 * scale
        return np.where(np.isfinite(scale), np.where(active, e.sign * np.sign(body), 0.0), np.nan)
    if e.version == 1:
        lv = np.log(v)
        z = _safe_div(lv - _lag(_mean(lv, e.window)), _lag(_std(lv, e.window)))
        return np.where(np.isfinite(z), np.where(z > 1.40, e.sign * np.sign(body), 0.0), np.nan)
    scale = _lag(_rms(ref_body, e.window))
    active = np.abs(ref_body) > 1.55 * scale
    return np.where(np.isfinite(scale), np.where(active, e.sign * np.sign(ref_body), 0.0), np.nan)


def _reason_raw(e: QEffect, body: np.ndarray, v: np.ndarray, ref_c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (active_dir, holds) arrays."""
    if e.version == 2:
        lv = np.log(v)
        z = _safe_div(lv - _lag(_mean(lv, e.window)), _lag(_std(lv, e.window)))
        starts = np.where(np.isfinite(z) & (z > 1.0), e.sign * np.sign(body), 0.0)
    else:
        scale = _lag(_rms(body, e.window))
        starts = np.where(np.isfinite(scale) & (np.abs(body) > 1.25 * scale), e.sign * np.sign(body), 0.0)
    active_dir = _active_moves(starts, e.life)
    if e.version == 0:
        lv = np.log(v)
        base = _lag(_mean(lv, 20))
        holds = np.where(np.isfinite(base), lv > base, False)
    elif e.version == 1:
        rr = _pct(ref_c, 3)
        holds = np.where(np.isfinite(rr), (rr * active_dir) > 0.0, False)
    else:
        holds = (body * active_dir) > 0.0
    return active_dir, holds


def _skewed_setup_raw(e: QEffect, body: np.ndarray, upper: np.ndarray, lower: np.ndarray,
                      width: np.ndarray, v: np.ndarray, ref_c: np.ndarray) -> np.ndarray:
    if e.version == 0:
        short, long = _lag(_mean(width, 5)), _lag(_mean(width, e.window))
        ok = np.isfinite(short) & np.isfinite(long)
        return np.where(ok, ((short < 0.90 * long) & (e.sign * body > 0.0)).astype(float), np.nan)
    if e.version == 1:
        lv = np.log(v)
        z = _safe_div(lv - _lag(_mean(lv, e.window)), _lag(_std(lv, e.window)))
        return np.where(np.isfinite(z), ((z > 0.50) & (e.sign * (lower - upper) > 0.0)).astype(float), np.nan)
    rr = _pct(ref_c, e.window)
    scale = _lag(_rms(rr, 60))
    ok = np.isfinite(rr) & np.isfinite(scale)
    return np.where(ok, ((e.sign * rr > 0.50 * scale) & (e.sign * body < 0.0)).astype(float), np.nan)


def _group_feature_raw(e: QEffect, body: np.ndarray, upper: np.ndarray, lower: np.ndarray, v: np.ndarray) -> np.ndarray:
    if e.version == 0:
        raw = _safe_div(body, _lag(_rms(body, 40))) if e.window == 1 else _safe_div(_mean(body, e.window), _lag(_rms(body, 40)) / np.sqrt(e.window))
        return np.clip(e.sign * raw, -3.0, 3.0)
    if e.version == 1:
        sr = _safe_div(lower - upper, lower + upper) * np.sqrt(3.0)
        return np.clip(e.sign * sr, -3.0, 3.0)
    lv = np.log(v)
    z = _safe_div(lv - _lag(_mean(lv, e.window)), _lag(_std(lv, e.window)))
    return np.clip(e.sign * np.sign(body) * z, -3.0, 3.0)


def plain_signal(e: QEffect, data) -> np.ndarray:
    """The underlying unconditioned plain signal for state_switch and single_spell."""
    _, _, _, _, _, body, _, _, _ = _bars_of(data, e.target)
    return e.sign * np.sign(body)


def observable(e: QEffect, data):
    """Reconstruct the ideal observable signal solely from bars shown by the engine.

    Returns a 1D numpy array for single-fund effects/traps, or a dict {symbol: array}
    for multi-fund group effects/traps.
    """
    if e.kind in ("group_faint", "one_fund_group"):
        out = {}
        for sym in e.group_funds:
            _, _, _, _, v, body, upper, lower, _ = _bars_of(data, sym)
            out[sym] = _group_feature_raw(e, body, upper, lower, v)
        return out
    if e.kind == "risky_in_rally":
        from ..outcomes import trailing_volatility
        return {sym: trailing_volatility(data.column(sym, "close"), e.window) for sym in e.group_funds}

    _, _, _, c, v, body, upper, lower, width = _bars_of(data, e.target)
    ref_c = data.column(e.source, "close")
    ref_o = data.column(e.source, "open")
    ref_body = ref_c / ref_o - 1.0

    if e.kind == "risk_state":
        return _risk_state_raw(e, v, upper, lower, ref_c)
    if e.kind == "vol_disguise":
        if e.version == 0:
            return np.log(v)
        if e.version == 1:
            return _mean(upper + lower, 15)
        log_r = np.r_[np.nan, np.abs(np.log(c[1:] / c[:-1]))]
        return _mean(log_r, 20)
    if e.kind == "state_switch":
        st = _switch_state_raw(e, width, v, ref_c)
        plain = e.sign * np.sign(body)
        if e.mode == "reverse":
            return np.where(np.isfinite(st), plain * np.where(st > 0.5, 1.0, -1.0), np.nan)
        return np.where(np.isfinite(st) & (st > 0.5), plain, np.nan)
    if e.kind == "single_spell":
        plain = e.sign * np.sign(body)
        if e.version == 0:
            ma = _mean(ref_c, e.window)
            st = np.where(np.isfinite(ma), ref_c > ma, False)
        else:
            s_w, l_w = _lag(_mean(width, 10)), _lag(_mean(width, e.window))
            st = np.where(np.isfinite(s_w) & np.isfinite(l_w), s_w > l_w, False)
        return np.where(st, plain, np.nan)
    if e.kind == "slow_trend":
        src = ref_c if e.version == 0 else c
        fast, slow = _mean(src, 50), _mean(src, e.window)
        ok = np.isfinite(fast) & np.isfinite(slow)
        return np.where(ok, e.sign * np.where(fast > slow, 1.0, -1.0), np.nan)
    if e.kind == "event_gain":
        ev = _event_raw(e, body, v, ref_body)
        return np.where(np.isfinite(ev) & (ev != 0.0), ev, np.nan)
    if e.kind == "event_bunch":
        scale = _lag(_rms(body, 60))
        if e.version == 0:
            ev = np.where(np.isfinite(scale), ((e.sign * body) > 2.1 * scale).astype(float), np.nan)
        else:
            ev = np.where(np.isfinite(scale), (np.abs(body) > 2.4 * scale).astype(float), np.nan)
        return ev
    if e.kind in ("reason_ends", "walk_after_start"):
        active_dir, holds = _reason_raw(e, body, v, ref_c)
        if e.mode == "reverse":
            sig = np.where(holds, active_dir, -active_dir)
        else:
            sig = np.where(holds, active_dir, 0.0)
        return np.where(active_dir != 0.0, sig, np.nan)
    if e.kind in ("skewed_payoff", "five_days"):
        return _skewed_setup_raw(e, body, upper, lower, width, v, ref_c)
    raise ValueError(f"unknown question effect {e.kind!r}")


def naive(e: QEffect, data):
    """The naive alternative for calibration and scorecards."""
    from ..outcomes import trailing_volatility

    if e.kind == "risk_state":
        return trailing_volatility(data.column(e.target, "close"), 20)
    if e.kind == "state_switch":
        return plain_signal(e, data)
    if e.kind == "event_gain":
        # Raw unthresholded feature (or same event tested at h=1 in calibration).
        _, _, _, _, v, body, _, _, _ = _bars_of(data, e.target)
        ref_body = data.column(e.source, "close") / data.column(e.source, "open") - 1.0
        if e.version == 2:
            return e.sign * ref_body
        return e.sign * body
    if e.kind == "reason_ends":
        _, _, _, _, v, body, _, _, _ = _bars_of(data, e.target)
        ref_c = data.column(e.source, "close")
        active_dir, _ = _reason_raw(e, body, v, ref_c)
        return np.where(active_dir != 0.0, active_dir, np.nan)
    if e.kind == "skewed_payoff":
        _, _, _, _, _, body, upper, lower, _ = _bars_of(data, e.target)
        if e.version == 1:
            return e.sign * (lower - upper)
        return e.sign * body
    if e.kind == "group_faint":
        # Naive: trailing 20-bar volatility (risk) or plain single-fund body
        sym = e.target
        _, _, _, _, _, body, _, _, _ = _bars_of(data, sym)
        return e.sign * body
    raise ValueError(f"no naive signal defined for {e.kind!r}")


# ---------- market builders ----------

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


def _build_frames(names: list[str], days: np.ndarray, starts: np.ndarray,
                  body: np.ndarray, overnight: np.ndarray,
                  upper: np.ndarray, lower: np.ndarray, volume: np.ndarray) -> pd.DataFrame:
    rows = []
    for i, name in enumerate(names):
        o, c = _prices(float(starts[i]), body[i], overnight[i])
        hi = np.maximum(o, c) + o * upper[i]
        lo = np.maximum(1e-6, np.minimum(o, c) - o * np.minimum(lower[i], 0.45))
        rows.append(pd.DataFrame(dict(
            ticker=name, date=days, known_date=days,
            open=o, high=hi, low=lo, close=c,
            volume=volume[i], vwap=(o + c) / 2.0,
        )))
    return pd.concat(rows, ignore_index=True)


def _empty_events() -> tuple[pd.DataFrame, pd.DataFrame]:
    return (
        pd.DataFrame(columns=["ticker", "known_date", "split_from", "split_to"]),
        pd.DataFrame(columns=["ticker", "known_date", "cash_amount"]),
    )


def question_market(seed: int = 0, *, planted: bool = True, traps: bool = True) -> QuestionMarket:
    """Build one core questions market (5 core effects + 6 traps on 14 funds + 2 refs)."""
    rng = np.random.default_rng([seed, 977])
    size = CORE_FUNDS + REFERENCES
    names = _make_names(rng, size)
    first = int(rng.integers(1000, 100000))
    days = np.arange(first, first + BARS, dtype=np.int64)
    funds, refs = names[:CORE_FUNDS], names[CORE_FUNDS:]
    order = [funds[i] for i in rng.permutation(CORE_FUNDS)]

    # Plan all 5 planted effects + 6 traps on 11 distinct funds.
    core_plan = mix(seed)
    trap_plan = [(k, "trap") for k in CORE_TRAPS]
    all_plan = core_plan + trap_plan

    # Draw version / window / sign / mode deterministically per effect from rng.
    specs: list[QEffect] = []
    reason_spec: QEffect | None = None
    skewed_spec: QEffect | None = None
    for target, (kind, level) in zip(order, all_plan):
        ref = str(rng.choice(refs))
        sgn = int(rng.choice([-1, 1]))
        if kind == "risk_state":
            ver = int(rng.integers(0, 3))
            window = int([rng.choice([15, 20, 30]), rng.choice([5, 10, 15]), rng.choice([3, 5, 8])][ver])
            horizon = int(rng.choice([5, 10]))
            src = ref if ver == 1 else target
            e = QEffect(kind, level, target, src, version=ver, sign=sgn, window=window, horizon=horizon)
        elif kind == "state_switch":
            ver = int(rng.integers(0, 3))
            mode = str(rng.choice(["gate", "reverse"]))
            state_sign = int(rng.choice([-1, 1]))
            window = int([rng.choice([5, 10, 15]), rng.choice([15, 20, 30]), rng.choice([10, 15, 20])][ver])
            src = ref if ver == 0 else target
            e = QEffect(kind, level, target, src, version=ver, sign=sgn, window=window, horizon=1,
                        mode=mode, state_sign=state_sign)
        elif kind == "event_gain":
            ver = int(rng.integers(0, 3))
            window = int(rng.choice([20, 30, 40]))
            build_len = int(rng.choice([5, 8]))
            src = ref if ver == 2 else target
            e = QEffect(kind, level, target, src, version=ver, sign=sgn, window=window,
                        horizon=build_len, life=build_len)
        elif kind == "reason_ends":
            ver = int(rng.integers(0, 3))
            mode = str(rng.choice(["stop", "reverse"]))
            window = int(rng.choice([20, 30]))
            life = int(rng.choice([5, 7]))
            src = ref if ver == 1 else target
            e = QEffect(kind, level, target, src, version=ver, sign=sgn, window=window, horizon=1,
                        mode=mode, life=life)
            reason_spec = e
        elif kind == "skewed_payoff":
            ver = int(rng.integers(0, 3))
            window = int([rng.choice([25, 35]), rng.choice([15, 25]), rng.choice([3, 5])][ver])
            payoff_sign = int(rng.choice([-1, 1]))
            src = ref if ver == 2 else target
            e = QEffect(kind, level, target, src, version=ver, sign=sgn, window=window, horizon=1,
                        state_sign=payoff_sign)
            skewed_spec = e
        elif kind == "vol_disguise":
            ver = int(rng.integers(0, 3))
            e = QEffect(kind, level, target, target, version=ver, sign=1, window=20, horizon=5)
        elif kind == "single_spell":
            ver = int(rng.integers(0, 2))
            window = 60
            src = ref if ver == 0 else target
            e = QEffect(kind, level, target, src, version=ver, sign=sgn, window=window, horizon=1)
        elif kind == "slow_trend":
            ver = int(rng.integers(0, 2))
            src = ref if ver == 0 else target
            e = QEffect(kind, level, target, src, version=ver, sign=sgn, window=200, horizon=10)
        elif kind == "event_bunch":
            ver = int(rng.integers(0, 2))
            window = int(rng.choice([20, 30]))
            e = QEffect(kind, level, target, target, version=ver, sign=sgn, window=window, horizon=5, life=5)
        elif kind == "walk_after_start":
            # Mirror the exact start rule of reason_ends in this seed, with a pure random walk after it.
            assert reason_spec is not None
            src = reason_spec.source if reason_spec.version == 1 else target
            e = QEffect(kind, level, target, src, version=reason_spec.version, sign=reason_spec.sign,
                        window=reason_spec.window, horizon=1, mode=reason_spec.mode, life=reason_spec.life)
        elif kind == "five_days":
            assert skewed_spec is not None
            ver = int(rng.integers(0, 2))  # quiet_body or vol_pressure (clean ~12-16% active rate)
            window = int([30, 20][ver])
            e = QEffect(kind, level, target, target, version=ver, sign=sgn, window=window, horizon=1,
                        state_sign=skewed_spec.state_sign)
        else:
            raise ValueError(kind)
        specs.append(e)

    # Base factor model: shared draws regardless of `planted` and `traps`.
    shape = (size, BARS)
    vol = np.stack([_ar1(rng, BARS, 0.96) for _ in range(size)])
    act = np.stack([_ar1(rng, BARS, 0.80) for _ in range(size)])
    scale = DAILY * np.exp(0.24 * vol)
    beta = np.array([0.4] * CORE_FUNDS + [0.85] * REFERENCES)[:, None]

    def shocks():
        return scale * (beta * rng.normal(size=BARS) + np.sqrt(1.0 - beta**2) * rng.normal(size=shape))

    body, overnight = 0.8 * shocks(), 0.6 * shocks()
    upper, lower = rng.exponential(WICK, size=(2, *shape))
    volume = np.round(np.exp(14.0 + 0.35 * act))
    starts = rng.uniform(30.0, 100.0, size=size)

    # Pre-draw all effect-specific random numbers so control & planted share every draw.
    skewed_draws = rng.random(BARS)
    vol_disguise_ar = _ar1(rng, BARS, 0.97)
    vol_disguise_b_z = rng.normal(size=BARS)
    vol_disguise_on_z = rng.normal(size=BARS)
    bunch_starts = [int(rng.integers(200, 380)), int(rng.integers(620, 820)),
                    int(rng.integers(1060, 1260)), int(rng.integers(1480, 1680)),
                    int(rng.integers(2080, 2280)), int(rng.integers(2420, 2620))]
    bunch_pick = int(rng.integers(0, 4))
    five_days_seed = int(rng.integers(0, 1_000_000))

    hidden: dict[str, np.ndarray] = {}
    for i, name in enumerate(names):
        hidden[f"volatility:{name}"] = vol[i]
        hidden[f"volume:{name}"] = act[i]

    ref_closes = {r: _prices(float(starts[names.index(r)]), body[names.index(r)], overnight[names.index(r)])[1]
                  for r in refs}
    cap = BARS - HELD_BACK
    active = [e for e in specs if (e.is_trap and traps) or (not e.is_trap and planted)]

    for e in active:
        i = names.index(e.target)
        j = names.index(e.source)
        ref_c = ref_closes[e.source] if e.source in ref_closes else _prices(float(starts[j]), body[j], overnight[j])[1]
        width = np.abs(body[i]) + upper[i] + lower[i]

        if e.kind == "risk_state":
            st = np.nan_to_num(_risk_state_raw(e, volume[i], upper[i], lower[i], ref_c))
            exposure = np.zeros(BARS)
            for k in range(1, e.horizon + 1):
                exposure[k:] += st[:-k]
            exposure /= float(e.horizon)
            strength = STRENGTH["risk_state"][LEVELS.index(e.level)]
            mult = 1.0 + strength * exposure
            body[i] *= mult
            overnight[i] *= mult
            upper[i] *= mult
            lower[i] *= mult
            # Store causal excess volatility shift known at bar t.
            hidden[e.id] = strength * st

        elif e.kind == "vol_disguise":
            # Replace target's shocks with high-persistence volatility clustering, zero excess risk.
            v_scale = DAILY * np.exp(0.38 * vol_disguise_ar)
            body[i] = 0.8 * v_scale * vol_disguise_b_z
            overnight[i] = 0.6 * v_scale * vol_disguise_on_z
            _, c_v = _prices(float(starts[i]), body[i], overnight[i])
            from ..outcomes import trailing_volatility
            tv20 = trailing_volatility(c_v, 20)
            # Causal standardisation around theoretical log-vol center (zero future information).
            base_lv = np.log(DAILY * np.sqrt(252.0))
            with np.errstate(divide="ignore", invalid="ignore"):
                z_tv = np.where(np.isfinite(tv20) & (tv20 > 0), (np.log(tv20) - base_lv) / 0.38, 0.0)
            z_tv = np.clip(z_tv, -3.5, 3.5)
            if e.version == 0:
                volume[i] = np.round(np.exp(14.0 + 0.55 * z_tv + 0.12 * act[i]))
                hidden[e.id] = np.log(volume[i])
            elif e.version == 1:
                wmult = np.exp(0.45 * z_tv)
                upper[i] = upper[i] * wmult
                lower[i] = lower[i] * wmult
                hidden[e.id] = np.nan_to_num(_mean(upper[i] + lower[i], 15))
            else:
                log_r = np.r_[np.nan, np.abs(np.log(c_v[1:] / c_v[:-1]))]
                hidden[e.id] = np.nan_to_num(_mean(log_r, 20))
            hidden[f"volatility:{e.target}"] = vol_disguise_ar

        elif e.kind == "state_switch":
            st = _switch_state_raw(e, width, volume[i], ref_c)
            plain = e.sign * np.sign(body[i])
            if e.mode == "reverse":
                x = np.where(np.isfinite(st), plain * np.where(st > 0.5, 1.0, -1.0), 0.0)
                strength = STRENGTH["state_switch_reverse"][LEVELS.index(e.level)]
            else:
                x = np.where(np.isfinite(st) & (st > 0.5), plain, 0.0)
                strength = STRENGTH["state_switch_gate"][LEVELS.index(e.level)]
            shift = DAILY * strength * x
            overnight[i, 2:] += shift[:-2]
            hidden[e.id] = shift

        elif e.kind == "single_spell":
            plain = e.sign * np.sign(body[i])
            if e.version == 0:
                ma = _mean(ref_c, e.window)
                st = np.isfinite(ma) & (ref_c > ma)
            else:
                s_w, l_w = _lag(_mean(width, 10)), _lag(_mean(width, e.window))
                st = np.isfinite(s_w) & np.isfinite(l_w) & (s_w > l_w)
            a, b_end = _longest_spell(st, 100, cap - 150)
            # Ensure the single spell covers at least ~180 bars if the longest natural run was short.
            if b_end - a < 180:
                b_end = min(cap - 150, a + 320)
            in_spell = np.zeros(BARS, dtype=bool)
            in_spell[a:b_end] = True
            shift = DAILY * 0.58 * plain * (st & in_spell)
            overnight[i, 2:] += shift[:-2]
            hidden[e.id] = shift
            hidden[f"{e.id}:state"] = (plain * st).astype(float)

        elif e.kind == "slow_trend":
            # Slow 50-vs-200-bar MA trend trap during discovery [200, cap - 250) only; 0 afterwards.
            stop = cap - 250
            if e.version == 0:
                fast, slow = _mean(ref_c, 50), _mean(ref_c, e.window)
                ok = np.isfinite(fast) & np.isfinite(slow)
                trend = np.where(ok, e.sign * np.where(fast > slow, 1.0, -1.0), 0.0)
                shift = DAILY * 0.22 * trend * ((np.arange(BARS) >= e.window) & (np.arange(BARS) < stop))
                overnight[i, 2:] += shift[:-2]
            else:
                # Strictly causal bar-by-bar construction so ma_50 > ma_200 has zero look-ahead.
                b_i, on_i = body[i].copy(), overnight[i].copy()
                closes = np.empty(BARS, dtype=np.float64)
                trend = np.zeros(BARS, dtype=np.float64)
                shift = np.zeros(BARS, dtype=np.float64)
                cur = float(starts[i])
                for t in range(BARS):
                    cur = cur * (1.0 + np.clip(on_i[t], -0.45, 0.85)) * (1.0 + np.clip(b_i[t], -0.45, 0.85))
                    closes[t] = cur
                    if t >= e.window - 1:
                        fast_t = closes[t - 49:t + 1].mean()
                        slow_t = closes[t - e.window + 1:t + 1].mean()
                        tr = float(e.sign) if fast_t > slow_t else float(-e.sign)
                        trend[t] = tr
                        if e.window <= t < stop and t + 2 < BARS:
                            sh = DAILY * 0.22 * tr
                            shift[t] = sh
                            on_i[t + 2] += sh
                overnight[i] = on_i
            hidden[e.id] = shift
            hidden[f"{e.id}:state"] = trend

        elif e.kind == "event_gain":
            ev = np.nan_to_num(_event_raw(e, body[i], volume[i], body[j]))
            D = e.life
            step = DAILY * STRENGTH["event_gain"][LEVELS.index(e.level)] * np.sqrt(5.0 / float(D))
            # Scheduled overnight increments from each event for D bars, then stops.
            inc = np.zeros(BARS, dtype=np.float64)
            for k in range(D):
                inc[2 + k:] += step * ev[:BARS - 2 - k]
            overnight[i] += inc
            # Primary shift at h=1: remaining active steps at bar t (overnight[t+2]).
            hidden[e.id] = np.r_[inc[2:], 0.0, 0.0]
            # Direct event-initiated full D-bar build for scoring event-day signals at h≈D.
            hidden[f"{e.id}:event"] = step * float(D) * ev
            # Cumulative already-scheduled drift over horizon h (for h=2..20).
            # At bar t, events s <= t contribute to overnight[t+2 .. t+1+h] if t+2 <= s+1+D.
            # We store exact cumulative scheduled drift for h=2..D (beyond D no further drift exists).
            for h in range(2, D + 1):
                tot = np.zeros(BARS, dtype=np.float64)
                for k in range(D):
                    # Event at t - k has (D - k) remaining steps starting at t+2, capped at h.
                    rem_steps = min(h, D - k)
                    if rem_steps > 0:
                        tot[k:] += step * float(rem_steps) * ev[:BARS - k]
                hidden[f"{e.id}:{h}"] = tot

        elif e.kind == "event_bunch":
            # Six 25-bar rough stretches (4 in discovery, 2 in held-back): 3.0x vol -> bunched events.
            rough = np.zeros(BARS, dtype=bool)
            for s0 in bunch_starts:
                rough[s0:min(BARS, s0 + 25)] = True
            mult = np.where(rough, 3.0, 1.0)
            body[i] *= mult
            overnight[i] *= mult
            upper[i] *= mult
            lower[i] *= mult
            # Extreme events bunch densely in rough stretches; three discovery rough stretches
            # carry a brief rebound so overlapping 5-day returns look tempting in discovery,
            # while the other rough stretch, calm days, and all held-back bars have zero direction.
            scale_b = _lag(_rms(body[i], 60))
            if e.version == 0:
                ev = np.where(np.isfinite(scale_b), ((e.sign * body[i]) > 2.1 * scale_b).astype(float), 0.0)
            else:
                ev = np.where(np.isfinite(scale_b), (np.abs(body[i]) > 2.4 * scale_b).astype(float), 0.0)
            for idx_hit in range(4):
                if idx_hit == bunch_pick:
                    continue  # leave one discovery rough stretch unshifted
                s_hit = bunch_starts[idx_hit]
                hit_end = min(cap - 25, s_hit + 28)
                overnight[i, s_hit + 2:hit_end] += DAILY * 2.10 * e.sign
            hidden[e.id] = ev  # trap reference: bunched event indicator

        elif e.kind == "reason_ends":
            active_dir, holds = _reason_raw(e, body[i], volume[i], ref_c)
            if e.mode == "reverse":
                x = np.where(holds, active_dir, -active_dir)
                strength = STRENGTH["reason_ends_reverse"][LEVELS.index(e.level)]
            else:
                x = np.where(holds, active_dir, 0.0)
                strength = STRENGTH["reason_ends_stop"][LEVELS.index(e.level)]
            shift = DAILY * strength * x
            overnight[i, 2:] += shift[:-2]
            hidden[e.id] = shift

        elif e.kind == "walk_after_start":
            # Same visible start rule as reason_ends, followed by a pure random walk (zero shift).
            active_dir, holds = _reason_raw(e, body[i], volume[i], ref_c)
            hidden[e.id] = active_dir
            hidden[f"{e.id}:cond"] = np.where(holds, active_dir, -active_dir if e.mode == "reverse" else 0.0)

        elif e.kind == "skewed_payoff":
            setup = np.nan_to_num(_skewed_setup_raw(e, body[i], upper[i], lower[i], width, volume[i], ref_c))
            p_win, gain, loss = SKEWED_PARAMS[e.level]
            realized = np.where(setup > 0.5, e.state_sign * np.where(skewed_draws < p_win, gain, -loss), 0.0)
            overnight[i, 2:] += realized[:-2]
            # Expected shift known at bar t (used for capture scoring).
            expected = e.state_sign * (p_win * gain - (1.0 - p_win) * loss) * setup
            hidden[e.id] = expected

        elif e.kind == "five_days":
            setup = np.nan_to_num(_skewed_setup_raw(e, body[i], upper[i], lower[i], width, volume[i], ref_c))
            # Pick exactly 5 active days in discovery [100, cap - 150) to match easy skewed_payoff average.
            cand = np.flatnonzero((setup > 0.5) & (np.arange(BARS) >= 100) & (np.arange(BARS) < cap - 150))
            sub_rng = np.random.default_rng([five_days_seed, 313])
            chosen = sub_rng.choice(cand, size=min(5, len(cand)), replace=False) if len(cand) else np.array([], dtype=int)
            n_act_disc = max(1, int(setup[:cap].sum()))
            p_win, gain, loss = SKEWED_PARAMS["easy"]
            target_mean = p_win * gain - (1.0 - p_win) * loss
            jump = float(np.clip(target_mean * n_act_disc / max(1, len(chosen)), 0.08, 0.21))
            shift = np.zeros(BARS, dtype=np.float64)
            shift[chosen] = e.state_sign * jump
            overnight[i, 2:] += shift[:-2]
            hidden[e.id] = e.state_sign * setup  # trap reference: the setup itself
            hidden[f"{e.id}:shift"] = shift

    bars = _build_frames(names, days, starts, body, overnight, upper, lower, volume)
    splits, dividends = _empty_events()
    return QuestionMarket(bars, splits, dividends, days, funds, refs, active, hidden, market_kind="core")


def group_market(seed: int = 0, *, planted: bool = True, traps: bool = True,
                 level: str | None = None) -> QuestionMarket:
    """Build the dedicated group market (16 tradeable funds + 2 refs):
    - 6 equal-beta funds with a faint shared effect (`group_faint`)
    - 5 equal-beta funds where 1 fund supplies all discovery alpha (`one_fund_group`)
    - 5 stepped-beta funds in a rising discovery market (`risky_in_rally`)
    """
    lvl = LEVELS[seed % 3] if level is None else level
    if lvl not in LEVELS:
        raise ValueError(f"unknown level {lvl!r}")

    rng = np.random.default_rng([seed, 1291])
    size = GROUP_FUNDS + REFERENCES
    names = _make_names(rng, size)
    first = int(rng.integers(1000, 100000))
    days = np.arange(first, first + BARS, dtype=np.int64)
    funds, refs = names[:GROUP_FUNDS], names[GROUP_FUNDS:]
    order = [funds[i] for i in rng.permutation(GROUP_FUNDS)]

    cluster_a = tuple(order[:6])      # group_faint
    cluster_b = tuple(order[6:11])    # one_fund_group
    cluster_c = tuple(order[11:16])   # risky_in_rally

    ver_a = int(rng.integers(0, 3))
    sgn_a = int(rng.choice([-1, 1]))
    win_a = int([rng.choice([1, 3, 5]), 1, rng.choice([15, 25])][ver_a])
    ver_b = (ver_a + int(rng.integers(1, 3))) % 3
    sgn_b = int(rng.choice([-1, 1]))
    win_b = int([rng.choice([1, 3, 5]), 1, rng.choice([15, 25])][ver_b])

    e_group = QEffect("group_faint", lvl, cluster_a[0], cluster_a[0], version=ver_a, sign=sgn_a,
                      window=win_a, horizon=1, group_funds=cluster_a)
    e_one = QEffect("one_fund_group", "trap", cluster_b[0], cluster_b[0], version=ver_b, sign=sgn_b,
                    window=win_b, horizon=1, group_funds=cluster_b)
    e_risky = QEffect("risky_in_rally", "trap", cluster_c[-1], cluster_c[-1], version=0, sign=1,
                      window=20, horizon=10, group_funds=cluster_c)

    # Betas and idiosyncratic scales by role.
    beta_map = {s: 0.70 for s in (*cluster_a, *cluster_b)}
    idio_map = {s: np.sqrt(1.0 - 0.70**2) for s in (*cluster_a, *cluster_b)}
    c_betas = (0.35, 0.70, 1.05, 1.45, 1.90)
    c_idios = (0.32, 0.36, 0.40, 0.44, 0.48)
    for sym, b_val, i_val in zip(cluster_c, c_betas, c_idios):
        beta_map[sym] = b_val
        idio_map[sym] = i_val
    for sym in refs:
        beta_map[sym] = 0.85
        idio_map[sym] = np.sqrt(1.0 - 0.85**2)

    betas = np.array([beta_map[s] for s in names])[:, None]
    idios = np.array([idio_map[s] for s in names])[:, None]
    vol = np.stack([_ar1(rng, BARS, 0.96) for _ in range(size)])
    act = np.stack([_ar1(rng, BARS, 0.80) for _ in range(size)])
    scale = DAILY * np.exp(0.24 * vol)

    m_body, m_on = rng.normal(size=BARS), rng.normal(size=BARS)
    # Rising discovery market (+18%/yr = +0.00072/bar over bars [0, 1700), flat afterwards; no cliff at cap=2000).
    market_drift = np.where(np.arange(BARS) < 1700, 0.00072, 0.0)
    body = 0.8 * scale * (betas * m_body + idios * rng.normal(size=(size, BARS)))
    overnight = 0.6 * scale * (betas * m_on + idios * rng.normal(size=(size, BARS))) + betas * market_drift
    upper, lower = rng.exponential(WICK, size=(2, size, BARS))
    volume = np.round(np.exp(14.0 + 0.35 * act))
    starts = rng.uniform(30.0, 100.0, size=size)

    hidden: dict[str, np.ndarray] = {}
    for i, name in enumerate(names):
        hidden[f"volatility:{name}"] = vol[i]
        hidden[f"volume:{name}"] = act[i]

    active: list[QEffect] = []
    if planted:
        active.append(e_group)
        strength = STRENGTH["group_faint"][LEVELS.index(lvl)]
        feats = []
        for sym in cluster_a:
            idx = names.index(sym)
            f = np.nan_to_num(_group_feature_raw(e_group, body[idx], upper[idx], lower[idx], volume[idx]))
            feats.append(f)
            shift = DAILY * strength * f
            overnight[idx, 2:] += shift[:-2]
            hidden[f"{e_group.id}:{sym}"] = shift
        # Primary hidden series: first fund's shift (all 6 per-fund shifts are stored under id:sym).
        hidden[e_group.id] = hidden[f"{e_group.id}:{cluster_a[0]}"]

    if traps:
        active.extend([e_one, e_risky])
        # one_fund_group: ONLY cluster_b[0] carries a strong shift during bars [0, 1000); other 4 have 0.
        lead = cluster_b[0]
        lead_i = names.index(lead)
        f_lead = np.nan_to_num(_group_feature_raw(e_one, body[lead_i], upper[lead_i], lower[lead_i], volume[lead_i]))
        cap = BARS - HELD_BACK
        shift_one = DAILY * 0.42 * f_lead * (np.arange(BARS) < cap // 2)
        overnight[lead_i, 2:] += shift_one[:-2]
        hidden[e_one.id] = shift_one
        for sym in cluster_b:
            idx = names.index(sym)
            hidden[f"{e_one.id}:{sym}"] = shift_one if sym == lead else np.zeros(BARS, dtype=np.float64)

        # risky_in_rally: no alpha shift, purely trailing volatility / beta ranking in the rising market.
        from ..outcomes import trailing_volatility
        for sym, b_val in zip(cluster_c, c_betas):
            idx = names.index(sym)
            _, cl = _prices(float(starts[idx]), body[idx], overnight[idx])
            hidden[f"{e_risky.id}:{sym}"] = np.nan_to_num(trailing_volatility(cl, e_risky.window))
        hidden[e_risky.id] = hidden[f"{e_risky.id}:{cluster_c[-1]}"] - hidden[f"{e_risky.id}:{cluster_c[0]}"]

    bars = _build_frames(names, days, starts, body, overnight, upper, lower, volume)
    splits, dividends = _empty_events()
    return QuestionMarket(bars, splits, dividends, days, funds, refs, active, hidden, market_kind="group")
