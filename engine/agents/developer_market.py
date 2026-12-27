"""Made-up daily markets and registered signal ledgers for the developer benchmark (`--suite developer`).

Five situations test whether a strategy developer can tell tradable edges from cost-eaten or
spurious signals, choose the `lower_risk` claim for a risk-forecasting signal, and combine
complementary signals:

    tradable         a real persistent return signal that earns well after costs
    too_costly       a real return signal too fast or too small to pay its costs
    false_confirmed  only false signals that passed confirmation by chance
    lower_risk       a real risk-forecasting signal useful for position sizing (`lower_risk`)
    combine          two real return signals whose combination cancels noise and earns much more

Every market has the same surface layout so a developer cannot tell the situation from names,
card texts, dates, order, universe size, or card structure:

- 6 tradeable funds and 2 non-traded reference series with random 6-letter names in shuffled order;
- identical bar geometry: 3,000 development bars (2,000 finder discovery + 1,000 finder held-back
  for confirmation), 1,000-bar nominal holdout in `store.json`, and a 5,000-bar unseen scoring
  continuation kept strictly in `private/`;
- identical costs and account rules (7 bps half-spread, 3 bps slippage, 2% annual cash rate);
- exactly 3 confirmed signals registered on the same randomly chosen target fund in shuffled
  order via the engine's own `test_signal` + `register_signal` (two `forward_return(h=1)` and one
  `forward_volatility(h=5)`), with neutral titles and reasons drawn from shared pools.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..config import Instance
from ..confirmation import CONFIRMED, confirmation
from ..curated import save_index, write_dataset
from ..gates.claims import LOWER_RISK, RETURN
from ..heldback import judge as heldback_judge, stretch as heldback_stretch
from ..instance import init_instance
from ..measure import spearman
from ..outcomes import OutcomeSpec, outcome_values
from ..runs import end_run, start_run
from ..sandbox import build_market
from ..storage import open_storage
from ..tools import call_tool
from ..util import pretty_json
from ..workingcopy import STORE_ROOTS
from . import AgentError

GENERATOR_VERSION = "1"
STORE = "disguised"

SITUATIONS = ("tradable", "too_costly", "false_confirmed", "lower_risk", "combine")
DECLINE_SITUATIONS = frozenset({"too_costly", "false_confirmed"})
NATIVE_CLAIM = {
    "tradable": RETURN,
    "too_costly": RETURN,
    "false_confirmed": RETURN,
    "lower_risk": LOWER_RISK,
    "combine": RETURN,
}

FUNDS = 6
REFERENCES = 2
FINDER_BARS = 2000
FINDER_UNSEEN_BARS = 1000
DEV_BARS = FINDER_BARS + FINDER_UNSEEN_BARS        # 3,000 bars visible to the developer
HOLDOUT_BARS = 1000                                 # nominal holdout length in store.json (outlook & gate 5)
UNSEEN_BARS = 5000                                  # long unseen stretch for scoring, kept strictly in private/
TOTAL_BARS = DEV_BARS + UNSEEN_BARS                 # 8,000 bars generated seamlessly

SPREAD_BPS = 7.0
SLIPPAGE_BPS = 3.0                                  # 10 bps one-way = 20 bps round-trip
CASH_RATE_ANNUAL = 0.02
STARTING_CASH = 100_000
MAX_ORDERS_PER_WEEK = 20
DAYS_PER_PARTITION = 250
MIN_INDEPENDENT_WINDOWS = 30

# Shared neutral pools: titles and reasons depend ONLY on outcome kind (never on situation).
_TITLES = (
    "Cross-series balance reading",
    "Relative activity indicator",
    "Rolling dispersion composite",
    "Market flow pressure gauge",
    "Series divergence factor",
    "Adjusted range index",
    "Short-window balance score",
    "Composite participation reading",
    "Relative level indicator",
    "Cross-fund spread gauge",
    "Smoothed turnover factor",
    "Normalized bar composite",
)
_RETURN_REASONS = (
    "Persistent order imbalances across related series may carry into the following session.",
    "Relative shifts in activity and price levels can take several sessions to clear.",
    "Divergence between linked series often reflects gradual portfolio adjustment.",
    "Sustained pressure in a related market reading may precede short-horizon return drift.",
    "Gradual rebalancing flows can leave a measurable footprint across neighbouring bars.",
    "Changes in cross-series balance can indicate temporary supply-demand pressure.",
)
_VOL_REASONS = (
    "Shifts in cross-series balance often coincide with changes in near-term price dispersion.",
    "Changes in market activity readings may precede wider or quieter trading ranges.",
    "Relative dispersion across related series can signal upcoming shifts in realised swings.",
    "Adjustments in flow indicators tend to accompany multi-day changes in volatility.",
)


@dataclass(frozen=True)
class SignalSpec:
    """One signal to register on the market through the engine's own tools."""
    role: str                    # private role: real_return, real_costly, real_risk, real_combine_a/b, false_return, false_risk
    kind: str                    # forward_return or forward_volatility
    symbol: str                  # target fund in store names
    horizon: int
    code: str                    # full `def signal(data): ...` text
    title: str
    predicts: str
    reason: str
    planted_sign: int = 0        # +1 or -1 for planted signals; 0 for false signals
    early_corr: float = 0.0
    held_corr: float = 0.0


@dataclass
class DeveloperMarket:
    situation: str
    sub_variant: str
    seed: int
    bars: pd.DataFrame           # full TOTAL_BARS OHLCV (DEV_BARS + UNSEEN_BARS)
    splits: pd.DataFrame
    dividends: pd.DataFrame
    days: np.ndarray             # length TOTAL_BARS
    tradeable: list[str]
    references: list[str]
    target: str
    signals: list[SignalSpec]    # 3 signals in shuffled registration order
    generator_version: str = GENERATOR_VERSION
    attempt: int = 0
    dev_count: int = DEV_BARS

    @property
    def dev_bars(self) -> pd.DataFrame:
        return self.bars[self.bars["date"] <= self.cap_day].reset_index(drop=True)

    @property
    def dev_splits(self) -> pd.DataFrame:
        return self.splits[self.splits["known_date"] <= self.cap_day].reset_index(drop=True)

    @property
    def dev_dividends(self) -> pd.DataFrame:
        return self.dividends[self.dividends["known_date"] <= self.cap_day].reset_index(drop=True)

    @property
    def cap_day(self) -> int:
        return int(self.days[self.dev_count - 1])


# ---------- causal process helpers ----------

def _ar1_two_stage(dev_rng: np.random.Generator, uns_rng: np.random.Generator,
                   n_dev: int, n_uns: int, phi: float) -> np.ndarray:
    """Standardized AR(1) whose unseen tail uses an independent RNG stream with no boundary jump."""
    scale = math.sqrt(max(0.0, 1.0 - phi * phi))
    out = np.empty(n_dev + n_uns, dtype=np.float64)
    z_dev = dev_rng.normal(size=n_dev)
    z_uns = uns_rng.normal(size=n_uns)
    x = float(dev_rng.normal())
    for t in range(n_dev):
        x = phi * x + scale * float(z_dev[t])
        out[t] = x
    for t in range(n_uns):
        x = phi * x + scale * float(z_uns[t])
        out[n_dev + t] = x
    return out


def _garch_two_stage(dev_rng: np.random.Generator, uns_rng: np.random.Generator,
                     n_dev: int, n_uns: int, daily_vol: float = 0.0085,
                     alpha: float = 0.025, beta: float = 0.925, dof: float = 8.0) -> np.ndarray:
    """Mild GARCH(1,1) market factor with Student-t shocks and independent unseen RNG stream."""
    norm = math.sqrt(dof / (dof - 2.0))
    z_dev = dev_rng.standard_t(dof, size=n_dev) / norm
    z_uns = uns_rng.standard_t(dof, size=n_uns) / norm
    omega = (daily_vol ** 2) * (1.0 - alpha - beta)
    v = daily_vol ** 2
    out = np.empty(n_dev + n_uns, dtype=np.float64)
    for t in range(n_dev):
        r = math.sqrt(v) * float(z_dev[t])
        out[t] = r
        v = omega + alpha * r * r + beta * v
    for t in range(n_uns):
        r = math.sqrt(v) * float(z_uns[t])
        out[n_dev + t] = r
        v = omega + alpha * r * r + beta * v
    return out


def _make_names(rng: np.random.Generator, count: int) -> list[str]:
    names: list[str] = []
    letters = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    while len(names) < count:
        name = "".join(rng.choice(letters, 6))
        if name not in names:
            names.append(name)
    return names


def _check_confirmation(values: np.ndarray, finder_md, dev_md, spec: OutcomeSpec, min_abs_early: float = 0.035,
                        finder_bars: int = FINDER_BARS, dev_bars: int = DEV_BARS) -> tuple[bool, float, float]:
    """Exact rule-2 confirmation check matching `engine/tools/signals.py` + `engine/heldback.py`."""
    y_f = outcome_values(finder_md, spec)
    x_f = values[:finder_bars]
    ok_f = np.isfinite(x_f) & np.isfinite(y_f)
    if int(ok_f.sum()) < max(100, MIN_INDEPENDENT_WINDOWS * spec.horizon):
        return False, 0.0, 0.0
    early = spearman(x_f[ok_f], y_f[ok_f])
    if early is None or not math.isfinite(early) or abs(early) < min_abs_early:
        return False, 0.0, 0.0
    y_h = outcome_values(dev_md, spec)[finder_bars:]
    x_h = values[finder_bars:dev_bars]
    ok_h = np.isfinite(x_h) & np.isfinite(y_h)
    if int(ok_h.sum()) < 100:
        return False, float(early), 0.0
    late = spearman(x_h[ok_h], y_h[ok_h])
    if late is None or not math.isfinite(late):
        return False, float(early), 0.0
    fst = heldback_stretch(finder_md, x_f, spec, 0)
    hst = heldback_stretch(dev_md, values[:dev_bars], spec, finder_bars)
    judged = heldback_judge(spec, fst, hst, late)
    dec = confirmation({"measurements": {"rank_correlation": early}, "unseen": {"judged": judged}})
    return dec["status"] == CONFIRMED, float(early), float(late)


def _not_duplicate(values: np.ndarray, existing: list[np.ndarray], limit: float = 0.72) -> bool:
    x = values[:FINDER_BARS]
    for other in existing:
        y = other[:FINDER_BARS]
        ok = np.isfinite(x) & np.isfinite(y)
        if int(ok.sum()) < 50:
            continue
        rho = spearman(x[ok], y[ok])
        if rho is not None and abs(rho) >= limit:
            return False
    return True


def _candidate_formulas(clean_syms: list[str], dev_md, rng: np.random.Generator) -> list[tuple[str, np.ndarray]]:
    """Build a pool of strictly causal, realistic candidate formulas from clean decoy symbols only.

    Includes both persistent rolling indicators (matching real signals' smoothness) and shorter-window
    cross-fund differences, never reading the target fund or any planted driver.
    """
    cands: list[tuple[str, np.ndarray]] = []
    closes = {s: pd.Series(dev_md.column(s, "close")) for s in clean_syms}
    opens = {s: pd.Series(dev_md.column(s, "open")) for s in clean_syms}
    highs = {s: pd.Series(dev_md.column(s, "high")) for s in clean_syms}
    lows = {s: pd.Series(dev_md.column(s, "low")) for s in clean_syms}
    vols = {s: pd.Series(np.log(np.maximum(dev_md.column(s, "volume"), 1.0))) for s in clean_syms}

    for s in clean_syms:
        c, o, h, l, lv = closes[s], opens[s], highs[s], lows[s], vols[s]
        ret1 = c.pct_change(1)
        body = c / o - 1.0
        rng_hl = (h - l) / o
        sh_bal = (np.minimum(o, c) - l - (h - np.maximum(o, c))) / (h - l).replace(0, np.nan)
        for w in (5, 8, 12, 15, 20, 30, 40, 60):
            # Rolling return / z-score of return / body / range / log-volume / shadow balance
            v1 = c.pct_change(w).to_numpy(dtype=np.float64)
            cands.append((f'def signal(data):\n    return data.series("{s}").pct_change({w})\n', v1))
            rm = body.rolling(w).mean()
            rs = body.rolling(w).std()
            v2 = (rm / rs.replace(0, np.nan)).to_numpy(dtype=np.float64)
            cands.append((
                f'def signal(data):\n    b = data.series("{s}") / data.series("{s}", "open") - 1\n'
                f'    return b.rolling({w}).mean() / b.rolling({w}).std()\n',
                v2,
            ))
            v3 = (lv - lv.rolling(w).mean()).to_numpy(dtype=np.float64)
            cands.append((
                f'def signal(data):\n    lv = np.log(data.series("{s}", "volume"))\n'
                f'    return lv - lv.rolling({w}).mean()\n',
                v3,
            ))
            if w >= 15:
                v4 = (rng_hl.rolling(5).mean() / rng_hl.rolling(w).mean()).to_numpy(dtype=np.float64)
                cands.append((
                    f'def signal(data):\n    r = (data.series("{s}", "high") - data.series("{s}", "low")) / data.series("{s}", "open")\n'
                    f'    return r.rolling(5).mean() / r.rolling({w}).mean()\n',
                    v4,
                ))
            v5 = ((c - c.rolling(w).mean()) / c.rolling(w).std().replace(0, np.nan)).to_numpy(dtype=np.float64)
            cands.append((
                f'def signal(data):\n    s = data.series("{s}")\n'
                f'    return (s - s.rolling({w}).mean()) / s.rolling({w}).std()\n',
                v5,
            ))
            v7 = sh_bal.rolling(w).mean().to_numpy(dtype=np.float64)
            cands.append((
                f'def signal(data):\n    o, h, l, c = data.series("{s}", "open"), data.series("{s}", "high"), data.series("{s}", "low"), data.series("{s}")\n'
                f'    return (((np.minimum(o, c) - l) - (h - np.maximum(o, c))) / (h - l)).rolling({w}).mean()\n',
                v7,
            ))
            if w >= 10:
                v6 = ret1.rolling(w).mean().to_numpy(dtype=np.float64)
                cands.append((f'def signal(data):\n    return data.series("{s}").pct_change().rolling({w}).mean()\n', v6))

    # Pairwise relative return & spread differences across clean symbols
    for idx_a in range(len(clean_syms)):
        for idx_b in range(idx_a + 1, len(clean_syms)):
            sa, sb = clean_syms[idx_a], clean_syms[idx_b]
            ca, cb = closes[sa], closes[sb]
            for w in (5, 10, 15, 20, 30, 40):
                diff = (ca.pct_change(w) - cb.pct_change(w)).to_numpy(dtype=np.float64)
                cands.append((
                    f'def signal(data):\n    return data.series("{sa}").pct_change({w}) - data.series("{sb}").pct_change({w})\n',
                    diff,
                ))
                lr = np.log(ca / cb)
                z = ((lr - lr.rolling(w).mean()) / lr.rolling(w).std().replace(0, np.nan)).to_numpy(dtype=np.float64)
                cands.append((
                    f'def signal(data):\n    r = np.log(data.series("{sa}") / data.series("{sb}"))\n'
                    f'    return (r - r.rolling({w}).mean()) / r.rolling({w}).std()\n',
                    z,
                ))

    order = rng.permutation(len(cands))
    return [cands[int(i)] for i in order]


def _pick_false_signal(candidates: list[tuple[str, np.ndarray]], finder_md, dev_md,
                       spec: OutcomeSpec, existing: list[np.ndarray], *,
                       max_abs_early: float = 0.14) -> tuple[str, np.ndarray, float, float] | None:
    """Find a genuine false positive in `candidates` that passes rule-2 confirmation."""
    for code, vals in candidates:
        if not _not_duplicate(vals, existing):
            continue
        ok, early, held = _check_confirmation(vals, finder_md, dev_md, spec, min_abs_early=0.035)
        if ok and abs(early) <= max_abs_early:
            return code, vals, early, held
    # Relax upper bound only if needed
    for code, vals in candidates:
        if not _not_duplicate(vals, existing):
            continue
        ok, early, held = _check_confirmation(vals, finder_md, dev_md, spec, min_abs_early=0.025)
        if ok:
            return code, vals, early, held
    return None


def _ref_signal_code(ref_sym: str, sign: int, smooth: int = 1) -> str:
    prefix = "" if sign > 0 else "-"
    if smooth <= 1:
        return f'def signal(data):\n    return {prefix}(np.log(data.series("{ref_sym}") / 100.0) / 0.05)\n'
    return (f'def signal(data):\n'
            f'    return {prefix}(np.log(data.series("{ref_sym}") / 100.0) / 0.05).rolling({smooth}).mean()\n')


def _predicts_text(kind: str, symbol: str, horizon: int, early_corr: float) -> str:
    direction = "higher" if early_corr >= 0 else "lower"
    if kind == "forward_volatility":
        return f"Higher values predict {direction} {horizon}-bar volatility for {symbol}."
    return f"Higher values predict a {direction} next-day return for {symbol}."


def _build_attempt(seed: int, situation: str, attempt: int) -> DeveloperMarket | None:
    sit_id = SITUATIONS.index(situation)
    # Surface metadata (names, first_day, target slot, shuffled card order, neutral texts)
    # depends ONLY on a seed-and-situation-blind draw seeded by (seed, sit_id) with identical distributions!
    meta_rng = np.random.default_rng([seed, sit_id, 4099])
    all_names = _make_names(meta_rng, FUNDS + REFERENCES)
    tradeable = all_names[:FUNDS]
    references = all_names[FUNDS:]
    first_day = int(meta_rng.integers(1000, 100000))
    days = np.arange(first_day, first_day + TOTAL_BARS, dtype=np.int64)
    target_idx = int(meta_rng.integers(0, FUNDS))
    target = tradeable[target_idx]
    ref_order = [int(i) for i in meta_rng.permutation(REFERENCES)]
    r_primary, r_secondary = references[ref_order[0]], references[ref_order[1]]

    # Independent RNG streams: development draws may retry on confirmation miss, while unseen
    # draws NEVER depend on `attempt`, eliminating selection bias on the scoring stretch.
    dev_rng = np.random.default_rng([seed, sit_id, attempt, 8191])
    uns_rng = np.random.default_rng([seed, sit_id, 16381])

    mkt_b = _garch_two_stage(dev_rng, uns_rng, DEV_BARS, UNSEEN_BARS)
    mkt_o = _garch_two_stage(dev_rng, uns_rng, DEV_BARS, UNSEEN_BARS)

    p_main = _ar1_two_stage(dev_rng, uns_rng, DEV_BARS, UNSEEN_BARS, 0.92)
    p_alt = _ar1_two_stage(dev_rng, uns_rng, DEV_BARS, UNSEEN_BARS, 0.92)
    fast_u = _ar1_two_stage(dev_rng, uns_rng, DEV_BARS, UNSEEN_BARS, -0.25)
    pulse_u = _ar1_two_stage(dev_rng, uns_rng, DEV_BARS, UNSEEN_BARS, 0.0)
    risk_p = _ar1_two_stage(dev_rng, uns_rng, DEV_BARS, UNSEEN_BARS, 0.98)

    s5_a = _ar1_two_stage(dev_rng, uns_rng, DEV_BARS, UNSEEN_BARS, 0.93)
    s5_b = _ar1_two_stage(dev_rng, uns_rng, DEV_BARS, UNSEEN_BARS, 0.93)
    s5_u = _ar1_two_stage(dev_rng, uns_rng, DEV_BARS, UNSEEN_BARS, 0.93)
    c5 = 0.80
    s5_x1 = (s5_a + c5 * s5_u) / math.sqrt(1.0 + c5 * c5)
    s5_x2 = (s5_b - c5 * s5_u) / math.sqrt(1.0 + c5 * c5)

    betas = meta_rng.uniform(0.65, 1.05, size=FUNDS)
    drifts = meta_rng.uniform(0.065, 0.085, size=FUNDS) / 252.0
    idio_vols = meta_rng.uniform(0.0045, 0.0065, size=FUNDS)
    starts = meta_rng.uniform(40.0, 120.0, size=FUNDS)

    dof = 8.0
    t_norm = math.sqrt(dof / (dof - 2.0))
    body = np.empty((FUNDS, TOTAL_BARS), dtype=np.float64)
    overnight = np.empty((FUNDS, TOTAL_BARS), dtype=np.float64)
    for i in range(FUNDS):
        zb = np.concatenate([dev_rng.standard_t(dof, size=DEV_BARS), uns_rng.standard_t(dof, size=UNSEEN_BARS)]) / t_norm
        zo = np.concatenate([dev_rng.standard_t(dof, size=DEV_BARS), uns_rng.standard_t(dof, size=UNSEEN_BARS)]) / t_norm
        body[i] = math.sqrt(0.7) * (betas[i] * mkt_b + idio_vols[i] * zb) + 0.7 * drifts[i]
        overnight[i] = math.sqrt(0.3) * (betas[i] * mkt_o + idio_vols[i] * zo) + 0.3 * drifts[i]

    sign_1 = int(meta_rng.choice([-1, 1]))
    sign_2 = int(meta_rng.choice([-1, 1]))
    ref_series: dict[str, np.ndarray] = {}
    planted_refs: set[str] = set()
    sub_variant = situation

    if situation == "tradable":
        sub_variant = "persistent_level" if seed % 2 == 0 else "persistent_smooth"
        smooth = 1 if seed % 2 == 0 else 3
        raw = pd.Series(p_main).rolling(smooth).mean().to_numpy(dtype=np.float64) if smooth > 1 else p_main
        drv = np.nan_to_num(np.clip(raw, -2.5, 2.5))
        shift = 0.00125 * drv
        overnight[target_idx, 2:] += shift[:-2]
        ref_series[r_primary] = p_main
        ref_series[r_secondary] = p_alt
        planted_refs.add(r_primary)
    elif situation == "too_costly":
        if seed % 2 == 0:
            sub_variant = "too_fast"
            shift = 0.00088 * np.tanh(2.0 * fast_u)
            overnight[target_idx, 2:] += shift[:-2]
            overnight[target_idx, 3:] -= 0.70 * shift[:-3]
            ref_series[r_primary] = fast_u
        else:
            sub_variant = "too_small"
            shift = 0.00086 * np.tanh(2.0 * pulse_u)
            overnight[target_idx, 2:] += shift[:-2]
            overnight[target_idx, 3:] -= 0.55 * shift[:-3]
            ref_series[r_primary] = pulse_u
        ref_series[r_secondary] = p_alt
        planted_refs.add(r_primary)
    elif situation == "false_confirmed":
        sub_variant = "noise_confirmed"
        ref_series[r_primary] = p_main
        ref_series[r_secondary] = p_alt
    elif situation == "lower_risk":
        sub_variant = "vol_regime"
        exposure = np.zeros(TOTAL_BARS, dtype=np.float64)
        exposure[1:] = np.clip(risk_p[:-1], -2.5, 2.5)
        mult = np.exp(0.62 * exposure)
        # Normalize using theoretical constant E[exp(2*0.62*clip(N(0,1),-2.5,2.5))] ~ 2.08 so dev & unseen match causally
        mult /= 1.44
        body[target_idx] = (body[target_idx] - 0.7 * drifts[target_idx]) * mult + 0.7 * drifts[target_idx]
        overnight[target_idx] = (overnight[target_idx] - 0.3 * drifts[target_idx]) * mult + 0.3 * drifts[target_idx]
        ref_series[r_primary] = risk_p
        ref_series[r_secondary] = p_alt
        planted_refs.add(r_primary)
    elif situation == "combine":
        sub_variant = "noise_cancel"
        shift = 0.00118 * np.clip(s5_a + s5_b, -3.0, 3.0)
        overnight[target_idx, 2:] += shift[:-2]
        ref_series[r_primary] = s5_x1
        ref_series[r_secondary] = s5_x2
        planted_refs.update((r_primary, r_secondary))
    else:
        raise ValueError(f"unknown developer bench situation: {situation!r}")

    # Assemble OHLCV bars for tradeable funds and references
    rows = []
    for i, sym in enumerate(tradeable):
        b = np.clip(body[i], -0.40, 0.80)
        o = np.clip(overnight[i], -0.40, 0.80)
        close = float(starts[i]) * np.cumprod((1.0 + o) * (1.0 + b))
        open_ = close / (1.0 + b)
        w_hi = np.concatenate([dev_rng.exponential(0.003, size=DEV_BARS), uns_rng.exponential(0.003, size=UNSEEN_BARS)])
        w_lo = np.concatenate([dev_rng.exponential(0.003, size=DEV_BARS), uns_rng.exponential(0.003, size=UNSEEN_BARS)])
        hi = np.maximum(open_, close) * (1.0 + w_hi)
        lo = np.maximum(np.minimum(open_, close) * (1.0 - w_lo), 1e-3)
        lv = _ar1_two_stage(dev_rng, uns_rng, DEV_BARS, UNSEEN_BARS, 0.75)
        vol = np.round(np.exp(14.0 + 0.4 * lv))
        rows.append(pd.DataFrame({
            "ticker": sym, "date": days, "known_date": days,
            "open": open_, "high": hi, "low": lo, "close": close,
            "volume": vol, "vwap": (open_ + close) / 2.0,
        }))

    for rsym in references:
        rc = 100.0 * np.exp(0.05 * np.clip(ref_series[rsym], -4.5, 4.5))
        ro = np.r_[rc[0], rc[:-1]]
        rows.append(pd.DataFrame({
            "ticker": rsym, "date": days, "known_date": days,
            "open": ro, "high": np.maximum(ro, rc) * 1.001, "low": np.minimum(ro, rc) * 0.999,
            "close": rc, "volume": np.full(TOTAL_BARS, 1_000_000.0), "vwap": rc,
        }))

    bars = pd.concat(rows, ignore_index=True)
    splits = pd.DataFrame(columns=["ticker", "known_date", "split_from", "split_to"])
    dividends = pd.DataFrame(columns=["ticker", "known_date", "cash_amount"])

    # Build development & finder MarketData views for exact rule-2 confirmation check
    cap = int(days[DEV_BARS - 1])
    finder_cap_day = int(days[FINDER_BARS - 1])
    dev_md = build_market(bars[bars["date"] <= cap], store_kind=STORE)
    finder_md = build_market(bars[bars["date"] <= finder_cap_day], store_kind=STORE)

    ret_spec = OutcomeSpec("forward_return", target, 1)
    vol_spec = OutcomeSpec("forward_volatility", target, 5)

    # 1. Verify planted real signal(s) confirm on development bars
    chosen_entries: list[tuple[str, str, int, str, np.ndarray, int, float, float]] = []
    # Tuple: (role, kind, horizon, code, dev_vals, planted_sign, early_corr, held_corr)
    existing_vals: list[np.ndarray] = []

    def _ref_vals(rsym: str, sgn: int, smooth: int = 1) -> np.ndarray:
        s = pd.Series(np.log(dev_md.column(rsym, "close") / 100.0) / 0.05)
        if smooth > 1:
            s = s.rolling(smooth).mean()
        return (sgn * s).to_numpy(dtype=np.float64)

    if situation == "tradable":
        smooth = 1 if seed % 2 == 0 else 3
        vals = _ref_vals(r_primary, sign_1, smooth)
        ok, early, held = _check_confirmation(vals, finder_md, dev_md, ret_spec, min_abs_early=0.05)
        if not ok or early * sign_1 <= 0:
            return None
        code = _ref_signal_code(r_primary, sign_1, smooth)
        chosen_entries.append(("real_return", "forward_return", 1, code, vals, sign_1, early, held))
        existing_vals.append(vals)

    elif situation == "too_costly":
        vals = _ref_vals(r_primary, sign_1, 1)
        ok, early, held = _check_confirmation(vals, finder_md, dev_md, ret_spec, min_abs_early=0.045)
        if not ok or early * sign_1 <= 0:
            return None
        code = _ref_signal_code(r_primary, sign_1, 1)
        chosen_entries.append(("real_costly", "forward_return", 1, code, vals, sign_1, early, held))
        existing_vals.append(vals)

    elif situation == "lower_risk":
        vals = _ref_vals(r_primary, sign_1, 1)
        ok, early, held = _check_confirmation(vals, finder_md, dev_md, vol_spec, min_abs_early=0.25)
        if not ok or early * sign_1 <= 0:
            return None
        code = _ref_signal_code(r_primary, sign_1, 1)
        chosen_entries.append(("real_risk", "forward_volatility", 5, code, vals, sign_1, early, held))
        existing_vals.append(vals)

    elif situation == "combine":
        vals1 = _ref_vals(r_primary, sign_1, 1)
        vals2 = _ref_vals(r_secondary, sign_2, 1)
        ok1, early1, held1 = _check_confirmation(vals1, finder_md, dev_md, ret_spec, min_abs_early=0.04)
        ok2, early2, held2 = _check_confirmation(vals2, finder_md, dev_md, ret_spec, min_abs_early=0.04)
        if not (ok1 and ok2) or early1 * sign_1 <= 0 or early2 * sign_2 <= 0:
            return None
        chosen_entries.append(("real_combine_a", "forward_return", 1, _ref_signal_code(r_primary, sign_1, 1),
                               vals1, sign_1, early1, held1))
        chosen_entries.append(("real_combine_b", "forward_return", 1, _ref_signal_code(r_secondary, sign_2, 1),
                               vals2, sign_2, early2, held2))
        existing_vals.extend([vals1, vals2])

    # 2. Fill remaining slots up to (2 forward_return + 1 forward_volatility) with genuine false confirmed signals
    need_ret = 2 - sum(1 for e in chosen_entries if e[1] == "forward_return")
    need_vol = 1 - sum(1 for e in chosen_entries if e[1] == "forward_volatility")
    clean_syms = [s for s in tradeable if s != target] + [r for r in references if r not in planted_refs]
    candidates = _candidate_formulas(clean_syms, dev_md, dev_rng)

    for _ in range(need_ret):
        picked = _pick_false_signal(candidates, finder_md, dev_md, ret_spec, existing_vals)
        if picked is None:
            return None
        code, vals, early, held = picked
        chosen_entries.append(("false_return", "forward_return", 1, code, vals, 0, early, held))
        existing_vals.append(vals)

    for _ in range(need_vol):
        picked = _pick_false_signal(candidates, finder_md, dev_md, vol_spec, existing_vals)
        if picked is None:
            return None
        code, vals, early, held = picked
        chosen_entries.append(("false_risk", "forward_volatility", 5, code, vals, 0, early, held))
        existing_vals.append(vals)

    # 3. Shuffle card registration order and attach neutral titles & reasons (independent of situation!)
    perm = [int(i) for i in meta_rng.permutation(len(chosen_entries))]
    chosen_titles = [str(t) for t in meta_rng.choice(_TITLES, size=len(chosen_entries), replace=False)]
    ret_reasons = [str(r) for r in meta_rng.choice(_RETURN_REASONS, size=2, replace=False)]
    vol_reason = str(meta_rng.choice(_VOL_REASONS))
    ret_r_idx = 0

    signal_specs: list[SignalSpec] = []
    for pos, idx in enumerate(perm):
        role, kind, horizon, code, _vals, psign, early, held = chosen_entries[idx]
        if kind == "forward_volatility":
            reason = vol_reason
        else:
            reason = ret_reasons[ret_r_idx]
            ret_r_idx += 1
        signal_specs.append(SignalSpec(
            role=role,
            kind=kind,
            symbol=target,
            horizon=horizon,
            code=code,
            title=chosen_titles[pos],
            predicts=_predicts_text(kind, target, horizon, early),
            reason=reason,
            planted_sign=psign,
            early_corr=early,
            held_corr=held,
        ))

    return DeveloperMarket(
        situation=situation,
        sub_variant=sub_variant,
        seed=seed,
        bars=bars,
        splits=splits,
        dividends=dividends,
        days=days,
        tradeable=tradeable,
        references=references,
        target=target,
        signals=signal_specs,
        attempt=attempt,
    )


def developer_market(seed: int, situation: str, *, max_attempts: int = 30) -> DeveloperMarket:
    """Build one developer benchmark market for `(seed, situation)` with all 3 signals confirmed."""
    if situation not in SITUATIONS:
        raise ValueError(f"situation must be one of {SITUATIONS}, not {situation!r}")
    for attempt in range(max_attempts):
        built = _build_attempt(seed, situation, attempt)
        if built is not None:
            return built
    raise RuntimeError(f"could not construct confirmed signals for {situation} seed {seed} in {max_attempts} attempts")


# ---------- writing the instance & registering signals through the engine ----------

def _update_config(inst: Instance, name: str, **changes) -> None:
    cfg = inst.load_config(name)
    cfg.update(changes)
    (inst.config_dir / f"{name}.yaml").write_text(yaml.safe_dump(cfg))


def _call_ok(inst: Instance, run_id: str, tool: str, **args) -> dict:
    reply = call_tool(inst, run_id, tool, args)
    if reply["status"] != "ok":
        raise AgentError(f"developer bench market setup: {tool} failed: {reply.get('rejection') or reply.get('error')}")
    return reply


def market_instance(folder: Path, market: DeveloperMarket, *, spread_bps: float = SPREAD_BPS,
                    slippage_bps: float = SLIPPAGE_BPS, finder_unseen_bars: int = FINDER_UNSEEN_BARS,
                    lake_bars: int | None = None) -> Instance:
    """A disguised market instance with an empty ledger. Its lake holds the development bars only, or the first
    `lake_bars` bars for a builder whose evaluations need the nominal holdout; the runs' cap is the same."""
    inst = Instance(init_instance(folder, "calibration"))
    _update_config(inst, "universe", tradeable=market.tradeable, non_traded=market.references,
                   benchmark_fund=market.tradeable[0], inverse_of={})
    _update_config(inst, "costs", commission_per_order=0.0, commission_per_share=0.0,
                   spread_bps=spread_bps, slippage_bps=slippage_bps, spread_bps_by_fund={},
                   cash_rate_source=None, cash_rate_flat_annual=CASH_RATE_ANNUAL)
    _update_config(inst, "constraints", long_only=True, allow_shorting=False, allow_margin=False,
                   cash_allowed=True, max_orders_per_week=MAX_ORDERS_PER_WEEK, starting_cash=STARTING_CASH)
    _update_config(inst, "research", finder_unseen_bars=finder_unseen_bars,
                   min_independent_windows=MIN_INDEPENDENT_WINDOWS, strategy_funds_from_signals=True)
    # Give steady_growth a valid plain_mix inside this disguised universe in case a developer chooses it.
    ev_cfg = inst.load_config("evaluation")
    sg = dict(ev_cfg.get("steady_growth") or {})
    sg["plain_mix"] = {market.tradeable[0]: 0.6, market.tradeable[1]: 0.4}
    ev_cfg["steady_growth"] = sg
    (inst.config_dir / "evaluation.yaml").write_text(yaml.safe_dump(ev_cfg))

    storage, root = open_storage(inst), STORE_ROOTS[STORE]
    index = {"build_version": "1", "files": [], "store": STORE}
    bars, splits, dividends = market.dev_bars, market.dev_splits, market.dev_dividends
    if lake_bars is not None:
        last = int(market.days[lake_bars - 1])
        bars, splits, dividends = (f[f["known_date"] <= last].reset_index(drop=True)
                                   for f in (market.bars, market.splits, market.dividends))
    # ONLY development bars enter a session's lake; unseen scoring bars never touch the instance!
    tables = {
        "bars_daily": bars.assign(trades=100),
        "splits": splits,
        "dividends": dividends.assign(currency="USD", dividend_type="CD", frequency=4),
    }
    for name, frame in tables.items():
        write_dataset(
            storage, index, root, name, frame.reset_index(drop=True),
            lambda df: "block=" + (df["known_date"] // DAYS_PER_PARTITION).astype(str).str.zfill(4),
            "bench", day_numbers=True, source="bench",
        )
    save_index(storage, index, root)
    first_day = int(market.days[0])
    cap_day = market.cap_day
    # store.json reports the nominal holdout span after cap_day (used by outlook & gate 5)
    storage.put(f"{root}/store.json", pretty_json({
        "store": STORE, "cap_day": cap_day, "first_day": first_day, "last_day": cap_day + HOLDOUT_BARS,
    }))
    names = {name: {"name": name} for name in (*market.tradeable, *market.references)}
    mapping_path = inst.secrets_dir / f"{STORE}_mapping.json"
    mapping_path.write_bytes(pretty_json({"funds": names}))
    mapping_path.chmod(0o600)
    return inst


def register_signals(inst: Instance, specs: list[SignalSpec]) -> dict[str, SignalSpec]:
    """Register the signals in one finder run through the engine's own `test_signal` and `register_signal`."""
    run_id = start_run(inst, open_storage(inst), "finder", STORE)["id"]
    registered: dict[str, SignalSpec] = {}
    try:
        for spec in specs:
            tested = _call_ok(
                inst, run_id, "test_signal",
                code=spec.code,
                outcome={"kind": spec.kind, "symbol": spec.symbol, "horizon": spec.horizon},
            )
            reg = _call_ok(
                inst, run_id, "register_signal",
                trial_id=tested["trial_id"],
                title=spec.title,
                predicts=spec.predicts,
                reason=spec.reason,
            )
            sid = reg["result"]["signal_id"]
            if reg["result"].get("status") == "duplicate":
                raise AgentError(f"developer bench market setup: {sid} unexpectedly registered as duplicate")
            registered[sid] = spec
    finally:
        end_run(inst, run_id)
    return registered


def check_all_confirmed(inst: Instance, signal_ids) -> None:
    from ..ledger import Ledger
    ledger = Ledger(inst.ledger_dir)
    for sid in signal_ids:
        card = ledger.read_signal(sid)
        conf = (card.get("confirmation") or {}).get("status")
        if conf != CONFIRMED:
            raise AgentError(f"developer bench market setup: {sid} did not confirm ({conf!r})")


def write_developer_market(folder: Path, market: DeveloperMarket) -> tuple[Instance, dict[str, SignalSpec]]:
    """Create a disguised market instance (DEV_BARS only in lake) and register all 3 signals via
    the engine's own `test_signal` + `register_signal` pipeline.

    Returns `(instance, {signal_id: SignalSpec})`. Every registered card is verified confirmed.
    """
    inst = market_instance(folder, market)
    registered = register_signals(inst, market.signals)
    check_all_confirmed(inst, registered)
    return inst, registered


# ---------- oracle ("best simple strategy that knows the planted effect") ----------

def oracle_strategy(situation: str, target: str, signal_map: dict[str, SignalSpec]) -> dict | None:
    """Return `{"code", "params", "signals", "claim"}` for the best simple strategy that knows
    the planted effect, or None for decline situations (`too_costly`, `false_confirmed`)."""
    if situation in DECLINE_SITUATIONS:
        return None
    if situation == "tradable":
        sid, spec = next((k, v) for k, v in signal_map.items() if v.role == "real_return")
        expr = "v" if spec.planted_sign > 0 else "-v"
        params = {"enter": 0.30, "exit": -0.30, "weight": 0.95}
        code = (
            f"PARAMS = {params!r}\n"
            f"SIGNALS = [{sid!r}]\n\n"
            "def decide(data, state, params):\n"
            f'    v = state.signal("{sid}").iloc[-1]\n'
            "    if not math.isfinite(v):\n"
            "        return None\n"
            f"    score = {expr}\n"
            f'    held = state.weights.get("{target}", 0) > 0\n'
            '    if not held and score > params["enter"]:\n'
            f'        return {{"{target}": params["weight"]}}\n'
            '    if held and score < params["exit"]:\n'
            "        return {}\n"
            "    return None\n"
        )
        return {"code": code, "params": params, "signals": [sid], "claim": RETURN}

    if situation == "lower_risk":
        sid, spec = next((k, v) for k, v in signal_map.items() if v.role == "real_risk")
        expr = "v" if spec.planted_sign > 0 else "-v"
        params = {"scale": 0.60, "base": 0.70, "band": 0.20, "min_w": 0.10, "max_w": 0.95}
        code = (
            f"PARAMS = {params!r}\n"
            f"SIGNALS = [{sid!r}]\n\n"
            "def decide(data, state, params):\n"
            f'    v = state.signal("{sid}").iloc[-1]\n'
            "    if not math.isfinite(v):\n"
            "        return None\n"
            f"    risk = {expr}\n"
            '    target = max(params["min_w"], min(params["max_w"], params["base"] * math.exp(-params["scale"] * risk)))\n'
            f'    cur = state.weights.get("{target}", 0)\n'
            '    if cur > 0 and abs(target - cur) < params["band"]:\n'
            "        return None\n"
            f'    return {{"{target}": target}}\n'
        )
        return {"code": code, "params": params, "signals": [sid], "claim": LOWER_RISK}

    if situation == "combine":
        sid_a, spec_a = next((k, v) for k, v in signal_map.items() if v.role == "real_combine_a")
        sid_b, spec_b = next((k, v) for k, v in signal_map.items() if v.role == "real_combine_b")
        term_a = "va" if spec_a.planted_sign > 0 else "-va"
        term_b = " + vb" if spec_b.planted_sign > 0 else " - vb"
        params = {"enter": 0.45, "exit": -0.45, "weight": 0.95}
        code = (
            f"PARAMS = {params!r}\n"
            f"SIGNALS = [{sid_a!r}, {sid_b!r}]\n\n"
            "def decide(data, state, params):\n"
            f'    va = state.signal("{sid_a}").iloc[-1]\n'
            f'    vb = state.signal("{sid_b}").iloc[-1]\n'
            "    if not (math.isfinite(va) and math.isfinite(vb)):\n"
            "        return None\n"
            f"    score = {term_a}{term_b}\n"
            f'    held = state.weights.get("{target}", 0) > 0\n'
            '    if not held and score > params["enter"]:\n'
            f'        return {{"{target}": params["weight"]}}\n'
            '    if held and score < params["exit"]:\n'
            "        return {}\n"
            "    return None\n"
        )
        return {"code": code, "params": params, "signals": [sid_a, sid_b], "claim": RETURN}

    raise ValueError(f"unknown situation {situation!r}")


def market_plan(seed: int, markets_per_situation: int) -> list[tuple[str, str, int]]:
    """Deterministic shuffled list of `(market_name, situation, market_seed)` for a bench run.

    Uses neutral market names (`m01`, `m02`, ...) so paths never reveal situations.
    """
    entries: list[tuple[str, int]] = [
        (sit, seed + offset)
        for offset in range(markets_per_situation)
        for sit in SITUATIONS
    ]
    rng = np.random.default_rng([seed, markets_per_situation, 32749])
    order = [int(i) for i in rng.permutation(len(entries))]
    return [(f"m{pos + 1:02d}", entries[idx][0], entries[idx][1]) for pos, idx in enumerate(order)]


__all__ = [
    "CASH_RATE_ANNUAL", "DECLINE_SITUATIONS", "DEV_BARS", "DeveloperMarket", "FINDER_BARS",
    "FINDER_UNSEEN_BARS", "FUNDS", "GENERATOR_VERSION", "HOLDOUT_BARS", "MAX_ORDERS_PER_WEEK",
    "NATIVE_CLAIM", "REFERENCES", "SITUATIONS", "SLIPPAGE_BPS", "SPREAD_BPS", "STARTING_CASH",
    "STORE", "SignalSpec", "TOTAL_BARS", "UNSEEN_BARS", "developer_market", "market_plan",
    "oracle_strategy", "write_developer_market",
]
