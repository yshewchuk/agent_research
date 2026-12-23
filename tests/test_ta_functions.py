"""Every function added to `ta`, against a plain loop written from its definition; and no function,
old or new, may read ahead.

The loops use lists and the standard library only, and share no code with the functions. The data has
missing days, a late start, a constant stretch and a stretch without volume."""
from __future__ import annotations

import inspect
import math
import statistics

import numpy as np
import pandas as pd
import pytest

from engine.sandbox import ta
from tests.study_luck import market

NAN = float("nan")


def ok(*xs) -> bool:
    return all(x == x for x in xs)


# ---------- made-up data ----------

def daily(n: int = 170, seed: int = 5) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    close = 40 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    close[90:104] = close[90]                                   # nothing moves
    open_ = np.concatenate(([close[0]], close[:-1])) * np.exp(rng.normal(0, 0.004, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, n)))
    for x in (open_, high, low):
        x[91:104] = close[90]
    volume = np.round(rng.lognormal(12, 0.5, n))
    volume[120:130] = 0.0
    out = {"open": open_, "high": high, "low": low, "close": close, "volume": volume}
    for x in out.values():
        x[:9] = NAN                                             # a late start
        x[[31, 57, 58, 141]] = NAN                              # missing days
    return {k: v.tolist() for k, v in out.items()}


DAILY = daily()
OTHER = daily(seed=8)
INDEX = pd.date_range("2001-01-01", periods=170, name="day")


def S(x) -> pd.Series:
    return pd.Series(np.asarray(x, dtype=float), index=INDEX[:len(x)])


# ---------- the plain loops ----------

def last(x, t, n):
    """The n values ending at t, or None unless all of them are there."""
    w = x[t - n + 1:t + 1] if t - n + 1 >= 0 else []
    return w if len(w) == n and ok(*w) else None


def each(x, fn):
    return [fn(t) for t in range(len(x))]


def windowed(x, n, fn):
    return each(x, lambda t: NAN if last(x, t, n) is None else fn(last(x, t, n)))


def mean(w):
    return math.fsum(w) / len(w)


def sd(w):
    return NAN if max(w) == min(w) else statistics.pstdev(w)


def sma(x, n):
    return windowed(x, n, mean)


def ema(x, n):
    """alpha = 2 / (n + 1); after a gap the older average counts for less, as if the missing bars had passed."""
    alpha, out, value, seen, gap = 2 / (n + 1), [], NAN, 0, 0
    for v in x:
        gap += 1
        if ok(v):
            keep = (1 - alpha) ** gap
            value, seen, gap = (v if not seen else (keep * value + alpha * v) / (keep + alpha)), seen + 1, 0
        out.append(value if seen >= n and ok(v) else NAN)
    return out


def wilder(x, n):
    out, start, value, gap = [], [], None, 0
    for v in x:
        gap += 1
        if ok(v) and value is None:
            start.append(v)
            if len(start) == n:
                value = mean(start)
            gap = 0
        elif ok(v):
            keep = (1 - 1 / n) ** gap
            value, gap = (keep * value + v / n) / (keep + 1 / n), 0
        out.append(NAN if value is None else value)
    return out


def over(a, b):
    return NAN if not ok(a, b) or b == 0 else a / b


def before(x, t, k=1):
    return x[t - k] if t >= k else NAN


def changes(x):
    return each(x, lambda t: x[t] - before(x, t))


def logs(x):
    return each(x, lambda t: math.log(x[t] / before(x, t)) if ok(x[t], before(x, t)) else NAN)


def macd(s, fast, slow, signal):
    line = [a - b for a, b in zip(ema(s, fast), ema(s, slow))]
    average = ema(line, signal)
    return {"macd": line, "signal": average, "histogram": [a - b for a, b in zip(line, average)]}


def linreg(s, n):
    def fit(w):
        fitted = statistics.linear_regression(range(n), w)
        r = NAN if max(w) == min(w) else statistics.correlation(range(n), w) ** 2
        return fitted.intercept + fitted.slope * (n - 1), fitted.slope, r
    out = windowed(s, n, fit)
    return {k: [v[i] if isinstance(v, tuple) else NAN for v in out] for i, k in enumerate(("value", "slope", "r2"))}


def efficiency(s, n, still=NAN):
    def at(t):
        w = last(s, t, n + 1)
        if w is None:
            return NAN
        path = math.fsum(abs(b - a) for a, b in zip(w, w[1:]))
        return still if path == 0 else abs(w[-1] - w[0]) / path
    return each(s, at)


def kama(s, n, fast, slow):
    out, value = [], None
    for x, e in zip(s, efficiency(s, n, still=0.0)):
        if ok(e):
            c = (e * (2 / (fast + 1) - 2 / (slow + 1)) + 2 / (slow + 1)) ** 2
            value = x if value is None else value + c * (x - value)
        out.append(value if ok(e) else NAN)
    return out


def dema(s, n):
    once = ema(s, n)
    return [2 * a - b for a, b in zip(once, ema(once, n))]


def distance(s, line, n):
    return [over(a - b, c) for a, b, c in zip(s, line, windowed(changes(s), n, sd))]


def band(s, middle, reach):
    lower, upper = [m - r for m, r in zip(middle, reach)], [m + r for m, r in zip(middle, reach)]
    return {"lower": lower, "middle": middle, "upper": upper, "position": [over(x - a, b - a) for x, a, b in zip(s, lower, upper)]}


def true_range(h, l, c):
    return each(c, lambda t: max([h[t] - l[t]] + ([abs(h[t] - c[t - 1]), abs(l[t] - c[t - 1])] if ok(before(c, t)) else []))
                if ok(h[t], l[t]) else NAN)


def donchian(h, l, c, n):
    upper, lower = windowed(h, n, max), windowed(l, n, min)
    return {"lower": lower, "middle": [(a + b) / 2 for a, b in zip(lower, upper)], "upper": upper,
            "position": [over(x - a, b - a) for x, a, b in zip(c, lower, upper)]}


def stochastic(h, l, c, n, smooth):
    k = [100 * p for p in donchian(h, l, c, n)["position"]]
    return {"k": k, "d": sma(k, smooth)}


def cci(h, l, c, n):
    p = [(a + b + d) / 3 for a, b, d in zip(h, l, c)]

    def at(w):
        away = mean([abs(v - mean(w)) for v in w])
        return NAN if max(w) == min(w) else (w[-1] - mean(w)) / (0.015 * away)
    return windowed(p, n, at)


def adx(h, l, c, n):
    size = len(c)
    up, down, span = [NAN] * size, [NAN] * size, [NAN] * size
    for t in range(1, size):
        if ok(h[t], l[t], h[t - 1], l[t - 1], c[t - 1]):
            a, b = h[t] - h[t - 1], l[t - 1] - l[t]
            up[t], down[t] = a if a > b and a > 0 else 0.0, b if b > a and b > 0 else 0.0
            span[t] = max(h[t] - l[t], abs(h[t] - c[t - 1]), abs(l[t] - c[t - 1]))
    s = wilder(span, n)
    plus, minus = [100 * over(a, b) for a, b in zip(wilder(up, n), s)], [100 * over(a, b) for a, b in zip(wilder(down, n), s)]
    apart = [100 * over(abs(a - b), a + b) if ok(u) else NAN for a, b, u in zip(plus, minus, up)]
    keep = [ok(u) for u in up]
    return {k: [x if y else NAN for x, y in zip(v, keep)] for k, v in (("adx", wilder(apart, n)), ("plus", plus), ("minus", minus))}


def range_vol(o, h, l, c, n, method):
    def root(x):
        return math.sqrt(x) if ok(x) and x > 0 else NAN
    o, h, l, c = ([math.log(v) if ok(v) else NAN for v in x] for x in (o, h, l, c))
    if method == "parkinson":
        return [root(v / (4 * math.log(2))) for v in sma([(a - b) ** 2 for a, b in zip(h, l)], n)]
    if method == "garman_klass":
        return [root(v) for v in sma([0.5 * (a - b) ** 2 - (2 * math.log(2) - 1) * (d - e) ** 2
                                      for a, b, d, e in zip(h, l, c, o)], n)]
    k = 0.34 / (1.34 + (n + 1) / (n - 1))
    night = windowed(each(o, lambda t: o[t] - before(c, t)), n, statistics.variance)
    day = windowed([a - b for a, b in zip(c, o)], n, statistics.variance)
    rs = sma([(a - d) * (a - e) + (b - d) * (b - e) for a, b, d, e in zip(h, l, c, o)], n)
    return [root(x + k * y + (1 - k) * z) for x, y, z in zip(night, day, rs)]


def ewm_vol(s, n):
    return [math.sqrt(v) if ok(v) and v > 0 else NAN for v in ema([r * r for r in logs(s)], n)]


def semivol(s, n):
    def part(sign):
        return windowed(logs(s), n, lambda w: NAN if not any(w) else math.sqrt(mean([max(sign * r, 0) ** 2 for r in w])))
    return {"down": part(-1), "up": part(1)}


def bar_shape(o, h, l, c):
    out = {k: [] for k in ("body", "upper_wick", "lower_wick", "close_place", "gap", "inside", "outside")}
    for t in range(len(c)):
        span, H, L = h[t] - l[t], before(h, t), before(l, t)
        known = ok(span, H, L)
        for k, v in (("body", over(c[t] - o[t], span)), ("upper_wick", over(h[t] - max(o[t], c[t]), span)),
                     ("lower_wick", over(min(o[t], c[t]) - l[t], span)), ("close_place", over(c[t] - l[t], span)),
                     ("gap", over(o[t], before(c, t)) - 1), ("inside", float(h[t] <= H and l[t] >= L) if known else NAN),
                     ("outside", float(h[t] > H and l[t] < L) if known else NAN)):
            out[k].append(v)
    return out


def vs_usual(s, n):
    return each(s, lambda t: over(s[t], mean(last(s, t - 1, n))) if t >= 1 and last(s, t - 1, n) else NAN)


def obv(c, v):
    out, total, known = [], 0.0, NAN
    for a, b in zip(c, v):
        if ok(a, b, known):
            total += b if a > known else -b if a < known else 0
        known = a if ok(a) else known
        out.append(total if ok(a, b) else NAN)
    return out


def money_flow(h, l, c, v, n):
    def at(t):
        hs, ls, cs, vs = (last(x, t, n) for x in (h, l, c, v))
        if None in (hs, ls, cs, vs) or not any(vs) or all(a == b for a, b in zip(hs, ls)):
            return NAN
        return math.fsum(0 if a == b else w * (2 * d - a - b) / (a - b) for a, b, d, w in zip(hs, ls, cs, vs)) / math.fsum(vs)
    return each(c, at)


def vwap(p, v, n):
    def at(t):
        ps, vs = last(p, t, n), last(v, t, n)
        return NAN if ps is None or vs is None or not any(vs) else math.fsum(a * b for a, b in zip(ps, vs)) / math.fsum(vs)
    return each(p, at)


def price_impact(c, v, n):
    return sma([over(abs(over(a, b) - 1) * 1e6, w) for a, b, w in zip(c, [NAN] + c[:-1], v)], n)


def pairs(a, b, t, n):
    x, y = last(a, t, n), last(b, t, n)
    return None if x is None or y is None else (x, y)


def residual(a, b, n):
    def at(t):
        w = pairs(a, b, t, n)
        if w is None or max(w[1]) == min(w[1]):
            return NAN
        fit = statistics.linear_regression(w[1], w[0])
        return a[t] - fit.intercept - fit.slope * b[t]
    return each(a, at)


def autocorrelation(s, n, lag):
    moved = [NAN] * lag + s[:-lag]

    def at(t):
        w = pairs(s, moved, t, n)
        return NAN if w is None or max(w[0]) == min(w[0]) or max(w[1]) == min(w[1]) else statistics.correlation(*w)
    return each(s, at)


def moment(w, k):
    m = mean(w)
    return NAN if max(w) == min(w) else mean([(v - m) ** k for v in w]) / mean([(v - m) ** 2 for v in w]) ** (k / 2)


def so_far(s, t, n):
    return [v for v in s[:t + 1] if ok(v)] if n == "all" else last(s, t, n)


def drawdown(s, n):
    return each(s, lambda t: s[t] / max(so_far(s, t, n)) - 1 if ok(s[t]) and so_far(s, t, n) else NAN)


def since(s, n, best):
    def at(t):
        w = so_far(s, t, n)
        if not ok(s[t]) or not w:
            return NAN
        return next(k for k in range(t + 1) if s[t - k] == best(w))
    return each(s, at)


def crossed(a, b, up):
    return each(a, lambda t: t > 0 and ok(a[t], b[t], a[t - 1], b[t - 1]) and
                ((a[t] > b[t] and a[t - 1] <= b[t - 1]) if up else (a[t] < b[t] and a[t - 1] >= b[t - 1])))


def bars_since(f):
    return each(f, lambda t: next((k for k in range(t + 1) if f[t - k]), NAN))


def bars_true(f):
    return each(f, lambda t: next((k for k in range(t + 1) if not f[t - k]), t + 1))


def latch(on, off):
    out, state = [], False
    for a, b in zip(on, off):
        state = False if b else True if a else state
        out.append(state)
    return out


def hold(s, n):
    return each(s, lambda t: next((s[t - k] for k in range(min(n, t) + 1) if ok(s[t - k])), NAN))


def percent_rank(s, n):
    return each(s, lambda t: mean([float(v <= s[t]) for v in last(s, t, n + 1)[:-1]]) if last(s, t, n + 1) else NAN)


# ---------- each function beside its loop ----------

O, H, L, C, V = (DAILY[k] for k in ("open", "high", "low", "close", "volume"))
D = OTHER["close"]
UP = [ok(a, b) and a > b for a, b in zip(C, [NAN] + C[:-1])]
DOWN = [ok(a, b) and a < b * 0.98 for a, b in zip(C, [NAN] + C[:-1])]
FLAG, STOP = pd.Series(UP, index=INDEX), pd.Series(DOWN, index=INDEX)
o, h, l, c, v, d = map(S, (O, H, L, C, V, D))

CASES = {
    "macd": (lambda: ta.macd(c, 5, 12, 4), lambda: macd(C, 5, 12, 4)),
    "linreg": (lambda: ta.linreg(c, 9), lambda: linreg(C, 9)),
    "kama": (lambda: ta.kama(c, 8, 3, 20), lambda: kama(C, 8, 3, 20)),
    "dema": (lambda: ta.dema(c, 6), lambda: dema(C, 6)),
    "distance": (lambda: ta.distance(c, ta.sma(c, 7), 10), lambda: distance(C, sma(C, 7), 10)),
    "bollinger": (lambda: ta.bollinger(c, 8, 1.5), lambda: band(C, sma(C, 8), [1.5 * x for x in windowed(C, 8, statistics.pstdev)])),
    "keltner": (lambda: ta.keltner(h, l, c, 7, 1.5), lambda: band(C, ema(C, 7), [1.5 * x for x in wilder(true_range(H, L, C), 7)])),
    "donchian": (lambda: ta.donchian(h, l, c, 6), lambda: donchian(H, L, C, 6)),
    "stochastic": (lambda: ta.stochastic(h, l, c, 6, 3), lambda: stochastic(H, L, C, 6, 3)),
    "cci": (lambda: ta.cci(h, l, c, 8), lambda: cci(H, L, C, 8)),
    "adx": (lambda: ta.adx(h, l, c, 5), lambda: adx(H, L, C, 5)),
    "efficiency": (lambda: ta.efficiency(c, 7), lambda: efficiency(C, 7)),
    "range_vol": (lambda: ta.range_vol(o, h, l, c, 6, "yang_zhang"), lambda: range_vol(O, H, L, C, 6, "yang_zhang")),
    "range_vol parkinson": (lambda: ta.range_vol(o, h, l, c, 6, "parkinson"), lambda: range_vol(O, H, L, C, 6, "parkinson")),
    "range_vol garman_klass": (lambda: ta.range_vol(o, h, l, c, 6, "garman_klass"), lambda: range_vol(O, H, L, C, 6, "garman_klass")),
    "ewm_vol": (lambda: ta.ewm_vol(c, 9), lambda: ewm_vol(C, 9)),
    "semivol": (lambda: ta.semivol(c, 7), lambda: semivol(C, 7)),
    "bar_shape": (lambda: ta.bar_shape(o, h, l, c), lambda: bar_shape(O, H, L, C)),
    "vs_usual": (lambda: ta.vs_usual(v, 6), lambda: vs_usual(V, 6)),
    "obv": (lambda: ta.obv(c, v), lambda: obv(C, V)),
    "money_flow": (lambda: ta.money_flow(h, l, c, v, 6), lambda: money_flow(H, L, C, V, 6)),
    "vwap": (lambda: ta.vwap(c, v, 5), lambda: vwap(C, V, 5)),
    "price_impact": (lambda: ta.price_impact(c, v, 5), lambda: price_impact(C, V, 5)),
    "ratio": (lambda: ta.ratio(c, v), lambda: [over(a, b) for a, b in zip(C, V)]),
    "residual": (lambda: ta.residual(c, d, 9), lambda: residual(C, D, 9)),
    "skew": (lambda: ta.skew(c, 9), lambda: windowed(C, 9, lambda w: moment(w, 3))),
    "kurtosis": (lambda: ta.kurtosis(c, 9), lambda: windowed(C, 9, lambda w: moment(w, 4) - 3)),
    "autocorrelation": (lambda: ta.autocorrelation(c, 9, 2), lambda: autocorrelation(C, 9, 2)),
    "drawdown": (lambda: ta.drawdown(c, 9), lambda: drawdown(C, 9)),
    "drawdown all": (lambda: ta.drawdown(c, "all"), lambda: drawdown(C, "all")),
    "bars_since_high": (lambda: ta.bars_since_high(c, 9), lambda: since(C, 9, max)),
    "bars_since_high all": (lambda: ta.bars_since_high(c, "all"), lambda: since(C, "all", max)),
    "bars_since_low": (lambda: ta.bars_since_low(c, 9), lambda: since(C, 9, min)),
    "bars_since_low all": (lambda: ta.bars_since_low(c, "all"), lambda: since(C, "all", min)),
    "crossed_above": (lambda: ta.crossed_above(c, d), lambda: crossed(C, D, True)),
    "crossed_above a number": (lambda: ta.crossed_above(c, 40), lambda: crossed(C, [40.0] * len(C), True)),
    "crossed_below": (lambda: ta.crossed_below(c, d), lambda: crossed(C, D, False)),
    "became_true": (lambda: ta.became_true(FLAG), lambda: each(UP, lambda t: UP[t] and t > 0 and not UP[t - 1])),
    "bars_since": (lambda: ta.bars_since(FLAG), lambda: bars_since(UP)),
    "bars_true": (lambda: ta.bars_true(FLAG), lambda: bars_true(UP)),
    "value_when": (lambda: ta.value_when(d, FLAG), lambda: [D[t - int(k)] if ok(k) else NAN for t, k in enumerate(bars_since(UP))]),
    "count_true": (lambda: ta.count_true(FLAG, 6), lambda: each(UP, lambda t: sum(UP[t - 5:t + 1]) if t >= 5 else NAN)),
    "latch": (lambda: ta.latch(FLAG, STOP), lambda: latch(UP, DOWN)),
    "only_while": (lambda: ta.only_while(d, FLAG), lambda: [a if f else NAN for a, f in zip(D, UP)]),
    "choose": (lambda: ta.choose(FLAG, c, -1), lambda: [a if f else -1 for a, f in zip(C, UP)]),
    "hold": (lambda: ta.hold(c, 1), lambda: hold(C, 1)),
    "combine": (lambda: ta.combine([c, d], 8, "zscore"), lambda: [(x + y) / 2 for x, y in zip(*(
        [over(a - m, s) for a, m, s in zip(z, sma(z, 8), windowed(z, 8, sd))] for z in (C, D)))]),
    "combine rank": (lambda: ta.combine({"x": c, "y": d}, 8, "rank"), lambda: [(x + y) / 2 for x, y in zip(percent_rank(C, 8), percent_rank(D, 8))]),
}


def same(got, want, name=""):
    if isinstance(want, dict):
        assert list(got.columns) == list(want), name
        for k in want:
            same(got[k], want[k], f"{name} {k}")
        return
    assert got.index.equals(INDEX[:len(want)]), name
    np.testing.assert_allclose(got.to_numpy(dtype=float), np.array(want, dtype=float), rtol=1e-8, atol=1e-11, equal_nan=True, err_msg=name)


@pytest.mark.parametrize("name", CASES)
def test_against_a_plain_loop(name):
    got, want = CASES[name][0](), CASES[name][1]()
    same(got, want, name)
    numbers = got.to_numpy(dtype=float)
    assert np.isfinite(numbers).sum() >= 50 and not np.isinf(numbers).any()


def frame(k: str) -> pd.DataFrame:
    return pd.DataFrame({"AAA": DAILY[k], "BBB": OTHER[k], "CCC": daily(seed=21)[k]}, index=INDEX)


def test_functions_across_funds_against_plain_loops():
    f = frame("close")
    f.iloc[40, 1:] = NAN                                        # a bar on which one fund alone has a value
    f.iloc[41] = NAN
    rows = f.to_numpy().tolist()
    n = 8

    def across(row, fn, least=2):
        have = [x for x in row if ok(x)]
        return fn(have) if len(have) >= least else NAN

    same(ta.dispersion(f), [across(r, statistics.pstdev) for r in rows])
    same(ta.share_above(f, 40.0), [across(r, lambda w: mean([float(x > 40) for x in w]), 1) for r in rows])
    level = pd.DataFrame({k: ta.sma(f[k], 5) for k in f})
    below = level.to_numpy().tolist()
    same(ta.share_above(f, level), [across([float(x > y) if ok(x, y) else NAN for x, y in zip(r, m)], mean, 1)
                                    for r, m in zip(rows, below)])
    ranked = ta.rank_across(f)
    for j, k in enumerate(f):
        same(ranked[k], [NAN if not ok(r[j]) else across(r, lambda w: (sum(x < r[j] for x in w) + (sum(x == r[j] for x in w) - 1) / 2)
                                                         / (len(w) - 1)) for r in rows], k)

    def alike(t):
        found = []
        for i in range(3):
            for j in range(i + 1, 3):
                w = pairs([r[i] for r in rows], [r[j] for r in rows], t, n)
                if w and max(w[0]) > min(w[0]) and max(w[1]) > min(w[1]):
                    found.append(statistics.correlation(*w))
        return mean(found) if found else NAN
    same(ta.average_correlation(f, n), [alike(t) for t in range(len(rows))])


# ---------- five-minute bars ----------

def sessions():
    """Twelve sessions of 78 bars, the fifth of 42, with a fund that misses bars and one that starts late."""
    m = market(np.random.default_rng(2), funds=3, sessions=33)
    for a in m.arrays.values():
        a[np.random.default_rng(4).random(len(m)) < 0.15, 1] = NAN
        a[[0, 1, 79], 1] = NAN                                  # no trade in a session's first bars
        a[:78 * 11 + 30, 2] = NAN
    return m.view()


FIVE = sessions()
CLOCK = FIVE.clock()
ROWS = list(zip(CLOCK["session"], CLOCK["bars_since_open"]))


def of_session(x, t, back=0):
    """The values of bar t's session up to t, or all those of the session `back` before it."""
    days = list(dict.fromkeys(s for s, _k in ROWS))
    k = days.index(ROWS[t][0]) - back
    return [] if k < 0 else [x[i] for i in range(len(x)) if ROWS[i][0] == days[k] and (back or i <= t) and ok(x[i])]


SUMMARY = {"first": lambda w: w[0], "last": lambda w: w[-1], "highest": max, "lowest": min, "sum": math.fsum, "mean": mean}


@pytest.mark.parametrize("fund", ["AAA", "BBB", "CCC"])
def test_session_functions_against_plain_loops(fund):
    x, vol = FIVE.series(fund), FIVE.series(fund, "volume")
    xs, vs = x.tolist(), vol.tolist()
    some = [*range(0, 90), *range(78 * 11, 78 * 11 + 120), *range(len(xs) - 130, len(xs))]
    for how, fn in SUMMARY.items():
        for back in (0, 1, 2):
            got = ta.session(x, CLOCK, how, back).to_numpy()
            want = [fn(w) if (w := of_session(xs, t, back)) else NAN for t in some]
            np.testing.assert_allclose(got[some], want, rtol=1e-9, equal_nan=True, err_msg=f"{how} {back}")
    assert ta.session(x, CLOCK, "count", 0).to_numpy()[some].tolist() == [len(of_session(xs, t)) for t in some]
    got = ta.session_vwap(x, vol, CLOCK).to_numpy()
    want = [over(math.fsum(p * q for p, q in zip(of_session(xs, t), of_session(vs, t))), math.fsum(of_session(vs, t))) for t in some]
    np.testing.assert_allclose(got[some], want, rtol=1e-9, equal_nan=True)

    got, n = ta.same_time(vol, CLOCK, 5), 5
    days = list(dict.fromkeys(s for s, _k in ROWS))
    place = {r: i for i, r in enumerate(ROWS)}
    for t in some:
        day, k = ROWS[t]
        at = days.index(day)
        w = [vs[place[days[j], k]] for j in range(max(0, at - n), at) if (days[j], k) in place]
        w = [q for q in w if ok(q)] if at >= n else []
        usual = mean(w) if len(w) >= 3 else NAN
        want = (usual, over(vs[t], usual), over(vs[t] - usual, sd(w) if len(w) >= 3 else NAN))
        np.testing.assert_allclose(got.iloc[t].to_numpy(), want, rtol=1e-8, atol=1e-9, equal_nan=True, err_msg=str(t))


@pytest.mark.parametrize("fund", ["AAA", "BBB", "CCC"])
def test_a_part_of_a_session_against_a_plain_loop(fund):
    """Over bars first to last of the session, and nothing before bar last has ended. (37, 60) runs
    past the end of a session that closes after 42 bars; there it never ends."""
    x = FIVE.series(fund)
    xs = x.tolist()
    place = {r: i for i, r in enumerate(ROWS)}
    for first, last in ((20, 31), (40, 40), (37, 60), (71, 78), (70, 79)):
        for how, fn in {**SUMMARY, "count": len}.items():
            by_day = {}
            for day in dict.fromkeys(s for s, _k in ROWS):
                if (day, last) in place:
                    w = [xs[place[day, k]] for k in range(first, last + 1)]
                    w = [v for v in w if ok(v)]
                    by_day[day] = float(fn(w)) if w or how == "count" else NAN
            want = [by_day[day] if k >= last else NAN for day, k in ROWS]
            got = ta.session_part(x, CLOCK, how, first, last)
            np.testing.assert_allclose(got.to_numpy(), want, rtol=1e-9, equal_nan=True, err_msg=f"{how} {first} to {last}")
            assert last > 78 or np.isfinite(want).any()
    for k in (1, 25, 78):                                       # up to bar k, at bar k: the session so far
        at = (CLOCK["bars_since_open"] == k).to_numpy()
        pd.testing.assert_series_equal(ta.session_part(x, CLOCK, "mean", 1, k)[at], ta.session(x, CLOCK, "mean", 0)[at])


def test_a_part_of_a_session_is_known_when_all_its_bars_are_in_the_history():
    whole = ta.session_part(FIVE.series("AAA"), CLOCK, "sum", 30, 50)
    for bars in range(30, 110, 7):                              # the history begins before, inside and after the part
        x, clock = FIVE.series("AAA", bars=bars), FIVE.clock(bars=bars)
        got, begins = ta.session_part(x, clock, "sum", 30, 50), int(clock["bars_since_open"].iloc[0])
        want = whole.iloc[-bars:].copy()
        if begins > 30:
            want[(clock["session"] == clock["session"].iloc[0]).to_numpy()] = NAN
        np.testing.assert_allclose(got.to_numpy(), want.to_numpy(), rtol=1e-9, equal_nan=True, err_msg=str(bars))


def test_a_history_cut_inside_a_session_gives_nothing_that_needs_its_open():
    x = FIVE.series("AAA", bars=100)
    clock = FIVE.clock(bars=100)                                # begins inside a session: its open is not known
    first = int((clock["session"] == clock["session"].iloc[0]).sum())
    assert clock["bars_since_open"].iloc[0] > 1
    for got in (ta.session(x, clock, "highest", 0), ta.session_vwap(x, FIVE.series("AAA", "volume", bars=100), clock)):
        assert got.iloc[:first].isna().all() and got.iloc[first + 3:].notna().all()
    assert ta.session(x, clock, "last", 1).isna().all()         # and the session before is not whole either


# ---------- no function reads ahead ----------

def calls(data, daily_bars: bool) -> dict:
    """Every function of the library once, on what `data` holds."""
    s = {k: data.series("BBB", k) for k in ("open", "high", "low", "close", "volume")}
    a, f, up = data.series("AAA"), data.frame(), data.series("AAA").diff() > 0
    given = {"s": s["close"], "a": s["close"], "b": a, "line": a, "price": s["close"], "frame": f, "level": f.mean(axis=1),
             "state": up, "on": up, "off": ~up, "values": [s["close"], a], **s, "n": 7, "fast": 3, "slow": 9, "signal": 4, "width": 2.0,
             "smooth": 3, "lag": 2, "method": "yang_zhang", "scale": "zscore", "how": "mean", "back": 1,
             "first": 20, "last": 31}
    if not daily_bars:
        given["clock"] = data.clock()
    out = {}
    for name in ta.__all__:
        wanted = [p.name for p in inspect.signature(getattr(ta, name)).parameters.values() if p.name in given or p.default is p.empty]
        if "clock" in wanted and daily_bars:
            continue
        out[name] = getattr(ta, name)(**{k: given[k] for k in wanted})
        if given.get("n") and wanted[:1] == ["s"] and name in ("drawdown", "bars_since_high", "bars_since_low"):
            out[name + " all"] = getattr(ta, name)(given["s"], "all")
        if "clock" in wanted and name == "session":
            out[name + " so far"] = ta.session(given["s"], given["clock"], "highest", 0)
    return out


@pytest.mark.parametrize("bars", ["daily", "five-minute"])
def test_no_function_reads_ahead(bars):
    """On a history cut at many points, every value is what it is on the full history."""
    m = FIVE._m if bars == "five-minute" else market(np.random.default_rng(6), 260, funds=3, late=(0.2,))
    if bars == "daily":
        for a in m.arrays.values():
            a[[40, 41, 99, 180], 1] = NAN
    full = calls(m.view(), bars == "daily")
    assert {k.split(" ")[0] for k in full} == set(ta.__all__) - (set() if bars == "five-minute" else {
        "session", "session_vwap", "session_part", "same_time"})
    cuts = [0, 1, 5, 8, 39, 40, 41, 100, 181, 257, 258] if bars == "daily" else \
        [0, 5, 77, 78, 79, 400, 1000, 78 * 29 - 1, 78 * 29 + 20, 78 * 29 + 41, 78 * 29 + 42, len(m) - 2]
    for cut in cuts:
        for name, part in calls(m.view(cut), bars == "daily").items():
            whole = full[name].iloc[:cut + 1]
            assert part.index.equals(whole.index), name
            np.testing.assert_allclose(part.to_numpy(dtype=float), whole.to_numpy(dtype=float), rtol=1e-9, atol=1e-12,
                                       equal_nan=True, err_msg=f"{name} cut at {cut}")


# ---------- frames of funds, mistakes, and what is said about each function ----------

def test_a_frame_of_funds_gives_what_each_fund_gives_alone():
    f, highs, lows = frame("close"), frame("high"), frame("low")
    for name, got, alone in (
            ("sma", ta.sma(f, 5), lambda k: ta.sma(f[k], 5)),
            ("residual on one series", ta.residual(f, d, 9), lambda k: ta.residual(f[k], d, 9)),
            ("atr", ta.atr(highs, lows, f, 5), lambda k: ta.atr(highs[k], lows[k], f[k], 5)),
            ("a condition", ta.crossed_above(f, 40), lambda k: ta.crossed_above(f[k], 40)),
            ("combine", ta.combine([f, highs], 8, "zscore"), lambda k: ta.combine([f[k], highs[k]], 8, "zscore"))):
        assert list(got.columns) == list(f.columns), name
        for k in f:
            pd.testing.assert_series_equal(got[k], alone(k), check_names=False)
    bands = ta.bollinger(f, 8, 2)
    assert list(bands.columns.get_level_values(0).unique()) == ["lower", "middle", "upper", "position"]
    pd.testing.assert_frame_equal(bands["position"], pd.DataFrame({k: ta.bollinger(f[k], 8, 2)["position"] for k in f}))
    with pytest.raises(ValueError, match="same columns, one per fund"):
        ta.atr(highs, lows.drop(columns="CCC"), f, 5)


def test_constant_values_and_no_volume_give_no_error_and_no_infinity():
    flat, none = S([5.0] * 60), S([0.0] * 60)
    given = {"s": flat, "a": flat, "b": flat, "line": flat, "price": flat, "open": flat, "high": flat, "low": flat, "close": flat,
             "volume": none, "frame": pd.DataFrame({"x": flat, "y": flat}), "level": 5.0, "state": flat > 1, "on": flat > 9,
             "off": flat > 9, "values": [flat, flat], "n": 6, "fast": 2, "slow": 5, "signal": 3, "width": 2, "smooth": 3, "lag": 1,
             "method": "garman_klass", "scale": "zscore"}
    undefined = {"zscore", "rsi", "correlation", "beta", "efficiency", "distance", "cci", "adx", "range_vol", "ewm_vol", "money_flow",
                 "vwap", "price_impact", "residual", "average_correlation", "skew", "kurtosis", "autocorrelation", "combine",
                 "semivol", "stochastic"}
    for name in ta.__all__:
        wanted = [p.name for p in inspect.signature(getattr(ta, name)).parameters.values() if p.name in given or p.default is p.empty]
        if "clock" in wanted:
            continue
        got = getattr(ta, name)(**{k: given[k] for k in wanted}).to_numpy(dtype=float)
        assert not np.isinf(got).any(), name
        assert np.isnan(got).all() == (name in undefined), name
    assert ta.vs_usual(none, 5).isna().all() and ta.ratio(flat, none).isna().all()
    assert ta.bollinger(flat, 5, 2)["position"].isna().all() and ta.linreg(flat, 5)["r2"].isna().all()
    assert ta.vs_usual(S([1.0, 2.0, math.inf, 4.0, 5.0, 6.0]), 1).tolist()[1:] == pytest.approx([2, NAN, NAN, 1.25, 1.2], nan_ok=True)


@pytest.mark.parametrize("call, kind, said", [
    (lambda: ta.macd(c, 12, 26), TypeError, ("missing a required argument: 'signal'", "ta.macd(s, fast, slow, signal)")),
    (lambda: ta.macd(c, 26, 12, 9), ValueError, ("fast must be a shorter length than slow",)),
    (lambda: ta.linreg(c, -3), ValueError, ("a length must be a whole number of 2 or more, not -3", "ta.linreg(s, n)")),
    (lambda: ta.vs_usual(C, 5), TypeError, ("s must be a pandas Series", "ta.vs_usual(s, n)")),
    (lambda: ta.bollinger(c, 20, 0), ValueError, ("width must be a number above 0",)),
    (lambda: ta.only_while(c, c), ValueError, ("True or False", "s > 0")),
    (lambda: ta.ratio(c, c.iloc[5:]), ValueError, ("do not cover the same bars",)),
    (lambda: ta.session(c, None, "first", 0), TypeError, ("clock must be data.clock()",)),
    (lambda: ta.session(FIVE.series("AAA"), CLOCK, "open", 0), ValueError, ("how must be one of first, last",)),
    (lambda: ta.session_part(FIVE.series("AAA"), CLOCK, "highest", 31, 20), ValueError,
     ("first must not come after last", "ta.session_part(s, clock, how, first, last)")),
    (lambda: ta.session_part(FIVE.series("AAA"), CLOCK, "highest", 20), TypeError, ("missing a required argument: 'last'",)),
    (lambda: ta.range_vol(o, h, l, c, 5, "rs"), ValueError, ("parkinson, garman_klass, yang_zhang",)),
    (lambda: ta.williams_r(h, l, c, 5), AttributeError, ("stochastic(high, low, close, n, 1)",)),
    (lambda: ta.bolinger(c, 5, 2), AttributeError, ("bollinger", "list_universe")),
])
def test_a_mistake_is_answered_with_what_was_wrong_and_a_correct_call(call, kind, said):
    with pytest.raises(kind) as e:
        call()
    assert type(e.value).__name__ == kind.__name__ and len(str(e.value)) <= 300
    for text in said:
        assert text in str(e.value)


def test_what_is_left_out_can_be_had_from_what_is_here():
    k = ta.stochastic(h, l, c, 6, 1)["k"] - 100
    williams = each(C, lambda t: NAN if last(H, t, 6) is None else -100 * (max(last(H, t, 6)) - C[t]) / (max(last(H, t, 6)) - min(last(L, t, 6)))
                    if last(H, t, 6) and max(last(H, t, 6)) > min(last(L, t, 6)) else NAN)
    same(k, williams)
    aroon = 100 * (1 - ta.bars_since_high(h, 8) / 7)
    same(aroon, windowed(H, 8, lambda w: 100 * (7 - next(i for i in range(8) if w[7 - i] == max(w))) / 7))


def test_new_functions_have_no_hidden_settings():
    """A length or a level is always given: no function added since the first 17 has a default."""
    for name in ta.__all__:
        defaults = [p for p in inspect.signature(getattr(ta, name)).parameters.values() if p.default is not p.empty]
        assert not defaults or name in ("stdev", "change", "roc", "log_return", "rsi", "atr", "realized_vol"), name


def test_every_function_is_described_by_the_call_it_takes():
    described = {call.split("(")[0]: call for family in ta.CATALOGUE.values() for call in family}
    assert sorted(described) == sorted(ta.__all__) and len(set(ta.__all__)) == len(ta.__all__)
    for name, call in described.items():
        parameters = inspect.signature(getattr(ta, name)).parameters
        assert [p.split("=")[0] for p in call.split("(")[1].rstrip(")").split(", ")] == list(parameters)
        assert not any(p.startswith("n=") for p in call.split("(")[1].split(", "))      # no length is suggested
    assert "rsi(s, n)" in described.values() and ta.rsi(c).equals(ta.rsi(c, 14))
