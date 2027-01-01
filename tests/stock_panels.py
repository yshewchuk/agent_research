"""Made-up stocks in the daily stock table, for the tests and the study of what a ranking of stocks is worth."""
import numpy as np

from engine import stock_table
from tests.test_stock_groups import write_year


def sessions(years, first=2001):
    """Every weekday of these years."""
    days = np.arange(f"{first}-01-01", f"{first + years}-01-01", dtype="datetime64[D]")
    return days[np.is_busday(days)]


def persistent(rng, shape, kept, size=1.0):
    """One slowly moving number for each column, with this standard deviation."""
    x = np.empty(shape)
    x[0] = rng.normal(size=shape[1])
    for t in range(1, len(x)):
        x[t] = kept * x[t - 1] + np.sqrt(1 - kept ** 2) * rng.normal(size=shape[1])
    return size * x


def made_up(storage, days, stocks, seed, edge=0.0, spread=0.0, drift=0.0, vanish=0.0, fall=0.0, members=None, alike=False, change=None):
    """Write `stocks` histories over these days, and return what the truth about them is.

    A hidden, slowly moving number q shows in the volume, and lifts the next day's return by `edge` a unit. `spread`:
    how much the stocks differ in how far they move with the market, which gains `drift` a day. `vanish`: the chance
    a day that a stock is seen for the last time, after losing `fall` of its value over its last 20 sessions.
    `members`: {year: a mask}; all stocks without it. `alike`: nobody's own moves are larger than another's.
    `change(rows, there)` may alter the rows, days by stocks, and which of them are there, before they are written."""
    rng = np.random.default_rng(seed)
    shape = len(days), stocks
    market = drift + 0.009 * rng.normal(size=shape[0])
    beta = np.clip(1 + spread * rng.normal(size=stocks), 0.1, 3.5)
    sigma = 0.016 * np.exp(0.3 * rng.normal(size=stocks) + persistent(rng, shape, 0.97, 0.35))
    if alike:
        sigma = np.full(shape, 0.016)
    q = persistent(rng, shape, 0.95)
    own = sigma * rng.normal(size=shape)
    lift = np.concatenate([np.zeros((1, stocks)), edge * q[:-1]])
    night, day = 0.3 * market[:, None] * beta + 0.5 * own, 0.7 * market[:, None] * beta + np.sqrt(.75) * sigma * rng.normal(size=shape) + lift
    last = np.full(stocks, len(days))
    if vanish:
        last = np.minimum(rng.geometric(vanish, size=stocks) + 30, len(days) + 1)
        for i in np.flatnonzero(last < len(days)):
            day[last[i] - 20:last[i], i] += np.log(1 - fall) / 20
    log = np.log(rng.uniform(30, 120, stocks)) + np.cumsum(night + day, axis=0)
    close, opened = np.exp(log), np.exp(log - day)
    volume = np.exp(rng.normal(14, 0.8, stocks) + 0.4 * q + persistent(rng, shape, 0.9, 0.3) + 0.2 * rng.normal(size=shape))
    rows = np.zeros(shape, stock_table.ROW)
    rows["stock_id"] = rng.permutation(np.arange(stocks) * 7919 + 101)
    rows["date"], rows["part"], rows["sessions_since"] = days[:, None], 1, 1
    rows["close"], rows["open"], rows["volume"], rows["traded_value"] = close, opened, volume, volume * close
    rows["high"], rows["low"] = np.maximum(close, opened) * 1.004, np.minimum(close, opened) / 1.004
    rows["close_return"], rows["intraday_return"], rows["overnight_return"] = np.expm1(night + day), np.expm1(day), np.expm1(night)
    for name in ("close_return", "overnight_return"):
        rows[name][0] = np.nan
    rows["reason"][0] = stock_table.REASONS.index("no_previous")
    there = np.arange(len(days))[:, None] < last
    if change:
        change(rows, there)
    year = days.astype("datetime64[Y]").astype(int) + 1970
    for y in np.unique(year):
        now = year == y
        if members is not None:
            rows["part"][now] = np.where(members[y], 1, 0)
        write_year(storage, rows[now][there[now]])
    return {"q": q, "beta": beta, "last": last, "ids": rows["stock_id"][0], "close": close, "rows": rows}
