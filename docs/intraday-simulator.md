# Five-minute strategy simulation

This document describes the core five-minute bar simulator (`engine.sim`, slice 3a). Daily
simulation (`docs/simulator.md`) is unchanged: given daily inputs, `simulate`, `stats`,
`load_costs`, `InProcessSource` and `SandboxedSource` produce identical fills, cash, equity and
errors to the last digit.

Developer tools, walk-forward folds, benchmarks, outlook, evaluation gates and wiring schedules
into `engine/sim/declared.py` belong to slice 3b. Developer and evaluator runs on the `intraday`
track remain refused until then.

## Decision schedules

A strategy on five-minute bars may decide at any five-minute boundary or on every bar. There is
no list of approved times; declaring a schedule keeps simulations fast and tells a person when
to look.

Parsing lives in `engine/sim/schedule.py` so `engine/sim/declared.py` stays untouched for now:

```python
from engine.sim.schedule import parse_schedule, read_schedule

sched = parse_schedule(["open+6", "close-4"], flat=True)
every = parse_schedule("every")
parsed = read_schedule(strategy_source_text)   # reads DECISIONS and optional FLAT without executing code
```

Literal forms accepted by `parse_schedule` and `read_schedule`:

- `DECISIONS = "every"` — ask on every regular-session five-minute bar.
- `DECISIONS = [...]` — a non-empty list (or tuple) of up to 78 distinct slot strings:
  - `"open+N"` (`1 <= N <= 78`): the `N`-th completed bar of the session (`bars_since_open == N`;
    `"open+1"` ends at 09:35, `"open+6"` ends at 10:00).
  - `"close-N"` (`0 <= N <= 77`) or `"close"` (canonicalised to `"close-0"`): `N` bars before
    the session's last bar (`bars_to_close == N`; `"close-4"` ends at 15:40 on a full session
    and 12:40 on a 13:00 early close; `"close-0"` ends at 16:00 or 13:00).
  - `"HH:MM"`: a New York wall-clock bar-end time on a five-minute boundary between `09:35` and
    `16:00` inclusive.
- `FLAT = True | False` (optional, default `False`): declares that the strategy ends each
  session with no open positions.

On a short session (such as a 13:00 early close with 42 bars), any declared slot that does not
occur on that session (such as `"open+50"` or `"15:40"`) is skipped, and two declarations that
resolve to the same bar (such as `"open+38"` and `"close-4"` on a 42-bar day, or `"open+6"` and
`"10:00"`) are asked once. Exact duplicate literals in the declaration itself are rejected with
`ScheduleError`.

## Building inputs and running a simulation

```python
from engine.sim.accounting import build_inputs, inputs_from_market, simulate
from engine.sim.decisions import InProcessSource
from engine.sim.sandboxed import sandbox_factory
from engine.sim.schedule import parse_schedule
from engine.sim.stats import stats

# From curated bars_5m (carrying bar_end), splits and dividends:
inputs = build_inputs(bars_5m, splits, dividends, tradeable=["AAA", "BBB"],
                      costs=cost_settings, cash_returns=0.0001)

# Or directly from an existing five-minute MarketData (avoids rebuilding the market):
inputs = inputs_from_market(market, splits=splits, tradeable=["AAA", "BBB"],
                            costs=cost_settings, cash_returns=0.0001)

sched = parse_schedule(["open+6", "close-4"], flat=True)
run = simulate(inputs, source, starting_cash=100_000, schedule=sched,
               placement_bars=1, max_orders_per_week=20)
report = stats(run)
```

`build_inputs` also accepts minute-keyed tables paired with an explicit `clock` dict matching
`engine.sandbox.market.build_market`.

`simulate` enforces track separation:
- Five-minute markets require `schedule`, default `placement_bars=1`, and refuse `fill_delay != 0`.
- Daily markets refuse non-`None` `schedule`, `placement_bars` and `flat`.

## Account rules, orders and fills

The account models one person placing whole-share orders by hand in a long-only cash account
(RRSP/TFSA rules: cash or permitted long funds, inverse funds treated as ordinary long
positions, no borrowing, no shorting).

### Bar order of operations

The account advances across every scheduled regular-session bar in `[start, stop)` (missing bars
are `NaN` in `MarketData`, never filled forward into synthetic trades). At each bar:

1. **Idle cash interest** — credited **once per session**, at the session's first bar, and never
   on intraday bars. The starting session of a run earns no interest. `cash_returns` may be a
   scalar per-session rate, a 1-D array with one return per session, or a per-bar array whose
   interior bars are all zero (non-zero interior rates raise `ValueError`). Across a weekend or
   holiday, interest is credited once at the next session's first bar.
2. **Splits** — applied on the fund's first observed bar on or after the split's `known_date`
   (normally the session's first bar, carried forward if that bar is missing), before dividends
   and before fills. Existing shares multiply by the exact `Fraction(split_to) / Fraction(split_from)`;
   any fractional share is paid out in cash at that bar's raw open without fees. Every pending
   order for that fund (whether due at this bar or a later bar) is multiplied by the same ratio
   and rounded toward zero; a pending order rounded to zero is cancelled.
3. **Dividends** — applied on the fund's first observed bar on or after the ex-date, after splits
   and before fills. Only shares held coming into the ex-date receive the cash dividend; shares
   bought at the ex-date's opening bar do not.
4. **Due fills** — orders scheduled for this bar execute at `raw_open`:
   - If `raw_open` is missing (`NaN`), the order is **not** filled at another bar or stale price:
     it is cancelled and recorded in `run.unfilled` with `reason="missing_bar"`, the attempted
     fill bar's open time, and `decision_bar`. The strategy sees its unchanged holdings at its
     next scheduled decision.
   - If `missed_orders` (stress option) drops an order on a present bar, it is cancelled and
     recorded in `run.unfilled` with `reason="missed"`.
   - Sells execute before buys, adding proceeds to cash. If sale commissions alone would leave
     negative cash, `RuleBreach(..., "no_margin", ...)` is raised.
   - Buys are scaled down proportionally (`_affordable_intraday`) when cash is insufficient, with
     flat-commission refinement; any unpurchased shares are recorded in `run.unfilled` with
     `reason="cash"`.
   - If `max_orders_per_week` is set, fills are checked over every rolling **five trading
     sessions** (short sessions count once; weekends and exchange holidays are spanned by
     counting sessions, not calendar days). Exceeding the limit raises
     `RuleBreach(bar, "max_orders_per_week", ...)`.
5. **Mark-to-market** — every bar values each holding at its most recent finite `raw_close`
   (stale mark when a bar is missing).
6. **Scheduled decision** — only on bars in `schedule.resolve(market, start, stop)`:
   - Decisions use only bars that have ended (`[0, bar]`).
   - Target weights are validated immediately (`RuleBreach` on negative, non-finite, unknown,
     non-tradeable weights, or sum above `1 + 1e-9`). `None` leaves holdings alone; `{}` targets
     zero for every tradeable fund; omitted funds target zero.
   - Orders are sized at the decision bar in exact `Decimal` arithmetic from current equity and
     the latest known mark (`raw_close` if present, else the latest prior finite `raw_close`;
     exits to weight `0` are always allowed even on a missing bar). The resulting share order is
     **kept unchanged** through `placement_bars` (adjusted only for splits) rather than re-sized
     at a later bar.
   - **In-flight orders:** at most one pending order per fund is in flight at a time. While an
     order for a fund is waiting to fill across `placement_bars`, subsequent decisions do not
     stack or replace it for that fund; this prevents every-bar strategies from double-buying or
     oscillating on 1-share price jitter while waiting for a fill.
   - **Placement delay (`placement_bars`):** a decision at bar `b` (time `bar_end[b]`) targets
     fill bar `b + 1 + placement_bars`, executing at that bar's open (`bar_start = bar_end - 5m`).
     Default is `1`: a 10:00 decision fills at the 10:05 open (`bar b + 2`). `placement_bars=0`
     is the ideal fill at the 10:00 open (`bar b + 1`). `placement_bars=3` fills at the 10:15
     open (`bar b + 4`).
   - **Orders due after the session's last bar** (`b + 1 + placement_bars > session_last`):
     - For a **flat strategy** (`flat=True`): the order expires unfilled at the session close
       and is recorded in `run.unfilled` with `reason="session_close"` and `time=session_close`.
       No fill is ever invented at the close.
     - For an **overnight-allowed strategy** (`flat=False`): the order carries to the next
       session's first bar (`session_last + 1`, the next 09:30 open) if within `[start, stop)`.
       No open is invented beyond `stop`.
7. **Session-close check** (`bars_to_close == 0`):
   - Any session ending with non-zero holdings is recorded in `run.sessions_with_holdings`.
   - If the strategy declared `flat=True` and is still holding at the close (for instance because
     an exit decision came too late for `placement_bars`, its exit fill bar was missing, or it
     never exited), the account **keeps the real holdings and real P&L** and records a
     `FlatBreach(bar, session, shares)` entry in `run.flat_breaches`.

## Costs by time of day (assumptions)

`load_costs` and `engine/simconfig.py` keep all existing cost settings and add two optional
five-minute settings (also documented in `templates/config/costs.yaml`):

| Setting | Default | Meaning (five-minute bars only) |
|---|---|---|
| `open_spread_bars` | `6` | First `N` bars of each session (`bars_since_open <= N`, default first 30 minutes: opens 09:30–09:55) |
| `open_spread_multiplier` | `2.0` | Multiplier applied to each fund's half-spread during `open_spread_bars` (must be `>= 1`; `1.0` or `open_spread_bars: 0` disables) |

Per-side execution rate in basis points:

- During `bars_since_open <= open_spread_bars`: `half_spread * open_spread_multiplier + slippage_bps`
- All other bars: `half_spread + slippage_bps`

where `half_spread` is `spread_bps_by_fund[fund]` if set, else `spread_bps`. Fixed and per-share
commissions (`commission_per_order`, `commission_per_share`) apply on top, unchanged. With the
defaults (`spread_bps: 2`, `slippage_bps: 1`, `open_spread_bars: 6`, `open_spread_multiplier: 2`),
liquid funds pay 5 bps per side in the opening half hour and 3 bps midday; a thin fund with
`spread_bps_by_fund: 8` pays 17 bps at the open and 9 bps midday.

**These cost figures are placeholder assumptions.** Five-minute OHLCV bars do not observe actual
bid-ask spreads, book depth, order-placement latency or partial fills. Check them against real
broker/paper fills before relying on any backtest result. On daily bars (`market.clock is None`)
these settings are ignored completely.

## Decision sources and isolation

`SandboxedSource` (`engine/sim/sandboxed.py`) and `InProcessSource` (`engine/sim/decisions.py`)
produce identical fills, cash, equity, unfilled records and rule breaches on five-minute markets:

- **One message per scheduled decision:** on each scheduled bar `bar`, `SandboxedSource` packs
  all bars since its last answer `(prev_bar, bar]` into a single fixed-size little-endian binary
  payload (keys, `clock`, all 12 `FIELDS`, and declared `signals`) accompanied by a small JSON
  header with current holdings, and sends it over the pipe to the locked-down child. On the
  first decision bar, bars `[0, first_bar)` are written to `history.npz` before lockdown and
  `first_bar` is sent on the first exchange.
- **No future information:** the child never holds any bar past the decision bar in memory,
  files or pipes. Buffer capacities in `Book` depend only on bars received so far (growing by
  at most 32,768 bars per reallocation to stay well inside `RLIMIT_AS`). Message sizes depend
  only on `(bar - prev_bar)`, symbol count, signal count and current holdings. Changing every
  price, volume, split, dividend and signal strictly after a decision changes nothing sent to
  the child up to that decision.
- **Child replies** remain strict JSON capped at 64 KiB (`_strict_json` and `interpret`).
- **In-process parity:** on five-minute markets, `InProcessSource` maintains the same incremental
  `Book` prefix buffer so it matches `SandboxedSource` without O(N²) prefix copies.

## Results and session-based statistics

A five-minute `Simulation` provides:

- `equity`, `cash`, `shares`, `weights`, `dividends`, `interest`, `cash_returns` — per bar,
  indexed by `bar_end` (New York wall clock).
- `session_equity`, `session_cash`, `session_cash_returns` — per session, indexed by session date.
- `fills` — list of `Fill(bar, fund, shares, price, cost, time, decision_bar)` where `time` is
  the fill bar's open (`bar_start`).
- `unfilled` — list of `Unfilled(bar, fund, shares, reason, time, decision_bar)` (`"missing_bar"`,
  `"missed"`, `"session_close"`, `"cash"`).
- `orders_per_week` — rolling five-session fill count per session.
- `sessions_with_holdings` — `DatetimeIndex` of sessions ending with non-zero holdings.
- `flat_breaches` — list of `FlatBreach(bar, session, shares)` for flat strategies still holding
  at a session close.
- `total_cost`, `placement_bars`, `schedule`, `starting_cash`, `interval="5m"`.

`performance_frame(run)` and `stats(run)` in `engine/sim/stats.py` operate on **sessions**, not
bars (78 bars of a day are never treated as 78 return observations):

- Return, annualised return (252 sessions/year), annualised volatility and Sharpe use one return
  per session, starting from `starting_cash` for session 0 so first-session intraday P&L is
  included and every session's return compounds exactly to `final_equity / starting_cash - 1`.
- `max_drawdown` is the session-close drawdown; `intraday_max_drawdown` is the bar-by-bar
  drawdown across all five-minute bars.
- `average_invested` is the bar-weighted mean of `(1 - cash / equity)` across all bars in the
  period, so flat intraday strategies report their true intraday exposure rather than zero.
- Also reported over the full run and `by_year`: `orders`, `turnover`, `cost`, `missed_orders`,
  `sessions`, `sessions_with_holdings`, `max_orders_per_week`; plus top-level `placement_bars`
  and `flat_breaches`.

## Measured speed and memory

Measured on 10 years of made-up five-minute bars on the real XNYS calendar (2017-01-01 through
2026-12-21: 194,712 bars across 2,506 sessions) with 19 funds and 1 registered signal, inside
the sandbox's default limits (`simulation_seconds: 300`, `decision_seconds: 10`,
`memory_mb: 1024` extra address space on top of the 186.5 MB child baseline, i.e. 1,210.5 MB
total `RLIMIT_AS`):

| Schedule | Decisions | Source | Wall time (quiet / loaded host) | Child `VmPeak` (above 186.5 MB base) | Child `VmHWM` |
|---|---|---|---|---|---|
| `["open+6", "close-4"]` | 5,012 | `InProcessSource` | 2.86 s / 42.31 s | — | — |
| `["open+6", "close-4"]` | 5,012 | `SandboxedSource` | 8.51 s / 25.66 s | 562.5 MB (**376.1 MB** / 1,024 MB) | 430.4 MB |
| `"every"` (using `data.price`) | 194,712 | `InProcessSource` | 4.65 s / 73.79 s | — | — |
| `"every"` (using `data.price`) | 194,712 | `SandboxedSource` | 83.62 s / 203.98 s | 562.3 MB (**375.9 MB** / 1,024 MB) | 429.8 MB |

Both two-decision-a-session and lightweight every-bar strategies fit inside the default 300 s
and 1,024 MB sandbox limits without raising them. Strategies that allocate pandas `Series` or
`DataFrame` slices on all 194,712 bars can still exceed the 300 s limit; when that happens,
`StrategyProcess` stops the child cleanly with `StrategyError("TimeLimit")` and removes all
temporary files.
