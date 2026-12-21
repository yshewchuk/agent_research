# Strategy simulation

`engine.sim` runs one account on daily bars. The caller supplies the market tables, the
tradeable names, the cost settings, the cash returns and a source of decisions. There is
no instance, ledger, runner or trial log inside the simulator.

## Running a strategy

Use `InProcessSource` only with trusted Python. It executes the text in this process with
the caller's permissions. The text defines a dict called `PARAMS` and a function
`decide(data, state, params)`. It can use `np`, `pd`, `math` and `ta`. For tests and
benchmarks the source can also take a function directly.

```python
from engine.sim.accounting import build_inputs, simulate
from engine.sim.constraints import check_constraints
from engine.sim.decisions import InProcessSource
from engine.sim.declared import undeclared_numbers
from engine.sim.stats import stats

text = """
PARAMS = {"weight": 0.5}
def decide(data, state, params):
    if state.signal("example").iloc[-1] > 0:
        return {"A": params["weight"]}
    return {}
"""

inputs = build_inputs(bars, splits, dividends, tradeable=["A", "B"],
                      costs=cost_settings, cash_returns=rates)

def source():
    return InProcessSource(inputs.market, text, signals={"example": values})

warnings = undeclared_numbers(text)
check = check_constraints(inputs, source(), constraint_settings, starting_cash=10_000)
if check.permitted:
    run = simulate(inputs, source(), starting_cash=10_000,
                   max_orders_per_week=constraint_settings["max_orders_per_week"])
    report = stats(run)
```

- `cost_settings` and `constraint_settings` are the mappings returned by
  `instance.load_config("costs")` and `instance.load_config("constraints")`.
  `load_costs` uses each fund's `spread_bps_by_fund` entry if present and `spread_bps`
  otherwise. Both already give the half-spread. Add slippage once per fill.
- `bars`, `splits` and `dividends` are the curated tables accepted by `build_market`.
  The same `symbols` and `store_kind` options are available. An event on a missing day
  takes effect on the fund's next bar. The tradeable list defaults to every symbol.
  Include reference series in the market and leave them out of that list.
- `rates` is one return per market bar in calendar order, or one flat return.
  The caller supplies it even when the cost file names a cash rate source.
  Costs and returns default to zero. A signal such as `values` has one value per market
  bar, including any initial missing values.
- `undeclared_numbers` parses the text without executing it. It lists line numbers and
  signed values in source order, skipping the top-level parameter declaration and
  the values 0, 1 and -1. These are warnings only.

## One bar

The account starts in cash. At each open after the first, apply interest, splits and
dividends in that order, then sell before buying. A split changes the holding and the
pending order separately. Pay for any fractional holding at the raw open without fees.
Round the order toward zero. Only the remaining overnight shares earn the dividend.

If the buys cost too much, multiply all quantities by cash divided by total cost, then
round down. A fixed commission can still leave a shortfall. Only then, reduce the common
factor further until the basket fits. An order reduced to zero pays no commission.
If sale commissions alone would leave negative cash, the run stops.

After the close the simulator calls `source.decide(bar, holdings)`. The zero-based bar
number always refers to the original market. Holdings include whole shares and weights
for every tradeable fund, cash and equity. A fund missing today keeps its last valuation
and gets no new order. A mapping replaces all targets, with zero for omitted funds.
`{}` sells everything available and `None` leaves holdings alone. Target shares are
the target fraction of equity divided by the raw close, rounded down. The last decision
is checked, but no open is invented beyond the end of a run.

The in-process source gives the strategy a `DataView` and a copy of the holdings with
`state.signal(id)`. Even the arrays behind them end at the current bar. Copying these
prefixes takes work proportional to the square of the history length over a full run.
Each simulation should use a fresh source so strategy globals start fresh too.

`simulate` raises `RuleBreach` with the bar, rule and detail. `check_constraints` runs
the same simulation and returns these fields on the first breach with `permitted=False`.
Negative weights, non-finite weights, unknown or non-tradeable names, and totals above
1 by more than 1e-9 always fail. Pass `max_orders_per_week` to enforce the configured
limit on fills in any five bars. A partial fill counts once.

## Options for stress tests

Two options of `simulate` are for the evaluator's stress gate. Both are off by default,
and runs without them are unchanged.

- `fill_delay=d` makes every decision late by `d` bars. The decision made at close `t` is
  checked at once, as usual, but turned into orders only at close `t + d`, from the
  holdings, equity and closes of that bar, and filled at the next open. The strategy
  meanwhile sees its actual holdings. Because a decision is a set of targets, a strategy
  that repeats the same targets while it waits does not trade twice. Decisions still
  waiting at the end of the run are dropped.
- `missed_orders` drops orders at the open where they would fill. Give a probability,
  drawn independently for each order in placement order from `missed_seed`, or a function
  of `(bar, fund, shares)` that returns True to drop that order. A dropped order is
  recorded in `unfilled` with the reason `missed` and is not placed again; the strategy
  sees its unchanged holdings at the next close. An order on a missing bar is cancelled
  as before and draws nothing. `random_misses(probability, seed)` builds the function.

```python
late = simulate(inputs, source(), starting_cash=10_000, fill_delay=1)
missed = simulate(inputs, source(), starting_cash=10_000, missed_orders=0.1, missed_seed=3)
```

For costs at a multiple of the assumption, build inputs with scaled costs instead
(`engine.gates.scale_costs`).

## Reading a run

Shares and weights are frames indexed by day. Cash, equity, dividends received, interest
and the cash returns used are Series on those days. The account uses decimal amounts
internally and reports money as floats. Each fill records the bar, fund, signed shares
(positive for buys), execution price including spread and slippage, and total cost
including commissions. The unfilled list records cancellations on missing bars and
quantities left over after cash cuts. Neither carries forward.

`stats(run)` gives the same measures for the full run and for each entry of `by_year`.
Use calendar years for dates and consecutive 252-bar blocks numbered from 1 otherwise.
The first return of a year is measured from the preceding close when available.

| Measure | Definition |
|---|---|
| `total_return` | Final equity divided by starting equity, less one. |
| `annualised_return` | Compound growth over 252 bars at the observed rate, using the number of close-to-close returns. |
| `annualised_volatility` | Sample standard deviation of simple daily returns times the square root of 252. |
| `sharpe` | Subtract each day's cash return. Divide the mean excess return by its sample standard deviation and multiply by the square root of 252. |
| `max_drawdown` | Largest fractional drop from a running peak, reported as a positive loss. |
| `average_invested` | Mean fraction of closing equity in funds, including cash-only bars. |
| `orders` | Number of fills. |
| `turnover` | Sum of absolute traded values at execution prices, buys and sells together, divided by mean closing equity. |

Annualisation needs a return and sample volatility needs two. Missing measures and a
ratio with no measurable variation in excess returns are `None`. If compounding a large
gain over 252 bars exceeds the floating-point range, only that period's
`annualised_return` is `None`. Its total return and other measures are still available.

## Comparisons and parameter choices

`benchmark_report(inputs, source(), benchmark_fund="A", starting_cash=10_000)` in
`engine.sim.benchmarks` runs the strategy and four comparisons with the same costs.
Buy and hold enters as soon as possible. The fixed mix targets the strategy's average
closing weights on bar 0 and every 21 bars after it. The trend rule enters above the
200-bar mean of adjusted closes and exits at or below it. The volatility rule targets
10% annual volatility up to full investment every five bars. It uses `ta.realized_vol`
on 20 adjusted log returns. Both indicators wait for a full window and leave positions
alone when the window has missing prices.

If the strategy breaks an account rule, `benchmark_report` raises `RuleBreach`.
If a benchmark breaks a rule, the report keeps the strategy and the other comparisons.
The failed benchmark's entry contains a `breach` with the bar, rule and detail in place
of statistics. For example, `report["fixed_mix"]["breach"]["bar"]` gives the bar where
the fixed mix broke the rule.

```python
from engine.sim.walkforward import nearby_parameters, walk_forward

options = dict(starting_cash=10_000, signals={"example": values},
               max_orders_per_week=constraint_settings["max_orders_per_week"])
tests = walk_forward(inputs, text, train_bars=252, test_bars=63, gap=5,
                     grid={"weight": [0.25, 0.5, 0.75]}, **options)
nearby = nearby_parameters(inputs, text, **options)
```

The first test begins at `train_bars`. For each test, fit on all preceding bars except
the last `gap`. The grid can be a mapping of names to choices or a list of parameter
mappings. Keep the highest defined training Sharpe, with the first point winning ties
or winning when all ratios are undefined. Without a grid there are no training runs.

Each test starts with the same cash, no orders and no first-bar interest. Past data and
signals remain visible for indicators. The last block may be shorter. The individual
accounts are in `tests.blocks`, with exclusive stop positions. Chain their returns into
`tests.equity` and use the same scale for cash and trading values in `tests.stats`.
`grid_points` counts distinct settings, `grid_points_tried` counts training runs across
all blocks and `simulations` includes those runs and the tests.

`nearby.rows` gives full-period results with one parameter at a time multiplied by 0.8,
0.9, 1.1 and 1.2. Integer declarations use Python's nearest-integer rounding. Repeats
and unchanged values are skipped. Each row counts as one simulation and no grid trials.
