# Strategy simulation

`engine.sim` runs one account on daily bars. The caller supplies the market tables, the
tradeable names, the cost settings, the cash returns and a source of decisions. There is
no instance, ledger, runner or trial log inside the simulator.

## Running a strategy

A strategy is text that defines, at the top level, a dict called `PARAMS` (names to numbers,
written as literals), optionally a list called `SIGNALS` of the registered signal ids it reads
(`["sig-0001"]`), and a function `decide(data, state, params)`. It can use `np`, `pd`, `math`
and `ta`. `read_declarations(text)` in `engine.sim.declared` reads `PARAMS` and `SIGNALS`
from the syntax tree without running anything, and refuses anything that is not a plain
literal of finite numbers or of signal ids.

There are two decision sources. They give a strategy the same view, and a test
(`tests/test_sim_sandboxed.py`) holds them to identical fills, cash and equity on random
made-up markets with splits, dividends and missing bars.

- `SandboxedSource` (`engine.sim.sandboxed`) is for text that is not trusted, which is all
  strategy text that comes from an agent. It runs the text in the runner's locked-down child
  (Landlock, seccomp, resource limits, a separate user where configured), one fresh child per
  simulation, and never in the calling process. The child is given the history up to its first
  decision bar, then exactly one more bar per decision over a pipe, and that bar only once it
  has answered for the one before. It never holds a later bar, and nothing it is given says how
  many bars remain. Its answers are parsed strictly: at most 64 KiB, `null` or pairs of fund
  and weight, rebuilt so that the account applies the same rules as in process. A per-decision
  and a per-simulation time limit (`decision_seconds`, `simulation_seconds` in
  config/runner.yaml) and the runner's memory limit apply; a child that dies, hangs or answers
  out of form raises `StrategyError` and leaves no process or folder behind.
  `sandbox_factory(runner, text, market, signals)` returns `(make_source, declared)`.
- `InProcessSource` (`engine.sim.decisions`) executes the text in this process with the
  caller's permissions: use it only with trusted Python, such as the engine's own benchmarks
  and tests. `trusted_factory(market, text, signals)` returns `(make_source, declared)`. For
  tests and benchmarks the source can also take a function directly.

Registered signal values are computed once over the run's whole capped history, by the
engine, from the signal's stored code. The strategy is given them one bar at a time like
prices, but whether a value for a bar depends only on that bar and earlier ones rests on the
look-ahead test the signal passed when it was registered, not on how the strategy is run.

```python
from engine.sim.accounting import build_inputs, simulate
from engine.sim.constraints import check_constraints
from engine.sim.decisions import InProcessSource
from engine.sim.declared import undeclared_numbers
from engine.sim.stats import stats

text = """
PARAMS = {"weight": 0.5}
SIGNALS = ["sig-0001"]
def decide(data, state, params):
    if state.signal("sig-0001").iloc[-1] > 0:
        return {"A": params["weight"]}
    return {}
"""

inputs = build_inputs(bars, splits, dividends, tradeable=["A", "B"],
                      costs=cost_settings, cash_returns=rates)

def source():
    return InProcessSource(inputs.market, text, signals={"sig-0001": values})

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
`state.signal(id)`. The values of a signal that ranks a group of funds are read one fund at a
time, as `state.signal("sig-0001:AAA")`; `SIGNALS` lists the signal itself. Even the arrays behind them end at the current bar. Copying these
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

A third option, `placed`, is for an account that is already running
([paper trading](paper-trading.md)). It gives, for some bars, the share orders placed at that
close, as an earlier run reported them in `Simulation.orders`. They stand in place of what the
decision would order now, except that a sale is never of more shares than are held. It is off
by default, applies to daily bars only, and leaves runs without it unchanged.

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
Buy and hold enters as soon as possible. Every 21 bars from the start it invests available cash,
including dividends, in whole shares at the next open with the usual costs. The developer's
backtest keeps its original comparison with dividends in cash until the new reply is benchmarked.
The fixed mix targets the strategy's average
closing weights on the run's first bar and every 21 bars after it. The trend rule enters above the
200-bar mean of adjusted closes and exits at or below it. The volatility rule targets
10% annual volatility up to full investment every five bars, counted from the run's first bar.
With `start`, the strategy and all four comparisons run from cash on that bar. It uses `ta.realized_vol`
on 20 adjusted log returns. Both indicators wait for a full window and leave positions
alone when the window has missing prices.

If the strategy breaks an account rule, `benchmark_report` raises `RuleBreach`.
If a benchmark breaks a rule, the report keeps the strategy and the other comparisons.
The failed benchmark's entry contains a `breach` with the bar, rule and detail in place
of statistics. For example, `report["fixed_mix"]["breach"]["bar"]` gives the bar where
the fixed mix broke the rule.

```python
from engine.sim.sandboxed import sandbox_factory
from engine.sim.walkforward import nearby_parameters, walk_forward

make_source, declared = sandbox_factory(runner, text, inputs.market, {"sig-0001": values})
options = dict(starting_cash=10_000, max_orders_per_week=constraint_settings["max_orders_per_week"],
               parallel=4)
tests = walk_forward(inputs, make_source, declared, train_bars=252, test_bars=63, gap=5,
                     grid={"weight": [0.25, 0.5, 0.75]}, **options)
nearby = nearby_parameters(inputs, make_source, declared, **options)
```

`make_source(params)` gives a fresh source for one simulation, and each simulation closes
its source when it ends. `parallel` runs up to that many simulations at once (each sandboxed
one in its own process); the results do not depend on it.

The first test begins at `start + train_bars` (`start` is 0 by default). For each test, fit on
all bars from `start` to the test except the last `gap`. The grid can be a mapping of names to choices or a list of parameter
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
A value that breaks an account rule gets `breach` (bar, rule, detail) and no statistics.

`start` in `walk_forward`, `nearby_parameters`, `benchmark_report` and `check_constraints` is the
strategy's first measured bar (`engine/sim/measured.py`; `docs/evaluation.md`, "Where a strategy's
measurement starts"). `compare_with_benchmarks` takes it from the run it is given.

## The developer's tools

`engine/tools/strategies.py` puts this together for the strategy developer. The account
comes from the run's settings, frozen when the run started (`engine/simconfig.py`): costs
from config/costs.yaml, idle cash earning the daily total return of `cash_rate_source` (or
`cash_rate_flat_annual` when that fund is not in the store), the rules and `starting_cash`
from config/constraints.yaml, and `benchmark_fund` and the tradeable funds from
config/universe.yaml. Fund names in configuration are translated to the store's own names
through the instance's mapping before they meet a disguised store.

`run_research_backtest` runs the strategy over the run's data with its declared values and
the four benchmarks, the walk-forward test with the lengths in config/research.yaml
(`walk_forward_train_bars`, `walk_forward_test_bars`, `walk_forward_gap`), and the nearby
values, with up to `parallel_simulations` (config/runner.yaml) at once. It counts one trial
per distinct parameter setting asked for (1 without a grid, else the grid's distinct points);
its trial-log entry also records the simulations run and the grid points tried.
`submit_strategy` freezes a strategy only when this exact code had a successful backtest in
the run (so its declared values keep the account's rules over the run's data), it passes the
static check and it holds no undeclared numbers.

`check_constraints` and `run_research_backtest` first work out the strategy's first measured bar
from its signals' values, the stand-ins it declares in `STAND_INS` and the first prices of the
funds it may hold, and start every simulation there. Both replies give it as `measured_from`. A
strategy with no such bar is refused with check `measured_period`, and a backtest with too few
measured bars for the first training window with check `walk_forward`; no code has run by then, so
neither counts a trial.

What a strategy may build on is checked by all three tools (`docs/evaluation.md`, "What a
strategy may build on"): where the store holds bars back from finders, each signal in `SIGNALS`
must be confirmed, or the call is refused with check `signals` before any code runs; with
`strategy_funds_from_signals` on, every simulation's source is wrapped by `engine/sim/funds.py`,
which stops it at the first decision giving weight to a fund that the signals' cards do not
name (nor their inverse funds), and the backtest is refused with check `funds`. The backtest's
trial-log entry records `funds`: the allowed funds, the funds the strategy gave weight to, and
the first breach. `submit_strategy` and `decline` take an optional `ideas` list, kept for the
owner (`ideas/<run id>.jsonl`) and returned by no tool.

### Break-even costs

For the daily `return` claim, `breaks_even_at_cost_multiple` estimates where the annual
edge over the fixed mix disappears. `annual_edge_at_cost_multiple` gives the edge at 0, 1
and 2 times the assumed spread and slippage. Commissions stay the same, even at zero.
Each new multiple gets a fresh run at the declared parameters and a fixed mix at that
run's own average weights, both at the new costs. Orders can change with costs.

The search starts at 0, 1 and 2 and goes as far as the highest configured stress multiple
if that is higher and the edge is still positive. It bisects the first interval showing a
loss of edge up to four times, testing tenths. The figure is the tested end where the
edge is zero or negative. `break_even_note` gives both ends. The search can miss a loss
and recovery between samples.

Zero means no edge even at zero spread and slippage. A null figure comes with a note
explaining whether the edge survived the highest multiple, a run was unavailable, or
the claim has its own screen rules and the return comparison does not apply. A breach
in an extra run makes that edge unavailable and leaves the backtest intact. These runs
count no trials. The trial log records `break_even_simulations` and `break_even_seconds`
separately from the existing simulation count and outlook time.

### The walk-forward test beside the fixed mix

`walk_forward.beside_fixed_mix` (`engine/tools/beside_mix.py`) sets each test block, and all of
them joined, beside a fixed mix over the same bars. The mix is held as the strategy was: from cash
at each block's first bar, with the same costs. It holds the strategy's average weights over all
the test blocks, so being in or out of the market for a whole block counts.

- `rows`, under `columns`: for each block its first day and length, then yearly return, Sharpe
  ratio, downside swings and worst fall, the strategy's and the mix's, and the yearly edge (the
  mean daily return over the mix). The last row, `chained`, is the blocks joined into one account.
- `claim_figures`: the claim's own figures for that account: the yearly edge and its t-statistic
  for `return`, and for the other claims the figures their rules read.
- `one_block`: how noisy one block is. It gives the block's length in independent stretches (the
  bars behind the t-statistic) and the range chance alone gives its yearly edge nine times in ten,
  or its change in downside swings for `lower_risk`: 1.645 standard errors of the chained figure,
  scaled to one block's length.
- `by_year`: the full period's edge added up within each year, so the years add up to the whole
  and a part year is not scaled up. `lower_risk` adds each year's change in downside swings and
  `falling_markets` its growth beyond the mix in the declines. `steady_growth` has no figure for
  one year alone.

The figures come from the functions behind the outlook. A test block covering the full period gives
the outlook's own figures (a test checks it for every claim). The mix is the only extra
simulation, with the plain mix for `steady_growth`. No strategy code runs and no trial is
counted. The trial log records `beside_mix_seconds`. When the outlook is unavailable, so is this.
`search_ledger` leaves it out of a strategy's card, as it does the outlook. Five-minute backtests
have their own version ([intraday-simulator.md](intraday-simulator.md#comparisons-and-stress)).

### Beside an earlier strategy

With `compare_with`, the id of one recorded strategy, the reply gets `compared_with`
(`engine/tools/beside_earlier.py`): that strategy and this one over exactly the same days, and
whether this one is clearly better, clearly worse, or cannot be told apart at the job it claims.
Without the argument the reply is what it always was.

The recorded strategy is run again with its recorded code, parameters, signals and stand-ins, on
this run's own capped data, account and costs. Both start from cash on the later of their two first
measured days, given as `first_day`, and run to the last day the run may see. Nothing else is read
of the earlier strategy but its claim: not its recorded results, and nothing of its evaluations or
of a holdout. The extra runs count no trial and write nothing to the ledger; the trial log's entry
for the call adds `compare_with` and `compare_seconds`.

- `rows`, under `columns`: yearly return, volatility, Sharpe ratio, worst fall and average share
  invested of both, by the functions behind `full_period`, and the difference. `range_from` and
  `range_to` are where the difference lies in 90% of 2,000 resamplings that draw the same blocks of
  days for both (`resample_rows`). The worst fall is a single event and the share invested is a
  choice, so they get none.
- `daily_correlation`: how alike their daily returns are. `better_years` of `years`: the calendar
  years, part years included, in which this strategy earned more above cash, with each account at
  the swings of its whole period.
- `judged_on`: the one figure behind the verdict, with its difference and range. `verdict`, and
  `why` when it is missing or is not what the range alone would give.
- `lost_final_test`, first in the section, when the earlier strategy was rejected on the holdout: that
  these figures all come from the days before it and cannot show whether its signal still pays, and
  which of its signals this strategy reads too. It repeats the verdict that `search_ledger` shows and
  gives no figure.
- `other_claim`, when the earlier strategy claims another job. The verdict is about this one's.

| Claim | Judged on | Least difference |
|---|---|---|
| `return` | Sharpe ratio | 0.05 |
| `lower_risk` | `downside_reduction`: how much smaller the swings on falling days are than those of its own fixed mix, in returns above cash | 0.03 |
| `steady_growth` | `steadiness`: yearly gain above cash over its variation, from 21-day months, in blocks of at least `steady_growth.min_block_bars` | 0.1 |
| `falling_markets` | `sharpe_in_declines`: yearly gain above cash in the benchmark fund's declines for each unit of its swings over all the days, in blocks of at least `falling_markets.min_block_bars` | 0.05 |

None of the figures rewards holding more or less of the same thing. The return or the swings
themselves would: a strategy at twice the size earns more, and one at half the size swings less.
Two details differ from the claims' own rules, because interest and compounding would make size
count: the falls and the months are taken above cash, and months are added up, not compounded.

For two claims the better one must also do the job itself, by the claim's own rules; if it does not,
the verdict is `cannot be told apart` and `why` says so. For `lower_risk` that is smaller swings than
its own mix, without giving up more return than they are worth. For `falling_markets` it is more than
cash in at least `min_share` of the declines, `min_edge_share` of that beyond its own mix, and no more
than `max_given_back` lost outside them. That reply also has `in_declines`, the claim's own figures of
both.

A verdict needs a range that leaves out zero and a difference of at least the size in the table.
It also needs ten independent stretches as long as the strategies hold, and for `falling_markets` at
least `min_declines` declines, or `verdict` is null. The comparison needs two years of common days.

The range is 90%, as the engine's other ranges are. A wider one would give fewer verdicts by chance,
but would miss more strategies that are truly worse. That costs more here: nobody needs a strategy
that is merely equal to a recorded one.

**How often chance gives a verdict.** About one comparison in nine, which the reply's note says.
Pairs of strategies of equal worth on made-up markets with spells of high volatility and fat tails,
8 years long, called clearly better / clearly worse (`tests/study_compare_with.py`, 500 pairs each):

| Pairs | `return` | `lower_risk` | `steady_growth` |
|---|---|---|---|
| two equally good signals on one fund | 4.4% / 4.2% | 0% / 0% | 4.2% / 6.2% |
| the same on two funds | 5.8% / 4.8% | 0% / 0% | 6.6% / 5.2% |
| near copies of one signal | 5.4% / 6.0% | 0% / 0% | 4.6% / 6.0% |
| two funds, always held | 6.2% / 6.8% | 0% / 0% | 6.6% / 6.4% |
| in and out at random, for a quarter at a time | 6.4% / 6.4% | 0% / 0.4% | 6.4% / 7.8% |
| in and out at random, in shorter spells | 4.6% / 5.4% | 0% / 0.2% | 5.6% / 5.0% |
| two equally good volatility forecasts on one fund | 7.6% / 6.0% | 0.4% / 2.2% | 7.8% / 6.8% |
| the same on two funds | 6.2% / 7.0% | 6.4% / 5.4% | 6.8% / 6.8% |
| one strategy and the same at a third the size | 0% / 0% | 0% / 0% | 0% / 0% |

For `falling_markets`, on markets with falling spells and 1,000 pairs each, as shares of the pairs
judged. In a third of the 8-year pairs the data held too few declines for a verdict:

| Pairs | 8 years | 16 years |
|---|---|---|
| two equally good shelters | 7.0% / 5.2% | 5.3% / 5.0% |
| each works in 3 of 4 falling spells | 5.9% / 7.2% | 5.1% / 6.2% |
| each works in half of them | 4.6% / 6.1% | 5.7% / 3.9% |
| each works in a quarter of them | 3.1% / 2.8% | 1.0% / 0.9% |
| one shelter and the same at a third the size | 0% / 0% | 0% / 0% |

Better and worse together, the worst case of any length (4, 8 and 16 years; 8 and 16 for
`falling_markets`) is 14.6% for `return`, 12.0% for `lower_risk`, 14.8% for `steady_growth` and 13.1%
for `falling_markets`. `lower_risk` is near zero where neither strategy does the job. That most
declines must beat cash keeps one lucky decline from deciding a `falling_markets` verdict.

**How often it sees a real difference.** Many are still missed, so "cannot be told apart" does not
mean equal. Called clearly better:

| The first is truly better | Claim | 8 years | 16 years |
|---|---|---|---|
| a signal of twice the skill (0.5 of Sharpe ratio more) | `return` | 44.5% | 71.5% |
| the same | `steady_growth` | 41.5% | 69.0% |
| a volatility forecast, against always holding | `lower_risk` | 24.0% | 57.5% |
| a good volatility forecast, against a poor one | `lower_risk` | 42.5% | 61.0% |
| a shelter that works in every falling spell, against one that works in half | `falling_markets` | 22.4% | 27.8% |
| the same, against one that works in a quarter | `falling_markets` | 35.1% | 41.7% |
| a shelter warned on 80% of falling days, against one warned on 40% | `falling_markets` | 24.2% | 37.8% |

None of these was called clearly worse in more than 1% of pairs. On the markets of the `earlier-work`
suite (4,000 development bars, 60 seeds a situation), by the claim `return`, against the recorded
strategy:

| Version | Sharpe ratio on the unseen bars | Clearly better | Clearly worse |
|---|---|---|---|
| the planted better version | +0.41 to +0.43 | 43 of 60 | 0 |
| add smoothed S2, where that is worse | −0.12 to −0.16 | 0 | 35 of 100 |
| size by V, where that is worse | −0.29 to −0.31 | 0 | 61 of 100 |
| S2 alone | −0.32 to −0.42 | 0 | 86 of 120 |

So the versions that are truly worse, by 0.1 or more, are called clearly worse in 182 of 320 cases and
clearly better in none.

**Time.** The comparison adds one simulation, or two when the earlier strategy starts later, to the
backtest's own (18 without a grid in the store timed here). Each has the usual limits, `simulation_seconds`
for a run and `decision_seconds` for one decision, and one that exceeds them only leaves the section
unavailable. On 4,000 made-up bars on a busy machine it took 2 to 10 seconds beside a plain strategy
and 21 beside one that works out averages of four funds every day, in calls of 25 to 140 seconds. The
resampling is under 2 seconds of that.

When the two cannot be compared, the backtest stands and the section is `{"strategy_id",
"unavailable": reason}`: an id this store's ledger does not have, a strategy seen through a later
date than the run's cap, one that reads a signal no longer confirmed or breaks a rule of the
account here, code that fails, too few common days, or an unavailable outlook. An id of the wrong
form is refused before anything runs. `compare_with` works on daily bars only; on five-minute bars
it is refused with that reason. `submit_strategy` freezes the section with the rest of the backtest,
and `search_ledger` leaves it out of a strategy's card, as it does the outlook.

### The outlook

The backtest's reply ends with `outlook` (`engine/tools/outlook.py`): how the evaluator will
measure the full-period run at the declared values at its screen and evidence check (gates 4
and 5 in `docs/evaluation.md`), and whether the strategy's family has a test left (gate 6). It is worked out on the trusted side from the
simulation the backtest already made, by the functions the gates themselves call
(`engine.gates.outlook`), so it runs no strategy code, counts no trial and reads no bar after
the run's cap. Grid points, walk-forward blocks and neighbours get none.

- `claim`: what the backtest's `claim` argument said, `return` when absent, and `figures`: what the
  strategy earns and what it loses beside the fixed mix, how dependably it beats cash (`steady`) and
  how it does in the benchmark fund's declines (`declines`), the same whichever claim is made. With a
  claim other than `return`, `screen` holds that claim's `rules` and `evidence` its `claim_shows`
  (`docs/evaluation.md`, from "The lower-risk claim" on).
- `maximum_risk`: what the account would lose if every holding had a terrible day at once, on the highest
  day, the usual day and on average, with the yearly return above cash for each unit of the highest;
  `declared` is the backtest's `max_risk`, and `within_declared` whether it was kept
  (`docs/evaluation.md`, "Maximum risk").
- `edge`: the annual edge over the fair benchmark (the fixed mix at the run's own average
  weights, as the evaluator builds it), its yearly volatility, their ratio, the t-statistic,
  the number of returns, the block length, the holding period and the benchmark's weights.
- `screen`: the `level` (`screen.min_t`), `t` and whether it `passes`. No trial count enters
  it, so the outlook does not change as the run's trials grow.
- `evidence`: `holdout_bars`, counted as the evaluator would count it now (`holdout_span`,
  from the store's calendar and `holdout_last_day`, never from prices); `prior_holdout_runs`
  in any of the strategy's [signal families](evaluation.md#which-strategies-share-tests)
  and the `holdout_bar` they give, the
  `share` of resampled holdouts in which `edge_share` of the edge reaches that bar, the
  `threshold` and `edge_shows`; `holdout_bars_needed`, the length that would be enough, up
  to `searched_up_to_bars`; `expected_position_changes` against `min_position_changes`, the
  `development_fill_rate` and the length that would give enough. The search for
  `holdout_bars_needed` is the one thing coarser than the evaluator's: at most 500 resamples
  and to within 5% (`QUICK_SEARCH` in `engine/gates/outlook.py`), where the evaluator uses
  `evidence.samples` (2,000) and 1%, because the full search alone can take several seconds.
  `holdout_bars_needed_is` says so. The share at the holdout's own length is never coarsened.
- `family_tests` gives the holdout runs already `used` across those families,
  the `limit` (`holdout.max_tests_per_family`), how many are `left`, and
  `holdout_bar_next_test`, the bar this strategy's test would have to reach.
- `expected_result`: `result` (`rejected_at_screen`, `insufficient_evidence`,
  `no_tests_left` or `holdout`), the same in words, and what it assumes: that the account,
  audit and stress checks pass, and that no other strategy in those families uses a test
  before this one is evaluated.

Settings come from the instance's `config/evaluation.yaml` through `evaluation_config`, the
evaluator's own loader. A part that cannot be worked out is `{"unavailable": reason}`: no
t-statistic (a run that never trades, or one shorter than two blocks), no bars after the
cap, a store calendar that cannot be read, or a missing settings file (the whole outlook). An error inside the outlook never fails the
backtest. The trial-log entry records `outlook_seconds`. For the same strategy submitted
straight after the backtest, every number but `holdout_bars_needed` equals what
`research evaluate --no-holdout` reports at gates 2, 4, 5 and 6, when the evaluation reaches them
(a test checks it field by field). A strategy stopped by the account, audit or stress checks
gets no gate 4 or 5 numbers from the evaluator, so the outlook assumes those checks pass. If
this exact strategy's holdout has been run already, `expected_result` says the evaluator will
not evaluate it again.

`submit_strategy` freezes the backtest it relied on, outlook included, as the spec's
`development` block. The outlook there is a record only: the checksum is over code,
parameters and signals, and the audit compares only the full-period figures.
`search_ledger` leaves it out of a strategy's card.
