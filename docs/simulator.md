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
  Both time limits count the processor time of the child, all its threads together, so a child
  that waits for its turn on a busy machine does not use them up. What it uses in the first tenth
  of a second of a bar is not counted for that bar. A child that neither computes nor answers is
  stopped by the clock, after 12 times the limit (`CLOCK_TIMES` in `engine/runner.py`: two minutes
  for a bar and an hour for a simulation, at the defaults). That error says that the machine may
  have been busy and that the same call can be tried again.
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
time, as `state.signal("sig-0001:AAA")`; `SIGNALS` lists the signal itself. Even the arrays behind them hold nothing after the current bar:
they are a buffer that grows bar by bar, as in the sandbox.
Each simulation should use a fresh source so strategy globals start fresh too.

### What a strategy knows of its own trades

`state.position(fund)` is `None` for a fund the account does not hold at this close, never held
ones included. For one it holds it gives five values:

- `entry_price`: the average price paid per share, with the spread and slippage of each fill
  and without commissions;
- `bars_held`: 1 at the close of the bar it was bought on, then one more for each bar of `data`,
  whether or not the fund traded on it;
- `highest_close` and `lowest_close` of the bars held, up to this one. On five-minute bars every
  bar counts, not only those the strategy is asked on;
- `return_since_entry`: the fund's latest close over `entry_price`, less 1.

`state.bars_since_sold(fund)` is for a fund not held: 1 at the close of the bar on which its last
share was sold. It is `None` while the fund is held and when it never was. Both raise `KeyError`
for a name that is not a tradeable fund.

The prices are on the scale of `data.price(fund)` and `data.series(fund)`, the adjusted close, and
must not be compared with the `raw_` fields. A fill is put on that scale by its own bar's
adjusted close over raw close. Adjusted prices are carried forward from the first bar, so what a
position holds never has to be restated. What changes a position:

| Event | `entry_price` | `bars_held`, highest and lowest close |
| --- | --- | --- |
| Buying more | the average, weighted by shares | go on |
| Selling a part | stays | go on |
| Selling everything, then buying again | starts afresh | start afresh |
| Split | stays, as the adjusted close does | go on |
| Split that leaves less than one share, paid out in cash | the position has ended, as in a sale | |
| Dividend | stays; the adjusted close counts it as a gain | go on |

They follow the account's real fills: a late, missed or reduced order shows as what it became. A
walk-forward test and every other run starts from cash, so with nothing held and nothing sold. A
paper account is replayed from its first session at each update and knows the same after a
restart. The engine keeps the average price and the bar numbers and hands them over when they
change; the rest is worked out beside the strategy, from the bars it already has
(`State` in `engine/sandbox/strategy.py`).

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
one in its own process); the results do not depend on it. The engine's side of all of them shares one
processor, unless `apart` is given: a `Processes` (`engine/sim/processes.py`), which runs each simulation,
accounts included, in an engine process of its own.

The first test begins at `start + train_bars` (`start` is 0 by default). For each test, fit on
all bars from `start` to the test except the last `gap`. The grid can be a mapping of names to choices or a list of parameter
mappings. Keep the highest defined training Sharpe, with the first point winning ties
or winning when all ratios are undefined. Without a grid there are no training runs.

All training runs of a point start alike, and a decision reads nothing later than its own bar. So on daily bars
each point is run once, from `start` to the last bar, and its score on every window is read from that run up to the window's
end. `tests.whole` keeps these runs for the sweep below. Where a point fails in training, each window's run is made by
itself, in order, so a refusal and its reason are those of the first that fails. One that fails only after
the last training day has failed for the sweep alone.

Each test starts with the same cash, no orders and no first-bar interest. Past data and
signals remain visible for indicators. The last block may be shorter. The individual
accounts are in `tests.blocks`, with exclusive stop positions. Chain their returns into
`tests.equity` and use the same scale for cash and trading values in `tests.stats`.
`grid_points` counts distinct settings, `grid_points_tried` counts the fits of them across
all blocks and `simulations` counts those fits and the tests, whether or not a fit had a run of its own.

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
values, with up to `parallel_simulations` (config/runner.yaml) at once, each in an engine process of its
own unless that is 1. The benchmarks run side by side too, and the cost search beside the walk-forward test and the
nearby values: it is mostly one run after another, and uses places that they leave empty. It counts one trial
per distinct parameter setting asked for (1 without a grid, else the grid's distinct points);
its trial-log entry also records `simulations` and the grid points tried, and for daily bars `simulations_run`: how many
runs of the strategy the whole call made, every section included. Each nearby value has `claim_figures`, the strategy's own claim beside that value's
fixed mix, by the functions that the evaluator's stress checks use (`beside_mix.claim_figures`): the edge and its t for `return`, and what the
screen of any other claim looks at. They are worked out from the runs that are made anyway.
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

Both `check_constraints`, for a permitted strategy, and `submit_strategy`, before it records anything, run the strategy a
few times more with orders missed at random (`engine/tools/missed_orders.py`): the first 8 of the evaluator's own replays with
[missed orders](evaluation.md#before-the-hand-in), with its chance, seeds, first bar, times of decision and costs. In the reply of
`check_constraints`, `missed_orders` says how many ran, how many broke off, how many did not run, and the day, rule and detail of the first break-off,
and no result of a run, so they count no trial. They run side by side (`parallel_simulations`), and after 60 seconds no further one is
started. Where one broke off, `submit_strategy` records nothing and is refused with check `missed_orders`; the same code handed in
again in that run is recorded without them. The trial log keeps what became of each under `missed_orders`.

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
separately from the existing simulation count and outlook time. The search runs beside the walk-forward test and the
nearby values, so its seconds overlap with theirs.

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

### Beside the recorded strategies

`overlap` (`engine/tools/overlap.py`) says how closely the strategy's daily results follow those of
the strategies on the record. Two strategies that hold different funds can still be near copies in
their results, so it compares results first. For the five closest it gives the
correlation of the daily edge, each strategy's return less that of the fixed mix at its own average
weights, and of the daily returns. The rows are ordered by the first. The second is high for any
two strategies that are mostly invested. `holdings_overlap` is the weight the two hold in common
over the larger weight, summed over funds and days, as `research strategies similar` measures it.

`left` says what the strategy adds to them. It gives the yearly edge with its t, before and after
the daily edges of the listed strategies are taken out by least squares. Both are on the same days,
those that all of them were measured on, and the t is the evaluation's. A listed strategy that covers
less than half of the new one's days is not taken out, since it would shorten the comparison for
all; `taken_out` names those that were. An edge of a copy is 0 afterwards, with no t.

- Only strategies of the run's own store, seen through a day no later than its cap, are compared.
  Each is run again as it was recorded, on the run's own data and account, from its own first
  measured day. Its recorded results, evaluations, holdout tests and paper accounts are not read.
- The days compared are those on which both were measured, at least 250 of them.
- Each strategy is run once. Its daily returns, edges and holdings are kept in the instance's cache, under
  `cache/strategy_days/`, in a folder named by the data, the cap, the account's settings, the way the edge is
  measured and the engine's commit. When one of these changes, the next backtest runs them all again. The
  five newest folders are kept, and `research purge-data` clears them with the rest of the cache.
- One backtest starts no more recorded strategies after 60 seconds. `left_out` counts those that
  wait for a later backtest, those that share too few days, and those that could not be run.
- These runs count no trial. The trial log records `overlap_seconds` and `overlap_simulations`.

It is on daily bars only. `search_ledger` leaves it out of a strategy's card, as it does the outlook.

### The whole sweep

With a grid of several settings on daily bars the reply has `sweep` (`engine/tools/sweep.py`), ahead of any single setting.
The best of a grid was picked for being best, so it flatters. The sweep gives, in this order:

- how many settings there are, how many failed, and what share of those that ran beat their own fixed mix (their average weights, as
  in the outlook). Settings of one sweep move together, so most of them can be ahead by luck;
- **all settings together**, as if an equal part of the account followed each, over the full period and over the walk-forward test
  days, and the middle setting by its yearly edge over its mix (a year is `bars_per_year` long, as in the outlook);
- **one short row for every setting**: its values, its yearly edge over its mix, the t-statistic of that edge and its worst fall, and for a claim
  other than `return` the figures of that claim. The rows follow the parameters' values and not the results, so a neighbour stands beside its neighbour. Up to 20 rows, which is today's
  largest grid; of a larger one every second (third, ...) setting has a row, and `settings_without_a_row` counts the others;
- the middle and the best setting's rows, the best one last.

The parts start equal and are then left alone. In the walk-forward test nothing is chosen: all settings are held, beside the setting
chosen on each training window. The chosen one starts each block from cash and pays to get in again, the parts do not. Each setting was
run on the whole starting cash, so whole shares and fixed commissions would weigh a little more on a real part. The t of the parts
together uses the longest of their blocks.

It takes the full-period runs that the walk-forward test has made, or makes those it has not, and one trusted run of each one's mix. They count no trial, since the grid's
settings are counted already; the trial log records `sweep_seconds` and, for the settings besides the declared one, `sweep_simulations`. A setting that breaks an account rule or
fails is counted in `failed` and its row is empty. The share, the settings together and the middle one are then those of the settings
that ran, which can flatter the sweep: the rows of the settings together are labelled "settings that ran (3 of 4; 1 failed)", and the
note says it. If the figures cannot be worked out, `sweep_simulations` still counts the settings that were begun. A submitted strategy's
card, which other agents read, does not show the sweep. Five-minute backtests do not have it.

### The time shift

Where the run's own setting `backtest_time_shift` is true (the line in `config/research.yaml`, off when absent, or what the session
[drew](#features-for-a-share-of-the-sessions) in its place; a run keeps what it started with) the backtest takes one more input, `time_shift`. Set to true, the reply says how much of the edge is left without the timing of all its signals, and, with two to four of them, without
that of each one ([the time shift](ranking-strategies.md#the-time-shift)). These are statistics for the developer to read, and no verdict on a signal.

- `answer` comes first, a sentence for each. `what_it_does_not_say` follows: first of all, that it cannot tell a lucky signal from a real one. `delayed` then has a row for each view: the share left and its
  90% range, the result behind it, how much was invested and the orders a year.
- It takes 20 simulations for each view and one for the strategy's own result: 21 with one signal, 61 with two, 101 with four. They go through the pool of the nearby
  values and count no trial, since nothing is chosen among them. The trial log records `time_shift_seconds`.
- It is there for the claims `return` and `lower_risk`, and [on five-minute bars](intraday-simulator.md#comparisons-and-stress), by whole sessions. A part that cannot be worked out is `{"unavailable": reason}` and never fails the
  backtest. `search_ledger` leaves it out of a strategy's card.
- Without the setting neither the tool's description nor its inputs name it, and sending it is refused as any unknown input is.

### What it did

Where the run's own setting `backtest_details` is true (the line in `config/research.yaml`, off when absent, or what the session
[drew](#features-for-a-share-of-the-sessions) in its place; a run keeps what it started with) the reply has `what_it_did` (`engine/tools/what_it_did.py`), after the full-period statistics, on daily and five-minute bars. It
is read from the full-period simulation and the outlook's mix, so it runs nothing and counts no trial.

- **One row for each fund ever held**, by its average weight: orders, share of days held, average weight while held, the number of
  holding spells and the quarter points of their lengths in bars, the first and last day held, costs, and `yearly_edge`, its part of
  the yearly result beyond the mix. At most six rows; of more funds, the last row sums up the rest.
- A fund's part is what it added to the account each day (change in value, dividends and split fractions, what was paid or received
  for its shares, costs included) over the account of the day before, less the same for the mix (`engine/sim/parts.py`). With
  `edge_from_cash_interest`, what idle cash earned beyond the mix's, the parts add up to `annual_edge` in the outlook. On
  five-minute bars the mix has no account, so its return is taken apart step by step. When the outlook is unavailable the parts are null.
- **Overall**: the first position and how many bars after `measured_from` it came, the longest stretch wholly in cash, the share of
  days by the number of funds held at once, the most orders in five days, and orders missed by reason (`cash`: a buy cut to the cash
  there was). On five-minute bars a day is a session, which counts by the most held at any time in it, and
  `sessions_held_overnight` counts the closes with holdings.
- `declines`, for the claim `falling_markets`: a row for each decline, with the benchmark fund's fall and the log growth above cash and
  beyond the mix. They add up to the outlook's `above_cash` and `beyond_mix`.
- `looks_like_a_fault` is there only when something does: no fund ever held, a first position more than about half a year
  (126 days) after the start, a fund bought that long ago and never sold, or a last order followed by a pause longer than that and than any
  before it. It is a hint and decides nothing.

`check_constraints` then has `did` for a permitted strategy: the orders filled, the first fill, the decisions made and how many
gave a fund a weight above 0, with a `warning` when no order was filled.

Both are in the trial's record too. `search_ledger` leaves `what_it_did` out of a strategy's card, as it does the outlook.

### Summaries and reports

With `reply_reports: true` in `config/research.yaml`, or [drawn for a share of the sessions](#features-for-a-share-of-the-sessions), finders and developers get a summary where a
tool's result is long, and one more tool, `read_report`, which opens the whole. It holds for daily and five-minute bars alike. Off, which it is when left out, nothing changes.

| Reply | The summary has | Only the report has |
|---|---|---|
| `run_research_backtest` | the strategy, its fixed mix and the claim's figures beyond it; a row for each grid setting; the worst and the middle of the nearby settings; higher costs and a late fill, where they were run; the walk-forward blocks and the edge by year; the closest recorded strategies; the outlook in words; what to expect from here | the other benchmarks, each fund, the years' returns, every nearby setting, the steps behind the outlook |
| `list_universe` | every fund, field, series and function by name, the account, the limits and the rules for code | what each series and function is |
| `search_ledger` | one short row for each item, or a card with all its texts and its main figures; from 5,000 characters on | the other figures |
| `test_signal` | what [the short reply](measurements.md#the-short-reply) has, and the size of the move | the rest of the measurements |

- **What speaks against a result is always in the summary**, word for word, under `to_note` where it has no place of its own. `engine/tools/summaries.py` goes through the whole result with a list of
  the plain figures that may be left out and carries everything else, so a warning that is added to a tool later is in the summary without more work. A new plain figure is carried too until its name is on that list.
- **The report** is the result as the agent would have got it without the summary, after everything that is done to a reply. The reference in the summary (`report`) has its number, `r1` and so on
  within the session, and its sections with their sizes. `read_report` takes the number and, if wanted, names of sections. It runs nothing and uses up no trial and no tool call.
- **A session reads its own reports only.** They lie in `reports/runs/<run>/reply_reports/`, which neither agents nor submitted code can reach, and are no part of the ledger. A number has one form and names nothing but a
  report of the open run (`engine/tools/reports.py`).
- **For the owner**, the session's summary has `reply_reports`: how many reports the session was given, which it opened and which sections, and the characters in the summaries and in what was opened.
  `reply_reports.jsonl` beside the folder has every call.
- **They are deleted** by `research daily` once the session is over and has neither written nor read one for 14 days (`kept_reports_days` in `config/data.yaml`). A session that was cut off and never
  closed counts as over: what tells is a lock that its tool server holds while it runs. Only the folder goes. The line above, the transcript and the summary stay.
- When a summary cannot be made or kept, or would be no shorter, the agent gets the whole result.

### Features for a share of the sessions

The lines `backtest_details`, `backtest_time_shift`, [`strategy_signals`](ranking.md#choosing-signals-by-strength) and [`strength_shown`](ranking-strategies.md#the-figure-that-developers-see)
of `config/research.yaml` hold for every developer run or for none, and [`held_up_shown`](ranking.md#what-finders-are-told-of-earlier-signals) for every finder run. [`more_series`](series.md#more-series-for-a-share-of-the-sessions) and [`reply_reports`](#summaries-and-reports) hold for both.
`developer_features` and `finder_features` in `config/agents.yaml` give each to a share of the sessions instead, so that sessions with and without it can be compared later:

    developer_features:
      backtest_details: 0.5
      backtest_time_shift: 0.5
      strategy_signals: 0.5          # the share that chooses signals by strength
      strength_shown: 0.5
      more_series: 0.5
      reply_reports: 0.5
    finder_features:
      held_up_shown: 0.5
      more_series: 0.5
      reply_reports: 0.5

- `research agent run` draws for each such session as it starts, each feature by itself, from 0 (none) to 1 (all). A feature that is named goes by its share,
  whatever `research.yaml` says; one that is not named stays as that file says. `least_strength` always comes from there.
- **On the instance's own store only** (`curated` or `intraday` of a `research` instance). Trials, benchmarks, made-up markets and `research run start` go by
  `research.yaml` alone.
- What was drawn takes the place of the file's line in the settings that the run keeps. So texts, tools and replies are those of a run started with that line.
- **The record.** The run record, the session's summary and the strategies or signals it hands in have `features`: for each feature its `setting` (the line as it held
  for the session), `chosen: drawn` and the `share`. No tool shows it, and the session is not told. The handoff page names it, and `research agent web-access` counts the
  sessions on each side on its last lines. Nothing compares their results yet.
- **Afterwards.** A strategy is judged by what its own session was allowed, which stands in its `spec.json` ([ranking.md](ranking.md#choosing-signals-by-strength)):
  one on an unconfirmed signal is checked, ranked, followed on paper and compared like any other where `research.yaml` says `confirmed`. A later
  session goes by its own settings. One that reads confirmed signals only sees such a strategy on the record and cannot read its unconfirmed signal itself.
- An assignment that names a signal (`--signal`) is refused before the session starts when the session's own rule does not allow that signal. With a share, a strong
  unconfirmed one is therefore refused in the sessions that did not draw the choice by strength. The handoff page of a finder run offers only signals that every session may read.

### The outlook

The backtest's reply ends with `outlook` (`engine/tools/outlook.py`), and in some sessions with
[what to expect of the strategy from here](ranking-strategies.md#the-figure-that-developers-see) after it: how the evaluator will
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
- `expected_result`: `result` (`weak_at_screen`, `too_few_declines`, `unlikely_to_show_in_holdout`, `no_tests_left`,
  `holdout` or `over_declared_risk`), the same in words, and what it assumes: that the account,
  audit and stress checks pass, and that no other strategy in those families uses a test
  before this one is evaluated. The evaluator records the first four as
  [weaknesses](evaluation.md#faults-and-weaknesses), which keep no strategy out, and the last as a fault.

Settings come from the instance's `config/evaluation.yaml` through `evaluation_config`, the
evaluator's own loader. A part that cannot be worked out is `{"unavailable": reason}`: no
t-statistic (a run that never trades, or one shorter than two blocks), no bars after the
cap, a store calendar that cannot be read, or a missing settings file (the whole outlook). An error inside the outlook never fails the
backtest. The trial-log entry records `outlook_seconds`. For the same strategy submitted
straight after the backtest, every number but `holdout_bars_needed` equals what
`research evaluate --no-holdout` reports at gates 2, 4, 5 and 6
(a test checks it field by field). If
this exact strategy's holdout has been run already, `expected_result` says the evaluator will
not evaluate it again.

`submit_strategy` freezes the backtest it relied on, outlook included, as the spec's
`development` block. The outlook there is a record only: the checksum is over code,
parameters and signals, and the audit compares only the full-period figures.
`search_ledger` leaves it out of a strategy's card.
