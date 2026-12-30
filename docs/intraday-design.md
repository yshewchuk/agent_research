# Five-minute bars for trades held from minutes to a day

**Proposal for the owner.** The download, monthly files and quality report are built
(slice 1), and so are the finder's tools on five-minute bars (slice 2, see "Built in
slice 2" below). Slice 2b adds finder agents and trials. The simulator and
[developer tools](intraday-simulator.md#developer-tools) are built in slices 3a and 3b.
The checks are built in slice 4, just below. The daily tools, simulator, gates
and role instructions work as before.

## Decided in slice 4: the checks

The six gates of the [strategy evaluation](evaluation.md) run on five-minute strategies too, in the same
order, with the same records and the same rules for a final test. Only what is below differs. It replaces
what the proposal further down says about evaluation. Only the `return` claim is checked on this track.

**One unit is one session.** A session runs from the previous close to its own close, so the night before
it belongs to it. The first session starts from cash at the first measured bar. Every t-statistic, every
resampled history, the evidence check and the length of the final test count sessions. The 78 bars of a day
are never treated as 78 observations.

**The comparison** holds the same funds at the same times of day, in the strategy's own average sizes, and
pays no costs. Full and short sessions have average sizes of their own. The developer's backtest and the
checks work it out with one function (`engine/sim/time_of_day.py`). The final test uses the average sizes
of development, fixed before the test starts, as the daily track does. A kind of short session that
development never had counts as cash. It follows that a strategy which trades the same amount at the same times every
day has no edge here, only its costs, even where that time of day itself pays.

**Holding overnight** links neighbouring sessions. So sessions are resampled in blocks: at least 10, and at
least as long as the strategy holds its positions on average. That average is worked out as on daily bars: twice the
money invested over the money traded in a session, between 1 and 126 sessions. The developer's backtest used
the longest unbroken position before. For a strategy that is always invested and only changes its size, that
was the whole history, which left no t-statistic at all. The backtest and the checks now share the rule. The
longest position is still shown.

**Stress.**

| Check | What must hold |
|---|---|
| Dearer costs | a positive edge at twice spread and slippage, the dearer spread after the open included. Commissions do not change |
| Later fills | a positive edge with every order filled one five-minute bar late, and two bars late |
| Missed orders | a positive edge in at least 80% of 20 runs in which each order is missed with a chance of 10% |
| Nearby settings | as on daily bars |
| Short days | a positive edge with the short sessions left out, so that a handful of half days cannot carry a result |

An order that comes too late for its session behaves as in the simulator: it waits for the next open, or it
lapses if the strategy promised to end the day flat. Then the position stays overnight. That is what being
late does to a person, so the stress runs record such a night and go on. In the first gate, the audit and
the final test it breaks the promise, and the strategy is rejected. A short session must be handled there
like any other. The limit on orders a week is the instance's own, as in the simulator: any five sessions in a row.

**No look-ahead.** The strategy sees one bar at a time. Its signals are worked out again on histories cut
inside a session and at a session's close, on the development bars and again in the final test. A value that
changes rejects the strategy. Registration does the first part too, when the card is written. The checks do it
again on cuts of their own, because a card may be older than that rule and the draw of the cuts is random.

**Blocks.** Development runs up to the strategy's `seen_through`, the end of the signal test. The final test runs
from the next session to `intraday.holdout_last_day` in `config/evaluation.yaml`. Empty means the newest day
with five-minute bars. The daily setting does not touch this track.

**Thresholds.** They stand in a section of their own, `intraday`, in `config/evaluation.yaml`. Its keys are those
of the daily settings, and what is called a bar there counts one session. They are set on made-up five-minute
markets alone, never on a real strategy:

1. Worthless strategies of the kinds developers build: one fund at fixed times, a pair, sizes by a
   volatility forecast, and positions held overnight or for days. Each is the best of many tries, as on the daily track.
2. The same kinds with a planted effect of several known sizes.
3. The daily gates are measured in the same way under today's daily settings, since `docs/evaluation.md`
   has no measurement of them.
4. The settings are chosen so that worthless strategies pass gates 1 to 5, and clear the final bar, about as often as on the
   daily track. Then the share of real ones that pass is reported beside the daily one, with
   margins of error, and what the daily thresholds would have done on this track.

The result: the evidence check asks for a share of 0.25 here and not 0.20, and nothing else differs. The figures are in
[evaluation.md](evaluation.md#how-the-five-minute-thresholds-were-set).

**Not built:** the other three claims, a declared maximum risk, the comparison with the plain volatility rule, and
the ranking of strategies. Each needs measures of its own on five-minute bars.

## Decided after slice 4: paper trading

A five-minute strategy that passed gates 1 to 5 can be [followed on paper](paper-trading.md#five-minute-strategies),
with the account the daily track has (`engine/paper.py`, `engine/paper_intraday.py`). Four choices:

- **Followed only.** The approved page lists trades for the next open. On this track a day's bars arrive after its
  close, so there is never such a trade to list.
- **Recorded orders stand.** When a price is corrected later, the shares ordered stay as recorded, at the corrected
  price, as on daily bars. The simulator takes them by the bar of their decision.
- **A day must be whole.** The newest session is recorded when every fund that traded the session before has a bar in
  its last half hour. Otherwise the account waits. Once a later session is there, a fund's gap is taken as such,
  as on daily bars. A session with no bar of any fund is never taken as such: it stops the account.
- **Recorded in time** means written before the next session opened. The orders of a day cannot be written down before
  they are filled, and the page says so.

## Built in slice 2: finder tools

The owner's decisions (2026-12-22) replace parts of this proposal: any five-minute
boundary may be used, positions may be held overnight, and the blocks are 2017-2020,
2021-2022 and 2023 on. What was built, and where it differs from the text below:

- **The track is a store.** `research run start --role finder --store intraday`
  (`engine/intraday.py`). Every ledger rule already compares on the store, so cards say
  `"store": "intraday"` and are compared, listed and reused only within the track. The
  blocks are `intraday.discovery_start`, `signal_test_start` and `strategy_test_start` in
  `config/data.yaml`, each optional. The finder's cap is a date, the day before
  `signal_test_start`; the bars are cut physically at both ends of the discovery block.
  Slice 3b adds developers through the end of the signal test, slice 4 the evaluator.
- **The grid** is every scheduled regular slot of every XNYS session in the run's span;
  a missing bar is NaN. Keys are bar ends in New York wall-clock minutes, and the schedule
  travels with the job (no calendar package in the child). The daily view is unchanged;
  on five-minute bars `data.days` is the bar-end index and `data.clock()` gives the bar
  start, session date, `bars_since_open` and `bars_to_close`. There is no mixed-frequency
  view yet: no daily bars, `asof_daily`, `session_open` or `prior_close` helpers.
- **Outcomes** follow the table in "Predictions and measurements" with these changes: a
  `bars` window crosses into the next session instead of being dropped (overnight holding
  is allowed); there is no "next session" window; horizons run to 78 bars. Ends at the
  close use the last five-minute close, not the official close (see
  `docs/measurements.md`).
- **No predeclared decision slot.** Measurements pool every bar where the signal is
  finite; a finder who wants one time of day returns NaN elsewhere. The time-of-day
  baseline (same slot, previous 20 sessions) carries the opening-volume kind of effect.
- **Measurements** resample whole sessions, count independent windows from sessions and
  report stability by calendar year, as proposed. The look-ahead cut-offs are the daily
  ones over bars, half moved inside a session and half to a session's close, so that
  reading later in the day and reading the next session are both caught.
- **Confirmation** uses the signal-test block in place of `finder_unseen_bars`, by the
  existing rule.

## Built in slice 2b

The [agent commands](../README.md#a-finder-on-five-minute-bars) accept `--store intraday`
for finders. The launcher selects `roles/finder_intraday.md` and the corresponding method
paragraph, and a trial defaults to `assignments/finder_intraday_open.md`. Keeping a separate
short role avoids giving a finder both daily and five-minute rules. The long search is identical
on both tracks. The methods vary how to start the search and leave what to look for open.
`upgrade-instance --apply` copies missing texts.

The tool server selects descriptions from the run's store. The tools, budget accounting,
startup checks, record and cleanup follow the daily path. Tables are limited to 400 cells,
charts return a picture and short series descriptions, and signal values stay in the engine.
Registration and later ledger queries reveal no confirmation result. The owner's handoff
shows the three blocks recorded at launch and stops before developer commands.

[Make a trial instance](../README.md#a-five-minute-trial) with `research agent intraday-market`.
`engine.intraday_market.build_intraday_market(out, seed, planted=True)` returns an instance
and the path of its private answers. Pass `planted=False` for independent returns and volumes.
`trial_market` also offers the generated tables and answers in memory. Neither market has
a volume profile by time of day or a different distribution of opening jumps. The planted
market uses the existing pair and volatility relationships. Each answer describes its
predictor, window, sign and strength. The answers file is outside the lake and working copies.
Each trial run has its own ledger. The existing finder scorer reruns code on five-minute bars
cut to the recorded discovery dates, using the same clock as the run.

## Original proposal

The decisions and built sections above take precedence where the proposal differs.

Give a finder the path prices took through the day. Give a strategy one or two
prearranged chances to act on it. A person places each order. Both the RRSP and
the TFSA must hold only cash and long positions, including eligible inverse funds.
The owner chooses the times and order budget before the search.

## What a bar says

Use the US equity calendar (XNYS) for the current universe. The key in `bars_5m`
is `(ticker, date, bar_start)`, where `date` is the trade date. `bar_start` and
`bar_end` are timezone-aware times in `America/New_York`. The interval includes
its start and excludes its end. A regular session runs from 09:30 to 16:00, giving
78 intervals. A 13:00 close gives 42. `engine/sessions.py` uses the exchange
schedule, so an early close is known even if the last trade was at noon. A fixed
UTC offset would move the open by an hour in part of the year.

[Massive's aggregate endpoint](https://massive.com/docs/rest/stocks/aggregates/custom-bars)
timestamps the start in Unix milliseconds and can omit a window with no qualifying
trade. The raw zone keeps every page. The curated default keeps only regular bars.
With extended hours enabled, `regular_session` distinguishes the two. Under
[Massive's overnight convention](https://massive.com/blog/us-equities-move-to-23-5-trading),
a bar at 21:00 on the evening of 6 December 2026 belongs to 7 December. This matters
at month boundaries too. Keep research on regular hours initially. Including the
other hours buys more observations at the cost of thinner trading, a second calendar
for execution and less reliable cost estimates.

Keep gaps in the lake. In a run, lay each symbol on the same scheduled grid and mark
absent values missing. A gap at 09:40 leaves 09:45 in its usual place. Compressing the
grid changes what “six bars later” means from fund to fund. Filling forward invents a
trade. Carry a stale mark for valuation only, record its age and refuse a fill there.
A gap alone cannot tell us whether a fund was inactive, halted, unlisted or missing
from the feed. The report checks every requested session, including empty ones.
Daily prices are compared with regular prices, volume with the sum of retained
volumes. Daily volume can include trading outside regular hours. Five-minute bars
always come from Massive. If the daily source is Yahoo, the comparison also picks
up differences between suppliers and rounding when undoing split adjustments.
Treat a discrepancy as a reason to investigate, never as a correction to either series.

The earliest a whole bar can be used is `bar_end`. In a realistic run, add the
feed delay, rounded up to a grid boundary. The 09:55 bar can first inform a
decision at 10:00 on an immediate feed, or 10:15 on a feed delayed 15 minutes.
`known_date` alone cannot enforce that rule. Downloaded history gives no record of
the first publication time or of subsequent corrections. The owner's actual delay
is unknown and must be fixed before testing execution.

## Joining days, bars and events

Keep the unadjusted OHLC, volume, VWAP and trade count. Leave the events in
`splits` and `dividends`. Extend `engine/sandbox/market.py:build_market` to
build each frequency separately. Its current de-duplication by day would discard
all but one bar. Apply the existing forward adjustment on the **first observed
regular bar** of the ex-date or split date, once per fund. A missing opening bar
delays that observation. If the whole day is missing, carry the event to the next
observation and flag the gap. At an event use

    adjusted price = (raw price + dividend) × previous adjusted close
                     / (previous raw close × split_from / split_to)

Thereafter the dividend is zero and the split ratio one until another event.
Carry volume on the first bar's share basis using the cumulative split ratio.
Use each series' own past for the adjustment. Never scale an earlier open from the
event day's closing price. An end-anchored adjusted history would change yesterday
when tomorrow's split arrives. For fills and P&L use raw prices, apply the split
to existing shares and pending orders before the opening trade, and credit cash
only to holders going into the ex-date. Never pay a dividend through both ledgers.
If a split leaves no opening quote, adjust the position and stale mark together,
and defer cash in lieu until there is a quote.

For the first version of mixed-frequency work, expose a completed daily bar starting
at the next regular session, subject to its publication delay. At noon Tuesday a
daily moving average ends on Monday. Tuesday's high so far comes only from completed
Tuesday intervals. Even at Tuesday's last decision, Tuesday's final daily volume is
unavailable. Conversely, a daily feature built from five-minute bars may use only
intervals already available at the daily decision. Join backwards on availability
time. A join on date alone leaks the afternoon into the morning. Waiting until the
next session sacrifices some same-evening decisions but avoids assuming a publication
time for the daily file.

## What submitted code sees

Let the assignment set the track, allowed funds and decision times. Keep the
daily API unchanged. For an intraday assignment, use this form in both
`signal(data)` and `decide(data, state, params)`.

```python
recent = data.series("AAA", "close", bars=6, interval="5m")
history = data.series("AAA", "close", bars=20, interval="1d")
opening = data.session_open("AAA")
prior = data.prior_close("AAA")
```

In `DataView` give `price` and `frame` the same interval option. A five-minute
series has a bar-end index. A daily series has its own availability index. Provide
`data.asof_daily(...)` for the backward join to each signal row. Expose
`time_of_day`, `bars_since_open` and `bars_to_close` on the grid, and the two
price helpers as aligned series. At the end of the first interval the counts
are 1 and 77, or 1 and 41. They count slots even where a symbol has no trade.
Use the opening slot's raw open and the preceding session's daily raw close for the
price helpers, with an explicit split adjustment option for comparability. Return
missing until available or if the required slot is absent. Never search ahead for
the first trade. One shared view costs more work than a second tool but lets
`explore`, `chart`, `test_signal` and a strategy reproduce the same observation.
Describe it in `engine/tools/universe.py:list_universe`.

- In `engine/runs.py:start_run`, `store_cap` and `finder_cap` record the track,
  schedule, delay, cap and settings. Start with a timestamp cap at the last
  permitted session boundary. Keep the seen-through rule for sources, ideas and
  ledger entries across tracks. A daily source with a later cap is still later.
- In `engine/workingcopy.py:build_working_copy` filter each table physically
  before writing it. Check both trade date and availability time, including
  daily bars, events and cached signals. A date test by itself would let an
  entire afternoon through a morning cut. Keep later copies separate and private.
- Extend `engine/runner.py:JobData.from_frames` and `truncated` with integer
  timestamps and session indices. Rebuild both views on every cut. In
  `engine/lookahead.py:choose_cutoffs` and `run_lookahead_test` keep the full
  repeat, random bands and penultimate cut. Add cuts inside sessions, around
  decision times, an early close and an event. Compare every earlier value with
  `same_values`. Repeat on registration and check prefix agreement again in
  `engine/tools/signals.py:measure_unseen` and on strategy-test release.
  More cuts cost processes and still miss some isolated cheats. Strategy children
  must physically receive only history available at each decision.

## Predictions and measurements

Extend `OutcomeSpec.key`, `parse_outcome`, `outcome_menu`, `outcome_values`
and `baseline_values` in `engine/outcomes.py`. Include interval, window,
decision slot and horizon in the key. Two forecasts made at different hours need
different baselines. Set a maximum of one session for the initial bar horizon.
Keep the relative return option for funds with both endpoints available.

| Window at a completed decision bar | Return endpoints | Volatility and volume |
|---|---|---|
| Next `h` slots | Next open to the open `h` slots later, in this session | The `h` intervening intervals |
| To the close | Next open to this session's last regular close (built: every return runs between two reachable fills, see [measurements](measurements.md#five-minute-bars)) | Remaining intervals, including the last |
| Overnight | This regular close to the next session's open, forecast before the close | Absolute log gap. No regular volume exists between those prices |
| Next session | Next regular open to that session's close | Its scheduled intervals, including a short session |

Measure from the actual decision boundary, after the feed delay. For example,
a decision at 10:00 with `h=3` predicts the return from the 10:00 open to the
10:15 open. A 12:50 decision on a half day has no such outcome, even if the
next morning's open is known. A to-close prediction still has two intervals.

Use split-adjusted prices and include distributions only across an entitlement
boundary. Measure window volatility as the square root of the sum of squared
log returns between successive endpoints, including a final close where specified.
Use mean split-adjusted volume per scheduled interval. For an overnight volume
question offer next opening interval volume as a separately named prediction.
Actual overnight volume needs complete extended coverage and a separate definition.
Never turn its absence into zero. Compare with the same slot and window over the
last 20 complete sessions. Put trailing levels in the baseline only. Dividing a
future outcome by a known quantity would let a signal predict the denominator.

A window with a missing required price or interval, or one crossing the cap or
test boundary, has no outcome. Drop a next-`h` window if its exit open would be
tomorrow. Do not shorten it, count a two-day weekend in bars or roll to the next
print. Forecasts to the close require a remaining interval. The official close
is a useful label even if the person must exit earlier. Score actual fills separately.

In `engine/measure.py:measure_signal` compute Spearman correlation with average
ranks at a predeclared decision slot, one pair per eligible session. Show different
slots separately. Freeze one primary claim per registration. Pooling all times can
make an ordinary opening volume pattern look predictive. Keep baseline and partial
correlations, quintiles, turnover between decisions, duplicate checks and missing
counts on matching slots.

Change `bootstrap_range` to sample consecutive blocks of **whole sessions**,
carrying all slots, funds and missing values together. Use 1,000 seeded draws,
re-rank each draw and take the 5th and 95th percentiles. Start with the longer of
10 sessions and the longest outcome span in sessions. Require two blocks or give no
range. Report usable slots and distinct usable sessions. Replace `N / h` with a
conservative count of non-overlapping session windows, choosing the next window
after the previous one's last session. Label it an upper bound on independent
observations since dependence can last longer. In `period_labels` use calendar
years or groups of 252 disguised sessions, showing coverage and sign by period
and slot. Require at least ten usable sessions in a period. This loses precision
relative to treating each interval as independent, especially on thin funds.

## Decisions and orders placed by hand

Extend `engine/sim/declared.py:read_declarations` with a literal schedule such
as `DECISIONS = ["open+6", "close-4"]` and a choice of flat or overnight.
These are offsets in scheduled slots from the two boundaries. Resolve them on
each session's calendar, reject duplicates and skip times outside a short day.
Freeze them with the code, signal ids and parameters in
`engine/tools/strategies.py:submit_strategy` and `code_checksum`. Allow only
times approved in the instance. A free choice on every bar would conceal a need
to watch the market all day, even if most answers were “hold”.

In `engine/sim/accounting.py:simulate` move the account forward on every slot.
Ask `DecisionSource.decide` only on the schedule. In `engine/sim/sandboxed.py`,
let `SandboxedSource.decide` send all newly available bars since the last
answer, stopping at the current
information cutoff. The child's view must never contain unreported prints, even
through marked holdings. Value the decision snapshot using the same cutoff.
The trusted account checks actual affordability at execution.

1. At a scheduled boundary size whole shares from the latest available marks
   and target weights. Sell first, scale buys to cash after costs, enforce the
   tradeable list, no negative weights and no borrowing. A long position in an
   eligible inverse fund is allowed. No broker connection is involved.
2. The ideal fill uses the unadjusted open of the next interval. At 10:00 that
   is the 10:00–10:05 interval. It assumes instant reaction at the boundary.
   I recommend allowing one further interval for a person as the base case, so
   the order fills at 10:05. Show the ideal too. With a 15-minute feed delay,
   a decision **using the 09:55–10:00 bar** first occurs at 10:15 and a manual
   fill at 10:20. Stress another one and two slots. Keep the original order
   through the delay, adjusted for splits. The current `fill_delay` re-sizes
   from later marks, which would model a different instruction.
3. A missing execution slot leaves the order unfilled. Expire pending orders
   at the regular close unless the spec explicitly requested next-open execution.
   Never fill an exit at the close just because time ran out. A flat strategy
   must schedule its exit with time to spare. Record an unintended overnight
   holding, keep its actual P&L and require the next permitted exit. Fail the
   flat rule if it carries overnight in ordinary execution. In stress runs show
   missed exits and their losses. Mark any remaining position at the test end
   and report it separately.
4. In `load_costs` and `_fill` keep commissions and use a per-side charge in
   basis points of `half_spread × multiplier + slippage_bps`. Use the
   `spread_bps_by_fund` override or fall back to `spread_bps`. Start with
   `open_slots=6`, `open_multiplier=2` and 1 elsewhere.
   For illustration a half-spread of 2 and slippage of 1 cost 5 at the open
   and 3 at midday. A thin fund set to 8 costs 17 and 9. Pay up on purchases
   and down on sales. Freeze settings in `engine/simconfig.py:simulator_settings`.
   One spread all day is simpler but favors the open. OHLCV cannot identify the
   actual spread, depth, latency or partial fills. These are assumptions to
   check against paper orders.
5. Change `engine/tools/strategies.py:cash_returns` to credit the preceding
   close's idle cash once at the next session open. Use the last available
   cash-fund daily return or the existing annual fallback converted at 252
   sessions per year. Pay nothing on the first bar. This approximation misses
   intraday interest and uses no later cash-fund close. Crediting a daily rate
   on every interval would compound it dozens of times.

### Feasible schedules

Apply `max_orders_per_week` from `config/constraints.yaml` to every rolling
five **sessions**, counting a short session once. Today `simulate` counts fills
in five bars. Count orders
requiring human action, including an attempt with no fill, and report fills
separately. This is stricter than counting only fills. A fund switch costs two
orders. Let `W` be the owner's limit. The template's 20 is a placeholder.
Reserve capacity for exits before approving entries.

| Shape | Example on a full day, with one slot for placement | Cost in orders |
|---|---|---|
| Morning to late afternoon | Decide at 10:00, buy at 10:05, decide to sell at 15:40, sell at 15:45 | Two per round trip, ten for five days. At `W=6` allow at most three round trips |
| Near close to morning | Decide 20 minutes before the close, buy 15:45, decide after the next session's first slot and sell 09:40 | Two per cycle, up to ten in five sessions. Count a carried sale against the new window before buying again |
| Midday until the next midday | At 12:00 keep cash or one eligible fund, review 24 hours later on consecutive trading days | Holding unchanged costs zero. A switch every session costs ten orders in five sessions. At `W=5` at most two switches plus one order |

Use relative times for a short session and skip an entry if there is no feasible
exit. Overnight exposure includes the risk of a gap or a weekend. Restrict a
one-day rule to consecutive dates if elapsed hours matter. Buying and selling a
basket of three funds each day would require 30 orders in five sessions.

## The evaluator

Use daily account returns for evidence and five-minute records for execution.
A full-year approximation of `252 × 78 = 19,656` intervals overstates actual
hours in early-close years. Count the scheduled intervals for intraday coverage.
In `engine/sim/stats.py:performance_frame` and `summarize` use 252 sessions
for annual return, volatility, Sharpe and cash. Retain intraday drawdown as
a separate risk figure. An intraday round trip can have zero closing exposure
every day, so closing weights alone are a poor benchmark.

**Require the strategy to beat a rule with the same trading hours.** Consider a
fund that usually rises in the morning. A strategy that buys every morning
and sits in cash overnight can beat a fixed mix simply because the mix holds
little of the fund during the rise. That tells us nothing about the signal's
ability to choose mornings.

In `engine/gates/edge.py` add a benchmark that holds each fund's mean
development weight for each scheduled interval, including zero weights when
the strategy stayed out. Give the overnight interval its own weights. For
example, investing fully on half the mornings gives the comparison half the
fund every morning, with the balance in cash. Use separate profiles for full
and short sessions. Skip trading on short days if there is no development
profile for them. Freeze the profiles before release. Compound the interval
returns into one return per session. Charge the strategy its actual simulated
costs and let the comparison hold fractional weights without friction. This
sets a demanding bar without allowing a comparison that pays for unnecessary
orders to flatter the strategy.

Use the difference from this comparison as the edge in stress, screening,
evidence and the strategy test. Recompute the profile for each development
stress. Keep `average_weights` and `fair_benchmark` as a separate fixed-mix
comparison, using elapsed time in each position, including cash, and rebalancing
every 21 sessions. Require positive net edge against that mix too. Keep the
other `engine/sim/benchmarks.py` rules on daily inputs and session counts.
The cost of this choice is that a profitable fixed schedule alone cannot
confirm a signal. The owner could test a schedule as a separate claim.

For `holding_period` report actual elapsed minutes and overnight crossings from
the fills. For blocking, use twice the sum of invested value times the length
of each holding interval in session units, divided by total absolute traded
value. Count one close-to-close cycle as one unit, splitting it in proportion to
elapsed time, including the overnight interval. Round up, with at least one
session. Keep the existing upper bound of 126 sessions and flag any position
outside the declared horizon. In `block_length` take the longer of this estimate
and ten sessions. Use that development block for every `t_statistic` on
close-to-close edge, including the strategy test. A five-minute holding does
not justify five-minute blocks. Long blocks cost power. Keep the two-block
minimum and recalibrate on synthetic markets with common session shocks.

Apply the gates in `engine/gates/core.py:evaluate` in order, following
[Evidence by stage](../ARCHITECTURE.md#evidence-by-stage). Its replacement of
the trial adjustment is a design decision in the architecture, still pending
implementation in this checkout.

| Gate | Change for this track |
|---|---|
| 1. Account fit | `check_constraints` checks the frozen schedule, eligible funds or their permitted inverses, cash, whole shares, weekly orders and the close rule on every run. Check the rolling window through holidays and week boundaries |
| 2. Audit | Repeat the frozen development run, compare timestamps, orders, reasons for misses, balances, costs and equity. Repeat declaration and prefix checks. There is one simulator today. Until an independent one exists, use hand-worked examples to catch shared bugs |
| 3. Stress | In `_stress` try 1×, 2× and 3× spread and slippage by slot, unchanged commissions. Require positive edge at 2× and one extra slot late. Report two slots late. Keep 10% missed orders over 20 seeds and positive edge in at least 80%. Also drop a whole decision window together to model a person unavailable. Keep nearby parameters, shift the times one slot, and resample paired session returns and edge in whole blocks for drawdowns. Show order breaches in stressed runs |
| 4. Screen | Start with development t ≥ 2. Keep trials for the ledger and budget. Tying the threshold to the number of examples examined inside a tool would be unverifiable |
| 5. Evidence | In `engine/gates/outlook.py:evidence` cut the development edge to `edge_share`, resample in session blocks to the strategy-test length and use the proposed 20% floor. Require at least 30 expected sessions with a position change. Multiple fills on one day count once. Otherwise park the strategy without spending the test |
| 6. Strategy test | Run once from cash with the weekly limit, prefix checks, development benchmark weights and block length. Require positive net edge over the fixed mix and t ≥ `z(1 − 0.10/k)` against the frozen time-of-day profile. Count this test and earlier tests sharing a signal in `k`. Cap the family at three tests. A pass goes to forward paper trading |

Keep developer outlook and evaluator calculations together. In
`engine/evaluation.py:holdout_span` count eligible sessions from the calendar
without reading prices. Record release in `Ledger.record_holdout_release` before
opening the later copy, even if the run then fails. Freeze thresholds only after
calibration. Applying existing daily cutoffs blindly would skip that check.

## Evidence by stage

Give this track its own dates. The daily fast track's discovery block ends
before this history begins. Start with the following fixed split, subject to
the first date actually available. The counts are approximate, before gaps,
warm-up, delays and the weekly limit.

| Block | Dates | Sessions and scheduled decisions | What the block can establish |
|---|---|---|---|
| Discovery | 2017-01-01 through 2020-12-31 | About 1,000 sessions, 1,000–2,000 decisions | Enough to compare simple rules across several years. Selection makes this evidence unsuitable for confirmation |
| Signal test | 2021-01-01 through 2022-12-31 | About 500 sessions, 500–1,000 decisions | One directional test for a persistent relationship. Only two annual signs, weak evidence about rare events |
| Strategy test | 2023-01-01 through the latest completed session, initially about four years through 2026 | Up to about 1,000 sessions, 1,000–2,000 decisions | A meaningful test for a frequent, sizeable net edge. Sparse triggers, small edges and costly fills can still leave too little evidence |
| Forward | From freeze | Count actual opportunities, attempts, fills and misses | The only prospective check on an unseen market and the person's ability to execute |

Even ideal independent session pairs give a rough 90% noise half-width near
`1.645 / √500 ≈ 0.074` for a small correlation. Two slots on the same day do
not automatically halve uncertainty. For an annual mean edge of half its
annual volatility, four independent years give an expected t around
`0.5 × √4 = 1`, below even the first one-sided bar of about 1.28.
These illustrations are optimistic. Use the block estimates for verdicts.
A 5/3/2 split would help discovery and signal confirmation at the expense of
the final test. I favor 4/2/4 because execution costs are the last and hardest
question.

Finders see discovery only. At registration the engine measures the fixed
claim once on the signal test, with confirmation only if the whole 90% range
lies on the claimed side of zero. Hide that result from the finder. Developers
see both blocks and can use confirmed signals only. Restrict holdings to the
signals' outcome funds, approved inverses and cash. Keep the strategy test
private and return only a verdict and failure category. Avoid importing the
old library, daily work or assignments informed by later dates. Start from
neutral assignments. In `engine/sim/walkforward.py:walk_forward` cut folds on
sessions, start each test from cash and embargo at least the full prediction and
execution span. Drop outcomes crossing any boundary. If the rolling subscription
has lost early history, report the shorter discovery period and seek a new cut
before opening either test.

## Size and speed

- At 20 funds × 252 sessions × 10 years × 78 slots, allow 3,931,200 rows, or
  196,560 instants per fund. Short sessions and gaps reduce this. Full 16-hour
  coverage would be about 9.7 million rows, 23 hours about 13.9 million.
  At an assumed 20–50 compressed bytes per regular row, budget 79–197 MB
  of Parquet. Six double columns alone take about 189 MB uncompressed. Twelve
  dense double fields in `MarketData` take about 377 MB before temporary arrays,
  indexes or the second frequency. These are sizing estimates. Actual compression,
  memory peaks and execution times for the owner's universe are unknown.
- A finder session on 19 made-up funds, with four years of bars and six at a
  registration, was measured in December 2026. The tool server holds about 0.3 GB
  between calls, about 0.6 GB in a test and 0.8 GB in a registration. A job
  takes about 0.26 GB, or 0.35 GB on the six years, and up to seven run at a time in
  one session. A whole session peaks at 2.4 GB, without the agent's own process.
  To keep it there, a call's tables must be unreachable when the call ends,
  bars are read a month at a time, and `MarketData` works out each field at its
  first reading (`tests/test_session_memory.py`).
- `engine/ingest/intraday.py` requests at most one calendar month at a time.
  The 50,000 base-minute limit accommodates even 31 full days and an extra hour.
  The manifest records every trade month a response contributes to, so even
  an overlapping overnight bar is partitioned once by its trade date.
  `engine/curated.py` writes one file per nonempty trade month across funds,
  sorted by ticker and start. A changed raw file, session filter or calendar
  version invalidates the month. Yearly files are cheaper to list but expensive
  to rebuild on each new day. Per-fund files would multiply small reads.
- Copy only approved symbols and columns, capped five-minute regular bars, daily
  context, splits, dividends and necessary warm-up. A four-year discovery run
  with five funds needs about 393,000 five-minute rows, roughly 8–20 MB compressed.
  Keep a single run copy in the 2,048 MB default cache. Read month by month,
  use numeric columns and precompute the schedule in the trusted process.
  Keep calendar packages outside the child.
- The template allows 30 CPU and 60 wall seconds for an ordinary job, 1,024 MB
  of extra address space, 64 MB per output file and 256 MB total output.
  A strategy has 10 seconds per decision and 300 per simulation. Vectorize
  window calculations, bootstrap only eligible decision rows in bounded batches
  in the engine, and cache capped signal arrays by code, inputs, schedule and
  cutoff. Batch history up to the next decision over the strategy pipe. That
  brings about 197,000 round trips down to 2,520–5,040. Keep a reference loop
  for accounting, then skip uneventful spans only after proving identical fills,
  cash and drawdowns. Benchmark four simultaneous simulations before increasing
  concurrency or relaxing limits.

## Build order after the data layer

1. **A capped reader.** Add the grid, event carry, mixed-frequency view and
   job serialization. Check a missing first bar, DST, a short session, a split
   and an ex-date by hand. Alter all later prices and check the morning copy
   byte for byte. Keep daily fixtures unchanged.
2. **Signal tests.** Wire the new view into `list_universe`, `explore`,
   `chart` and the look-ahead screen. Reject a next-slot leak, a daily
   high read at noon and normalization over a whole session. Test endpoints,
   gaps, overnight dividends and resampling against tiny hand calculations
   and independent made-up returns with shared session shocks.
3. **Registration.** Add track caps, slot-specific outcome keys, hidden
   confirmation and ledger filters. Show that a finder cannot see the test
   or a later daily result, and an unconfirmed signal cannot be traded.
4. **Orders and accounting.** Add scheduled decisions, the child protocol
   and manual fills. Match hand-worked cash and share balances around an
   early close, a missed exit, an inverse holding and a split. Prove the
   child cannot see the next bar. Breach the order limit across a holiday.
5. **Backtests and gates.** Add session folds, benchmarks and stresses.
   Plant an edge lost on a late fill and an apparent edge from repeated
   copies of one session. Also try buying every morning in a market that rises
   every morning. The time-of-day comparison must remove that apparent edge.
   Verify none of these strategies passes. Exercise one-use
   release, shared-signal limits, reproducibility and outlook agreement.
   Calibrate false passes on made-up tracks and time a ten-year run under
   the default limits before exposing this track to agents.

## Decisions for the owner

- Which one or two times are practical, including early closes, how long the
  feed and manual submission take, and how many attempts fit in five sessions.
  I would start with one full slot for placement after the data arrives.
- Whether to allow overnight positions, weekends and missed-exit recovery.
  I would start with regular-hours orders and require explicit overnight permission.
- Which funds need larger spreads or exclusion, and what commissions and cash
  rate to assume. Replace the illustrative costs with observations before use.
- Whether the signal must add value beyond the trading schedule. I recommend
  testing against the time-of-day profile and checking the fixed mix as well.
- Whether to reserve 2017–2020, 2021–2022 and 2023 onward as proposed, accept
  the confirmation and family rules subject to calibration, and keep all
  later-informed ideas out of this track. Fix these choices before discovery.
