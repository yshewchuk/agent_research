# Standard signal measurements

`test_signal` reports the same measurements for every signal. They are computed by the engine in `engine/measure.py` from three series with one value per bar, never by submitted code:

- the **signal**, returned by the submitted `signal(data)`;
- the **outcome** chosen from the menu, computed by the engine from the capped data (`engine/outcomes.py`);
- the **baseline predictor** for that kind of outcome.

A signal value for bar *t* is computed after that bar's close. Every outcome is made of what happens after it.

## Outcomes

*h* is the horizon in bars, from 1 to `max_horizon` (default 60, set in `config/research.yaml`). Prices are adjusted for splits and dividends. A bar whose window would pass the cap has no outcome.

An adjusted price of a bar is carried over from the previous bar's close: `(price + dividend that day) × previous adjusted close / (split ratio × previous raw close)`. For the close this is the usual total-return index. For the open, high, low and vwap it means that nothing of the bar beyond the price itself is used, so a return measured to the open of an ex-dividend day does not depend on where that day goes on to close: bought at an open of 100 and sold at the next open of 99 with 1.00 going ex-dividend that morning is a return of exactly zero.

| Kind | Definition for bar *t* | Baseline predictor |
|---|---|---|
| `forward_return` | `open[t+1+h] / open[t+1] - 1` | trailing return `close[t] / close[t-h] - 1` |
| `forward_relative_return` | `forward_return` of `symbol` minus `forward_return` of `symbol_b` | the same difference of trailing returns |
| `forward_volatility` | sample standard deviation of the daily log returns `ln(close[i] / close[i-1])` for *i* = *t+1* .. *t+h*, times √252. For *h* = 1: the absolute value of the one return, times √252 | a forecast from recent moves: [the yardstick](#the-yardstick-for-volatility-and-volume) |
| `forward_downside_volatility` | square root of the mean of `min(r[i], 0)²` over the same returns *r*, times √252: rises count as zero. A window in which no day falls has the value 0. For *h* = 1: the size of the fall times √252, or 0 | made of the same averages of moves both ways, with weights fitted to the falls |
| `forward_volume` | mean split-adjusted volume over *t+1* .. *t+h* | the same from recent volume |
| `forward_group_return` | `forward_return` of every fund of a group, ranked each day: see [Groups of funds](#groups-of-funds) | two rankings, by trailing return and by trailing volatility |

No outcome holds a quantity that is already known at bar *t*: each is made only of what happens after it. An outcome that divided by a trailing average, for example, could be predicted from that average by arithmetic alone, and any signal built from trailing data would appear to work on pure noise. What is known at *t* belongs in the baseline instead. Volume and volatility persist, so their baselines are strong, and the partial rank correlation after removing the baseline is what shows whether a signal adds anything. A test (`tests/test_outcomes.py`) holds every outcome in the menu to this on data whose bars are independent draws.

### The yardstick for volatility and volume

Calm follows calm, so almost any formula that averages recent moves forecasts volatility, and one trailing average is easy to add to: an average over another length already does. The baseline for these outcomes is therefore the best mixture of several averages (`engine/yardstick.py`):

- **Daily volatility and downside volatility:** exponentially weighted averages of the size of the daily move with spans of 5, 20 and 60 bars, each once as the mean size and once as the root of the mean square. Downside volatility uses the same averages, of moves both ways, with weights that forecast the falls.
- **Daily volume:** exponentially weighted averages with spans of 3, 10 and 40 bars, each once as the mean and once as the mean of logs.
- **Five-minute bars:** the outcome's usual size at this time of day (its mean over all earlier sessions), times how the bars so far ran against what is usual at their own times of day, over the last 3, 10, 30, 78 and 390 bars and over today so far; and the mean outcome at this time of day in the last 20 sessions.

**The weights** are worked out at every bar by weighted least squares, from outcome windows that had ended by that bar and nothing later. Each window counts relative to the equal-weight forecast, so calm years weigh as much as wild ones. They are held towards equal weights by as much as ten separate windows would, set to at least 0 and made to add up to 1. The long-run level takes part in the fit and is left out of the forecast. There is no yardstick before 20 daily bars, or before 10 sessions at that time of day.

**On made-up markets** (`uv run python -m tests.study_yardstick`; 20 markets of 2,500 daily bars or 5 of 500 sessions; volatility and volume wander at one or two speeds) the table gives the partial rank correlation left after removing the yardstick. "Restated" is the largest of 11 formulas (7 on five-minute bars) that only average the recent past. "Planted" is a value that really does raise the bars after it. Ranges are over the cases of that row.

| Outcome | Restated, before | Restated, now | Planted, before | Planted, now |
|---|---|---|---|---|
| Daily volatility, *h* = 1, 5, 20 | 0.12 to 0.24 | 0.02 to 0.12 | 0.12 to 0.24 | 0.08 to 0.19 |
| Daily downside volatility, *h* = 1, 5, 20 | 0.03 to 0.20 | 0.01 to 0.11 | 0.04 to 0.17 | 0.03 to 0.14 |
| Daily volume, *h* = 1, 5, 20 | 0.32 to 0.56 | 0.00 to 0.11 | 0.12 to 0.36 | -0.01 to 0.23 |
| Five-minute volatility, 12 bars and to the close | 0.25 to 0.53 | 0.01 to 0.04 | 0.17 to 0.36 | 0.08 to 0.29 |
| Five-minute volume, 12 bars and to the close | 0.39 to 0.72 | -0.01 to 0.10 | 0.23 to 0.42 | 0.05 to 0.25 |

It is not perfect. At a horizon of 20 days there are few separate windows to learn from, and about 0.1 is left where volatility moves at one slow speed. The planted value lasts about ten bars, so part of it shows in recent volume by itself; at 20 days of volume nothing is left of it that recent volume did not say. A value with no effect gets between -0.02 and +0.01.

### Definitions, and cards from before

What is measured has a number. A trial and a card store it as `measured_by`: `{"definition": 3}`, and on five-minute bars also the `placement_bars` the returns were measured with. A card without it was measured under definition 1:

| Definition | Five-minute returns | Baseline of volatility and volume |
|---|---|---|
| 1 | from `open[t+1]`, whether or not an order could have filled there, to `open[t+1+h]` or `close[L]`; overnight from `close[L]` to `open[L+1]` | daily: sample standard deviation of the last 20 returns, or mean volume over the last 20 bars; five-minute: the mean at the same time of day in the last 20 sessions |
| 2 | between two fills, as under [Five-minute bars](#five-minute-bars) | the yardstick above |
| 3 | the same, or from the very next open when the outcome says `"entry": "next_open"` | the same |

`delay` changed with definition 3. Before, the whole window moved, exit included, by 0, 1, 2 and 5 bars, and an overnight return had none; a card of definition 1 or 2 gets that again when it is measured again.

Every result of definition 2 is the same under 3. Daily returns and their baselines are the same under all three. The baseline of a five-minute return is found the same way under all, but averages the returns of its own definition. A stored card keeps its results, and everything that measures it again (the held-back measurement of a trial tested before, `recheck-signals`) uses its own definition. The outcome's key does not hold the definition, so duplicates and second claims are recognised between old and new cards. `search_ledger` says on a card's `measured_under` when it was measured the earlier way, or with another placement delay than the reader's run, and what that means.

## Rank correlation

Every correlation is a Spearman rank correlation: the values are replaced by their ranks, with tied values sharing the mean of the ranks they span, and the ordinary (Pearson) correlation of the ranks is taken. Fewer than 3 pairs, or a series with no variation, gives no value (`null`).

## The measurements

| Field | Definition |
|---|---|
| `bars` | Bars in the capped data. |
| `usable_bars` | Bars where the signal and the outcome are both finite. Call the count *N*. |
| `independent_observations` | Outcome windows that do not overlap; outcomes of neighbouring bars do when *h* > 1. Where the usable bars follow each other without a gap this is *N* / *h*. Where there are gaps the windows are counted as they lie, in time order, as the registration floor counts them ([series.md](series.md#histories-of-unequal-length)): 40 events that lie far apart are 40 windows at any horizon. The `independent` column of `study` still divides by the horizon. |
| `rank_correlation` | Between signal and outcome, over the usable bars. |
| `rank_correlation_range_90` | Moving-block bootstrap over the usable bars in time order. Block length *L* = max(*h*, 10). For each of `bootstrap_samples` resamples (default 1000), draw ceil(*N* / *L*) block starts uniformly from 0 .. *N* − *L*, join the blocks, keep the first *N* observations, and take their rank correlation. The range is the 5th to the 95th percentile of those values (linear interpolation). The draws come from numpy's `default_rng(bootstrap_seed).integers`, one row of starts per resample, so the same signal always gets the same range. Not given when *N* < 2 *L*. |
| `baseline.usable_bars` | Bars where signal, outcome and baseline are all finite. The other `baseline` fields use these bars. |
| `baseline.rank_correlation`, `baseline.rank_correlation_range_90` | The baseline predictor's rank correlation with the outcome, and its range by the same bootstrap. |
| `baseline.signal_rank_correlation` | The signal's rank correlation with the outcome on the same bars. |
| `baseline.difference` | `signal_rank_correlation` minus `baseline.rank_correlation`, signs included. |
| `baseline.abs_difference` | \|`signal_rank_correlation`\| minus \|`baseline.rank_correlation`\|. This is the one to read for strength, whatever the signs: a signal at −0.10 against a baseline at +0.04 is stronger by 0.06, though the signed difference is −0.14. |
| `baseline.partial_rank_correlation` | The signal's rank correlation with the outcome after removing the baseline: signal and outcome ranks are each regressed on the baseline's ranks (least squares, with a constant) and the residuals are correlated. |
| `baseline.partial_rank_correlation_range_90` | 5th to 95th percentile of `baseline.partial_rank_correlation` under the same moving-block bootstrap over the bars where signal, outcome and baseline are all finite (re-ranking and residualising in each resample). |
| `quintiles.mean_outcome`, `quintiles.counts` | The usable bars are ranked by signal (average ranks *r* = 1 .. *N*). A bar is in quintile min(4, floor(5 (*r* − 1) / *N*)), 0 being the lowest signal values. Mean outcome and number of bars per quintile. |
| `quintiles.top_minus_bottom` | Mean outcome of quintile 4 minus mean outcome of quintile 0. |
| `turnover.rank_autocorrelation_lag1` | Rank correlation between the signal and its value one bar earlier, over consecutive bars where both are finite. |
| `turnover.turnover` | One minus that. |
| `turnover.quintile_change_share` | Quintiles are assigned as above over all bars with a finite signal. The share of consecutive pairs of such bars whose quintile differs. |
| `stability.periods` | Rank correlation (`rank_correlation`) and partial rank correlation (`partial_rank_correlation`, removing the baseline) within each period: a calendar year in a real store, a block of 250 bars (counted from the first bar of the data) in a day-number store. Periods with fewer than 10 usable bars (or fewer than 10 common bars for the partial figure) get no value. |
| `stability.periods_measured`, `stability.periods_same_sign` | How many periods have a `rank_correlation`, and how many of those have the same sign as the overall `rank_correlation`. `partial_periods_measured` and `partial_periods_same_sign` do the same for `partial_rank_correlation` against `baseline.partial_rank_correlation`. |
| `registered.compared` | Registered signals of the same store the new signal was compared with. Their values are those of their stored code, run through the runner on the run's own capped data. What an earlier session worked out from exactly the same data, cap, code and sandbox is kept in the instance's `cache/signal_values/` and not run again (`engine/tools/kept_values.py`). Signals marked as duplicates are left out, and so are signals seen through a later date than the run's cap (the rule `search_ledger` applies to measurements): a run with an earlier cap is not compared with later work. |
| `registered.rank_correlations` | The new signal's rank correlation with each registered signal it was compared with, over bars where both are finite: a list of `{signal_id, title, rank_correlation, shared_bars, share_of_this, share_of_other, same_outcome}`, most similar first by absolute value. At most ten are listed (`compared` says how many there were); a signal with no correlation to speak of (too few bars in common, or no variation) has `null` and comes last. |
| `shared_bars`, `share_of_this`, `share_of_other` | Beside each of these correlations, on a card's `most_similar` too: how many bars both signals have a value on, and what share that is of the new signal's own bars and of the other's. A correlation on a few shared bars says little: two unrelated signals that share three have one of exactly 1 or -1 a third of the time. |
| `registered.most_similar` | The first of that list on its own: the registered signal with the largest absolute rank correlation with the new signal, and that correlation. |
| `registered.closest_same_outcome` | The same for the closest signal with the same outcome, listed among the ten or not; `null` when none has a correlation. |
| `registered.same_outcome_signals`, `registered.partial_rank_correlation` | The registered signals that target the same outcome (same kind, symbols and horizon), and the new signal's partial rank correlation with the outcome after removing all of them (residuals of the ranks regressed on their ranks, on bars where everything is finite). `null` when there is none, or when nothing of the signal is left once they are removed. |
| `registered.partial_usable_bars` | How many bars that partial correlation rests on: those where the signal, the outcome and every one of these signals have a value. |
| `registered.could_not_recompute` | Registered signals whose stored code no longer runs on this store, so the new signal was not compared with them. |
| `coverage.first_usable_bar` | Day label of the first usable bar. |
| `coverage.signal_missing`, `coverage.signal_non_finite`, `coverage.outcome_missing` | Signal values that are NaN, signal values that are infinite, and bars with no outcome. |

## The fuller reply

A rank correlation does not show the shape of what followed. `test_signal` therefore adds five fields beside the ones above (`engine/payoff.py`), for every signal of one fund or one pair. Nothing in them is chosen by the finder, so they count no trials. The reply rounds them to four significant figures; the record keeps full precision.

**High and low.** `high` is the highest fifth of signal values that holds any bar and `low` the lowest, by the fifths of `quintiles`. Tied values share a fifth, so for a signal with two values the two sides are always the two values, however rare one of them is. The sides follow from the signal's ranks on the bars measured; there is no threshold to choose. A signal with one value has no sides, and the fields are `null`.

| Field | Definition |
|---|---|
| `claim` | `order` or `payoff`: see below. |
| `high_low.high`, `high_low.low` | The outcome on each side: `bars`, `separate_windows` (outcome windows that do not overlap), `mean`, `median`, `spread` (sample standard deviation), the mean of the lowest and of the highest 5% of outcomes (at least one), and `mean_without_best_5_percent_of_days`: the mean once the days with the highest outcomes are left out. How far it lies below `mean` is how much of the result those few days supply; it lies below it for any outcome, so read one side against the other. |
| `high_low.mean_difference` | `high.mean` minus `low.mean`. |
| `high_low.mean_difference_range_90` | Studentised moving-block bootstrap, symmetric about the difference *D*. The bars from the first to the last on either side are cut into blocks of *L* = max(10, 2*h*) consecutive bars, bars on neither side adding nothing. Each resample draws ceil(*N* / *L*) blocks as for the rank correlation and gives a difference *D\** and its standard error *s\** (from the sums per block of each value's deviation from its side's mean). With *q* the 90th percentile of \|*D\** − *D*\| / *s\** and *s* the standard error on the data itself, the range is *D* ± *q s*. A resample in which one side has no bar counts as infinitely far. So a side that rests on a single short spell, and sometimes on two, gets no range (`null`), as does a stretch shorter than 2 *L*. |
| `delay` | Return outcomes: the result again for later entries, with the exit left where it is. `entered` has a row for each number of `opens_waited`: 0 is the next open after the signal's bar, then 1, 2 and 5 opens after it, and on five-minute bars the one an order placed by hand gets, marked `by_hand`. Opens are counted across the end of a session; only the hand-placed order waits there for the next session's first open, as it does in the simulator. Each row has the rank correlation, the mean difference and `bars_that_can_enter`. The rows are measured over the same `bars`: those on which every entry has an outcome. An entry that fewer than half of the usable bars can make before the exit is `null` and does not narrow the others. At a horizon of one bar only the first row has a result. An overnight return has one price to enter at, the session's last, so there the rows say who could still get it. The entries are fixed by the engine and the same for every signal, so they count no trials. A group has the mean daily rank correlation at each entry, by the same rules with days in place of bars. To see the whole window move, exit included, use `study.lags`. |
| `path` | Return outcomes. For each bar, the worst drop and the best gain from the entry price within the window, exit included: from the lows and highs of the bars held, or for a pair from the difference of the two returns at each close. A missing bar adds nothing. `high` and `low` give the averages and, as `_implied`, what volatility known at the time implies: the least-squares line of the drop (or gain) on the trailing volatility known at the bar (20 bars; on five-minute bars the mean volatility of the same window at this time of day in the last 20 sessions; both funds' for a pair; missing closes carried forward), fitted on the usable bars. `beyond_volatility` is high minus low of what the line leaves, with a 90% range as above. This describes the way to the outcome and is not itself an outcome. A signal that forecasts volatility better than trailing volatility does leaves something in both the drop and the gain. |
| `smallest_effect` | From numbers of windows alone: a rank correlation of 2.49 / √(*n* − 1) and a mean difference of 2.49 × spread × √(1/*n*high + 1/*n*low), with *n* the separate windows in all and on each side and the spread that of all the outcomes on the finder's bars. An effect that large is confirmed about four times in five, or more often when neighbouring values of the signal are unrelated. `held_back_bars` does the same for the number of bars held back, taking the signal to be as frequent there as on the finder's bars; nothing of those bars is read. For volatility and volume it is to be set against `baseline.partial_rank_correlation`, on which those signals are confirmed, and on daily bars one that large is confirmed about half the time ([why](#volatility-and-volume-what-a-signal-adds)). |

**The size of the move.** Return outcomes, of a group too, have `move_size` (`engine/sizes.py`), in basis points: `average_outcome`, the mean over the bars measured; `high_less_average` and `low_less_average`, how far the mean outcome on each side of `high_low` lies from it (for a group: the funds in the highest and lowest fifth of each day's ranking against that day's mean, averaged over the days). The card also stores `trading_cost`: `round_trip_cost`, for each fund, the spread and slippage of one buy and one sale under `config/costs.yaml` as the run found it when it started, and `commissions` per order or share where there are any. On five-minute bars the cost is the mean over the windows measured, because the simulator charges more in a session's opening bars. **A finder is never shown the cost**, in a reply or on a card: it depends on how the signal is traded, and that is decided later. A developer sees both. No rule looks at either. Cards from before hold the two together as `size_and_cost`; a finder is shown its size only. A group signal has these fields and `delay`, and none of the others above.

**`needs_fast_action`.** On five-minute returns `delay` also says whether the effect is there at the very next open and gone by hand. It is true when, for the statistic the signal claims, the 90% range at the next open lies on one side of zero, and either most bars can no longer enter by hand before the exit, or the effect by hand is on the other side, or it is less than half as large with a range that includes zero. A signal with nothing in it can get the label by chance, about as often as such a range misses zero. The card carries it at the top level too, from the finder's own bars. It is a description for the developer: it refuses nothing, changes no status, and the simulator fills as before. The fastest entry assumes a fill at the first open after the bar, which nobody placing orders by hand gets; there part of a move can also be the price jumping between bid and ask. Daily bars have no such label, because the next open is the one an order placed by hand gets.

**The claim.** A return outcome of one fund or one pair may carry `"claim": "order"`, the default, or `"claim": "payoff"`. Order says that higher values come before higher (or lower) outcomes and is judged by `rank_correlation`. Payoff says that the mean outcome differs between high and low and is judged by `high_low.mean_difference`. The claim is part of the outcome: `outcome_key` ends in `{"claim":"payoff"}` for a payoff and is as it always was for the default. It is stored on the trial and on the card, registration copies it from the trial, and a test under the other claim is another call and another trial. **A signal is registered under one claim only.** Each claim is another chance to be confirmed: one signal with nothing behind it, registered under both, would be confirmed under at least one of them 6% to 12% of the time. `register_signal` therefore compares a signal with every signal registered for the same target (kind, symbols, horizon and window) under the other claim, duplicates and other runs' signals included. If its rank correlation with one of them exceeds `duplicate_threshold` in absolute value, the registration is rejected with check `claim` before anything is measured on the held-back bars, and again as the card is written, in case both were being registered at once. The message names the earlier signal and does not say how it did. The rule stops near-copies and not every relative of a signal: a version of it that falls below the threshold is another signal, as it is for duplicates. Cards already in a ledger stay as they are. Comparisons with registered signals of "the same outcome" leave the claim out.

**How often chance puts that range on one side.** This table was measured by the first rule, which read the range above; for the rule in force see [Confirmation](#confirmation). With 1,512 made-up bars for the finder and 504 held back, 2,000 markets for each combination of signal, return distribution and horizon (1, 5 and 20):

| Signal | Normal | Student-t, 3 degrees | Fat tails and clustered volatility |
|---|---|---|---|
| new value every bar | 3.5% to 5.2% | 4.1% to 5.6% | 2.6% to 4.7% |
| slow (autocorrelation 0.95) | 4.9% to 6.8% | 4.6% to 6.1% | 3.4% to 4.6% |
| fires on 5% of days, scattered | 4.0% to 5.3% | 3.6% to 4.7% | 2.9% to 4.3% |
| fires on 5% of days, in spells of five | 3.1% to 5.8% | 3.8% to 4.8% | 3.1% to 4.9% |
| has a value one day in 21 | under 1% | under 1% | under 1% |
| fires on 10% of days, outcomes mostly small losses and a few large gains | 3.6% to 5.9% | 4.3% to 5.0% | 3.5% to 3.9% |
| the volatility of the next day, with noise | | | 3.5% to 5.8% |
| the same, only its highest 5% | | | 2.8% to 4.6% |

The highest figures are for slow signals at a horizon of 5. A signal with a value on few days is hardly ever confirmed: a fifth of 24 values is too little to tell.

What it can confirm is modest too. Where a signal fires on 10% of days and the outcome then gains four daily volatilities 15% of the time and loses 0.3 the rest, the payoff claim was confirmed in 16%, 40%, 70% and 87% of 1,000 markets (500 for the last) with 252, 504, 1,008 and 1,512 bars held back. The order claim was confirmed in 14% to 28%, but for the wrong side: most of those outcomes are small losses. It was confirmed for the right side in under 1%.

A plain percentile range, as the rank correlation has, confirmed up to 13% on the held-back bars in such markets, and blocks of *h* bars up to 8% at a horizon of 20; hence the studentised range and the longer blocks.

## The short reply

`"short": true` asks `test_signal` for a short reply (`in_short` in `engine/payoff.py`). It has the same field names and four significant figures: the statistic the signal claims with its range, what it adds beyond the baseline with its range, how many periods share the sign, the high and low side with their difference, the claimed statistic for each later entry, and the three closest registered signals. The outcome and the baseline's name are left out. Every warning stays: `registration` with too few windows, `could_not_recompute`, `needs_fast_action`, `without_largest_contributor`, values that are not finite, and a range that is `null`. The trial log keeps the whole measurement either way, and so does a card registered from it. Sessions with [`reply_reports`](simulator.md#summaries-and-reports) have no `short`: every reply comes that way, and `read_report` opens the rest.

## Beyond something named

A test may name up to three things in `beyond`, to see what the signal says that they do not (`engine/tools/beyond.py`):

- the id of a registered signal this run may read, or `sig-0001:AAA` for one fund of a signal that ranks a group;
- the name of a series the run is offered, or of a number it made with `stock_group`;
- one second formula, sent as code. It passes the static check, the look-ahead test and the sandbox like the first. If it fails one, the call fails, and the message says that it was the formula of `beyond`. Numbers it returns beside its values are ignored.

The engine's baseline is always taken out with them. The figure is the one `study` gives for `beyond` in `explore`: the ranks of all of them are taken out of the ranks of the signal and of the outcome, on the bars where everything has a value. For a group, a fund's place in each ranking is taken out, as under [Groups of funds](#groups-of-funds), so only signals that rank a group and formulas with a column per fund can be named.

| Field of `beyond` | Definition |
|---|---|
| `taken_out` | What was taken out: `baseline`, the names, and `formula` for the second formula. The trial log and the card keep its text under `formula`. |
| `usable_bars`, `usable_sessions`, `independent_observations` | What the result rests on, as in the table of measurements. |
| `partial_rank_correlation`, `partial_rank_correlation_range_90` | What is left, with the range by the bootstrap of the baseline's. `null` when nothing is left. |
| `periods`, `periods_measured`, `periods_same_sign` | The same within each period, as in `stability`. |

It is one trial, however many things are named. Nothing is decided on it: whether the signal is a copy, how it is confirmed and everything else stay as they are without it.

## Groups of funds

The outcome `forward_group_return` (daily bars only) asks whether a signal puts several funds in the right order. It names 5 to 30 funds in `symbols` and a `horizon` *h*; their order in the list does not matter. `signal(data)` returns a DataFrame with one column per fund, and a fund's outcome is its `forward_return`. The code is in `engine/groups.py`.

- **Each day is measured apart.** On day *t* the funds that have both a value and an outcome are ranked by each, and the day's result is the rank correlation of the two orders. A day counts when at least 4 funds have both and neither side is the same for all of them. A fund that starts late, or has a gap, joins the ranking on the days it can.
- **The result is the mean over the days that count.** What moves all funds together changes no order, so it drops out.
- **A day is one observation**, however many funds are ranked. `usable_bars` counts days, and the registration floor counts windows of days that do not overlap.
- **A fund and its inverse cannot be in one group**, where `inverse_of` in `config/universe.yaml` names the pair. The engine knows of no pair that is not named there.
- **It claims an order and nothing else.** `"claim": "payoff"` is refused, and of the fields under [The fuller reply](#the-fuller-reply) it has only `delay` and `move_size`.
- **One test is one trial.** The look-ahead test compares every fund's values: one fund's value that changes on one day fails the test.

| Field | Definition |
|---|---|
| `rank_correlation` | The mean over the *N* days that count. |
| `rank_correlation_range_90` | Moving-block bootstrap over those days in time order. A drawn day brings all of its funds, so funds are never drawn apart. Block length *L* = max(2*h*, 10); starts, joining and seed as for one fund. Each resampled mean is then placed *w* times as far from the result, and the range is the 5th to the 95th percentile. *w* = √( 1 / (1 − (*h*² − 1) / (3*hL*)) × *N* / (*N* − *L*) ) × (1 + 0.93 / (*N* / *L* − 1)): about 1.03 at *h* = 1 and 1.24 at *h* = 20 with 500 days. Not given when *N* < 2*L*. |
| `funds` | For each fund, the days it was ranked on and its `contribution`: its term of each day's rank correlation, averaged over all the days that count. The contributions add up to `rank_correlation`. |
| `without_largest_contributor` | The fund that contributes most in the result's direction, and the result and range with the others ranked again without it. |
| `baseline` | On the funds and days where the signal, the outcome and both baselines exist, still with at least 4 funds: `usable_bars`, `signal_rank_correlation`, and for `trailing_return` (over *h* bars) and `trailing_volatility` (over 120 bars) the result and range of ranking the funds by it, and `rank_correlation_with_signal`, the mean daily rank correlation between it and the signal. |
| `baseline.partial_rank_correlation` and its range | What the signal adds. For each place in a baseline's daily ranking (tenths of the ranking, so every place has its own in a group of up to ten), the average rank of the signal and of the outcome there is taken out, for both baselines together and over all days; then the remainders of all funds and days are correlated at once. The range resamples whole days. `null` when nothing of the signal is left. |
| `stability` | The mean `rank_correlation` and `partial_rank_correlation` (removing both baselines within the period) for periods with at least 10 days that count, and how many share the overall sign. |
| `registered` | As for one fund, against registered group signals of the same store only (below). `compared` counts those that share enough funds. `shared_bars` counts the days on which both rank at least 3 of the shared funds. |
| `coverage` | Also the days with too few funds, the days with no order, and the mean number of funds on a day that counts. |

**Why the range is widened.** With *h* above 1 the outcomes of neighbouring days overlap, and a ranking that changes slowly then makes neighbouring results alike. Blocks cut that overlap at their ends and few of them fit, so the plain range is too narrow: at a horizon of 20 it confirmed 8 to 10% of slow meaningless rankings. The first part of *w* undoes the cut, the rest allows for the small number of blocks.

**Why 5 funds, and 4 on a day.** With a rank correlation of 0.05 in every fund, a common move behind 60% of their variance and a horizon of 1, the share of made-up markets where the ranking is confirmed is 64% with 3 funds, 86% with 4, 94% with 5, 98% with 6 and over 99% with 8. Five is the smallest group that still says something with one fund left out or missing. When the funds share nothing the gain is smaller: 64% with 5 and 76% with 6.

**Why the places are taken out and not a straight line.** When one fund is far riskier than the rest and the rest are alike, a straight line through the volatility ranking leaves part of that one fund behind, and a signal that only puts it first seems to add something. The 120 bars serve the same end: a 20-bar volatility orders the funds so roughly that a longer one adds to it.

**Too close to a registered signal.** Two group signals are compared when they share at least half of the smaller group: the mean, over days, of the rank correlation between their values across the shared funds (at least 3 on a day). Above `duplicate_threshold` in absolute value the new one is a duplicate. So the same formula with a fund added or dropped, or on part of a registered group, is the same signal at the same horizon: most of its evidence has been used already. On mostly other funds it is a new question with evidence of its own, and `rank_correlation` is `null`. A group signal is not compared with signals of one fund or one pair, since the two have no values in common to correlate.

**On made-up markets** (`uv run python -m tests.study_groups`; six funds, 1,512 bars for the finder and 504 held back):

- *Chance.* With nothing planted, 2.7 to 6.9% of 1,000 markets were confirmed in each of 27 cases, 4.8% overall: horizons of 1, 5 and 20; funds independent, sharing 80% of their variance, or also with one twice as volatile; values new every day, slow, or a past return.
- *One fund supplies everything.* The reply named it in 99.5% of 200 markets, and the range without it included zero in 90%.
- *The riskiest fund first in a rising market.* The ranking looked good in 65 to 99% of markets and seemed to add to the baselines in at most 6.5%.

**Read by strategies, `explore` and `chart` one fund at a time.** `state.signal("sig-0001:AAA")` and `data.signal("sig-0001:AAA")` give the values the signal has for fund `AAA`, one per bar. A strategy lists the signal itself (`"sig-0001"`) in `SIGNALS`. The rules are those of any signal: it must be confirmed, the strategy may hold the group's funds and their inverse funds, and the evaluator recomputes every fund's values. The strategy is measured from the first day on which at least 4 funds have a value and every fund it may hold has a price, so a fund of the group that starts late moves the start.

## The look-ahead test

Before a signal is measured, `test_signal` runs its code several times, each time in a fresh process (`engine/lookahead.py`):

- once on all the capped data, which gives the values that are measured;
- once more on all the capped data. Every bar, the last one included, must come out the same;
- once for each cut-off, on data that really ends at the cut-off bar. Every bar up to and including the cut-off must come out the same as in the first run.

Two values are the same when they are both NaN or agree to a relative tolerance of 1e-9. If any bar differs, the call is rejected with check `look_ahead`, and the message says only how many bars changed.

The cut-offs are spread over the whole history. One is drawn at random inside each of five bands of the share of bars kept (10-25%, 25-45%, 45-65%, 65-85% and 85-98%) and the second-to-last bar is always added. A band too narrow to hold a bar is skipped, so a very short history gets fewer runs, down to a single cut-off for two bars. The draw comes from a seed that is fresh for every call. The seed and the cut-offs are written to the trial log and never returned, so code cannot be written around them.

`register_signal` repeats the test on the trial's code before it writes anything, with a denser set from another fresh seed: one cut-off in each of sixteen equal bands between 5% and 99% of the bars, plus the second-to-last bar and the repeat of the full run. If it fails, the registration is rejected with check `look_ahead` and no signal card is written.

The two numbers of bands are `lookahead_bands` and `lookahead_bands_at_registration` in `config/research.yaml` (like every research setting, as the file stood when the run started: the run record holds them under `measured_with.settings`). With another number than five, the bands of `test_signal` divide 10% to 98% equally.

## Known limits of the checks

- **The look-ahead test is a screen, not a proof.** It catches systematic look-ahead with certainty: a value that depends on the next bar everywhere, a statistic of the whole sample, parameters fitted on a leading window. It is also certain to catch look-ahead over a stretch of bars that covers a whole band of cut-offs, since that band's cut-off must fall inside the stretch; give or take a bar, any stretch as long as two neighbouring bands together does (40% of the history in `test_signal`, about 12% at registration). Look-ahead confined to a shorter stretch (say bars 150 to 300 of 1,000 use the next bar) is caught only if a cut-off happens to fall inside that stretch, so by chance, and that holds even for a stretch wider than one band: two neighbouring cut-offs can lie almost two bands apart. The denser test at registration makes a hit much more likely, not certain. Closing this would take one run per bar. The bar-by-bar strategy simulation, in which a decision is never given a later bar, is the check that cannot be fooled this way.
- **Look-ahead before the first band is not seen.** Every cut-off keeps at least 10% of the bars (5% at registration), so a value in the first few percent of the history that uses bars from the same early part comes out the same in every run.
- **A cut-off by position is not detected.** The static check refuses dates and, in a disguised store, day numbers written into the code. It does not notice `np.arange(len(c)) > 800`, which names a fixed day by counting bars from the start. Such code passes the look-ahead test too, since it uses no later data. The measurement on bars the finder never saw and the holdout are what limit rules shaped around remembered periods this way.
- **Rules that come round every year are allowed on purpose.** The month, the weekday, the day of the month, the week or a date built for every year of the data (`pd.Timestamp(year, 6, 1)` with `year` read from the data) are accepted, because calendar effects are a legitimate subject. A particular date or year is refused (`engine/calendarcheck.py`): written out, put together from parts, passed through a name, a loop, a table or one of the code's own functions, or reached by counting from the first year in the data. The check follows values through the code, and code written to hide a date can still get past it, as with a cut-off by position. Like that one, it is hygiene, and the bars the finder never saw are the real test.
- **The static check is not the security boundary.** It is there to give a clear message early and to keep honest code honest. It can be worked around, and does not need to hold: what stops code from reading files, reaching the network or leaving its job folder is the kernel (Landlock, seccomp, the resource limits and the separate user), which `research check-runner` tests.
- **The size of the job's input files can be seen.** Submitted code cannot open or list the job's input folder: it reaches the data only through the `data` object. Landlock has no rule for asking a file's size and dates, though, so code that knows a file's name can still learn how large it is. That tells it nothing the `data` object does not: the files hold exactly the bars the job was given.

## The status of a registered signal

`register_signal` compares the new signal with the registered signals of the store, as `test_signal` does, and gives the card one of three statuses:

| Status | Meaning |
|---|---|
| `registered` | Compared with every registered signal the run may see, and not too close to any that predicts the same thing. |
| `duplicate` | Its rank correlation with a registered signal **that predicts the same thing** exceeds `duplicate_threshold` in absolute value. The same thing means the same kind of outcome, funds, horizon, window and entry; the claim plays no part. For a group: the same horizon and at least half of the same funds. `duplicate_of` names that signal. Later work is not compared with a duplicate, since the signal it duplicates is there to compare with. |
| `registered_unchecked` | Not too close to any signal it was compared with, but some registered signals could not be recomputed (their stored code no longer runs on this store), so nothing says it is new with respect to those. Their ids are in `not_compared_with`, on the card and in the reply. Later work is compared with it like with any registered signal. |

The same formula asked about another fund, or about another outcome, is another prediction and no duplicate. `most_similar`, on the card and in the reply, names the closest registered signal of all, whatever that one predicts, so near-copies can still be recognised as relatives. Where the only earlier card for an outcome was itself marked a duplicate (before this rule it could be a copy of a signal for another fund), the new signal is compared with that card too.

The reply is a receipt. It has what is new: the id and status, the closest signal, what was not compared, the trials behind it and how many bars are held back. The measurements are those of the test's own reply, so `card` only says where to read them again.

A duplicate's card and reply carry `not_compared_with` too, when it applies. The engine never stores `registered` for a signal whose comparison was incomplete.

## The unseen stretch

Every number on a signal card is measured on the data the signal was chosen on. A signal picked as the best of thousands of meaningless candidates therefore looks as good on its card as a real one. To give the card one number a search cannot inflate, a finder can be kept from the last part of the development data: `finder_unseen_bars` in `config/research.yaml` (504 in the template; 0, or no such line, turns it off).

- **The finder's data ends earlier.** A finder run's cap is the store's cap moved back by that many bars of the store's own calendar: day numbers in a disguised or noise store, the market-days calendar for the real store (a run does not start if they cannot be counted that way, or if fewer bars than that would be left to the finder). The run record keeps the finder's cap as `cap` and the store's as `unseen_through`. Every finder tool stops at the finder's cap. A developer run sees through the store's cap as before, and the evaluator's holdout is untouched.
- **The engine measures the signal there at registration.** Once the denser look-ahead test has passed, `register_signal` runs the signal's code on the store's data through `unseen_through` (built like the run's own working copy, kept beside it and deleted with it). This counts no trial.
- **Values must not change.** The values on the finder's own bars, computed on the longer history, must be the same as on the finder's data, by the comparison the look-ahead test and the evaluator use (both NaN, or equal to a relative tolerance of 1e-9). The held-back bars get the look-ahead test too: the code is run again on the longer history and on it cut short inside the held-back bars (one cut-off drawn in each of four equal bands of them, plus the second-to-last bar), and no value may change. If either check fails, the signal read later data: the registration is rejected with check `read_later_data`, no card is written, one trial is counted, and the trial log records which check failed and how many bars changed. The finder is told neither. These checks let code learn one bit about the later data per attempt, since it can make itself fail depending on that data; every such rejection is in the trial log for the owner to count.
- **The measurements.** The standard set above, on the bars after the finder's cap only, with signal values and outcomes from the longer history (so the last bars of the stretch have no outcome, as at any cap). The comparison with registered signals is not repeated there. The card gains `unseen`: `first_day`, `last_day`, `bars` and `measurements`. If the stretch cannot be measured for a reason that is not the signal's fault (the data cannot be read, the store was rebuilt since the run started or does not hold every held-back bar, the sandbox did not start), or the code stops with an error on the longer history, the signal is registered anyway with `unseen: {"unavailable": reason}`. Nothing gates on the result: a signal that fades there is still registered.
- **Who sees it.** The finder never does. `register_signal`'s reply says only that the signal is measured on a later stretch and how many bars it has, whether or not the measurement could be made, and the finder's `search_ledger` shows only that the measurements exist. A developer's `search_ledger` shows the whole `unseen` block on the card. A signal that fades or changes sign there was probably fitted to chance.

## Confirmation

In a store that holds bars back from finders (`finder_unseen_bars` above 0), every signal gets a status from the measurement above (`engine/confirmation.py`):

| Status | When |
|---|---|
| `confirmed` | The `unseen` block has measurements, and the 90% range of its result (`unseen.judged.range_90`, below) lies wholly on the same side of zero as the `rank_correlation` on the finder's bars (strictly: a range that touches zero is not wholly on one side). |
| | For a signal whose outcome claims a **payoff** the same three rules read `high_low.mean_difference` in place of the rank correlation, and nothing else. |
| | For a signal of **volatility or volume** they read `baseline.partial_rank_correlation`: what it says beyond the engine's baseline, on both stretches (`unseen.judged.finder_result` is the finder's). |
| `unconfirmed`, reason `range includes zero` | The range on the held-back bars includes zero. |
| `unconfirmed`, reason `range includes zero once discounted for the years its web source had seen` | The range lies on the right side, but no longer once it is moved towards zero by the `d` standard errors of `unseen.discount`. Only a signal whose idea came from a web page has that ([web-access.md](web-access.md#the-discount)). |
| `unconfirmed`, reason `opposite sign` | The range lies wholly on the other side of zero. |
| `unconfirmed`, reason `measurement unavailable` | The block is `{"unavailable": ...}`, either stretch was too short for a range, the finder's result is null or zero, or (where bars are held back) the card was registered in a run that held nothing back and has no `unseen` block. |

### The rule

The range that decides is that of the rule in force (`engine/heldback.py`): rule 2 for returns, rule 3 for volatility and volume. It is in the block `judged` beside the measurements: `rule`, `statistic`, `result` (the ordinary statistic on the held-back bars, as measured), `lean`, `result_less_lean`, `range_90` and `block_length`. The first rule read `rank_correlation_range_90` or `high_low.mean_difference_range_90`. Those fields are still there and mean what they did. A card without the block is still judged by them.

A signal that ranks a [group of funds](#groups-of-funds) has no `judged` block: its funds are compared within a day, so nothing leans, and the range it is measured with decides, as before.

**What was wrong.** A correlation sets each value against the averages of the stretch it is measured on, and those hold later bars. A signal made from a fund's own past prices is then low where prices rise afterwards, whatever the prices do. Over a few years any random path therefore looks as if it returned to its average, on the finder's bars and on the held-back bars alike, and the first rule took that for confirmation. Its range was also too narrow for slow signals at long horizons.

**Return outcomes (rule 2).** The held-back values are placed among the finder's bars, all known beforehand. Each held-back bar with a value and an outcome gives the product of two parts:

| Claim | The signal's part, *x* | The outcome's part, *y* | Scale |
|---|---|---|---|
| `order` | the share of the finder's usable bars with a lower signal value (ties count half), less ½ | the same share for the outcome, less ½ | √(mean *x*² × mean *y*²) |
| `payoff` | 1 / *s*high at or above the finder's high side, minus 1 / *s*low at or below its low side, where *s* is the side's share of the finder's bars; 0 between | the outcome less the finder's mean outcome | half the mean of \|*x*\| |

The mean product divided by the scale is `result_less_lean`, and `lean` is `result` less it. The mean product is zero on average when the signal says nothing about what follows, however slow the signal is and whatever it is made from. So nothing has to be estimated and taken off.

**The range** is the result ∓ 1.645 standard errors. With *N* units from the first usable held-back bar to the last (bars, or sessions on five-minute bars) and blocks of *L* units, the variance of the sum is *N* / *L* times the mean square of all sums over *L* units in a row, divided by 1 − (*h*² − 1) / (3 *h* *L*), because a block cuts the overlapping windows at its ends. *L* is max(2*h*, 10). The squares are taken about zero and not about the result, which widens the range when there are few blocks as Student's *t* would. The finder's mean outcome is an estimate too: its variance, times the square of mean *x*, is added. No random numbers are drawn. There is no range when either stretch is shorter than 2 *L*, or when the ordinary statistic is not defined.

**How often chance confirms.** From `uv run python -m tests.study_confirmation`, on made-up markets with nothing planted, whose random numbers were not used while the rule was chosen (`--seed 20261223`). Volatility comes in clusters and moves have fat tails. The finder has 2,400 bars and 754 are held back. Each cell is the percentage confirmed at horizons 1 / 5 / 10 / 20: 2,000 markets for rule 2, and 400 for the first rule, which is slow and was given 200 resamples (the engine takes 1,000).

| Signal | order | order, first rule | payoff | payoff, first rule |
|---|---|---|---|---|
| new every day | 4.8 / 2.9 / 2.8 / 2.8 | 4.5 / 6.0 / 4.5 / 7.0 | 4.7 / 3.4 / 3.4 / 3.1 | 4.8 / 3.8 / 4.2 / 3.8 |
| slow, unrelated (0.98) | 4.5 / 5.0 / 4.6 / 4.1 | 5.5 / 7.0 / 8.0 / 8.2 | 5.1 / 5.2 / 4.6 / 3.9 | 5.8 / 4.8 / 5.0 / 5.0 |
| very slow, unrelated (0.995) | 4.2 / 4.6 / 4.2 / 4.2 | 5.0 / 6.8 / 8.8 / 9.8 | 4.9 / 4.5 / 4.2 / 3.8 | 5.2 / 8.0 / 6.5 / 5.0 |
| own 5-day return | 5.4 / 5.1 / 4.0 / 3.6 | 7.0 / 7.0 / 10.0 / 9.0 | 4.5 / 3.8 / 4.2 / 4.7 | 4.8 / 4.5 / 6.2 / 7.5 |
| own 20-day return | 5.7 / 5.1 / 5.4 / 4.3 | 7.0 / 8.2 / 10.5 / 11.2 | 4.8 / 4.7 / 4.3 / 3.2 | 4.0 / 7.2 / 7.8 / 6.5 |
| distance from own 100-day average | 5.9 / 5.8 / 6.3 / 6.3 | 11.0 / 13.8 / 16.0 / 17.0 | 5.0 / 6.0 / 5.8 / 5.9 | 7.5 / 7.8 / 6.8 / 8.0 |
| distance from own 200-day average | 6.1 / 5.7 / 5.8 / 6.2 | 17.2 / 17.8 / 22.0 / 24.8 | 6.9 / 7.2 / 7.0 / 6.3 | 9.0 / 12.0 / 12.8 / 10.2 |
| a pair's gap from its 60-day average | 6.6 / 5.9 / 5.6 / 5.2 | 14.0 / 11.8 / 13.0 / 14.5 | 6.0 / 5.7 / 6.1 / 5.7 | 5.8 / 8.8 / 9.2 / 9.5 |
| a flag on 5% of days | 5.3 / 3.7 / 3.8 / 2.6 | 7.2 / 5.5 / 5.0 / 5.2 | 5.0 / 3.9 / 3.4 / 2.3 | 4.0 / 3.0 / 3.8 / 3.5 |
| a state in spells of 120 days | 4.9 / 4.8 / 4.7 / 4.0 | 7.8 / 8.2 / 9.8 / 10.5 | 5.1 / 4.8 / 4.5 / 4.3 | 4.5 / 7.5 / 6.8 / 4.5 |
| mean, highest | 4.8, 6.6 | 10.1, 24.8 | 4.8, 7.2 | 6.4, 12.8 |

- *By direction.* The highest share with a negative result was 5.1% for order and 5.5% for payoff (23.0% and 12.8% by the first rule), and with a positive one 3.0% and 2.6%. For signals made from a fund's own prices most chance confirmations are still negative, because the finder's own result, which gives the side, is an ordinary one and is mostly negative there. What has gone is the lean on the held-back bars.
- *Shorter stretches*, order: 4.6% on average and 5.9% at most with 1,512 and 504 bars, 4.5% and 7.1% with 1,000 and 252 (one direction reached 5.6%), 4.6% and 6.1% with 900 and 600.
- *Signals that are new every day, or fire on few days*, are confirmed by chance less often than 5% at long horizons (2 to 4%): the blocks are long enough for slow signals and more than those need.

**Horizons of 40 and 60 days.** Ten years hold only about 33 to 40 separate windows of 60 days, and three unseen years 12. From `uv run python -m tests.study_confirmation looks --horizons 20 40 60 --seed 20270101`, the same with `--claim payoff` and for `looks-activity --drift 0.5`, and `uv run python -m tests.study_groups looks --horizons 20 40 60 --first 1000`, all with nothing planted: how often the finder's own 90% range lies on one side of zero, how often the signal is confirmed on the unseen bars, and how often both. 2,560 to 3,600 tests for each horizon, with 2,400 and 754 bars (groups 1,512 and 504). Each cell is for 20 / 40 / 60 days.

| Signals of | looks strong to the finder | confirmed | both |
|---|---|---|---|
| one fund or a pair, order | 17.3 / 16.7 / 16.3% | 4.6 / 3.8 / 2.6% | 0.9 / 0.9 / 0.8% |
| the same, payoff | 11.2 / 10.8 / 10.8% | 4.0 / 3.5 / 2.9% | 0.5 / 0.5 / 0.5% |
| volatility and volume, beyond the baseline | 19.5 / 18.8 / 18.5% | 4.1 / 2.8 / 2.2% | 0.8 / 0.6 / 0.3% |
| a group of funds | 9.9 / 9.8 / 10.1% | 5.8 / 5.6 / 6.6% | 0.8 / 0.4 / 0.4% |

So chance makes a long horizon look strong no more often than 20 days, and no rule was changed for it. With 2,010 and 504 bars (`chance --horizons 20 40 60 --finder 2010 --held 504 --seed 20270102`, 300 markets) 4.1 / 2.5 / 2.6% were confirmed by order and 4.2 / 2.8 / 3.2% by payoff. What long horizons lack is the power to show a real effect: with 754 unseen bars, `smallest_effect` names a rank correlation of about 0.41 at 20 days, 0.59 at 40 and 0.73 at 60. With 504 bars there are 8 windows of 60 days, too few for it to name any.

**What it can confirm**, in 1,000 markets each:

| Planted | rule 2 | first rule |
|---|---|---|
| a drift that follows the distance from the 100-day average, order | 44.3 / 39.5 / 34.4 / 25.2 | 19.5 / 22.6 / 25.6 / 21.7 |
| a drift against that distance, order | 28.9 / 24.9 / 26.4 / 25.8 | 53.7 / 51.0 / 51.5 / 53.2 |
| the same following drift, payoff | 28.6 / 29.7 / 26.5 / 19.9 | 11.0 / 15.4 / 13.0 / 7.9 |
| the same opposing drift, payoff | 19.9 / 21.5 / 23.3 / 23.6 | 29.0 / 36.9 / 33.3 / 31.9 |
| a slow signal (0.98) unrelated to price, 0.15 of a day's move, order | 96.3 / 93.4 / 89.6 / 81.8 | 95.7 / 92.7 / 92.2 / 87.3 |
| a flag on 10% of days before rare large gains, payoff | 47.2 / 18.6 / 11.8 / 6.9 | 45.8 / 22.3 / 14.2 / 8.4 |

The first rule favoured the opposing drift over the following one by more than two to one. The rest of the difference at a horizon of 1 is in the markets: an opposing drift brings the price back to its average and so stays smaller itself.

**Five-minute bars.** The same rule serves, with sessions as the unit. With 1,000 sessions for the finder and 500 held back, and nothing planted (`sessions`, 2,000 markets, order claims), 4.5% were confirmed by chance on average and 5.7% at most, and at most 4.2% in one direction:

| Signal | 12 bars | 78 bars | to close | overnight |
|---|---|---|---|---|
| new every bar | 4.5 | 4.8 | 5.6 | 4.5 |
| new every session | 4.4 | 4.0 | 4.9 | 4.8 |
| slow over sessions (0.98) | 4.2 | 4.2 | 4.6 | 3.6 |
| own return over a session | 4.0 | 3.9 | 4.5 | 4.7 |
| distance from own 5-session average | 3.9 | 4.1 | 4.0 | 3.9 |
| distance from own 20-session average | 5.7 | 5.2 | 5.2 | 4.3 |
| distance from own 60-session average | 5.2 | 4.9 | 4.7 | 4.7 |

The first rule confirmed 6.8% on average and 11.0% at most (200 markets, so each case is uncertain by some 3 points). The excess is where it is on daily bars: 8.0 to 11.0% for the distance from the 60-session average, mostly negative, against 4.5 to 9.0% for signals new every bar or every session. **Payoff claims from the hand-placed entry were not measured** on five-minute bars, by either rule. They are judged by the rule above all the same.

From the very next open (`sessions --entry next_open`), order claims, 600 markets, so each case is uncertain by about 1.5 points: 5.0% on average and 7.0% at most, and at most 5.8% in one direction.

| Signal | 1 bar | 12 bars | to close |
|---|---|---|---|
| new every bar | 5.2 | 5.0 | 5.7 |
| new every session | 6.3 | 6.0 | 5.2 |
| slow over sessions (0.98) | 3.7 | 2.7 | 5.5 |
| own return over a session | 4.0 | 4.0 | 4.3 |
| distance from own 5-session average | 5.8 | 3.5 | 4.5 |
| distance from own 20-session average | 5.8 | 5.8 | 6.5 |
| distance from own 60-session average | 4.7 | 7.0 | 4.8 |

Payoff claims from there, 300 markets: 4.5% on average and 6.0% at most.

### Volatility and volume: what a signal adds

Volatility and volume mostly go on as they were. A signal that only restates the recent past therefore has a large rank correlation with them, and rule 2, which read that figure, confirmed most such signals. **Rule 3** judges `forward_volatility`, `forward_downside_volatility` and `forward_volume` on what a signal says beyond the engine's [baseline](#the-yardstick-for-volatility-and-volume), and in the direction the finder's own partial result had.

`judged` then holds `statistic` (`baseline.partial_rank_correlation`), `finder_result` and `result` (that figure on the finder's bars and on the held-back bars, as measured), `result_less_lean`, `lean` (the difference) and `range_90`.

**Why the partial result has to be corrected.** The baseline is one mixture of a few averages of the past. Any other average still adds a little to it, on the finder's bars and on the held-back bars alike, so a range around the measured figure confirmed up to a third of such signals. And a rank within the held-back stretch knows what the rest of the stretch was like, which gives signals made from the fund's own price the lean described above. `result_less_lean` is the same figure with both taken out:

1. The outcome is divided by the baseline, which takes its level out, and placed among the finder's bars as for returns. The signal is placed among the finder's values.
2. The recent past is described by averages of the outcome's own past, each as the log of its ratio to the baseline: exponential averages over 2, 5, 10, 20, 40 and 100 bars and the average of all bars so far. The baseline's own place, its square and its cube are added.
3. The signal's and the outcome's parts are regressed on these, over the finder's bars only. The correlation is that of what the two fits leave on the held-back bars.

On five-minute bars the day has a shape, and the past says more at some times of day than at others. So there:

- The outcome is placed among the finder's at the same time of day. The signal and each part of the past are taken less their average on the finder's bars at that time of day. A signal that only says what time it is has nothing left.
- The past is described by exponential averages over 2, 4, 8 and so on up to 2,048 bars, the average of all bars and of today so far, the roots of averages of squares over 10, 30, 78 and 390 bars, and the usual outcome at that time of day.
- Each part of the past is also added times the time of day and times its square.

**The range** is made as for returns, from runs of *L* units about zero, with *L* at least *N* / 8. The finder's bars give the fits, so the variance of the fit is added: what each finder's bar contributes to the sum through the coefficients, in runs of *L* units too. A signal that is the baseline on another scale has nothing left, and counts as unconfirmed.

**How often chance confirms.** From `uv run python -m tests.study_confirmation activity --drift 0.5`: made-up markets whose volatility and volume move at one or two speeds and also drift over years, with 2,400 bars for the finder and 754 held back. 200 markets whose random numbers were not used while the rule was chosen (`--seed 20261228`), so each figure is uncertain by about 1.5 points. Each cell is the percentage confirmed at horizons 1 / 5 / 20, by rule 3 and by rule 2 on the plain result. Signals that only restate the past come first.

| Signal | volatility | downside volatility | volume | rule 2: volatility | rule 2: downside volatility | rule 2: volume |
|---|---|---|---|---|---|---|
| mean of 1 | 4 / 4 / 4 | 8 / 6 / 4 | 6 / 4 / 4 | 91 / 95 / 94 | 30 / 88 / 87 | 100 / 100 / 100 |
| mean of 5 | 4 / 6 / 4 | 2 / 6 / 4 | 4 / 4 / 4 | 98 / 98 / 91 | 53 / 88 / 84 | 100 / 100 / 100 |
| mean of 20 | 2 / 4 / 4 | 6 / 2 / 1 | 7 / 6 / 4 | 96 / 94 / 84 | 52 / 86 / 76 | 100 / 100 / 97 |
| mean of 60 | 6 / 2 / 4 | 3 / 4 / 4 | 7 / 6 / 4 | 89 / 83 / 68 | 36 / 69 / 59 | 98 / 96 / 78 |
| mean of 250 | 4 / 4 / 4 | 2 / 2 / 4 | 4 / 4 / 2 | 32 / 32 / 25 | 16 / 27 / 23 | 38 / 34 / 26 |
| smooth 20 | 3 / 4 / 4 | 4 / 4 / 4 | 7 / 9 / 6 | 100 / 98 / 90 | 56 / 91 / 81 | 100 / 100 / 98 |
| root of 20 | 5 / 3 / 6 | 8 / 2 / 2 | 6 / 6 / 5 | 96 / 94 / 83 | 52 / 82 / 74 | 100 / 99 / 98 |
| mean of 20 over mean of 250 | 5 / 4 / 4 | 3 / 3 / 4 | 5 / 3 / 4 | 84 / 78 / 61 | 40 / 66 / 62 | 95 / 90 / 78 |
| the baseline, with noise | 2 / 5 / 5 | 6 / 6 / 4 | 4 / 4 / 4 | 96 / 96 / 88 | 48 / 90 / 78 | 100 / 100 / 100 |
| new every day | 8 / 4 / 4 | 4 / 2 / 2 | 3 / 4 / 3 | 8 / 4 / 4 | 6 / 2 / 2 | 2 / 4 / 5 |
| slow, unrelated (0.98) | 4 / 5 / 4 | 2 / 2 / 4 | 4 / 4 / 4 | 7 / 8 / 6 | 4 / 5 / 5 | 8 / 8 / 10 |
| very slow, unrelated (0.995) | 4 / 6 / 4 | 5 / 4 / 6 | 4 / 5 / 4 | 15 / 12 / 10 | 8 / 12 / 11 | 11 / 11 / 10 |
| a flag on 5% of days | 4 / 6 / 5 | 2 / 5 / 4 | 4 / 4 / 4 | 6 / 5 / 7 | 3 / 6 / 6 | 6 / 6 / 5 |
| a state in spells of 120 days | 2 / 2 / 3 | 2 / 2 / 4 | 4 / 3 / 2 | 11 / 11 / 10 | 6 / 11 / 10 | 13 / 12 / 11 |
| own 20-day return | 3 / 3 / 4 | 4 / 2 / 4 | 3 / 4 / 4 | 6 / 2 / 3 | 4 / 6 / 4 | 6 / 4 / 5 |
| distance from own 200-day average | 2 / 4 / 2 | 4 / 2 / 4 | 4 / 5 / 4 | 8 / 7 / 9 | 12 / 9 / 8 | 13 / 12 / 12 |
| a value without effect | 2 / 6 / 4 | 2 / 4 / 3 | 6 / 6 / 3 | 8 / 6 / 5 | 2 / 4 / 4 | 6 / 3 / 5 |

- *Overall.* Signals that restate the past are confirmed 4.4% of the time on average and 9.0% at most, against 78% and 100% by rule 2. Signals that know nothing: 3.8% and 8.0%, against 7.2% and 15.0%.
- *By direction*, no case had more than 7.5% on one side.
- *Without the drift* (80 markets, so each figure is uncertain by about 2.4 points): 3.3% on average for signals that restate the past, 4.7% for those that know nothing, 11.2% at most.
- *With 1,000 and 252 bars* (80 markets): 3.4% and 3.1% on average, 10.0% at most.

**What it can confirm.** A value that moves the next bar's log volatility and log volume by a given amount for each standard deviation of itself (`--planted`), 120 markets each (`--drift 0.5 --seed 20261228`), confirmed at horizons 1 / 5 / 20, with the average partial result on the held-back bars:

| Planted | volatility | downside volatility | volume | average partial result, volatility | volume |
|---|---|---|---|---|---|
| a little, 0.05 | 12 / 8 / 6 | 1 / 6 / 3 | 23 / 10 / 3 | 0.03 / 0.05 / 0.04 | 0.05 / 0.06 / 0.02 |
| some, 0.10 | 27 / 20 / 8 | 3 / 13 / 3 | 47 / 21 / 6 | 0.06 / 0.09 / 0.06 | 0.10 / 0.10 / 0.02 |
| much, 0.25 | 87 / 60 / 13 | 13 / 38 / 9 | 96 / 62 / 4 | 0.15 / 0.21 / 0.11 | 0.23 / 0.21 / 0.04 |

The value lasts about ten bars (0.9), so little of it is left over 20 bars, and part of what it says is in the recent past by then. Rule 2 confirmed more of these at long horizons (44% for volume at 20 bars with 0.25), but it also confirmed most signals that say nothing new there. The blocks are long because levels wander, which costs power: an effect of the size that `smallest_effect` names is confirmed about half the time at horizons 1 and 5, against four times in five for returns.

**Five-minute bars.** From `uv run python -m tests.study_confirmation activity-sessions --finder 300 --held 120 --drift 0.3`, sessions: volatility that is higher near the open and the close, a night's move six times a bar's, and a level that moves within the day, over days and over years. 60 markets whose random numbers were not used while the rule was chosen (`--seed 20261228`), so each figure is uncertain by about 3 points. Confirmed for the next 12 bars / to the close / overnight, by rule 3 and by rule 2 on the plain result. Signals that only restate the past come first.

| Signal | volatility | volume (12 bars / to the close) | volatility, rule 2 | volume, rule 2 |
|---|---|---|---|---|
| mean of 3 bars | 3 / 5 / 7 | 3 / 5 | 100 / 100 / 88 | 100 / 100 |
| mean of 12, the day's shape left in | 3 / 7 / 2 | 2 / 7 | 100 / 100 / 87 | 100 / 100 |
| mean of 12, the day's shape taken out | 2 / 3 / 5 | 3 / 5 | 100 / 100 / 85 | 100 / 100 |
| mean of 26 | 7 / 3 / 5 | 2 / 12 | 100 / 100 / 83 | 100 / 100 |
| mean of 78 | 7 / 5 / 3 | 3 / 7 | 100 / 98 / 77 | 100 / 100 |
| mean of 390 | 2 / 3 / 3 | 2 / 2 | 100 / 85 / 70 | 100 / 100 |
| mean of 1,950 | 2 / 5 / 2 | 0 / 5 | 100 / 30 / 42 | 100 / 98 |
| smooth 78 | 7 / 3 / 5 | 3 / 8 | 100 / 100 / 80 | 100 / 100 |
| root of 78 | 0 / 2 / 5 | 5 / 7 | 100 / 93 / 70 | 100 / 100 |
| mean of 78 over mean of 1,950 | 5 / 5 / 8 | 5 / 7 | 92 / 92 / 37 | 95 / 93 |
| the time of day | 0 / 0 / 0 | 0 / 0 | 100 / 100 / 0 | 100 / 100 |
| new every bar | 7 / 5 / 3 | 3 / 5 | 3 / 8 / 2 | 7 / 7 |
| new every session | 8 / 5 / 2 | 8 / 3 | 3 / 2 / 0 | 5 / 8 |
| slow over sessions (0.98) | 2 / 5 / 5 | 5 / 5 | 13 / 10 / 5 | 12 / 13 |
| own return over a session | 3 / 3 / 3 | 7 / 0 | 3 / 8 / 5 | 3 / 7 |
| distance from own 20-session average | 2 / 5 / 0 | 3 / 7 | 13 / 12 / 7 | 13 / 13 |
| a value without effect | 3 / 2 / 5 | 7 / 3 | 3 / 3 / 5 | 2 / 3 |

- *Overall.* Signals that restate the past are confirmed 4.3% of the time on average and 11.7% at most, against 92% and 100% by rule 2. Signals that know nothing, without the time of day: 4.2% and 8.3%, against 6.7% and 13.3%. By direction, no case had more than 10.0% on one side.
- *With 150 and 60 sessions and no drift* (40 markets): 3.2% on average, 10.0% at most.
- *What it can confirm*, 40 markets each: a value that lasts about ten bars and raises the next bar's log volatility and volume by 0.10 for each standard deviation is confirmed over the next 12 bars 92% of the time for volatility and 52% for volume, by 0.25 100% and 98%. Its average partial result with 0.10 is 0.09 and 0.06, and `smallest_effect` names about 0.09 for a window of 12 bars here. To the close it is confirmed for volatility 10% and 28% of the time and overnight no more often than chance: it is long gone by then. For volume to the close, 12% and 15% are confirmed with the sign reversed, which is no error: of two stretches with the same recent volume, the one that owes it to a passing cause has less to come.
- *Why the past is taken times the time of day.* With one weight for the whole day, a mean of the last few bars was confirmed up to one time in four.

### Re-checking earlier signals

A card keeps the status it was registered with. `uv run research recheck-signals --store STORE` judges the signals of a store that were registered under an earlier rule (`engine/recheck.py`). It runs each card's stored code once, in the sandbox, on the bars the card was measured on and nothing later, and lists what would change: the status before and after and the figures behind it, for volatility and volume both the plain result and the one beyond the baseline. That run writes nothing. With `--record` it adds the outcome beside the card, in `signals/<id>/rechecks.jsonl`, with its date and the rule's number. From then on that decides. The card itself is never rewritten.

- **It reproduces first.** The number of usable bars, the result and its range on the held-back bars, and the result on the finder's bars, must come out as the card records them (to a relative tolerance of 1e-9). A signal that does not is reported and left alone. That happens when the store was rebuilt with other prices.
- **Every card is measured as its own run was**: through that run's cap and `unseen_through`, with its settings. So cards from earlier and later cut-offs, duplicates, payoff claims and five-minute signals are all judged, each on its own stretch.
- **A volatility or volume card is judged against today's baseline**, also one that was measured against the first, which was easy to add to. The card's own figures stay as they are.
- **Left alone, with the reason:** a signal that ranks a group of funds, whose rule has not changed; a card with no held-back measurement, one whose measurement is unavailable, one judged by the rule in force for what it predicts already, one whose run record is missing, and one whose bars the store no longer holds.
- **Nothing else changes.** No trial is counted, and no run, strategy or evaluation is touched. An evaluation made after a recorded re-check goes by it.
- **Both statuses are shown** where they differ: on the finder's handoff page, as "unconfirmed (range includes zero) since the re-check of 2030-01-02; confirmed at registration". A developer sees the status in force, and the re-checks under `unseen.rechecks`. A finder sees none of it.

### What follows from the status

- **Recorded at registration.** `register_signal` writes the status to the card as `confirmation` (`{"status", "reason"}`). A card registered before this existed gets it from the same function and its stored `unseen` block, so no card is rewritten. The engine always derives it again when it decides, from the card and its latest re-check.
- **What it decides.** A strategy may read confirmed signals only, unless the instance also [lets them be chosen by strength](ranking.md#choosing-signals-by-strength). `check_constraints`, `run_research_backtest` and `submit_strategy` refuse a strategy that declares an unconfirmed signal in `SIGNALS`, with check `signals` and a message naming it, before any code runs (so the call counts no trial); the evaluation rejects it with the failure category `unconfirmed_signal` before any gate runs. `explore` and `chart` may still read any registered signal.
- **A measurement after the run's cap is not looked at.** If a card's held-back measurement ends after a developer run's cap (or, in the evaluation, after the strategy's seen-through day), as can happen when a store is cut back, the signal counts as unconfirmed there with the reason `its held-back measurement lies after this run's cap`, whatever the measurement showed. The tools refuse it with that reason only, so neither the decision nor the message tells the run anything about bars after its cap. The same holds for a card whose own last day lies after the cap, also when its held-back measurement is missing or unavailable.
- **In a store that holds nothing back** there is no confirmation, and every registered signal can be used, as before. Which applies is read from the research settings in force: a developer run's own, and the instance's when a strategy is evaluated.
- **Who sees it.** A developer sees each signal's status in `search_ledger`, in the list and on the card, with the reason on the card and in a shorter list; the evaluator sees them in `read_submission`. Neither is shown a number it is not shown otherwise: the evaluator gets the status and the reason's fixed phrase only. A finder sees none of it, through any tool: its `search_ledger` has no status and refuses a filter by it like any unknown field, and it is not shown, or told the number of, strategies or declines seen through a later date than its cap, since which signals were built on or declined would say which were confirmed. Its `explore` and `chart` read a confirmed and an unconfirmed signal alike.
- **Confirmation is a filter, not evidence.** Of signals with nothing behind them, about one in twenty is confirmed by chance: 4.8% on the made-up markets above. By the first rule it was 10% of order claims and 6% of payoff claims on daily bars, and 7% of order claims on five-minute bars. The owner's handoff page for a finder run gives, for the store, how many signals were measured on held-back bars, how many were confirmed, and how many chance alone would give (5% of those judged by the present rule, and the daily shares, 10% and 6%, of those judged by the first); a signal with no usable measurement there is counted apart, as unconfirmed, and not among the measured. It offers developer commands only for the signals a strategy may read, by the same rules as the developer's tools, including the test against the store's cap (as the ledger last recorded it, from the latest run on the store: the page reads no data).

## Five-minute bars

A finder run on the five-minute track (`research run start --store intraday`, `engine/intraday.py`) uses the same tools and the same measurements, with these differences.

**The bars.** One row per scheduled slot of the regular session (09:30 to 16:00 New York time, 13:00 on an early close) of every exchange session in the run's span. A slot in which a fund did not trade is a row of NaN: nothing is filled forward, so a thinly traded fund simply has fewer usable bars (`list_universe` gives each fund's `share_of_scheduled_bars`). A bar is labelled by its end, the moment its values are known; `data.clock()` gives its start, its session, `bars_since_open` (1 for the first bar) and `bars_to_close` (0 for the last). Splits and dividends are applied by the rule above, bar by bar, on the first bar observed on or after their day.

**Outcomes.** Each kind is measured over a `window`; *h* is in five-minute bars, from 1 to 78. *L* is the last bar of bar *t*'s session, `r[u] = ln(close[u] / close[u-1])`.

| Kind | `window: "bars"` (with `horizon` *h*) | `window: "to_close"` | `window: "overnight"` |
|---|---|---|---|
| `forward_return`, with one bar to place an order | `open[t+2+h] / open[t+2] - 1`, *h* at least 2 | `open[L] / open[t+2] - 1`; none at a session's last 4 bars | `open[L+1] / open[L] - 1`; none at a session's last 2 bars |
| `forward_relative_return` | the same for `symbol` minus the same for `symbol_b` | the same | the same |
| `forward_volatility` | √(`r[t+1]`² + … + `r[t+h]`²), not annualised | √(`r[t+1]`² + … + `r[L]`²) | \|ln(`open[L+1] / close[L]`)\| |
| `forward_downside_volatility` | that of `forward_volatility` with `min(r, 0)` in place of `r`; 0 when no bar falls | the same | \|`min(ln(open[L+1] / close[L]), 0)`\| |
| `forward_volume` | mean volume of *t+1* .. *t+h* | mean volume of *t+1* .. *L* | none: no regular volume trades overnight |

- **A return runs between two prices an order can get.** An order decided at the end of bar *t* is placed by hand for `intraday.placement_bars` bars (default 1) and fills at the open of the bar after: decided at 10:00, filled at 10:05. One still being placed at the close fills at the next session's first open. The exit is decided at the earliest at the end of the bar in which the entry filled, which is why a return needs *h* of at least `placement_bars` + 1. An exit that would fall in the first `placement_bars` bars of a session, where no order can fill, is taken at that session's first open. The last fill of a session is the open of its last bar. A bar from which the window cannot be entered has no outcome. The simulator uses the same rule from the same place, `engine/sandbox/fills.py`; fills outside the regular session, if they are added, belong there.
- **A quicker entry can be asked for.** `"entry": "next_open"` in a return outcome starts it at `open[t+1]`, as if placing the order took no time: `open[t+1+h] / open[t+1] - 1` with *h* at least 1, `open[L] / open[t+1] - 1`, or the overnight return, which one more bar can then get. `"by_hand"` is the default and may be left out. This makes a move measurable that is over before an order placed by hand could fill. The entry is part of what is predicted: it stands in `outcome_key`, the held-back measurement uses it, a test with the other entry is another trial, and a signal registered under both is two predictions, each with its own check. Daily returns always start at the next open and take no `entry`.
- Volatility and volume start right after bar *t*. They forecast what happens, for sizing or for standing aside, and nothing has to be bought at their first bar.
- Positions count scheduled bars, so "*h* bars later" means the same for every fund. A `bars` window that reaches the close carries on at the next session's first bar, over a weekend or a holiday if need be, because positions may be held overnight. The overnight return includes a dividend going ex that morning.
- A window has no outcome when its entry or exit price is missing (for the returns) or any return or volume inside it is missing (for volatility and volume), or when it runs past the last bar of the data (the finder's cap, or the end of the signal-test block when the signal is measured there), has no outcome.
- `close[L]`, which volatility reads, is the last five-minute bar's close: the last trade before the closing auction. It usually differs by a few cents from the official close in the daily bars, which a market-on-close order would get. The five-minute close is used so that the outcome, the signal and the bars a strategy will trade on come from one series and one supplier, and because the official close is published only after the session; the official close's auction print sits in the 16:00 bar with after-hours trades and cannot be separated from them.
- **Baseline** for returns (for volatility and volume see [the yardstick](#the-yardstick-for-volatility-and-volume)): the same outcome at the same time of day (the same `bars_since_open`), averaged over the previous 20 sessions that have that slot, using only windows that had ended by bar *t*, and only when at least 10 of them have an outcome. An effect that is the same every day at that time, such as the volume of the opening bars, is in the baseline, and the partial rank correlation shows what a signal adds beyond it.
- To forecast at one time of day only, return NaN at every other bar: only bars where the signal and the outcome are both finite are measured.

**Measurements.** The 78 bars of a session move together, so whole sessions are the unit wherever independence matters:

| Field | On five-minute bars |
|---|---|
| `usable_sessions` | Sessions with at least one usable bar. |
| `independent_observations` | An upper bound: the number of outcome windows that share no session, taken in time order (the first usable bar, then the first usable bar in a session after the last session its window reads, and so on). Never counted from bars. |
| `rank_correlation_range_90` (and the baseline's and partial's) | The moving-block bootstrap above, over the usable sessions in time order instead of bars: *L* = max(10, the longest outcome window in sessions) sessions, ceil(*S* / *L*) block starts from 0 .. *S* − *L* for *S* usable sessions, the first *S* sessions kept, and every usable bar of a drawn session brought along (twice if it is drawn twice). The bars drawn are ranked again for each resample (and residualised on the baseline's ranks for `baseline.partial_rank_correlation_range_90`). Not given with fewer than 2 *L* usable sessions. `bootstrap.block_unit` is `sessions`. |
| `stability.periods` | By calendar year, with each year's `usable_sessions`; a year with fewer than 10 usable sessions gets no `rank_correlation`, and one with fewer than 10 common usable sessions gets no `partial_rank_correlation`. |

The fuller reply uses sessions in the same way: the range of `mean_difference` resamples blocks of whole sessions, *L* = max(10, twice the longest outcome window in sessions), separate windows share no session, and the best 5% of days are whole sessions by their summed outcome. A delay counts five-minute bars. On 420 made-up markets with a one-year signal-test block and nothing to find, 2.4% to 4.8% of payoff claims were confirmed for each of nine combinations of signal and window.

The other fields (baseline, partial correlation, quintiles, turnover, comparison with registered signals, coverage) are computed over bars as described above.

**The look-ahead test** draws its cut-offs over bars as above and makes them into two kinds: every other one ends the shortened history inside a session (one that falls on a session's last bar moves to the bar before), and the rest end it exactly at a session's close (one that falls inside a session moves to the close before). Code that reads a later bar of its own day (the day's close or high, a mean over the whole session, the next bar) changes at a cut inside a session; code that, at the close, reads the next session (its open, the overnight gap) changes at a cut at the close. Both kinds are in every test, at `test_signal`, at registration and on the signal-test block. The shortened history's schedule ends at the cut-off as well.

**The blocks and confirmation.** The track's held-back stretch is not `finder_unseen_bars` but its own blocks, `intraday.discovery_start`, `signal_test_start` and `strategy_test_start` in `config/data.yaml` (2017-01-01, 2021-01-01 and 2023-01-01 in the template). A finder's working copy holds the five-minute bars of the discovery block only, cut at both ends when it is built. At registration the engine builds a second copy through the day before `strategy_test_start`, checks that it begins with the finder's own bars, runs the screens of the unseen stretch above on the signal-test bars, and measures the signal there once. The card's `unseen` block gives the block's first and last session dates and `confirmation` follows by the rule above. `register_signal`'s reply gives the block's dates and nothing measured there. Nothing of the strategy-test block is copied for a finder. The figures that follow are for the range of the ordinary measurement, by which the first rule decided. On made-up markets with nothing in them and a one-year signal-test block (about 250 sessions), 5.7% of 3,000 candidate signals were confirmed with the template's 1,000 resamples, against 5% ± 0.8% by chance alone. Fewer resamples make the range's ends noisier and confirm more noise (8% of 1,200 with 200 resamples), and so may a shorter block (11 of 120 with a half-year), so keep `bootstrap_samples` at 1,000 or more on this track. Longer blocks of 20 sessions (6.9%), a circular block bootstrap (5.9%) and a stationary bootstrap (6.4%) did no better (`tests/test_intraday_outcomes.py`).

**Which track.** A card's `store` is `intraday`. Registered signals are compared, listed and reused only within their own store, so a five-minute signal is never a duplicate of a daily one, or compared with one.

## Study: tables for exploring

Code for `explore` and `chart` receives `study` beside `ta`. `ta` works out values known at each bar. `study` works out how values relate to what came after them, so it reads bars after the current one: a signal or a strategy that names it is refused before it runs, and the process that runs those is not given it. It reads only the bars the run holds, which end at the cap. `list_universe` gives every call.

An outcome is the object `test_signal` takes, and its figures are the same to the last digit: `engine/sandbox/later.py` and `engine/sandbox/yardstick.py` share the arithmetic of `engine/outcomes.py`, `engine/groups.py` and `engine/measure.py` inside the sandbox, and `tests/test_study.py` compares the two on every kind and window of the outcome menu. `study.baseline(data, outcome)` returns the engine's baseline predictor lined up with `data.days`, using the same implementation as registration — a Series for one outcome, a DataFrame for several, and for `forward_group_return` a dict of DataFrames (`trailing_return` and `trailing_volatility`) with one column per fund. `screen`, `levels` and `states` take `forward_group_return` too ([below](#several-funds-in-one-call)); `path`, `lags` and `nearby` leave it out and point to `forward_return` with a list of funds. **A new kind of outcome must be added in both places**; that test fails until it is. Rank correlations are not rounded. Means and spreads are shown to four significant digits, luck and shares to four decimals.

**What does not fit.** An `explore` reply holds 400 cells. A larger table keeps its strongest rows, in the order it had, and the reply's `left_out` says how many are missing. `tried` and `luck` still cover everything the call worked out. Rows that are read together stay together: a value and an outcome in all of their periods (as strong as the average of the periods), all levels of an outcome in a period, the inside and outside of a state. Only a grid of levels too large by itself is shown in part, with the row `all`. Several `study` tables returned side by side share the 400 cells in the same way. Tables of the code's own that are a little too large, up to 800 cells in all, share the 400 in the same way and keep their first rows, in the order the code gave them; `left_out` names each and says how many of its rows are there. Two things are refused instead, because an agent gets summaries and never rows of market data: more than 800 cells, and a table to be cut that has a row for most bars of a stretch of ten or more, by its labels or by a column (`_are_bars` in `engine/sandbox/tables.py`). One call makes at most 2,000 comparisons on up to 2,500 daily bars, fewer on a longer history (5,000,000 divided by the bars, but never below 500), and 500 on five-minute bars; `list_universe` gives the run's number. Time sets these: on daily bars the largest calls take 10 to 20 of the sandbox's 30 seconds of processor time, and on 1,000 sessions 500 comparisons take about 19. `screen`, `lags` and `nearby` asked for more make the first ones and say so; over a group or a pool `screen` takes the first values, each with all its funds, and refuses only when a single value is too much. The other functions refuse.

**Beyond what is known already.** `screen`, `lags` and `nearby` take `beyond` and then give `partial_rank_correlation` beside `rank_correlation`: the rank correlation of what is left of the values and of the outcome once the ranks of what `beyond` names are taken out of both, on the bars where all of them exist. `rank_correlation` is the plain one on the same bars; the order of the rows and `luck` go by the partial one. `beyond="baseline"` takes out the engine's baseline of each outcome, and the figure is the `partial_rank_correlation` that `test_signal` reports under `baseline`, by the same code. A Series, a DataFrame (every column) or a dict of names to these takes out columns of the finder's own, at most ten; registered signals given this way (`data.signal("sig-0001")`) make the figure `test_signal` reports under `registered`. With `same_fund=True` a fund's column goes with the outcomes of that fund. A pool takes a frame with a column per fund, or one Series for all of them. For a group `"baseline"` is both of the engine's rankings, taken out by place as `test_signal` does. `luck` is that of the partial figure: what is left of the values is slid against what is left of the outcomes (for a group, the blocks of days are those of the partial figure).

**Many pairs in one call.** For `forward_relative_return` an outcome may name `pairs` in place of `symbol` and `symbol_b`: `{"kind": "forward_relative_return", "pairs": [["AAA", "BBB"], ["AAA", "CCC"]], "horizon": 5}`. Every function that takes several outcomes takes it, and `luck` covers all the comparisons of the call. A value that belongs to one pair is a column named after it, `AAA-BBB`, with the funds in the order given. `screen(..., same_fund=True)` sets such a column only against that pair's outcome, and refuses, naming them, when a pair has no column or a column no pair. `beyond` works as elsewhere: `"baseline"` is each pair's own, and a frame needs a column per pair. `pool` takes pairs as it takes funds, in `screen`, `levels` and `states`. In `nearby` and `lags`, which look at one value at a time, each pair is one more outcome of that value. All 231 pairs of 22 funds with eight values each are 1,848 comparisons, which on 2,500 days took 3.5 seconds and 360 MB (beyond the baseline 4.0 seconds and 530 MB). `test_signal` takes one pair at a time.

**Every fund with every other.** Without `same_fund`, `screen` compares each value with each outcome. A frame with a column per fund and a list of funds as `symbol` therefore sets each fund's values against every fund's outcome, and `luck` covers all of them.

**Row labels.** A row is labelled with its value, level or state, and `outcome` names the fund or pair, with the kind and horizon when the call asks for several. One label can stand on many rows, such as those of a pool. The tool server therefore puts each row's label at its beginning, under `row`, in what the agent reads; the ledger keeps the labels apart, as `index`.

### Several funds in one call

On daily bars `screen`, `levels` and `states`, whole or by `periods`, can look at several funds together. On five-minute bars they refuse and say so. Values are a frame with one column per fund, or a dict of names to such frames.

**A group** is the outcome `forward_group_return` with its `symbols`. The funds are ranked within each day by the code that `test_signal` uses (`daily_terms` in `engine/sandbox/later.py`), so `rank_correlation`, `days` and `independent` equal the test's `rank_correlation`, `usable_bars` and `independent_observations`.

- `screen`: the mean daily rank correlation of each frame, for one or several horizons or groups.
- `levels`: a number of equal parts cuts each day's ranking; cut points cut the values themselves. `mean` is the average outcome of a level's funds on a day, averaged over days, and `difference` the same less the average of all the funds ranked that day. A day counts for a level when some of the funds are in it and not all. `above_group` is the share of days with a `difference` above zero.
- `states`: one condition per day, and the ranking measured on the days inside and outside it.

**A pool** (`pool=True`) is one formula measured in each of several funds, with an outcome of one fund each. The line `pool` is followed by a line for each fund, whose figures are those `test_signal` gives for that fund. `pool="only"` leaves the funds out, which also makes fewer comparisons.

- `rank_correlation` of the pool is the average of the funds' own, weighted by bars. Funds are never ranked against each other, so one that always has higher values or returns than another adds nothing.
- `levels` cuts each fund's own values into equal parts (or at the cut points). `mean` is over all bars of all funds in the level, and `difference` is taken from each fund's own average.
- `states` takes a condition for each fund, or one for all. A difference is that between the two sides of the same fund, averaged with the weight bars inside × bars outside / bars, so it need not equal the difference of the two lines above it.

**How much evidence there is** stands in `independent`: outcome windows that do not overlap. For a group that is days / *h*. For a pool it is the windows of an average fund times the number of separate funds the pool is worth, from 1 (copies of one fund) to all of them. The slides below show that number: what the funds move the pool by, added up as if they moved together, over what the pool does move, squared. On 300 made-up markets with eight funds, where the true number can be counted from how far the figures stray, it stated 2.7 for a true 2.5 when the funds shared 56% of their variance, 1.1 for 1.1 when they shared 94%, and 7.4 for 7.5 when they shared nothing (`tests/study_luck.py evidence`).

**What it finds.** In made-up markets of ten funds and 2,500 days, with values that have a correlation of 0.05 with each fund's own part of its next move, the group passed its `luck` in all of 100 markets and the pool in 98; a single fund did in 6.5% of cases. At 0.03 it was 93, 66 and 2.5%.

**How much one call may ask.** At most 2,000 columns, a column being a value in one fund, counted again in a pool for every outcome, period and level. The largest screen of a pool took about 4 seconds on 4,000 days on a busy machine and that of a group about 2, with 230 to 330 MB of memory. Beyond something a group counts its columns again for every outcome. The limits on comparisons and on the size of a table are those of any call, and a call counts one trial as before.

### What `luck` means

Every table that compares says how many comparisons the call made (`tried`) and what the strongest of them may reach by luck (`luck`). With nothing there, all of them should stay below their `luck` in about 95 of 100 histories. It covers one call, and not the calls made before it. The method is at the top of `engine/sandbox/study.py`: the values are slid along the history against the outcomes, which keeps how slow, how alike and how wild each is, and breaks only the tie between a bar and what followed it. A pool is slid with all of its funds in step, which keeps what they share. For a group, `luck` comes from the same blocks of days as the test's 90% range: for a single comparison it is 1.96 / 1.645 of half that range.

How often the best of one call passed on made-up markets with nothing in them (five funds that move together, ten where it says so, fat tails, volatility that wanders over months). `tests/study_luck.py` repeats any line:

| What was compared, with nothing there | Best of one call past its `luck` |
|---|---|
| 8 values unrelated to the market, new on every bar, against 5 funds (40 comparisons) | 4.6% |
| The same, slow (0.98 of each value carried to the next bar) | 1.0% |
| 9 values from the funds' own last 5 to 20 bars, against 5 funds (45) | 4.8% |
| The same with two funds that start late | 4.4% |
| 9 values from their own last 100 to 250 bars (45) | 6.8% |
| 3 raw price levels (15) | 11.2% |
| 8 slow values against later volatility (40) | 1.8% |
| One value in 5 periods (10); at 7 nearby settings (7) | 5.8%; 4.3% |
| Five levels of a value; three by three of two values | 4.0%; 2.2% |
| 20 bars after an event | 2.5% |
| A state in spells of 60 bars; of 250 bars; above the fund's own 200-bar average | 3.0%; 2.2%; 3.7% |
| Ten funds ranked each day: 8 rankings, new every day; slow (0.99 carried over); 4 that never change | 3.0%; 4.0%; 6.3% |
| 3 rankings by the funds' own last 5 to 20 bars, 1, 5 and 20 bars ahead | 4.3%; 5.6%; 6.3% |
| The same, 5 ahead, with funds that hardly differ; that share nothing; four of ten starting late | 6.3%; 6.7%; 6.0% |
| 3 rankings by their last 100 to 250 bars, 5 and 20 ahead | 5.7%; 6.0% |
| Three levels of a ranking; one ranking in 5 periods; inside and outside a state | 4.7%; 5.0%; 3.3% |
| A pool of ten funds, 3 values from their own last 5 to 20 bars: with a line for each fund (33); the pool alone (3) | 6.5%; 2.2% |
| The pool alone, with funds that hardly differ; that share nothing; four starting late | 2.5%; 2.5%; 5.0% |
| The pool alone, 3 values from their last 100 to 250 bars; 8 slow values unrelated to the market | 5.0%; 0.5% |
| The pool alone, three levels; inside and outside each fund's own state | 3.5%; 3.0% |
| Five-minute bars, 10 values against 3 funds (30): next 6 bars; to the close; overnight | 7.5%; 5.0%; 1.5% |
| Beyond the engine's baseline: 9 values from the funds' own last 5 to 120 bars; 8 slow values; the same against later volatility | 3.0%; 2.0%; 1.7% |
| The 8 slow values beyond the baseline and a column | 1.3% |
| All 45 pairs of ten funds, 3 values for each pair (135): unrelated to the market; from the pair's own last 5 to 20 bars; the same beyond the baseline | 2.6%; 8.6%; 3.6% |
| One value of each of ten funds, from its last 20 bars, against all ten funds (100) | 3.8% |
| Beyond the baseline: 4 rankings of ten funds by their own past; the same as a pool, alone; five-minute bars to the close | 2.3%; 3.7%; 3.5% |

About 5% is right. Below it, a real relationship needs to be a little stronger to pass. Values from a fund's own long past come out a little above it, as do those from a pair's own past in a scan of many pairs, which `beyond="baseline"` brings back; a raw price level comes out twice as high. Rows of slow values are usually marked `few swings`. A plain test of a state in spells of 60 to 250 bars, one that takes every bar as separate, is fooled in 36% to 65% of such markets. Daily lines are 2,000 bars and 500 or 600 markets (give or take 1 point), for several funds together 200 to 1,100 (1.5 to 0.7 points), beyond a baseline 300 (1.3), outcomes five bars ahead unless given; five-minute lines are 252 sessions and 200 markets (1.5 points).

`note` marks what no level can settle: `few cases` (under 30 windows that do not overlap; sessions on five-minute bars), `few spells` or `few events` (under 10 separate stretches) and `few swings` (the value turns so seldom that the history holds under 15 separate values of it).

## Trial counting

A `test_signal` call counts one trial plus one per value in its free-form result, and a result may hold at most 20 values. `explore` and `chart` count one each. Other tools count none when they succeed. Counts are a record and a budget: no pass bar depends on them. The evaluator reports the trials behind a strategy at its screen and decides nothing on them (`docs/evaluation.md`). The table each `explore` call returned is kept in the ledger beside its trial line (`outputs/<run id>/<trial id>.json`, named by the line's `output`), so a search can be reviewed from the ledger alone.

A call that does not succeed counts one trial if the code submitted in it ran on the data, and none if it did not. A failure is not free once code has run, because the code chooses how it fails: an exception's message can hold numbers, a look-ahead rejection reports how many bars changed, and even whether a call failed is one bit about the data.

| What happened | Status | Trials |
|---|---|---|
| The code raised an exception | `error` | 1 |
| The engine refused the code's output (`BadOutput`) | `error` | 1 |
| The code hit the time, processor, memory or output limit, or the process crashed | `error` | 1 |
| The look-ahead test failed, in `test_signal` or in `register_signal` | `rejected`, check `look_ahead` | 1 |
| `correct_signal` added a text to a card of its own run, or was refused | `ok` or `rejected`, check `signal` | 0 |
| The signal is already registered for the same target under the other claim | `rejected`, check `claim` | 1 |
| The signal's values changed on the longer history at registration | `rejected`, check `read_later_data` | 1 |
| The formulas of `rank_stocks` failed on the longer history at registration | `rejected`, check `later_years` | 1 |
| The free-form result held more than 20 values | `rejected`, check `free_form` | 1 |
| The input was malformed, or named an unknown symbol, outcome or trial | `rejected`, check `input` or `trial` | 0 |
| The static check refused the code | `rejected`, check `static` | 0 |
| The run's assignment was already closed | `rejected`, check `closed` | 0 |
| The sandbox did not start (`RunnerError`), or the engine failed before any code ran (`EngineError`) | `error` | 0 |
| The data could not be loaded, because the line to a remote lake was down for longer than the engine waits (`DataNotLoaded`) | `error` | 0, even if code had run |

The rule is whether the code ran, not the name of the check. A `chart` call whose `ratio` names a series its code did not return is refused for its input only after the code has run, so it counts one. If the engine itself fails after the code has run, the call also counts one. Data that could not be loaded are the exception: the code does not choose that failure, and the reply is the same fixed text whatever had run by then. The trial log names the kind of error under `not_loaded`. A registration that ends this way has written nothing, so the same call can be made again. A successful `register_signal` counts none, although it runs the trial's code again for the look-ahead test: it returns nothing that the trial did not already return. Every call is written to the trial log with the number of trials it counted and a field `code_ran`. `run_totals` and the trials behind a signal add up those numbers, so failed and rejected attempts are part of both.
