# Standard signal measurements

`test_signal` reports the same measurements for every signal. They are computed by the engine in `engine/measure.py` from three series with one value per bar, never by submitted code:

- the **signal**, returned by the submitted `signal(data)`;
- the **outcome** chosen from the menu, computed by the engine from the capped data (`engine/outcomes.py`);
- the **baseline predictor** for that kind of outcome.

A signal value for bar *t* is computed after that bar's close. Every outcome starts at bar *t+1*.

## Outcomes

*h* is the horizon in bars, from 1 to `max_horizon` (default 20, set in `config/research.yaml`). Prices are adjusted for splits and dividends. A bar whose window would pass the cap has no outcome.

| Kind | Definition for bar *t* | Baseline predictor |
|---|---|---|
| `forward_return` | `open[t+1+h] / open[t+1] - 1` | trailing return `close[t] / close[t-h] - 1` |
| `forward_relative_return` | `forward_return` of `symbol` minus `forward_return` of `symbol_b` | the same difference of trailing returns |
| `forward_volatility` | sample standard deviation of the daily log returns `ln(close[i] / close[i-1])` for *i* = *t+1* .. *t+h*, times √252. For *h* = 1: the absolute value of the one return, times √252 | the same standard deviation over the last 20 returns, *i* = *t-19* .. *t* |
| `forward_volume` | mean volume over *t+1* .. *t+h*, divided by mean volume over *t-19* .. *t* | mean volume over the last 5 bars divided by mean volume over the last 20 |

## Rank correlation

Every correlation is a Spearman rank correlation: the values are replaced by their ranks, with tied values sharing the mean of the ranks they span, and the ordinary (Pearson) correlation of the ranks is taken. Fewer than 3 pairs, or a series with no variation, gives no value (`null`).

## The measurements

| Field | Definition |
|---|---|
| `bars` | Bars in the capped data. |
| `usable_bars` | Bars where the signal and the outcome are both finite. Call the count *N*. |
| `independent_observations` | *N* / *h*. Outcomes of neighbouring bars overlap when *h* > 1. |
| `rank_correlation` | Between signal and outcome, over the usable bars. |
| `rank_correlation_range_90` | Moving-block bootstrap over the usable bars in time order. Block length *L* = max(*h*, 10). For each of `bootstrap_samples` resamples (default 1000), draw ceil(*N* / *L*) block starts uniformly from 0 .. *N* − *L*, join the blocks, keep the first *N* observations, and take their rank correlation. The range is the 5th to the 95th percentile of those values (linear interpolation). The draws come from numpy's `default_rng(bootstrap_seed).integers`, one row of starts per resample, so the same signal always gets the same range. Not given when *N* < 2 *L*. |
| `baseline.usable_bars` | Bars where signal, outcome and baseline are all finite. The other `baseline` fields use these bars. |
| `baseline.rank_correlation`, `baseline.rank_correlation_range_90` | The baseline predictor's rank correlation with the outcome, and its range by the same bootstrap. |
| `baseline.signal_rank_correlation` | The signal's rank correlation with the outcome on the same bars. |
| `baseline.difference` | `signal_rank_correlation` minus `baseline.rank_correlation`. |
| `baseline.partial_rank_correlation` | The signal's rank correlation with the outcome after removing the baseline: signal and outcome ranks are each regressed on the baseline's ranks (least squares, with a constant) and the residuals are correlated. |
| `quintiles.mean_outcome`, `quintiles.counts` | The usable bars are ranked by signal (average ranks *r* = 1 .. *N*). A bar is in quintile min(4, floor(5 (*r* − 1) / *N*)), 0 being the lowest signal values. Mean outcome and number of bars per quintile. |
| `quintiles.top_minus_bottom` | Mean outcome of quintile 4 minus mean outcome of quintile 0. |
| `turnover.rank_autocorrelation_lag1` | Rank correlation between the signal and its value one bar earlier, over consecutive bars where both are finite. |
| `turnover.turnover` | One minus that. |
| `turnover.quintile_change_share` | Quintiles are assigned as above over all bars with a finite signal. The share of consecutive pairs of such bars whose quintile differs. |
| `stability.periods` | Rank correlation between signal and outcome within each period: a calendar year in a real store, a block of 250 bars (counted from the first bar of the data) in a day-number store. Periods with fewer than 10 usable bars get no value. |
| `stability.periods_measured`, `stability.periods_same_sign` | How many periods have a value, and how many of those have the same sign as the overall `rank_correlation`. |
| `registered.compared` | Registered signals of the same store the new signal was compared with. Their values are recomputed by running their stored code through the runner on the run's own capped data. Signals marked as duplicates are left out. |
| `registered.most_similar` | The registered signal with the largest absolute rank correlation with the new signal, over bars where both are finite, and that correlation. |
| `registered.same_outcome_signals`, `registered.partial_rank_correlation` | The registered signals that target the same outcome (same kind, symbols and horizon), and the new signal's partial rank correlation with the outcome after removing all of them (residuals of the ranks regressed on their ranks, on bars where everything is finite). `null` when there is none, or when nothing of the signal is left once they are removed. |
| `registered.could_not_recompute` | Registered signals whose stored code no longer runs on this store. |
| `coverage.first_usable_bar` | Day label of the first usable bar. |
| `coverage.signal_missing`, `coverage.signal_non_finite`, `coverage.outcome_missing` | Signal values that are NaN, signal values that are infinite, and bars with no outcome. |

## Trial counting

A `test_signal` call counts one trial plus one per value in its free-form result, and a result may hold at most 20 values. `explore` and `chart` count one each. Other tools count none. Rejected and failed calls count none. Every call is written to the trial log.
