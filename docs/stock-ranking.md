# Putting single stocks in order

A finder can write a formula that puts the stocks of the year's sample in order each day, and learn whether the ones at the top later do better than the rest. It sees figures about the whole order and never a stock's row, name or ID. This needs the [daily stock table](stock-table.md) with its dividends. It is the first of several steps: no strategy can hold single stocks yet, and developers are not shown these signals.

## Turning it on

Set `stock_ranking: true` in `config/research.yaml`. Where the store has the stock table with dividends, "single stocks" is then drawn as one of the kinds of funds in the set `finders_daily` (the block `single_stocks`, see [assignments](assignments.md)), on daily bars of the owner's own store. Its `share` in `config/assignment_sets.yaml` is a fifth of that set's sessions. Only a session whose assignment holds the block is offered the tool, `rank_stocks`. It has all the other tools of a finder as well. Every other session reads and sends exactly what it did before. An instance with its own `assignment_sets.yaml` has to copy the block in by hand.

In place of `true` the setting can change who takes part. It is frozen in the run's record when it starts:

| Setting | Default | Meaning |
|---|---|---|
| `least_close` | 5 | a stock's close, in dollars |
| `least_traded_value` | 2000000 | dollars traded, reached on more than half of the last 20 sessions, which is what a middle value of that size means |
| `least_stocks` | 50 | stocks a day needs to count |
| `vanished_loss` | 0.3 | what comes off when a stock that had already lost more than half is not seen again |

## What a finder sends

`select(s)` and `score(s)` are single expressions in the language of [stock groups](series.md#stock-groups), which has `rank(x)`, a stock's place among that day's members from 0 to 1. There is one more column, `dividend`. Optional code `when(data)` says on which days the signal speaks. It is ordinary signal code and goes through the same look-ahead test. One call may ask for up to six outcomes, each a trial: the `return`, `volatility` or `volume` of each stock over 3, 5, 10, 20, 40 or 60 sessions.

## How it is measured

**Return.** From the open after the day to the open that many sessions later, with dividends. A stock that stops trading inside the window counts at its last price, and the rest is cash. If it had lost more than half over its last 63 sessions, another 30% comes off. A window with a flagged row is left out, and so is a stock without an open to buy at on the next day. All of these are counted in the reply. A [dividend that cannot be told](stock-table.md#dividends) counts as none. So returns over [new days](stock-table.md#new-days) leave dividends out until the table is built from whole histories again.

**Volatility and volume** persist, so a score that only repeats them would look strong. Each day, a straight line is fitted across that day's stocks from the logarithms of a stock's own past levels to the logarithm of the later one, and what is left over is the outcome. The past levels are taken over 1, 2, 5, 10, 20, 40, 100 and 250 sessions, for volatility from two sessions on and also from each day's high and low over 1, 5, 20 and 100. On made-up stocks a score made of a stock's own past level then keeps a rank correlation of at most about 0.01. So do not read much into one of that size, however narrow its range.

**A day is one observation**, as for [groups of funds](measurements.md#groups-of-funds): the rank correlation between score and outcome across that day's stocks, its mean over the days, and a range from resampling blocks of days. With `when`, days that do not count keep their place in time, so that no block joins days that lie apart, and the range is as wide as the days that do count allow. The figures for the other days stand beside.

**How far a stock moves with the market** is estimated from its last 252 sessions against the plain average of the sample, and pulled towards 1 by as much as the day's estimates differ by chance. The return without that movement is given beside the plain one. In rising years a score that only picks stocks that move a lot looks good in the one and not in the other.

The reply further holds the mean outcome by fifths of the score and for the best 5, 10, 20 and 30 stocks, how much of the best 30 changes, the share of their gain that comes from ten picks, and every year by itself. `list_universe` says in a line what each figure is.

## The best stocks as a daily series

The reply also holds references, five for each number of sessions that was asked for: the daily return of the best 5, 10, 20 and 30 stocks by this score, and of all that took part. They look like `SG.(20 characters).5.best_10` and are read like the reference of a [stock group](series.md#stock-groups), with `data.ref("ID")` in the code of `explore`, `chart`, `test_signal` and the `when` of a later `rank_stocks`, or as a series of `chart`. `list_universe` lists those of the session.

- **What a day's number is.** Each day's picks are bought in equal parts at the next open and sold at the open that many sessions later, as in the measurement. So with five sessions, the picks of five days are in hand side by side. The number is the mean, over these, of what each has gained since the close before: the newest since its open, the one that is sold up to that last open. Dividends are in it.
- **Known at that day's close.** The measurement may look ahead to leave a stock out, and this may not. Of the picks, only those are left out which do not trade at the next open, or whose return that day is flagged. The next best take their place. A flagged return later counts as no change. A stock that had lost more than half and is not seen on a day is worth 30% less from then on, and its last price again if it does come back.
- **Every day.** Picks are made on all days, whatever `when` says. A day on which fewer stocks than `least_stocks` can be bought makes none, and a day without any picks in hand has no number.
- **On new days** dividends are missing until the table is built again, as in the measurement, and the values then change a little. Paper accounts note that as a revision.
- **One number a day**, over at least five stocks. Stocks, counts and IDs stay in the engine.

A signal on a fund can read such a series in `test_signal`, and is then an ordinary signal. Its card holds the definition (both formulas, the settings above, the sessions and which stocks), and the series is worked out again from that on the unseen years, for a developer, in an evaluation and on paper, in the same place as stock groups. It keeps to the same look-ahead check.

For ten years with 1,500 members a year, the series add 1.5 to 2.5 seconds to a call. They are kept like those of stock groups, in the same folder and under the same limit: five files of 21 KB for each number of sessions. Reading kept ones takes about a second, and working one out again about 12.

## From a test to a signal

`register_signal` takes a trial of `rank_stocks` and the outcome to register. The look-ahead checks run again with more cut-offs. Then the signal is measured once on the years the finder does not see, judged by the same rule as every signal, and nothing of it is shown to the finder. If the stock formulas do not run to the end on those years, the registration is refused (`later_years`) and no card is written: the sandbox gives the same error when their values changed on a shortened history, so the one cannot be told from the other. The same call can be sent again. It is a copy when its scores and those of a registered signal with the same outcome have a mean daily rank correlation above `duplicate_threshold`, on the days both speak. The card keeps both functions, `when`, the outcome and the settings above, which is all it takes to work the signal out again.

These cards lie in `stock_signals/` in the ledger, with ids such as `stk-0001`. Whatever goes through all signals reads `signals/` and does not meet them: rankings, the score at registration, counts of what held up, paper accounts, the daily update and session reviews. Nor can a backtest name one. Sessions with the tool find them through `search_ledger`, and `research handoff` shows the owner those of a session.

## What the sandbox gives back

Stock groups give back one number a day. Here the sandbox returns a score for each day and column, in one file for each calendar year. The columns are shuffled and have no names, and the shuffle never enters the job: the engine keeps it in memory to put the scores back to the stocks. It takes only these files, no more and no fewer, each a table of 64-bit floats of exactly that year's days and columns, and refuses infinite numbers. Both formulas are repeated on reversed columns and shortened histories, and every cell must be the same.

The limits on what a job writes cover the files of all years (`config/runner.yaml`: 64 MB for one file, 256 MB and 64 files in all). Twenty years of 1,500 members take about 75 MB. Where the scores do not fit, the reply says that the formulas may be right and the history is too long for them. At registration on the years the finder does not see, that is refused like any other job that did not finish (`later_years`), and the message says that it is a limit of the machine. In an evaluation it is a [stop by the machine](evaluation.md#a-run-stopped-by-the-machine). The files go with the job's folder when it ends, also when it fails.

Ten years with 1,500 members a year take about 10 seconds for one outcome and under 1 GB of memory. The order of each registered score, on every tenth session and without IDs, is kept in `cache/stock_orders/` by the rules of the [kept groups](series.md#stock-groups), at most 300 MB. `uv run python -m tests.study_stock_ranking` measures all of this on made-up stocks.
