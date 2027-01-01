# Paper trading

The owner can follow any strategy on paper in which the [evaluator](evaluation.md) found no [fault](evaluation.md#faults-and-weaknesses), whatever its weaknesses, and whether or not it has had its final test. The engine records what the strategy would have held and traded, one session at a time. No account places orders.

```sh
uv run research paper update    # record the sessions that are missing
uv run research paper show      # holdings, the trades for the next open and the result, on one page
```

The page goes to `reports/paper/latest.md` in the instance, and to the screen.

## Which strategies, and from when

- **The approved accounts** and next-open trade lists hold only strategies whose latest evaluation has the older verdict `passed`. New evaluations never have it: a [final test](evaluation.md#the-final-test-is-evidence) is evidence and approves nothing by itself. Approving a strategy for real money is the owner's own decision, and there is no command for it yet.
- **Nothing is refitted.** The frozen code, parameters and signals run as they are, after the evaluator's own check of their checksums. A strategy that fails the check is reported and not run.
- **The fair benchmark** uses the strategy's average weights in development for every claim, including after a period of forward tracking. Weights measured during the holdout stay with that test.
- **The usual approved start** is the first session after both the day the specification was fixed (New York time) and the last day of the evaluation's holdout. The account starts in cash. Earlier bars serve as history only.
- **The settings** (starting cash, costs, account rules, funds) are the instance's on the day the account opens, and it keeps them. The page says so if the instance's have changed since.
- **Five-minute strategies** can be followed, with the claim `return`. They never get an approved account or a list of trades to place. See [five-minute strategies](#five-minute-strategies).
- **Buy and hold** reinvests available cash, including dividends, every 21 sessions in whole shares
  with normal costs. New approved and forward accounts record `reinvest_dividends` in `account.json`.
  An older account without the field keeps dividends in cash throughout, including on replay. Its
  recorded days stay unchanged and switching software introduces no adjustment.

The account is the evaluator's: the same loading, signals, sandbox and simulator. Started on the holdout's first day, it gives the evaluator's holdout result to the cent (`tests/test_paper_sandboxed.py`).

## Following a strategy without approving it

Only the owner can stop following a strategy, and start by hand. Give a reason each time. With
[`strength_at_registration`](ranking-strategies.md#strength-at-registration) in `config/data.yaml` the engine starts an account for every new strategy
without a fault, once. It never starts one again that you have stopped.

```sh
uv run research paper follow str-0001 --reason "Check how often the signal changes in practice"
uv run research paper unfollow str-0001 --reason "Finished observing this rule"
```

Use `paper update` and `paper show` as usual. The **Forward tracking** section has no trades to place. It shows separate results and how many sessions were recorded in time. Even before the first observation it gives a planning estimate from development. For `return` this is how long it might take to distinguish the edge from zero. For the other claims it is the share of resampled histories that met the claim's rules. A good record cannot approve a strategy, change a verdict, release a holdout or give a family another test.

The latest evaluation must have found no fault. This covers `holdout_not_released` with any weaknesses and `tested` whatever the test showed. It also covers [older records](evaluation.md#records-from-before-these-rules) that say `rejected` or `insufficient_evidence` for a mere weakness. A fault does not qualify, before the final test or in it. Neither does an evaluation that [the machine stopped](evaluation.md#a-run-stopped-by-the-machine), before the final test or in it, or a holdout that was released for an evaluation that was never recorded.

The first decision is on the first exchange session **after both** the day following began in New York and the evaluation's last holdout day. It starts in cash. Earlier prices are available as history. The engine makes no earlier decisions, computes no earlier account results and takes the comparison weights from the development audit. Forward failures omit raw strategy and signal messages because those can echo earlier data.

Stopping leaves the record as it stands. Starting again opens a fresh account and never fills the gap. A new evaluation, even one that only adds the figures an older one lacks, or a recorded holdout release also ends an observation. If a later holdout overlaps the period, the page withholds that history. A new period can still start after the latest end date reserved by any evaluation. So a strategy that was followed before its final test can be followed again after it, in a new account that starts in cash after the last day of the test. The earlier observations stay separate.

## Five-minute strategies

`paper follow` takes a five-minute strategy that passed gates 1 to 5, or was tested, by the same rules as a daily one. It starts after the decision and after the last day of the final test, in cash. Nothing is added backwards. A new evaluation ends the period. The record is never rewritten.

`research daily` downloads the day's five-minute bars and then takes the account one session forward. If the bars of a session are not there yet, the account waits and says for which day. Bars that stop more than half an hour before the close count as not there yet. Later it catches up in order. A session for which the store has no bar at all, while it holds later ones, stops the account until the download is complete. It is never skipped.

One record holds one session: every decision, order and fill with its New York time, the holdings, cash and equity at the close, and the prices the orders were filled at. Beside the account run:

- the same funds at the same times of day, in the average sizes the evaluation measured in development, without costs;
- the same holding [spread over the whole day](evaluation.md#beside-the-holding-spread-over-the-whole-day), without costs. It decides nothing;
- the same account with every fill one bar later;
- buy and hold, and cash.

The spread holding came on 30 December 2026. It needs no new evaluation, because it is worked out from the sizes that the evaluation's record
already holds. An account from before gets it with its next session. Every update works the comparison out from the account's first session,
so that session's record holds what it made since the account opened. The days recorded before stay as they were written. So the page
gives its whole return, and says that what it made on each of those days is not known.

The page shows the last session's orders under "after the fact". They were filled hours before, on paper. There is nothing to place.

**What these results leave out.** Read them as what the frozen rules would have done, not as what a person would have earned.

- **Fills.** An order is filled at the open of a five-minute bar, and in full as long as the cash is enough: without it fewer shares are bought, and without a price none. A real order meets the prices inside the bar, and may be filled in part or not at all for other reasons too.
- **Spreads.** The costs are the assumed ones from `config/costs.yaml`, dearer in the first bars where it says so. Real spreads change with the day, and are widest when prices move most.
- **A person.** Someone has to see the signal and place each order by hand, at the same minutes every day. The account waits one bar for that (`placement_bars`) and never comes late, mistypes or misses a day. The copy that fills one bar later gives a first idea of what lateness costs.
- **Time of writing.** A day's bars arrive after its close. So no order is written down before it is filled, unlike those of a daily strategy. A session counts as recorded in time when it was written before the next one opened. That shows the rules were fixed before the day. It does not show that the orders could have been placed.

## Each day

Run `research daily` after 20:00 New York time. Try again before the next open if a source was late.

```sh
uv run research daily --dry-run   # preview the session and sources without downloading or writing
uv run research daily
```

The exchange calendar sets the last session to request. From the open until 20:00, even on a short day, the command says it is too early, exits 1 and changes nothing. Before the open, on weekends and on holidays it catches up through the preceding session. Missed sessions are recorded with the actual time of writing. A retry adds only missing records. A second daily update on the same instance exits if the first is still running.

The command uses `funds_source` in `config/data.yaml`, refreshing splits and dividends with Massive. It gets the whole-market days for the evaluator and, when the `intraday` section is present, the five-minute bars. Both come from Massive even with Yahoo funds.

In `config/universe.yaml`, list `cboe` for the configured indices and `treasury` for both Treasury curves. You can also list individual series, such as `VIX`, `UST.10Y` or `TIPS.5Y`. Names listed alongside a source are included too, and so are those under `more_series`. `auctions` and `stress` work the same way. ORATS requires `series.orats.download: true` and the prices from EODHD `series.prices.download: true`. Scheduled events and foreign holidays are built with the curated data when `series.events` and `series.foreign_holidays` are true. See [series](series.md).

An instance that has a [stock sample](stock-table.md) and `EODHD_API_KEY` also gets the new stock prices of the year's sample. No setting is needed. The step costs about 201 EODHD calls a session, respects `eodhd.keep_calls` and writes `reports/eodhd_daily.md`, which lists the stocks without a price and why others were fetched whole. See [new days](stock-table.md#new-days). In January the summary asks for the new year's sample until `research ingest eodhd-sample` has chosen it.

Treasury rates are known on the next stock session. On Columbus Day and Veterans Day the stock market can open while the bond market stays closed. The last published rates then count as current through the previous bond trading day. An account that reads those rates may have to wait one extra session to record the day after the holiday.

Each download can finish even if another fails. The command builds and checks the curated data, then runs `paper update` and writes the `paper show` page. A failed fund download, build or check, including a hard data error, prevents recording. For late bars and series, the usual paper rules below decide how far each account can go. The separate `paper update` command still downloads nothing.

Then comes a [copy of the ledger](ledger-copies.md) in the instance's storage, whatever became of the other steps. If the instance asks for it, the
command ends with the checks of new strategies that [still wait](ranking-strategies.md#strength-at-registration), which can take a while. The report is written after them.

The summary goes to the screen and `reports/daily/latest.md`. Exit 0 means all updates are current. A dry run only previews the plan, so it exits 1 and leaves the previous report in place. Look in `reports/data_quality_curated.md` for warnings and `reports/paper/latest.md` for individual accounts.

### Weekday cron example

This example runs at 20:30 and 08:00 New York time. Replace the two absolute paths with the existing environment's command and the instance directory. Keep the entry on one line, including the backslashes before the percent signs.

```cron
* * * * * case "$(TZ=America/New_York date +\%u-\%H\%M)" in [1-5]-2030|[1-5]-0800) /path/to/checkout/.venv/bin/research daily --instance /path/to/instance ;; esac
```

Cron checks every minute in the server's time zone. Only the shell's `date` command decides the weekday and time, both in New York, so a UTC date change or a change to daylight saving time needs no edit. Nothing is installed or scheduled by `research daily`.

When the data does not include the last completed session, or the next open has passed, the page lists no trades and says why.

## What is recorded

The instance's ledger is its own private git repository. Approved accounts use `paper/<strategy id>/`. Each forward period uses `paper/forward/<strategy id>/<n>/`, with a `follow.json` and, on an owner stop, an `unfollow.json`. Each decision records the time, reason, strategy id, checksum and evaluation id. Both kinds of account keep the following records.

| File | What it holds |
| --- | --- |
| `account.json` | The start, the funds and the settings the account opened with. |
| `days/<day>.json` | One session of daily bars ([five-minute accounts](#five-minute-strategies) hold the same by time of day): fills with prices and costs, holdings, cash and equity at the close, the decision and the share orders for the next open, the same account with every fill one session late, the equity of the evaluator's benchmarks, the prices and signal values of the day, the strategy's checksum, a fingerprint of all bars and signal values up to that day, when it was written, and whether that was before the next open (`in_time`). |
| `notes/<n>.json` | Data revised under recorded sessions, and what kept a session from being recorded. |

A file is created whole, once, and never written again. A second update at the same time waits for the first, and then finds nothing to add. A killed update leaves whole records or none. If a file is changed afterwards, the ledger's history shows it: the strategy is reported, and nothing more is added to it. That protects against accidents and quiet edits, not against someone who rewrites the git history; push the ledger to a private remote if that matters to you.

A session is recorded only when its data looks complete:

- a session missing for every fund stops the record before it;
- when a fund of the universe that traded the day before has no bar on the newest day, or a daily series the strategy's signals read has no value yet, that day waits until it arrives or the next session's data does. Then it is recorded without it, as the simulator handles it. A day that waited past the next open is not recorded in time, so download everything before you update.

A strategy that fails keeps the days before the failure. The failure is noted and shown, the other strategies go on, and the next update tries again.

No agent tool reads any of this. Paper results lie after every agent's data cap, so keep them out of assignments too.

## When the data is revised

Vendors correct prices, and a split or dividend can arrive late. Each update compares the prices, events, signal values and decisions of every recorded session with what today's data gives. A difference above one part in a million is noted: the session, what changed, and the equity as recorded, as corrected, and as it would be had the strategy decided every day afresh. The records stay as written.

**The account then goes on with the trades it recorded, at the corrected prices.** The first new session starts from the corrected equity, and its record states the step (`adjustment`). This is what would happen to a real account: the orders were placed and cannot be taken back, while a wrong price in a file never was the price paid. Keeping the wrong prices would leave a late split in the account as a loss for good. Deciding again with the corrected data would swap the trades made for better-informed ones.

Splits and dividends that arrive on time change no recorded value, because the engine's adjusted prices are anchored at each fund's first bar.

The page's returns include the corrections, and it states their size. The largest fall is measured on the equity as recorded, so after a late split it can show a fall that never happened; the page says when that is possible.

## What counts as evidence

Every total is given twice: for all sessions, and for those **recorded in time**. A session counts as recorded in time when the trades it rests on were written down before they could be filled, that is, when the record of the session before it was written before its open. (On five-minute bars [it means less](#five-minute-strategies).) Sessions filled in later come out the same, but nobody can show that they were not looked at first. Only the second column is evidence.

Even that column says little for a long time. These figures are for made-up strategies (`tests/study_paper.py`). The ratio is a strategy's yearly lead over the fair benchmark divided by the yearly spread of that lead; 1 is very good, and the true ratio is usually well below the measured one.

Share of strategies that are ahead of the fair benchmark:

| True ratio | 20 sessions | 60 sessions | 1 year | 3 years | 5 years |
| --- | --- | --- | --- | --- | --- |
| 0 (empty) | 51% | 50% | 50% | 50% | 50% |
| 0.5 | 60% | 64% | 72% | 82% | 88% |
| 1 | 67% | 75% | 87% | 96% | 98% |
| 2 | 79% | 88% | 97% | 100% | 100% |

A test that is wrong one time in twenty and finds four working strategies in five needs about 25 years at a ratio of 0.5, 6 years at 1 and a year and a half at 2.

For an approved `return` strategy the page shows the range its return should fall in nine times in ten, and the range of its lead over the fair benchmark if it keeps the share of its measured edge the evaluator assumes (`evidence.edge_share`), and if it has none.

For `lower_risk`, `steady_growth` and `falling_markets`, both sections describe the claim and show how often resampled development histories met its rules over the planned number of sessions. This estimate comes from the evaluation's evidence gate.

What a few weeks can show is whether the machinery holds: signals that come out the same, trades that can be placed in time, few revisions, and a result that does not depend on filling at the very next open. That is why the page also shows the account with every fill one session late.

How long a strategy stays on paper, what moves it to a small live size and what retires it is the owner's decision. Nothing here changes a strategy's status, its size or the evaluator's gates.
