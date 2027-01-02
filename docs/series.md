# Series: data that is read and never held

A series is one number per day that is not a fund's bar: a volatility index, a fund's implied volatility, the trading days to the next option expiry. Submitted code reads it with `data.ref(name)`. It is not a symbol. It has no bars and no prices, it cannot be the fund of an outcome, and no strategy can hold it.

## Turning series on

1. In `config/data.yaml`, the section `series` says what is downloaded and built. `events: true` builds the scheduled events with the curated zone. The public files (`cboe`, `treasury`, `auctions`, `stress`) need no credentials. The downloads of [ORATS](#orats) and of [prices](#currencies-gold-and-oil) are off until you turn them on.
2. Download, build and check:
   ```sh
   uv run research ingest cboe
   uv run research ingest treasury
   uv run research build-curated
   uv run research check-data
   ```
3. In `config/universe.yaml`, `series` lists what a run may read, by name or by whole source: `series: [cboe, events]` or `series: [VIX, OPEX.TO]`. It is empty in the template, so an instance has no series until its owner lists some. Of a source's per-fund series, a run gets those of its own universe's funds.

### More series for a share of the sessions

`more_series` in the same file is a second list, in the same form. Only runs with the setting `more_series` are offered it, and only they may ask `chart` for `panels`, which gives each series a panel and a value axis of its own. Set `more_series: true` in `config/research.yaml` for every run, or draw it for a share of the finder and of the developer sessions ([features](simulator.md#features-for-a-share-of-the-sessions)). The other sessions are told nothing of either.

A registered signal that reads one of these series works everywhere all the same: in every developer session, in the checks, on paper and in the daily update. A run without the setting holds the series in its copy of the data for the code of such signals alone, and its record names them under `for_signals`. Code of its own that asks for one is refused, as for any series that is not offered. A source moved from `more_series` to `series` is there for everyone.

### In a run

`list_universe` shows a run the series it is offered. A long text that several of them share, such as when a source's values become known, is given once under `texts`, and each series names it (`"known": "text 1"`).

## One door

Every source ends in the same two places:

- the curated dataset **`series_daily`**, with a row per series and day: `ticker` (the series' name), `date` (the day the value describes), `known_date` (the day from which a run may read it) and `value`. A missing day is a missing row. It sits in the same index as the bars;
- the **catalogue**, under `series` in the curated `index.json`: for each name, what it is, its unit, its source, its first and last day, when its values become known, and the day publication began if early values were calculated later. It also holds the range the data check uses.

The working copy is cut by the same filter as the bars, on `known_date`. The look-ahead test cuts series with the bars: a value not yet known at a cut-off is not in the job's files.

Series are not entered as `non_traded` symbols, though those are also read and not traded. A symbol has prices and volume, can be the fund of an outcome, appears in `data.frame()` and is adjusted for dividends. None of that is right for an index of volatility, and each would have needed an exception.

## When a value can be read

The day a value became known is the only thing that places it. A value sits on the first bar on or after that day. It can be used on that bar like the bar's close: a return outcome begins at the next bar's open. A bar on which nothing new became known holds NaN, and `.ffill()` carries the last value forward. If two values land on one bar, the one for the later day stays.

```python
def signal(data):
    return ta.zscore(data.ref("VIX").ffill(), 60)
```

Write the name out in full in a signal. A job is given only the series its code names, so the engine knows from the text which series a piece of code read. `data.ref_names` lists those it was given. The trial log records the names, and a signal's card holds the catalogue entry of each one.

In `explore` and `chart` a name may also be put together from parts, such as a fund's symbol and an ending. The first run of the code then finds out which offered series it asks for: made-up numbers stand in for them, so that the code goes on to ask for the rest, and nothing it returns is used. The engine hands those series over and runs the code again. If it then asks for more (the made-up numbers may have stopped it early), a third and last run is given every series the run offers. It is one call and one trial, and the trial log records the series the code asked for or read, never those it was only offered.

`explore`, `chart` and `test_signal` take code that reads series. `chart` also plots one directly: `{"series": [{"ref": "VIX"}]}`, and with `"panels": true` under a fund's price ([where offered](#more-series-for-a-share-of-the-sessions)). A strategy's `decide` is given no series. It reaches one through a registered signal that reads it.

**On five-minute bars** a daily value is there from the session after the one in which it became known, and holds for every bar of that session. A count of days to an event is therefore the one of the session before: `OPEX.TO` reads 1 on expiry day.

## Coming sessions

`data.next_session(k=1, bars=None)` says what is known at each bar of the *k*-th session after it, *k* from 1 to 60. It gives `weekday` (0 for Monday), `day`, `month`, `left_in_month` (sessions of that month after it), `after_holiday` (a holiday on a weekday lies just before it) and `short` (it closes early). It is not a series: it needs no setting and no name written out, and signals and strategies may read it like prices.

It is worked out from the bar's own date and the exchange's rules for holidays and early closes (`engine/sandbox/exchange_days.py`), never from the days that have bars. A session cancelled at short notice, as after 11 September 2001, for a storm or for a day of mourning, is therefore still announced on the days before it. The rules reach back to 1981. Three early closes that followed no rule are not marked: 26 December 1997, 31 December 1999 and 26 December 2003.

A disguised store does not offer it, and the call fails there. Its days are numbers without gaps for weekends or holidays; the weekdays, the length of the months and the place of the holidays would say which days they are.

## Stock groups

Set `stock_groups: true` in `config/research.yaml` to offer `stock_group` to daily finders with a [stock table](stock-table.md) at their cap. Leave it out to keep the tool off. `stock_group_minimum` defaults to 20 and must be at least two. Both settings are fixed at run start.

Send `combine` and `code` together. The code contains two single-return functions. For example, with `combine` set to `mean`, the following illustrates the syntax.

```python
def select(s): return s.low + 17 > s.high / 3
def value(s): return s.open * 7 - s.close / 11
```

Each expression acts on days by stocks. The engine admits only the operations listed by `list_universe`. History follows the same stock across years on the run's bar calendar. Only members of the day's own sample count. A member can use earlier observations from before it joined or while it was out of the sample. Each observation must have been known at its own close. Missing sessions still occupy their place in a window. A missing observation never counts, even when the code fills a gap. All three returns on a flagged row are missing before either function runs.

`rank(x)` gives a stock's place among that day's members with a finite `x`, in both functions: 0 for the lowest, 1 for the highest, ties sharing their average, missing for every other stock. It compares them before the selection, so a rank in `value(s)` does not change with what `select(s)` leaves. Inside `lag`, `mean`, `std`, `min` and `max` the rank of an earlier day is the one among that day's members, also those that have left the sample since.

The summary counts flagged member rows once across the visible sample and masks small positive totals.

Choose `mean`, `median`, `share_positive` (fraction strictly above zero), `std` (population standard deviation) or `weighted_mean`. For the last, return a pair of arrays from `value(s)`, values first and weights second. Only selected finite values with finite positive weights count. Both the contributor count and, for weights, the effective count (sum of weights)² / sum of squared weights must meet the minimum. The engine repeats both functions on shuffled and shortened histories before combining.

Each call that runs counts one trial. The reply gives a summary and a reference ID for this run. Read the number with `data.ref("ID")`, the literal ID written out, in the code of `explore`, `chart` and `test_signal`, or plot it in `chart` with `{"series": [{"ref": "ID"}]}`. An ID this run did not make is refused before the code runs. The signal card keeps the functions, combination and minimum. Confirmation, developer backtests, evaluation and paper updates recompute those definitions from the table through their own last day, even if new definitions have since been switched off. A strategy declares the registered signal in `SIGNALS` and reads `state.signal("sig-0001").iloc[-1]` after the close.

`research daily` adds each day's stock prices ([new days](stock-table.md#new-days)) before it updates the paper accounts. Paper tracking waits if stock observations end before the newest fund bar. A day is added once 90% of the stocks priced the day before are there. The few that arrive the next morning can still change that day's value, which the account then notes as a revision.

Sessions that [put single stocks in order](stock-ranking.md) read the daily return of the best stocks by a score in the same way, and it is worked out again and kept in the same places.

The daily series of a group is kept in the instance's `cache/stock_group_series/`, so that the calls that read it need not work it out from the table each time (`engine/tools/kept_values.py`). It is used again only for the same definition, role, cap and days, while the year files behind it are what the stock index says and the index, the engine's code, the sandbox and its limits, and the number of look-ahead bands are the same. The year files are compared with their checksums before a kept series is used, once for all the groups read together. S3 is asked for the checksums it keeps, so nothing is downloaded for this; where the storage keeps none, the files are read. Anything else, and a damaged file, has the series worked out again. New prices for a year after the cap change nothing. `stock_group` itself, evaluations, paper accounts and `research recheck-signals` always work a group out. A file holds one number a day, 20 to 40 KB, and nothing about a single stock. Together they take at most 100 MB (2,500 to 5,000 series), and no more than a tenth of `cache_limit_mb`. The ones unused for longest go first.

Run `uv run python -m tests.study_stock_groups` on Linux to time complete calls on ten synthetic years.

## Histories of unequal length

Each series enters with its own first day, and nothing is cut to the shortest. A signal's usable bars begin where the youngest series it reads begins, and its measurements say so (`usable_bars`, `coverage.first_usable_bar`).

A series is offered to a run only if it covers the signal-test block: the bars a finder never sees, on which each registered signal is measured once. It must begin on or before the finder's last day and reach the end of the block, give or take a week. The five-minute track has blocks of its own, so the same series may be offered on one track and not on the other. One that is not offered is not in the run's working copy, and `list_universe` gives the reason. The choice is made when the run starts and is kept in its record.

**The registration floor.** `min_independent_windows` in `config/research.yaml` is the fewest independent windows a signal needs in the finder's own data to be registered. A window is the stretch of bars an outcome covers; the count takes, in time order, those that do not overlap. A signal with a value on every bar has about one window for every *horizon* bars. A signal with a value only on expiry days has one for each expiry, if they lie further apart than the horizon. `independent_observations` in the measurements is the usable bars over the horizon, or this count where the signal has gaps. On five-minute bars windows are counted in whole sessions, as there. `test_signal` returns the count and whether it is enough, and `register_signal` refuses a trial below the floor before any code runs, so no trial is counted.

The template sets it to 30. Ten years of bars less the 504 held back leave a finder about 2,000 bars:

| A signal with a value on every bar of | horizon 1 | horizon 5 | horizon 20 | horizon 60 |
|---|---|---|---|---|
| the whole history (2,000 bars) | 2,000 | 400 | 100 | 33 |
| a series that starts two years late (1,500) | 1,500 | 300 | 75 | 25: refused |
| a series with six months (125) | 125 | 25: refused | 6: refused | 2: refused |

A signal that speaks only at quarterly events has one window for each, about 32 in 2,000 bars, and is let through.

With 30 windows a rank correlation has a standard error of about 0.19, so a weaker effect cannot be told from luck. The floor does not stop a short series at a horizon of one bar. The range of its correlation and the signal test must judge that. An instance without the setting has no floor.

## Disguised and noise stores

They hold no series. `research build-calibration` copies bars, splits and dividends only. A volatility index would give the hidden dates away at once, and so would an event calendar: its gaps are the exchange's holidays. Rescaling would not hide the shape. A signal that reads a series is therefore tried on made-up markets, where the series is made up as well (`tests/test_series.py`).

## The sources

### Cboe

`research ingest cboe` downloads Cboe's public history file of each index, whole. A file that has not changed is not stored again; one that has is kept beside the older one, and the build reads the latest. The value is the day's close, known the same day after the close. Cboe calculates the indices on the S&P 500 until 4:15 p.m. New York time, and SKEW once a day after the close.

| Series | First day in Cboe's file | Publication began (Cboe's wording) |
|---|---|---|
| `VIX` 30 days, S&P 500 | 1990-01-02 | 2003-09-22 (September 22, 2003) |
| `VIX9D` 9 days | 2011-01-04 | 2013-10-31 (October 2013) |
| `VIX3M` 3 months | 2009-09-18 | 2013-10-31 (October 2013) |
| `VIX6M` 6 months | 2008-01-02 | 2013-11-30 (November 2013) |
| `VIX1Y` 1 year | 2007-01-03 | 2018-12-31 (2018) |
| `VIX1D` 1 day | 2022-05-13 | 2023-04-24 (April 24, 2023) |
| `VVIX` volatility of the VIX | 2006-03-06 | 2014-02-01 (February 1, 2014) |
| `SKEW` price of tail risk | 1990-01-02 | 2011-12-31 (2011) |
| `VXN` Nasdaq-100 | 2009-09-14 | 2001-01-31 (January 2001) |
| `RVX` Russell 2000 | 2009-09-16 | 2013-12-31 (2013) |
| `OVX` crude oil fund (USO) | 2009-09-18 | 2008-12-31 (2008) |
| `GVZ` gold fund (GLD) | 2009-09-18 | 2008-12-31 (2008) |

The dates of publication come from the "Launch Date" column of Cboe's [methodology documents](https://www.cboe.com/indices/governance/). Where Cboe gives a month or a year, its last day is used. Values before that day were calculated afterwards, by the method in force at the launch, and nobody saw them at the time. They keep the same known date and can be used: `list_universe` and a signal's card say which they are, under `calculated_afterwards`. An effect found only there may owe something to that.

Two things to know. The first months of `VVIX` have gaps of weeks, which the data check lists. And Cboe consulted in 2026 on a new method for `SKEW`, under which values before 2013-01-22 would no longer be published; a later download may differ from an earlier one.

### US Treasury rates

`research ingest treasury` downloads the Treasury's public files of [daily rates](https://home.treasury.gov/policy-issues/financing-the-government/interest-rate-statistics), one a year for each of two curves, in percent. Only the published rates are series. A spread, a slope or a change is for the code that reads them to work out.

| Series | First day | Gaps and notes |
|---|---|---|
| `UST.3M`, `UST.6M`, `UST.1Y`, `UST.2Y`, `UST.3Y`, `UST.5Y`, `UST.7Y`, `UST.10Y` | 1990-01-02 | |
| `UST.30Y` | 1990-01-02 | not published from 2002-02-18 to 2006-02-08 |
| `UST.20Y` | 1993-10-01 | |
| `UST.1M` | 2001-07-31 | |
| `UST.2M` | 2018-10-16 | |
| `UST.4M` | 2022-10-19 | |
| `UST.1.5M` | 2025-02-18 | |
| `TIPS.5Y`, `TIPS.7Y`, `TIPS.10Y` | 2003-01-02 | real yields; publication began on 2004-01-02, with one year of history |
| `TIPS.20Y` | 2004-07-27 | real yields |
| `TIPS.30Y` | 2010-02-22 | real yields |

**Known the next session.** The Treasury says: "[Yield curve rates](https://home.treasury.gov/policy-issues/financing-the-government/interest-rate-statistics/treasury-yield-curve-methodology) are usually available at Treasury's interest rate website by 6:00 PM Eastern Time each trading day, but may be delayed due to system problems or other issues." That is after the funds close, so a day's rates sit on the stock exchange's next session. On five-minute bars they are there one session later still, as for every daily value. A longer delay on some past day cannot be seen in the files.

**Holidays.** The bond market is closed on some days the exchange is open, such as Columbus Day: there is no rate for that day, and nothing new on the bar after it. Rates of a day the exchange is closed are read on its next session; if that session also brings the rates of the day before, the later day's stay.

**Gaps stay gaps.** Columns are read by their header, and a blank cell is a missing row. A header the engine does not know, a page that is not a table of rates and a year without rates are errors. In the first week of January the new year may have no file yet, which is not one.

**Corrections and method.** On 2021-12-06 the Treasury replaced its quasi-cubic Hermite spline by a monotone convex method. It calls that a series break, says earlier rates "remain official", and gives [average differences](https://home.treasury.gov/policy-issues/financing-the-government/yield-curve-methodology-change-information-sheet) of -0.1 to 0.5 basis points for the nominal curve and -2.7 to -0.6 for the real one. Its pages say nothing about corrected values. A day keeps the rates of the first downloaded file that holds it, as first released; a changed file is stored beside the older one. History downloaded for the first time is as the Treasury shows it on that day.

A year is asked for again until it has been checked once after the January that follows it. `--refresh` asks for every year.

### Scheduled events

Nothing is downloaded. The series are computed with the curated zone, for the span of the daily bars.

| Series | The event |
|---|---|
| `OPEX` | monthly option expiry: the third Friday, or the session before it when the exchange is closed |
| `QOPEX` | the monthly expiry of March, June, September and December |
| `MONTH_END`, `QTR_END` | the last session of the month, of the quarter |
| `FOMC` | the last day of a scheduled Federal Reserve meeting, when its decision is announced |
| `CPI` | the scheduled release of the Consumer Price Index |
| `JOBS` | the scheduled release of the Employment Situation |

Each has two series: `X.TO`, the trading days still to come up to the next event, and `X.SINCE`, the trading days since the last. Both are 0 on the day itself. An event on a day the exchange is closed counts as the next session. Values are usable on their own day.

The Federal Reserve and Bureau of Labor Statistics days are a table in `engine/ingest/event_dates.py`, from 2007 to 2027, with links to the public pages it was read from. Days are **as scheduled**: a release that a government shutdown moved or cancelled counts on the day it was first scheduled for, and unscheduled meetings are left out. Add a year to the table when its schedule is published. The 2027 days are tentative.

One limit: the counts use the exchange calendar as it turned out, so an unscheduled closure shortens the counts before it by one day.

### Foreign holidays

On with `series.foreign_holidays: true`. Nothing is downloaded: the holidays are those of the package exchange_calendars. Seven exchanges, each with three series in trading days of the US exchange: `TOKYO_CLOSED`, `LONDON_CLOSED`, `FRANKFURT_CLOSED`, `HONG_KONG_CLOSED`, `SEOUL_CLOSED`, `TAIPEI_CLOSED`, `SAO_PAULO_CLOSED`.

| Series | On each US session |
|---|---|
| `X_CLOSED.TO` | sessions to the next one on which that exchange is closed |
| `X_CLOSED.SINCE` | sessions since the last one |
| `X_CLOSED.LENGTH` | how many US sessions in a row that next closure lasts, or the one under way |

Closures that came unannounced are left out of all three: typhoons in Hong Kong and Taipei, Tokyo's failed trading system of 2020-10-01 and London's closure for the Queen's funeral. The rule is that a closure the package keeps in a list of its own, outside its holiday rules, was not known, unless `engine/ingest/foreign_holidays.py` names it as planned. Two things remain. A holiday declared only weeks ahead, as Korea does at times and for elections, is counted down to from the start. And for a year whose list of closures around the New Year the package does not have yet, Taipei's rules stand in. Shanghai and Mumbai are left out, as the package knows their holidays only through 2026.

### Treasury auctions

`research ingest auctions` reads two public files of the Treasury: the [history of auctions](https://fiscaldata.treasury.gov/datasets/treasury-securities-auctions-data/) since 2006, which runs months behind, and the [tentative schedule](https://home.treasury.gov/policy-issues/financing-the-government/quarterly-refunding) for the half year ahead. `AUCTION.2Y`, `AUCTION.5Y`, `AUCTION.7Y`, `AUCTION.10Y` and `AUCTION.30Y` each have a `.TO` and a `.SINCE`, like the scheduled events. An issue that is reopened counts with its original maturity. Inflation-linked and floating-rate issues are left out.

**Known from the announcement.** An auction is announced up to eight days before it is held, usually three to eight. `.TO` has a value only from the announcement to the auction, for the newest days too, although the schedule names them earlier. Everywhere else it is empty, and the data check expects that.

**A hole at the start.** When the first schedule you download begins after the last auction in the history, the auctions in between are in neither file. `.SINCE` is then empty from there to the next auction on record, and `.TO` where a nearer auction may be missing. Both fill in once the history has caught up. Every schedule is kept, so this happens once, unless the download stops for months.

### Financial stress

`research ingest stress` downloads the [Financial Stress Index](https://www.financialresearch.gov/financial-stress-index/) of the US Office of Financial Research: `STRESS`, and four of the parts that add up to it, `STRESS.CREDIT`, `STRESS.FUNDING`, `STRESS.SAFE` and `STRESS.EM`. Its parts for shares and volatility are left out. Daily since 2000-01-03; 0 is the average level. The credit part is the nearest thing to credit spreads among the sources here.

A day is published two business days later, so its value is read from the second session after it. Publication began on 2017-10-25, and the values before were calculated later, each from data up to its own day. A day keeps its value as first downloaded: of a later file only the new days are stored.

### Currencies, gold and oil

`research ingest prices` needs `EODHD_API_KEY` and `series.prices.download: true`. It asks for one daily history for each line of `series.prices.codes`, which maps a series' name to EODHD's code. Add a line to add a series; no code is needed. Each is an index that begins at 100 on its first day from 2000 on (before that EODHD's spot rates have gaps of months) and follows the daily changes of the adjusted close, so splits and payouts are no jumps, and a later adjustment changes no earlier value.

| Series | What it is | Known |
|---|---|---|
| `DOLLAR`, `EURO`, `YEN`, `POUND`, `AUD`, `CAD`, `GOLD` | funds listed in the US, as stand-ins for what they hold: UUP, FXE, FXY, FXB, FXA, FXC, GLD | the same day, like a bar |
| `OIL` | USO. It holds futures and replaces them as they run out, and over long spans it has lost against the oil price | the same day |
| `USDCNY`, `USDKRW`, `USDMXN`, `USDBRL` | spot rates, how much one US dollar buys | the next session, as their day ends at another hour |

**Impossible days are left out**, by a rule that sees only the days before: a US fund more than half above or a third below its last value, anything else a quarter above or a fifth below, unless the next day agrees with the new level. The catalogue names them under `left_out`. The bounds are wide so that real shocks stay (the won moved 10% in a day in October 2008). A wrong day within them cannot be told from a shock on the day itself, so it stays, and `research check-data` lists the days whose move of more than 4% was undone the next day. That is also why the dollar is a fund here: EODHD's own dollar index jumps 5.8% on 2008-12-15, which did not happen.

### ORATS

Three series for each fund, from ORATS's [Data API](https://orats.com/docs/historical-data-api), `GET /datav2/hist/summaries` ("end of day SMV summary history"). One request returns a fund's whole history, which begins on 2007-01-03 for SPY. Field names are ORATS's own, from its [definitions](https://orats.com/docs/definitions).

| Series | What it is | ORATS's fields |
|---|---|---|
| `SPY.IV30` | 30-day implied volatility | `iv30d` |
| `SPY.IVTERM` | term slope: 90-day less 30-day implied volatility | `iv90d` − `iv30d` |
| `SPY.IVSKEW` | skew at 30 days: the 75 call delta (the put side) less the 25 call delta | `dlt75Iv30d` − `dlt25Iv30d` |

Volatilities are fractions: 0.105 is 10.5 percent a year. ORATS takes its picture of the market about a quarter of an hour before the close, so a value is known the same day, after the close. If a row says it was updated on a later day in New York, that later day is its known date. ORATS does not say when each day was first published or whether early history was recalculated, so the catalogue records no publication day and says why.

**Errors are left out.** ORATS's history holds a few impossible days: a fund's volatility many times its usual level for one day on which nothing happened. When the curated zone is built, a day's three values are left out if the fund's 30-day volatility is far from its last ten readings, the other funds do not share the move, and the fund's own price that day does not explain it (`engine/ingest/orats_check.py`). Only what was known on the day is used, because leaving a value out for being gone the next day would tell a signal what came next. The day then holds NaN, like any day on which nothing new became known, and its prices are untouched. No made-up number is put in its place. A reading with no recent level to compare it with is left out too: the first three of a history, and the first three after a gap of more than 60 days. The raw files keep everything, and `research check-data` gives the number of days left out of each series and the first of them; `left_out` in the curated index lists them all.

The check needs at least three other funds with a reading that day. A fund with thinly traded options loses many days (one in ten is a sign not to offer it): name the series you want in `config/universe.yaml` instead of the whole source.

**Read the terms before downloading.** The clauses that matter, from ORATS's [Terms & Conditions](https://orats.com/terms-conditions), last updated November 18, 2026:

- **Storage.** No clause deals with storing data on your own machine or in your own cloud storage. Clause 6.2 grants a "non-transferable, non-exclusive, revocable limited license to use the Service and Materials for its own internal business purposes only, during the term of, in strict accordance with, this Agreement". "Materials" includes data (clause 1.1).
- **Keeping it after cancelling.** Clause 6.3: "Upon termination of this Agreement for any reason, the license granted herein to Client shall immediately terminate; provided, however, that Client is permitted to retain the Materials provided by ORATS pursuant to this Agreement for use in Client's own internal business after termination of this Agreement."
- **Sharing.** Clause 5.1: the user is "to use the Service and the Materials solely for his/her own purposes, and not to distribute/redistribute the Service or the Materials, including the publications, to third parties, including other employees or agents of the Client". Clause 4.4 speaks of penalty payments for unauthorised distribution.

The terms do not mention language models. An agent sees charts and small tables made from the data, which reach the model's provider. Whether that is allowed under clause 5.1 is a question for ORATS. This is a reading of the terms, not legal advice.

To download, put your token in the instance's `.env` as `ORATS_API_KEY`, set `series.orats.download: true` in `config/data.yaml`, and run `uv run research ingest orats`. The token travels in the address, because that is how ORATS takes it, so no message or stored file holds an address.

## The data check

`research check-data` adds a section on series. A value known before the day it describes, or two values for one day, is a hard error. These are listed for you to explain: a gap of more than `quality.series_max_gap_days` days (7 in the template), a value outside the range the catalogue gives, a large move in a [price series](#currencies-gold-and-oil) that the next day undid, and a series without a catalogue entry or an entry without values.

## Adding a source

Write a module in `engine/ingest/` that stores the raw files with a manifest and has two functions: `inputs(storage)`, naming the raw files and their hashes, and `curated(storage)`, returning the rows, the catalogue entries and the inputs. Add it to `build_series` in `engine/curated.py`. Name it in `SOURCES` in `engine/series.py`. `engine/ingest/daily_files.py` has what small sources share: a client for public files and the raw files of the new days. Decide the known date first, and take the later day when in doubt. If the source revises its figures, store the figure as first released.
