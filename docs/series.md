# Series: data that is read and never held

A series is one number per day that is not a fund's bar: a volatility index, a fund's implied volatility, the trading days to the next option expiry. Submitted code reads it with `data.ref(name)`. It is not a symbol. It has no bars and no prices, it cannot be the fund of an outcome, and no strategy can hold it.

## Turning series on

1. In `config/data.yaml`, the section `series` says what is downloaded and built. `events: true` builds the scheduled events with the curated zone. Cboe's files need no credentials. The ORATS download is off until you turn it on (see [ORATS](#orats)).
2. Download, build and check:
   ```sh
   uv run research ingest cboe
   uv run research build-curated
   uv run research check-data
   ```
3. In `config/universe.yaml`, `series` lists what a run may read, by name or by whole source: `series: [cboe, events]` or `series: [VIX, OPEX.TO]`. It is empty in the template, so an instance has no series until its owner lists some. Of a source's per-fund series, a run gets those of its own universe's funds.

`list_universe` then shows a run the series it is offered.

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

Write the name out in full. A job is given only the series its code names, so the engine knows from the text which series a piece of code read. `data.ref_names` lists those it was given. The trial log records the names, and a signal's card holds the catalogue entry of each one.

`explore`, `chart` and `test_signal` take code that reads series. `chart` also plots one directly: `{"series": [{"ref": "VIX"}]}`. A strategy's `decide` is given no series. It reaches one through a registered signal that reads it.

**On five-minute bars** a daily value is there from the session after the one in which it became known, and holds for every bar of that session. A count of days to an event is therefore the one of the session before: `OPEX.TO` reads 1 on expiry day.

## Histories of unequal length

Each series enters with its own first day, and nothing is cut to the shortest. A signal's usable bars begin where the youngest series it reads begins, and its measurements say so (`usable_bars`, `coverage.first_usable_bar`).

A series is offered to a run only if it covers the signal-test block: the bars a finder never sees, on which each registered signal is measured once. It must begin on or before the finder's last day and reach the end of the block, give or take a week. The five-minute track has blocks of its own, so the same series may be offered on one track and not on the other. One that is not offered is not in the run's working copy, and `list_universe` gives the reason. The choice is made when the run starts and is kept in its record.

**The registration floor.** `min_independent_windows` in `config/research.yaml` is the fewest independent windows a signal needs in the finder's own data to be registered. A window is the stretch of bars an outcome covers; the count takes, in time order, those that do not overlap. A signal with a value on every bar has about one window for every *horizon* bars. A signal with a value only on expiry days has one for each expiry, if they lie further apart than the horizon. `independent_observations` in the measurements is the usable bars over the horizon, so it is lower for such a signal. On five-minute bars windows are counted in whole sessions, as there. `test_signal` returns the count and whether it is enough, and `register_signal` refuses a trial below the floor before any code runs, so no trial is counted.

The template sets it to 30. Ten years of bars less the 504 held back leave a finder about 2,000 bars:

| A signal with a value on every bar of | horizon 1 | horizon 5 | horizon 20 |
|---|---|---|---|
| the whole history (2,000 bars) | 2,000 | 400 | 100 |
| a series that starts two years late (1,500) | 1,500 | 300 | 75 |
| a series with six months (125) | 125 | 25: refused | 6: refused |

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

`research check-data` adds a section on series. A value known before the day it describes, or two values for one day, is a hard error. These are listed for you to explain: a gap of more than `quality.series_max_gap_days` days (7 in the template), a value outside the range the catalogue gives, and a series without a catalogue entry or an entry without values.

## Adding a source

Write a module in `engine/ingest/` that stores the raw files with a manifest and has two functions: `inputs(storage)`, naming the raw files and their hashes, and `curated(storage)`, returning the rows, the catalogue entries and the inputs. Add it to `build_series` in `engine/curated.py`. Decide the known date first, and take the later day when in doubt. If the source revises its figures, store the figure as first released.
