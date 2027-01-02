# Daily US stock table

`research build-curated` builds `stocks_daily` when the lake contains EODHD end-of-day files. It needs no credential or download of its own. `research daily` adds the [new days](#new-days). A lake without those files is unchanged. The table is for the engine alone. It stays out of run working copies, fund data and the series catalogue.

The reader in `engine/ingest/eodhd_stocks.py` converts raw files into one `Stock` at a time. It supplies an ID, dated as-traded prices and shares, split events with observation dates, an optional independent check of each interval's split ratio, the days on which the source's prices change basis, and membership by year. The builder in `engine/stock_table.py` computes the returns, session counts and warnings and writes the Parquet files. Another source can supply the same inputs directly. The handoff is in memory.

## What one row means

There is one row for each observed stock and day, including dates outside its sample years and the last observations of failed companies. No row is added for a missing session. A last close says nothing about what holders received after delisting.

| Column | Meaning |
|---|---|
| `stock_id` | Stable unsigned 64-bit ID from the first eight bytes of SHA-256 of the full UTF-8 provider code. The build checks for collisions. A reused code and its predecessor ending in `_old` are distinct. |
| `date`, `known_date` | Trading date, usable after that day's close. |
| `open`, `high`, `low`, `close` | Prices as traded. |
| `volume`, `traded_value` | Shares on that day's basis, and close times those shares. Traded value is missing when the price scale is suspect, when a large later split's volume or price basis is not known, or when the close or volume is unusable. |
| `close_return` | Close divided by the previous observed close on the current share basis, minus one. |
| `overnight_return` | Open divided by that same previous close, minus one. |
| `intraday_return` | Close divided by open, minus one. |
| `sessions_since` | Number of exchange sessions since this ID's previous row. One means consecutive sessions. Early closes count as one session. Missing for the first row or when either date is off the XNYS calendar. |
| `dividend` | Cash paid since the previous row, as a fraction of the previous close: add it to `close_return` for the return with dividends. Zero when none was paid, missing when [it cannot be told](#dividends). |
| `dividend_flagged` | Whether the source shows a payment that is impossible. `dividend` is then missing. |
| `is_member`, `sample_part` | Membership for this calendar year alone, selected the previous December. The part is `most_traded`, `smaller` or null. A missing year's list gives false and null. |
| `return_flagged`, `flag_reason` | Whether the row needs attention before using it for a one-session return, and why. |

Returns are fractions. **The three returns are of the price alone.** A cash distribution lowers them by what `dividend` gives back. There is no filter on size, activity or security type. A code's absence from a symbols file does not remove its history. The table holds no names, ticker strings or adjusted closes. Its IDs identify provider codes, so continuity across renames and unlabelled ticker reuse cannot be established.

## Splits and warnings

For a split written as `4/1`, four new shares replace one old share. For each pair of rows, multiply all such factors in the interval **after** the previous date **through** the current date, even on dates with no bar. Divide the previous close by that product. Both endpoints of the intraday return already use the same units.

EODHD adjusts pre-split reported volume for most later splits, but leaves some splits already on the as-traded basis. Both the sample chooser (`engine/ingest/eodhd_sample.py`) and this table reader use one shared rule (`engine/ingest/eodhd_volume.py`) per stock and split:

- Splits with factor under `3` (such as 2-for-1 or 3-for-2) cannot be reliably told apart from normal month-to-month volume variation. They always use the **safe side** — whichever basis gives the smaller pre-split volume (`adjusted` for forward splits `r > 1`, `unadjusted` for reverse splits `r < 1`) — and leave `traded_value` populated.
- For each split (or gap group of splits with no traded bars between them) with factor at least `3`, the reader compares up to 30 traded bars strictly before the split against up to 30 traded bars on or after it (stopping at neighbouring splits, so later splits cancel out). If EODHD adjusted volume, reported share volume stays level and reported traded value jumps by `1 / r`; if EODHD left volume as traded, reported share volume jumps by `r` and reported traded value stays level.
- Choosing the risky (larger-volume) basis requires both share volume and traded value to agree strongly, and to be level on that basis within a factor of 3. When they disagree, sit in the ambiguous middle, or lack bars on either side (for instance a 1-for-12,500 cash-out with no post-split trading), the split is `undecided`: `volume` keeps the safe side, and `traded_value` is marked missing on every non-zero-volume bar strictly before that split.
- The risky basis holds back to the last day before the split on which volume, seen on that basis, falls for good by about the split's ratio (medians of 120 traded bars on each side). A history can change its basis there without any split. Bars before that day are `undecided`.
- Where several splits with no traded bar between them are decided together, a bar between them that has shares but no usable price is divided only by the splits after it.
- Prices are documented as traded, but some series come with the close adjusted already, mostly tiny companies with extreme reverse splits. Across a split with factor at least `3`, the median close of the five nearest traded bars on each side must move by the split's ratio. When it stays level, lies near the middle, or one side has no bars, `traded_value` is missing before the split. The prices themselves are left as received.
- **Bookkeeping only, not lookahead:** reading up to 30 bars on or after a split date, or a later split's ratio for a [change of price basis](#changes-of-price-basis), repairs or rejects the provider's split bookkeeping and nothing else. It never judges the stock, and no price, return, volume or flag from later days reaches an earlier row (or the sample choice). The one mark a later split can leave on an earlier row's returns is on the day the provider's prices change basis for it.

Rounding of reported shares cannot be undone. A missing or incorrect event can leave share counts and traded value wrong before it. The builder does not infer a replacement factor from prices.

- `no_previous` leaves the two returns needing a previous price empty. `bad_price` leaves the calculations missing that need an invalid price.
- `zero_volume` keeps the reported prices but leaves all returns empty. With a valid close, traded value is zero. The next row gets `previous_zero_volume` and can have an intraday return, but no return based on the untraded close.
- `gap` keeps the measured change over multiple sessions. `off_calendar` means the interval cannot be counted. A more specific error takes precedence.
- `bad_split` marks an unusable ratio. `split_mismatch` marks a listed factor that disagrees by more than 15% with the change in adjusted close divided by close between the two observations. That comparison is made only within one price file, so a common later rescaling cancels. For two rows from different files it is the later file, if it has both days.
- `suspected_split` marks an unlisted overnight step near a common split ratio or its reciprocal. The open must be within 5% of the implied price, with reported share volume moving the other way by a factor over 1.2 and within 0.65 to 1.55 times the expected share ratio. If the adjusted price scale also shows the split within 5%, the volume may already be rebased. In that case the price tolerance is 10% and reported volume must be between half and twice the previous reading.

All three split warnings leave the close-to-close and overnight returns null. A valid intraday return survives. The warning is fallible. Genuine news can move price and volume together like a split, and a noisy or unusual split can go undetected.

### Price scale changes

After applying known splits, a price ratio above 25 or below 1/25 in any of the three return intervals triggers `price_scale`. This threshold allows a 95% fall or a twentyfold rise. Genuine moves beyond it are lost. A suspected unlisted split cannot explain away a scale warning.

The warning starts on the day of the move. At each subsequent close, the builder compares the price with the pre-move close on the current share basis. It flags up to five observations in total, ending with the first close back within a factor of two of the old level. The move back is unreliable too. If the level persists, normal comparisons resume after the fifth observation. Without a usable prior close, an extreme intraday change flags just that bar. A later recovery never revises an earlier row. Changes below the threshold or long stretches of bad prices can go undetected.

All three returns and `traded_value` are missing on these rows, including the return to the old level. This keeps a suspect price out of traded-value rankings. The observed prices and volume remain available for inspection.

### Changes of price basis

A few series change between as traded and adjusted for a large later split on a day without any split, and often back a year or so later. With a later 1-for-15 split that day shows a false fall of 93% or a false fifteenfold rise. The adjusted close does not show it, because EODHD multiplies the close by the later splits either way, so both jump. `price_switches` in `engine/ingest/eodhd_volume.py` finds these days in each price file. All of this must hold:

- **Size:** the open and the close both move from the previous traded close by the ratio of the stock's own later splits, within a factor of 1.25. Only splits in that file's list with a factor of at least `3` count: one of them, or several in a row.
- **A calm stock:** no other day within 30 traded bars on either side moves by more than a factor of 1.7. A stock that jumps again and again keeps its returns.
- **No rush of volume:** the day's reported volume is at most 3 times its median over the 30 traded bars before. The volume can change basis on the same day and grow by the split's factor too. A rise may therefore have a volume of up to 3 times that factor, if it takes back an earlier change for the same splits, or if volume then stays near the new level (median of 120 traded bars). A fall needs both, since a real crash comes with heavy volume.

Prices that are still adjusted when the split comes change basis on that day: the listed split does not show in the price. There the size alone decides.

The row on which the basis changes gets `price_scale` and no returns. The label is shared on purpose: one of its own would tell a strategy that the stock splits later. The days between two changes are on one basis, so their returns stay. `traded_value` is missing on every row before the last change, since the volume can change basis on the same days, and up to the split itself if the prices are adjusted until then or the last change is less than 30 traded bars before it. If a change fits more than one reading of the later splits, the latest of their days counts, so `traded_value` can be missing for longer than needed. The prices are left as received.

In the merged history a row can follow one from another price file. The later file normally has its own close for both days. How far the kept closes are from these is taken together with any change found within the later file. If more than a factor of 1.7 remains, the two rows are on different bases, and the later row gets `price_scale` and no returns. If the two cancel, the return stays.

A real move of a later split's size on ordinary volume, in an otherwise calm stock, looks the same and is lost. These changes stay in: a first fall on which the volume grows by the factor, a stretch shorter than 30 traded bars, a change in a stock that jumps a lot, one that also includes a later split under factor `3`, and one between two price files of which the later lacks one of the two days.

## Dividends

EODHD's adjusted close is the raw close divided by all later splits and lowered by all later dividends. Before an ex-day it is lower by the fraction of the previous close that was paid. Between two neighbouring days of one file everything later cancels out, and the ratio of adjusted to raw close grows by the day's split factor and by 1 / (1 - fraction). `dividend` is that fraction. It is taken from the first whole history that holds both days, so a later download does not change a value, and it uses the same split factors as the returns. There is one rare exception: a later history that fills a gap in the earlier one with an impossible fall (see below) raises the bar for the rows after it, and can turn a small dividend there into zero.

- **Rounding is not a dividend.** The reader takes adjusted closes to have four decimals. A change counts only when it is larger than the rounding of both closes can explain, plus a hundredth of a percent. With a large later split the adjusted closes are small numbers and small dividends are lost. Where rounding could explain 1% or more, `dividend` is missing.
- **Impossible changes are flagged, not used.** Nothing but a split lets the ratio fall, so a fall beyond what rounding both the adjusted closes and closes in cents explains is an error of the source. For 20 rows from any such fall, however small, a rise must be twice as large to count: the error may be taken back, or the series be noisy. A payment above 10% must show in the price: the open or the close has to have fallen by at least half of it.
- **Across missing sessions a payment is unknown.** It would be a fraction of a close that is not in the files. `dividend` is then missing and not flagged, and stays zero where nothing was paid.
- **It goes with the return.** Where `close_return` is missing, so is `dividend`. Other columns and their flags do not depend on it.
- **What the source treats as a dividend counts as one**, such as a spin-off that it takes out of the adjusted close. So does a small stock split that it adjusts for and does not list.

Days that came one by one in the daily update have no dividend at first. Each file of a single day is fetched before any later adjustment, so its adjusted close is the raw one and two of them show nothing. The values appear at the next build after the stock's whole history was fetched again, for whatever reason. Earlier rows then change from missing to a number and in nothing else. No command fetches the whole sample again yet; it would cost 2 EODHD calls a stock. The other way is the day's dividends of the whole market from the endpoint that gives the splits, at 100 calls a session. The update does not ask for them, and this has not been tried.

## Snapshots and rebuilds

Under `raw/eodhd/`, the reader uses `sample/members-<date>.json.gz` by year, the per-code CSVs in `eod/` and `splits/`, and the single days in `daily/`. It ignores the current symbol directory. The last ISO date in a key is its UTC download day. Within a day, a later numbered batch for a code supersedes an earlier one. The reader reverses volume adjustments using only that day's split list and only events effective by the download day. With a missing or null list it retains the reported shares, which can still be adjusted.

Older EODHD downloads can contain exactly `Value\n` for a missing price history. The reader treats it like null. An unexpected header still fails the build. A close of `999999.9999` is a provider placeholder. The reader clears all prices on that row, including the adjusted price used in split checks, while retaining the day and volume. The next close cannot be compared with the placeholder.

Across days, the first observation of each bar wins. For sample membership, the latest `sample/members-<date>.json.gz` for each year wins, so re-choosing a year with repaired rules updates `is_member` and `sample_part`. Each new split list is a complete replacement for its code. The reader records when each new ratio, correction or retraction was first seen. The builder uses the last version available by the closing observation of the interval containing the event, or by the download that first brought that observation. A late report cannot revise a return or warning for an interval that was already there.

There is no publication time in the supplied CSVs. For the initial history the build assumes splits were known on their effective date. It cannot reconstruct a late publication predating the first snapshot, distinguish revisions within a snapshot, or preserve earlier knowledge if the only raw file is overwritten. Replacing a file in place rebuilds from that corrected history. The same raw files give the same results on a fresh build.

### New days

`research daily` keeps the year's sample up to date (`engine/ingest/eodhd_daily.py`). For each new session it downloads two whole-market files, the prices and the splits, at 100 EODHD calls each, and once a run the list of renamed codes for 1 call. It stores the rows of the sample as `daily/<day>_<fetched>.csv.gz`. The rest of the market is not kept.

| | EODHD calls |
|---|---|
| A normal evening | 201, plus 2 for each stock fetched whole |
| N missed sessions, caught up in the evening | 200 N + 1, plus the same |
| The same before the open of a session | 100 more, for the splits of that session |
| More missed sessions than a hundredth of the sample (15 of 1,500 stocks) | 2 for each stock, 3,000 in all |
| Asking for each of 1,500 stocks every day, for comparison | 3,000 |
| Nothing new | 0 |

**One price basis.** A row is added as sent only if it continues what is held: a price on the session before, no split since, and a close within a factor of 1.3 of the last one. Otherwise the stock's whole history and split list are fetched, and the new row comes from there. The table then has both days in one file and can tell a split, a [change of basis](#changes-of-price-basis) or a large correction from a real move. This also covers a stock that comes back after missing days. A split that the whole-market list has and the stock's own list lacks holds the stock back for up to seven days, because it would show as a return. A smaller correction of an earlier day is not looked for: the first observation of a bar stays anyway.

**Late and missing prices.** A session is stored once 90% of the stocks priced on the session before are there. Until then, nothing is stored for it or a later one, and the summary says `Stocks behind`. A stock that is missing gets one more try, whole, in the first run on a later day. Then it stays missing until it has a price again. Nothing is filled in: `sessions_since` shows the gap. A session without prices three days later is passed over and named in the summary.

**Renamed stocks.** EODHD moves the whole history to the new code. When that history has the closes held for the old code, the new code takes its place in the year's sample, for all of the year. The rows of the old code stay, no longer as a member.

**A new year.** Its sample is chosen from the December before, which takes 100 calls for each of its sessions and one for the split list of every stock that traded in them, and gives a report that should be read. The daily update does not do that by itself. In January it completes the old year, then adds no stock prices and asks for `research ingest eodhd-sample` in its summary. The first run after that adds the sessions since.

The files of single days hold prices and volume as traded, because the stocks with a split up to the day of the download are not in them. Run one EODHD command at a time.

### Reading and rebuilding

The reader uses the downloader's manifest hashes when present and verifies them when reading raw files. Otherwise it hashes the raw files directly. When an input changes the builder rechecks histories across year boundaries and writes only years with changed records. It reads all histories again for that, about 14 ms of processor time for each stock with 20 years (measured on 500 stocks, so some 70 seconds for 5,000; the dividends have since added about 2 ms), and nothing when no file was added. Local temporary disk holds CSVs and yearly records. Each year's Parquet file is sorted by date then ID. Prices, shares and traded value are 64-bit, returns are 32-bit, and repeated labels use dictionary encoding. An engine reader can project only the fields it needs, read batches in year order and carry the final partial day into the next batch. The optional [stock group tool](series.md#stock-groups) uses only anonymous arrays in a separate sandbox job.

### The copies on this machine

A remote lake is paid by the byte, and its connection can fail. So the instance keeps what it reads more than once in `cache/kept_files/` (`engine/kept_files.py`): the curated store, and the raw files and manifests that the daily build reads back. That covers every dataset and not the stock table alone. Files that are read once stay out: `raw/external/`, one-minute bars, bulk downloads and the copies of the ledger.

- **Is it still the same file?** A file is kept under its checksum and compared with it at every read. Where an index or a manifest names the checksum, the file is read from the disk without a request. Otherwise the storage is first asked for the checksum of what it holds now, which costs one small request and no download. A file that does not match is removed and fetched again.
- **What this machine writes** is kept as it is written, so the next build and the next session do not fetch it.
- **One fetch at a time.** When two processes need the same file, one fetches it and the other waits.
- **A run keeps its table.** It goes on with the index it started with when a new version is built, as long as the files it needs are kept or have not changed. A file that changed before anybody had fetched it is gone, and the call fails.
- **Files of one index only.** Every file of a working copy is compared with the checksum in the index. Where a build is replacing files at that moment and the old ones are not kept, the copy is begun again from a fresh index, once. Then it stops and says that the store is being rebuilt. No failure of a signal or strategy is recorded.
- **Private.** Only root can enter the folder, and no job in the sandbox can read it. The cap is applied when a working copy is made, as before.

What goes, and when:

| What | When it is removed |
|---|---|
| An old version of a raw file | as soon as a newer one is kept |
| An old version of a file of the store | at the next clean-up, once a new index is there too, unless the index of an open run names it, or one that was read within the hour. A run that began more than two days ago counts as ended. |
| A file that nobody used | after 14 days |
| The files unused for longest | when the folder would pass `kept_files_limit_mb` (4 GB unless you set it), but none that an open run may still read |
| Half-written files of a stopped machine | at the next clean-up |

A clean-up takes place at most once an hour when a session or a check starts, and in every daily update. Nothing more is kept when less than 5 GB would be left free on the disk. A full or failing disk costs a download and never a result. 4 GB leave room for all that is read regularly with a full stock table, and for a second version of that table while open runs still use the old one.

A lake on this machine is read where it lies. So is that of a trial's throwaway instance, which keeps no copy either. `research purge-data` removes the folder with the rest of the cache.

`research daily` ends with four lines about this. None of them names a file of the lake.

- **Kept files**: what the folder takes, and what was removed. The update also removes the working copies that a stopped machine left behind, but never one of an open run.
- **Session reports**: what the [full results behind summaries](simulator.md#summaries-and-reports) take, and how much was deleted.
- **Downloaded**: what came from the remote lake in the last 24 hours and this month, the kind of command that fetched most, and how much was read from the disk instead. The counts lie in `reports/downloads.json`.
- **Disk**: what the instance takes by part, how much it grew since the day before, what the [prepared sandboxes](../README.md#runner-setup) take, and what is free. The ledger, all other reports and the transcripts of sessions are never removed by themselves, so this line shows when they need your attention.

`downloads_warn_gb`, `disk_free_warn_gb` and `disk_growth_warn_gb` in `config/data.yaml` set when a line also appears under "Needs attention".

Run `uv run python -m tests.study_stock_table` on Linux to reproduce the synthetic warning, dividend and performance measurements. The timing starts with local raw files already present. Peak process memory includes generating them, and the read measures a local scan immediately after writing.
