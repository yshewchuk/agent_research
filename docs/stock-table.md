# Daily US stock table

`research build-curated` builds `stocks_daily` when the lake contains EODHD end-of-day files. It needs no credential or download of its own. A lake without those files is unchanged. The table is for the engine alone. It stays out of run working copies, fund data and the series catalogue.

The reader in `engine/ingest/eodhd_stocks.py` converts raw files into one `Stock` at a time. It supplies an ID, dated as-traded prices and shares, split events with observation dates, an optional independent check of each interval's split ratio, and membership by year. The builder in `engine/stock_table.py` computes the returns, session counts and warnings and writes the Parquet files. Another source can supply the same inputs directly. The handoff is in memory.

## What one row means

There is one row for each observed stock and day, including dates outside its sample years and the last observations of failed companies. No row is added for a missing session. A last close says nothing about what holders received after delisting.

| Column | Meaning |
|---|---|
| `stock_id` | Stable unsigned 64-bit ID from the first eight bytes of SHA-256 of the full UTF-8 provider code. The build checks for collisions. A reused code and its predecessor ending in `_old` are distinct. |
| `date`, `known_date` | Trading date, usable after that day's close. |
| `open`, `high`, `low`, `close` | Prices as traded. |
| `volume`, `traded_value` | Shares on that day's basis, and close times those shares. |
| `close_return` | Close divided by the previous observed close on the current share basis, minus one. |
| `overnight_return` | Open divided by that same previous close, minus one. |
| `intraday_return` | Close divided by open, minus one. |
| `sessions_since` | Number of exchange sessions since this ID's previous row. One means consecutive sessions. Early closes count as one session. Missing for the first row or when either date is off the XNYS calendar. |
| `is_member`, `sample_part` | Membership for this calendar year alone, selected the previous December. The part is `most_traded`, `smaller` or null. A missing year's list gives false and null. |
| `return_flagged`, `flag_reason` | Whether the row needs attention before using it for a one-session return, and why. |

Returns are fractions. **Dividends are not removed.** A cash distribution can reduce the measured return. There is no filter on size, activity or security type. A code's absence from a symbols file does not remove its history. The table holds no names, ticker strings or adjusted closes. Its IDs identify provider codes, so continuity across renames and unlabelled ticker reuse cannot be established.

## Splits and warnings

For a split written as `4/1`, four new shares replace one old share. For each pair of rows, multiply all such factors in the interval **after** the previous date **through** the current date, even on dates with no bar. Divide the previous close by that product. Both endpoints of the intraday return already use the same units.

The provider reports volume on a later share basis. Divide it by the product of the factors **strictly after** each row in that price snapshot. This reverses the vendor's rescaling, including reverse splits. Rounding of reported shares cannot be undone. A missing or incorrect event can leave share counts and traded value wrong before it. The builder does not infer a replacement factor from prices.

- `no_previous` leaves the two returns needing a previous price empty. `bad_price` leaves the calculations missing that need an invalid price.
- `gap` keeps the measured change over multiple sessions. `off_calendar` means the interval cannot be counted. A more specific error takes precedence.
- `bad_split` marks an unusable ratio. `split_mismatch` marks a listed factor that disagrees by more than 15% with the change in adjusted close divided by close between the two observations. That comparison is made only within one price snapshot, so a common later rescaling cancels.
- `suspected_split` marks an unlisted overnight step near a common split ratio or its reciprocal. The open must be within 5% of the implied price, with reported share volume moving the other way by a factor over 1.2 and within 0.65 to 1.55 times the expected share ratio. If the adjusted price scale also shows the split within 5%, the volume may already be rebased. In that case the price tolerance is 10% and reported volume must be between half and twice the previous reading.

All three split warnings leave the close-to-close and overnight returns null. A valid intraday return survives. The warning is fallible. Genuine news can move price and volume together like a split, and a noisy or unusual split can go undetected.

## Snapshots and rebuilds

Under `raw/eodhd/`, the reader uses `sample/members-<date>.json.gz` by year and the per-code CSVs in `eod/` and `splits/`. It ignores the current symbol directory. The last ISO date in a key is its UTC download day. Within a day, a later numbered batch for a code supersedes an earlier one. The reader reverses volume adjustments using only that day's split list and only events effective by the download day. With a missing or null list it retains the reported shares, which can still be adjusted.

Across days, the first observation of each bar or year's membership wins. Each new split list is a complete replacement for its code. The reader records when each new ratio, correction or retraction was first seen. The builder uses the last version available by the closing observation of the interval containing the event. A late report cannot revise a return or warning for an interval that already ended.

There is no publication time in the supplied CSVs. For the initial history the build assumes splits were known on their effective date. It cannot reconstruct a late publication predating the first snapshot, distinguish revisions within a snapshot, or preserve earlier knowledge if the only raw file is overwritten. Replacing a file in place rebuilds from that corrected history. The same raw files give the same results on a fresh build.

The reader uses the downloader's manifest hashes when present and verifies them when reading raw files. Otherwise it hashes the raw files directly. When an input changes the builder rechecks histories across year boundaries and writes only years with changed records. Local temporary disk holds CSVs and yearly records. Each year's Parquet file is sorted by date then ID. Prices, shares and traded value are 64-bit, returns are 32-bit, and repeated labels use dictionary encoding. An engine reader can project only the fields it needs, read batches in year order and carry the final partial day into the next batch. No selector or agent interface is included.

Run `uv run python -m tests.study_stock_table` on Linux to reproduce the synthetic warning and performance measurements. The timing starts with local raw files already present. Peak process memory includes generating them, and the read measures a local scan immediately after writing.
