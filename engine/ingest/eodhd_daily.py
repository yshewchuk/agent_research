"""New days for the stock sample of the year (`eodhd_sample.py`), a step of `research daily`.

    1  every new session: the prices of the whole market, of which the sample's rows are kept     100 calls
    2  every new session: the splits of the whole market                                          100 calls
    3  the US codes renamed lately, once a run with a new session                                 1 call
    4  the whole history and split list of each stock whose own row cannot simply be added        2 calls each

A row is added as sent only when it continues what is held: the stock had a price on the session
before, no split is listed since, and the close is within a factor of `JUMP` of the last one. Else the
stock is fetched whole, with its row for the new day, so that the table can compare two days within
one file (`eodhd_stocks.py`). This covers splits, changes of price basis, large corrections, stocks
that come back after missing days and those new to the sample. Asking for every stock on its own
would cost 2 calls each a day. When more sessions are missing than that would cost, it is done.

Files: `daily/<day>_<fetched>.csv.gz`, the sample's rows of one session. It is written after the whole
histories of that run, so a run that is stopped half-way asks again only for what is not yet held.
A file that is written is never changed. What is still missing for a day afterwards stays missing,
unless the stock's whole history is fetched for another reason and has it.

A session's prices are taken once 90% of the stocks priced on the session before are there. Until
then nothing is stored for it or a later one. After `RECENT_DAYS` half is enough, and with less the
session is passed over. A stock that is missing gets one second try, whole, by the
first run on a later day. After that it counts as gone until it has a price again.

A year without a sample gets no prices: choosing one takes a call for every stock that traded in the
December, and its report should be read, so that is left to `research ingest eodhd-sample`. The days since are then caught up.
"""
from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path

from ..cache import Cache
from ..sessions import sessions_between
from ..storage import Storage
from ..util import canonical_json
from .eodhd import RECENT_DAYS, ROOT, DailyLimitReached, EodhdClient, EodhdError, RawZone, check_csv, fetched_on, rows
from .eodhd_sample import BULK_CALLS, CODES_A_FILE, SAME_DAYS, SAME_SHARE, _one_price, _Sample, split_ratios
from .eodhd_volume import read_bars

COLUMNS = ("Code", "Ex", "Date", "Open", "High", "Low", "Close", "Adjusted_close", "Volume")
JUMP = 1.3                   # a larger move of the close is checked against the whole history
PUBLISHED = 0.9              # of the stocks priced on the session before: with fewer, a day is not complete yet
FOR_EACH_DAY = BULK_CALLS     # stocks in the sample for each missing day: with fewer, 2 calls a stock cost less
SPLIT_WAIT = 7               # days that a stock waits for its own split list to show a split of the whole market's
ONE_DAY = timedelta(days=1)


def has_sample(storage: Storage) -> bool:
    return bool(storage.list(f"{ROOT}/sample"))


def _last_bar(text: str) -> str | None:
    """'<day> <close>' of the last row of a history."""
    row = next(rows(text.split("\n", 1)[0] + "\n" + text.rstrip().rsplit("\n", 1)[-1]), None)
    return f"{row['date']} {row['close']}" if row else None


def _usable(row: dict[str, str]) -> bool:
    """Whether the table can read the row, and it has a close. A stock without a usable one counts as missing."""
    try:
        return all(0 <= float(row[name.lower()]) < math.inf for name in COLUMNS[3:]) and float(row["close"]) > 0
    except (KeyError, ValueError):
        return False


class _Update:
    def __init__(self, client: EodhdClient, raw: RawZone, settings: dict, end: date):
        self.client, self.raw, self.end = client, raw, end
        self.sample = _Sample(client, raw, settings)
        self.today = client.exchange_day()
        self.held: dict[str, tuple[str, float]] = {}     # {code: (last day, its close)}
        self.whole: dict[str, str] = {}                  # {code: why it was fetched whole}
        self.caught_up = 0                               # stocks fetched whole because of many missing days
        self.renamed: dict[str, str] = {}
        self.passed_over: list[date] = []
        self.through: date | None = None
        self.closes: dict[str, float] = {}               # of the whole market on the last day asked for
        # Splits of the whole market's list that the stock's own list lacked, {code: {day: ratio}}
        self.unlisted: dict[str, dict[str, float]] = {
            code: due for code, due in raw.manifest.data.get("unlisted_splits", {}).items() if self._recent(due)}
        raw.manifest.data["unlisted_splits"] = self.unlisted
        self.single = self._last_single_days()

    def codes(self, year: int) -> set[str]:
        return {c for group in self.sample.members.get(str(year), {}).values() for c in group}

    def _last_single_days(self) -> dict[str, tuple[str, float]]:
        """{code: (day, close)}, the last in the files of single days. The manifest has them, unless a run
        was killed before it could save it."""
        keys, noted = self.raw.keys("daily/"), self.raw.manifest.data.get("daily") or {}
        if noted.get("files") == len(keys):
            return {code: (bar.split(" ")[0], float(bar.split(" ")[1])) for code, bar in noted["last"].items()}
        return {row["code"]: (row["date"], float(row["close"])) for key in keys for row in rows(self.raw.read(key))}

    def save(self) -> None:
        self.raw.manifest.data["daily"] = {"files": len(self.raw.keys("daily/")),
                                           "last": {code: f"{day} {close}" for code, (day, close) in self.single.items()}}
        self.raw.save()

    def _recent(self, splits: dict[str, float]) -> dict[str, float]:
        first = str(self.today - timedelta(days=SPLIT_WAIT))
        return {day: ratio for day, ratio in splits.items() if day >= first}

    # what is held
    def read_held(self, codes: set[str]) -> None:
        latest = self.raw.latest("eod")
        for code in sorted(codes & latest.keys()):
            entry = self.raw.files[latest[code]]
            if "last" not in entry:      # noted in the manifest, since the first files are large
                texts = json.loads(self.raw.read(latest[code]))
                entry["last"] = {c: bar for c, text in texts.items() if text and (bar := _last_bar(text))}
            if bar := entry["last"].get(code):
                day, close = bar.split(" ")
                self.held[code] = day, float(close or "nan")
        for code in codes & self.single.keys():
            self.held[code] = max(self.held.get(code, ("", 0.0)), self.single[code])

    def last_day(self, codes: set[str]) -> date | None:
        """The last day that half of the stocks have or have passed. The others are seen to one by one."""
        days = sorted(self.held[c][0] for c in codes & self.held.keys())
        if 2 * len(days) <= len(codes):
            return None
        last = date.fromisoformat(days[len(days) // 2])
        if last.year == self.end.year and not self.codes(last.year):      # whole histories pass the sample's own year
            last = sessions_between(date(last.year - 1, 12, 20), date(last.year - 1, 12, 31))[-1]
        return last

    # downloads
    def fetch_whole(self, why: dict[str, str], splits: dict[str, dict[str, float]]) -> None:
        """Fetch the split list, then the history of each stock. Without a list of the same UTC day, or
        while a split in `splits` is not in that list, there is no history yet: the split would show as
        a return."""
        self.whole |= why
        codes = sorted(why)
        for i in range(0, len(codes), CODES_A_FILE):
            batch, stored = codes[i: i + CODES_A_FILE], False
            while not stored:
                day = self.client.today()
                if self.sample.fetch_batch("splits", batch, day):
                    stored = self.sample.fetch_batch("eod", self._with_splits(batch, splits, day.isoformat()), day)
        self.read_held(set(codes))

    def _with_splits(self, codes: list[str], splits: dict[str, dict[str, float]], today: str) -> list[str]:
        latest, ready = self.raw.latest("splits"), []
        texts = dict(self.raw.texts("splits", codes))
        for code in codes:
            if code not in latest or fetched_on(latest[code]) != today:
                continue
            listed = dict(split_ratios(texts[code] or "") or ())
            # A split of today, before its session has ended, has no price yet that shows its basis. Of one
            # whose ratio is unreadable in the market's list only the day can be looked for.
            due = {d: r for d, r in self._recent(self.unlisted.get(code, {}) | splits.get(code, {})).items()
                   if d > str(self.end) or not (math.isclose(listed.get(d, 0), r, rel_tol=0.01) if r else d in listed)}
            self.unlisted.pop(code, None)
            if due:
                self.unlisted[code] = due
            else:
                ready.append(code)
        return ready

    def _market(self, day: date, what: str, **params) -> str:
        what = f"the {what} of {day}"
        body = self.client.get("eod-bulk-last-day/US", what, BULK_CALLS, date=day.isoformat(), fmt="csv", **params)
        return check_csv(body or b"", "date", what)

    def fetch_prices(self, days: list[date]) -> dict[date, dict[str, dict[str, str]]]:
        """{day: {code: row}} for the sample, up to the first day that is not published in full."""
        out, before = {}, {c for c, (day, _) in self.held.items() if day == str(self.through)}
        for day in days:
            # EODHD answers for the nearest earlier day when it has nothing for the one asked for.
            closes, found, codes = {}, {}, self.codes(day.year)
            for row in rows(self._market(day, "prices")):
                if row["date"] == str(day) and _usable(row):
                    closes[row["code"]] = float(row["close"])
                    if row["code"] in codes:
                        found[row["code"]] = row
            expected = before & codes
            share = len(expected & found.keys()) / len(expected) if expected else float(bool(found))
            if share < PUBLISHED and self.today - day <= timedelta(days=RECENT_DAYS):
                break
            if share < 0.5:
                self.passed_over.append(day)
                continue
            out[day], before, self.closes = found, set(found), closes
        return out

    def fetch_market_splits(self) -> dict[str, dict[str, float | None]]:
        """{code: {day: ratio, or None if unreadable}} since the last day held, today included: EODHD
        adjusts the volume of the days before a split."""
        out: dict[str, dict[str, float | None]] = {}
        for day in sessions_between(self.through + ONE_DAY, self.today):
            for row in rows(self._market(day, "splits", type="splits")):
                if row["date"] == str(day):
                    ratio = split_ratios(f"date,split\n{day},{row.get('split')}")
                    out.setdefault(row["code"], {})[str(day)] = ratio[0][1] if ratio else None
        return out

    def follow_renames(self, year: int, splits: dict[str, dict[str, float | None]]) -> None:
        """Put the new code of a renamed stock in its place in the sample of the year, when its history
        carries the closes held under the old one."""
        try:
            body = self.client.get("symbol-change-history", "the renamed codes", 1, fmt="csv",
                                   **{"from": str(self.through - timedelta(days=10)), "to": str(self.today)})
            listed = list(rows(check_csv(body or b"", "old_symbol", "the renamed codes")))
        except DailyLimitReached:
            raise
        except EodhdError:           # not in every plan: such a stock then ends with its old code
            return
        codes = self.codes(year)
        new_codes = {r["old_symbol"]: r["new_symbol"] for r in listed if r["old_symbol"] in codes & self.held.keys()
                     and r["new_symbol"] in self.closes.keys() - codes}
        # A stock sent under both codes keeps the old one. A different price there is another company's.
        new_codes = {old: new for old, new in new_codes.items() if old not in self.closes
                     or not _one_price(self.closes[old], self.closes[new])}
        if not new_codes:
            return
        # a split may be listed under either code
        self.fetch_whole({new: "new code" for new in new_codes.values()},
                         {new: self.unlisted.get(old, {}) | splits.get(old, {}) | splits.get(new, {})
                          for old, new in new_codes.items()})
        for old, new in new_codes.items():
            held = sorted(self._closes(old).items())[-SAME_DAYS:]
            theirs = self._closes(new)
            same = sum(d in theirs and _one_price(close, theirs[d]) for d, close in held)
            if len(held) == SAME_DAYS and same >= SAME_SHARE * SAME_DAYS:
                self.renamed[old] = new
        if self.renamed:
            groups = self.sample.members[str(year)]
            self.sample.members[str(year)] = {
                name: [self.renamed.get(c, c) for c in group] for name, group in groups.items()}
            self.raw.write(f"sample/members-{self.client.today()}", ".json.gz", canonical_json(self.sample.members))

    def _closes(self, code: str) -> dict[str, float]:
        out = {}
        for key in self.raw.keys("daily/"):
            out |= {row["date"]: float(row["close"]) for row in rows(self.raw.read(key)) if row["code"] == code}
        for _, text in self.raw.texts("eod", [code]):
            days, closes, _ = read_bars(text or "")
            out |= dict(zip(map(str, days), closes.tolist()))
        return out

    # the run
    def run(self) -> None:
        codes = self.codes(self.end.year) or self.codes(self.end.year - 1)
        self.read_held(codes | self.codes(self.end.year - 1))
        self.through = self.last_day(codes)
        if self.through is None:
            return
        self.try_late_again()
        days = self.new_days()
        most = max(1, len(codes) // FOR_EACH_DAY)
        if len(days) > most:
            wanted = {c for day in days for c in self.codes(day.year)}
            behind = {c for c in wanted if self.held.get(c, ("",))[0] < str(days[-most])}
            waiting = behind & self.unlisted.keys()              # these still wait for their own split list
            self.sample.fetch_histories(behind - waiting, self.client.today().isoformat())
            self.fetch_whole(dict.fromkeys(waiting, "split"), {})
            self.caught_up = len(behind)
            self.read_held(behind)
            self.through = self.last_day(codes) or self.through
            days = self.new_days()
        prices = self.fetch_prices(days)
        if not prices:
            return
        splits = self.fetch_market_splits()
        self.follow_renames(max(prices).year, splits)
        self.add(prices, splits)

    def new_days(self) -> list[date]:
        return [d for d in sessions_between(self.through + ONE_DAY, self.end) if self.codes(d.year)]

    def try_late_again(self) -> None:
        """Some stocks are sent hours after the others, over the counter ones only the next morning."""
        last = str(self.through)
        if self.today <= self.through or self.raw.manifest.data.get("late_tried") == last:
            return
        # `late_since`: where the run that stored the last sessions began, since a stock can miss all of them
        noted = self.raw.manifest.data.get("late_since") or {}
        before = (noted["day"] if noted.get("through") == last
                  else str(sessions_between(self.through - timedelta(days=10), self.through - ONE_DAY)[-1]))
        late = {c: "late" for c in self.codes(self.through.year) if before <= self.held.get(c, ("",))[0] < last}
        self.fetch_whole(late, {})
        self.raw.manifest.data["late_tried"] = last

    def add(self, prices: dict[date, dict[str, dict[str, str]]], splits: dict[str, dict[str, float | None]]) -> None:
        """Sort the stocks into rows to add and stocks to fetch whole, fetch these, then store the rows."""
        kept: dict[date, dict[str, dict[str, str]]] = {}
        why: dict[str, str] = {}
        held, before = dict(self.held), str(self.through)
        for day, found in prices.items():
            kept[day] = {}
            for code in sorted(self.codes(day.year) & found.keys()):
                last, close = held.get(code, ("", math.nan))
                if last >= str(day):
                    continue
                now = float(found[code]["close"])
                if any(d > last for d in splits.get(code, ())):
                    why[code] = "split"
                elif last != before:
                    why.setdefault(code, "no price on the session before" if last else "no history")
                elif not close / JUMP <= now <= close * JUMP:
                    why.setdefault(code, "large move")
                kept[day][code] = found[code]
                held[code] = str(day), now
            before = str(day)
        self.fetch_whole(why, splits)
        for day, found in kept.items():
            rest = {code: row for code, row in found.items() if code not in why}
            lines = [",".join(row[name.lower()] for name in COLUMNS) for row in rest.values()]
            self.raw.write(f"daily/{day}_{self.client.today()}", ".csv.gz", "\n".join([",".join(COLUMNS), *lines, ""]).encode())
            self.single |= {code: (str(day), float(row["close"])) for code, row in rest.items()}
        self.read_held({c for found in kept.values() for c in found})
        self.raw.manifest.data["late_since"] = {"day": str(self.through), "through": str(max(kept))}
        self.through = max(kept)


def _report(update: _Update, summary: dict) -> str:
    def listed(title: str, lines) -> list[str]:
        return [f"## {title}", "", *([f"- {line}" for line in lines] or ["None."]), ""]

    return "\n".join([
        "# Daily stock prices", "",
        f"- Prices through {summary['through'] or 'no day yet'}, for {summary['priced']:,} of {summary['stocks']:,} stocks",
        f"- EODHD calls used in this run: {summary['calls']:,}",
        *([f"- Fetched whole after many missing sessions: {update.caught_up:,} stocks"] if update.caught_up else []), "",
        *listed("Stocks without a price on that day", [f"{c}: last price {day}" for c, day in summary["missing"].items()]),
        *listed("Waiting for their split list", sorted(update.unlisted)),
        *listed("Fetched whole in this run", [f"{c}: {why}" for c, why in sorted(update.whole.items())]),
        *listed("Renamed in this run", [f"{old}: now {new}" for old, new in update.renamed.items()]),
        *listed("Sessions passed over, without any price", map(str, update.passed_over))])


def ingest_eodhd_daily(client: EodhdClient, storage: Storage, cache: Cache, settings: dict, end: date,
                       reports_dir: Path | None = None) -> dict:
    """Bring the sample of the year up to `end`, the last completed session."""
    raw = RawZone(storage, cache, client.today)
    update, stopped = _Update(client, raw, settings, end), False
    try:
        update.run()
    except DailyLimitReached:
        stopped = True
    finally:
        update.save()
    through = update.through
    codes = update.codes(through.year) if through else set()
    missing = {c: update.held.get(c, ("none",))[0] for c in sorted(codes) if update.held.get(c, ("",))[0] < str(through)}
    summary = {
        "calls": client.calls, "downloaded_files": raw.downloaded, "through": through, "stopped": stopped,
        "stocks": len(codes), "priced": len(codes) - len(missing), "missing": missing, "whole": update.whole,
        "waiting": sorted(update.unlisted), "failed": sorted(set().union(*update.sample.failed.values())),
        "renamed": update.renamed, "passed_over": update.passed_over,
        "no_sample_for": None if update.codes(end.year) else end.year,
    }
    if reports_dir is not None:
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "eodhd_daily.md").write_text(_report(update, summary), encoding="utf-8")
    return summary
