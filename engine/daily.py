"""The owner's daily update. Only fixed labels, counts and dates go into the cron output.
A vendor exception can contain a credential, and a paper outcome can quote submitted code.
"""
from __future__ import annotations

from datetime import date, timedelta, timezone
from zoneinfo import ZoneInfo

from . import cli, housekeeping, ledger_copies, paper, paper_page, registered, series
from .cache import Cache
from .config import ConfigError, Instance, resolve_instance
from .curated import load_index
from .downloads import counted_as
from .ingest import cboe, eodhd_daily, intraday, market_days, orats, prices, treasury, yahoo
from .ingest.eodhd_sample import sample_settings
from .ingest.funds import ingest_funds
from .ingest.manifest import Manifest
from .owner import Page
from .runner import NotReady
from .runs import _trading_days, matches_calendar
from .sessions import EXCHANGE_TZ, last_completed, opens, schedule, sessions_between
from .storage import open_storage
from .util import parse_date


SCORES = "Strength at registration"


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" + ("" if number == 1 else "s")


class Daily:
    def __init__(self, inst: Instance, end: date, today: date):
        self.inst, self.end, self.today = inst, end, today
        self.page = Page(f"Daily update for {end}")
        self.page.blank()
        self.attention = []
        self.treasury_check = None

    def step(self, name, action):
        """Keep the other sources going. Never include an exception's text in a report."""
        try:
            return action()
        except ConfigError:
            self.attention.append(f"{name} configuration or credentials")
        except NotReady:
            self.attention.append(f"{name} stopped: the sandbox is not ready (research check-runner says why)")
        except Exception:
            self.attention.append(f"{name} failed")
        return None

    def coverage(self, name: str, dates: list[date | None], downloaded: int, due: date | None = None, note: str = ""):
        """Give the last day reached by *all* the items, never the requested end."""
        through = min(dates) if dates and all(dates) else None
        span = f"through {through}" if through else "incomplete"
        self.page.field(name, f"{_count(downloaded, 'new file')}, {span}{note}")
        if through is None or through < (due or self.end):
            self.attention.append(f"{name} behind")

    def funds(self):
        first = parse_date(self.inst.data_settings["history_start"])
        tickers = cli._tickers(self.inst, None)
        if cli.funds_source(self.inst) == "yahoo":
            result = yahoo.ingest_yahoo_funds(cli.make_yahoo_client(self.inst), self.storage, self.cache,
                                              tickers, first, self.end, today=self.today, retry_short=True)
        else:
            # At 20:00 New York it is already the next UTC day. A morning retry, even
            # across a weekend, can keep the reference snapshot taken that evening.
            result = ingest_funds(cli.make_client(self.inst), self.storage, self.cache, tickers, first, self.end,
                                  refresh_reference=True, today=self.today, reference_since=self.end + timedelta(days=1))
        return result["downloaded_files"]

    def market(self):
        first = cli.market_days_start(self.inst)
        result = market_days.ingest_market_days(cli.make_client(self.inst), self.storage, self.cache, first, self.end,
                                                today=self.today, sessions_only=True, retry_empty=True)
        calendar = _trading_days(self.storage)
        days = set(calendar)
        through = None
        for day in sessions_between(first, self.end):
            if day not in days:
                break
            through = day
        self.coverage("Market days", [through], result["downloaded"])
        return calendar

    def minutes(self):
        first = parse_date(cli._intraday_settings(self.inst).get("history_start", "2017-01-01"))
        tickers = cli._tickers(self.inst, None)
        result = intraday.ingest_intraday(cli.make_client(self.inst), self.storage, self.cache, tickers, first, self.end)
        slots = Manifest(self.storage, intraday.MANIFEST_KEY, {}).data["bars_5m"]
        dates = [parse_date(slots[t]["covered_to"]) if slots[t]["covered_to"] else None for t in tickers]
        self.coverage("Five-minute bars", dates, result["downloaded_files"])
        if result["gaps"]:
            self.attention.append(f"five-minute gaps for {_count(len(result['gaps']), 'fund')}")

    def histories(self, source, names, label):
        """Both series clients return whole histories. Retry only the ones still short,
        even if they have already been checked on this UTC day."""
        def latest():
            manifest = Manifest(self.storage, source.MANIFEST_KEY, {}).data
            return {name: parse_date(f["to"]) for name, f in source.latest_files(manifest)}

        dates = latest()
        pending = [n for n in names if dates.get(n, date.min) < self.end]
        downloaded = 0
        if pending:
            if source is cboe:
                result = cboe.ingest_cboe(cli.make_cboe_client(self.inst), self.storage, self.cache, pending,
                                          today=self.today, refresh=True)
            else:
                result = orats.ingest_orats(cli.make_orats_client(self.inst), self.storage, self.cache, pending,
                                            self.end, today=self.today, refresh=True)
            downloaded = result["downloaded_files"]
            dates = latest()
        self.coverage(label, [dates.get(n) for n in names], downloaded)

    def rates(self, curves):
        due = treasury.rate_day(self.end)
        result = treasury.ingest_treasury(cli.make_treasury_client(self.inst), self.storage, self.cache,
                                          today=self.today, curves=tuple(curves), through=due)
        self.treasury_check = curves, due, result["downloaded_files"]

    def check_rates(self):
        # A curve can have blank cells. Check each explicitly requested maturity against
        # the first-published values the build kept, before the next-session shift.
        curves, due, downloaded = self.treasury_check
        entries = series.catalogue(load_index(self.storage))
        last = {n: parse_date(e["last_day"]) for n, e in entries.items() if e["source"] == treasury.SOURCE}
        dates = []
        for curve, names in curves.items():
            columns = treasury.CURVES[curve]["columns"].values()
            dates.append(max((last[n] for n in columns if n in last), default=None))
            dates.extend(last.get(n) for n in names)
        self.coverage("Treasury", dates, downloaded, due)

    def daily_source(self, source):
        result = cli.ingest_daily_source(self.inst, source, self.storage, self.cache, self.end, self.today)
        self.page.field(source.capitalize(), f"{_count(result['downloaded_files'], 'new file')}, through {result['through']}")
        if result["behind"]:
            self.attention.append(f"{source.capitalize()} behind")

    def has_stocks(self):
        try:
            self.inst.secret("EODHD_API_KEY")
        except ConfigError:
            return False
        return eodhd_daily.has_sample(open_storage(self.inst))

    def stocks(self):
        client, settings = cli._eodhd(self.inst)
        result = eodhd_daily.ingest_eodhd_daily(client, self.storage, self.cache, sample_settings(settings.get("sample")),
                                                self.end, reports_dir=self.inst.reports_dir)
        self.coverage("Stocks", [result["through"]], result["downloaded_files"],
                      note=f" for {result['priced']:,} of {result['stocks']:,}")
        if result["no_sample_for"]:
            self.attention.append(f"no stock sample for {result['no_sample_for']} yet (run research ingest eodhd-sample)")
        if result["stopped"]:
            self.attention.append("the day's EODHD calls are used up")
        if held_up := len({*result["waiting"], *result["failed"]}):
            self.attention.append(f"{_count(held_up, 'stock')} held up (see reports/eodhd_daily.md)")
        if result["passed_over"]:
            self.attention.append(f"no stock prices for {', '.join(map(str, result['passed_over']))}")

    def optional_sources(self):
        """The same plan for a preview and a download. Check each source independently."""
        if "intraday" in self.inst.data_settings:
            yield "Five-minute bars", self.minutes
        asked = self.step("Series", lambda: series.all_wanted(self.inst)) or []
        indices = [n for n in asked if n in cboe.INDICES]
        if "cboe" in asked:
            configured = self.step("Cboe", lambda: cli.cboe_indices(self.inst)) or []
            indices = list(dict.fromkeys(configured + indices))
        if indices:
            yield "Cboe", lambda: self.histories(cboe, indices, "Cboe")
        curves = {}
        for curve, info in treasury.CURVES.items():
            names = [n for n in asked if n in info["columns"].values()]
            if treasury.SOURCE in asked or names:
                curves[curve] = names
        if curves:
            yield "Treasury", lambda: self.rates(curves)
        settings = self.step("ORATS", lambda: series.series_settings(self.inst))
        if settings and settings["orats"].get("download") is True:
            yield "ORATS", lambda: self.histories(orats, cli._tickers(self.inst, None), "ORATS")
        for name, source in cli.DAILY_SOURCES.items():
            if (settings and settings[name].get("download") is True if source is prices else
                    name in asked or any(n.startswith(source.PREFIX) for n in asked)):
                yield name.capitalize(), lambda name=name: self.daily_source(name)
        if self.step("Stocks", self.has_stocks):
            yield "Stocks", self.stocks

    def record(self, clock):
        outcomes = paper.update(self.inst, storage=self.storage, clock=clock, through=self.end)
        added = sum(o.added for o in outcomes)
        days = [o.through for o in outcomes if o.through]
        incomplete = sum(o.failed or o.waiting for o in outcomes)
        status = f"{_count(added, 'session')} added" if added or incomplete else "nothing to add"
        if days:
            status += f", through {min(days)}"
        self.page.field("Paper", status)
        if incomplete:
            self.attention.append(f"{_count(incomplete, 'paper account')} incomplete (see reports/paper/latest.md)")

    def show(self, clock):
        page = paper_page.build(self.inst, storage=self.storage, clock=clock)
        page.write(self.inst, "paper", "latest")

    def run(self, clock):
        self.storage = open_storage(self.inst)
        self.cache = Cache(self.inst)
        fund_files = self.step("Funds", self.funds)
        calendar = self.step("Market days", self.market)
        for name, download in self.optional_sources():
            self.step(name, download)

        built = self.step("Curated build", lambda: cli.build_store(self.inst, self.storage))
        checked = None
        if built is not None:
            if self.treasury_check is not None:
                self.step("Treasury coverage", self.check_rates)
            checked = self.step("Data check", lambda: cli.check_data(self.inst, self.storage, "curated"))
        if checked is None:
            if fund_files is not None:
                self.page.field("Funds", _count(fund_files, "new file"))
            self.attention.append("paper update skipped")
            return
        report, _, daily = checked
        if fund_files is not None:
            tickers = self.inst.all_tickers
            bars = daily[daily.ticker.isin(tickers) & (daily.date <= self.end)]
            last = bars.groupby("ticker").date.max().to_dict()
            self.coverage("Funds", [last.get(t) for t in tickers], fund_files)
            if calendar and not matches_calendar(calendar, sorted(set(bars.date)), self.end):
                self.attention.append("fund dates differ from the market calendar")
        self.page.field("Curated", f"{_count(sum(built.values()), 'file')} rebuilt, "
                                   f"{_count(report.hard_errors, 'hard error')}")
        if report.hard_errors:
            self.attention.append("see reports/data_quality_curated.md")
        # A failed fund request can leave splits or dividends missing. For individual late
        # bars and series, paper.update itself decides how far each account can advance.
        if fund_files is None or report.hard_errors:
            self.attention.append("paper update skipped")
            return
        with counted_as("paper"):
            self.step("Paper update", lambda: self.record(clock))
            self.step("Paper page", lambda: self.show(clock))

    def copy_ledger(self, clock):
        storage = open_storage(self.inst)
        ledger_copies.make(self.inst, storage, clock())
        self.step("Tidying of ledger copies", lambda: ledger_copies.tidy(self.inst, storage))

    def last_copy(self):
        storage = open_storage(self.inst)
        good = ledger_copies.own_good(self.inst, storage)
        self.page.field("Last good ledger copy", f"{good[-1].when}, {len(good)} kept {ledger_copies.place(storage)}"
                        if good else "none")

    def housekeeping(self, clock):
        """Room on this machine and bytes over the line. Nothing but copies, leftovers and the reports of sessions long over is ever removed here."""
        now = clock()
        self.page.field("Kept files", housekeeping.tidy(self.inst, open_storage(self.inst), now))
        self.page.field("Session reports", housekeeping.session_reports(self.inst, now))
        text, warning = housekeeping.downloads(self.inst, now)
        self.page.field("Downloaded", text)
        use, warnings = housekeeping.disk_use(self.inst, now)
        self.page.field("Disk", use)
        self.attention.extend([warning] * bool(warning) + warnings)

    def score_registered(self, clock):
        """Check and score what sessions registered and the step after them has left, if the instance asks for it. A process of
        its own does it, so that this report is written whatever becomes of it."""
        settings = registered.settings_of(self.inst)
        if settings is None:
            return
        if registered.start(self.inst).wait() not in (0, 1):
            self.attention.append(f"{SCORES} broke off (see reports/{registered.FOLDER}/log.txt)")
        counts, given_up = registered.standing(self.inst, settings, clock())
        self.page.field(SCORES, counts)
        if given_up:
            self.attention.append(f"{', '.join(given_up)} not finished after {settings.tries} tries (research score-registered --again)")

    def finish(self):
        if self.attention:
            self.page.field("Needs attention", ", ".join(self.attention))
        else:
            self.page.field("Current through", str(self.end))
        try:
            _, text = self.page.write(self.inst, "daily", "latest")
        except Exception:
            print("\n".join(self.page.lines))
            print("Could not write reports/daily/latest.md.")
            return 1
        print(text, end="")
        return int(bool(self.attention))


def run(inst: Instance, *, dry_run=False, clock=paper.now) -> int:
    at = clock().astimezone(ZoneInfo(EXCHANGE_TZ))
    today = at.date()
    if today in schedule(today.year) and opens(today) <= at and at.hour < 20:
        print(f"Too early for {today}. Run after 20:00 New York or before the next open. Nothing changed.")
        return 1
    end = last_completed(at)
    update = Daily(inst, end, at.astimezone(timezone.utc).date())
    if dry_run:
        sources = [f"funds ({cli.funds_source(inst)})", "market days"]
        sources.extend(name for name, _ in update.optional_sources())
        print(f"Dry run through {end}. Would update {', '.join(sources)}, build curated data, "
              "check data, update paper accounts, write the paper page and copy the ledger"
              f"{', then check the new strategies that wait' if update.step(SCORES, lambda: registered.settings_of(inst)) else ''}. Freshness unchecked.")
        if update.attention:
            print(", ".join(update.attention))
        return 1

    try:
        with inst.alone():
            update.step("Daily update", lambda: update.run(clock))
            update.step("Ledger copy", lambda: update.copy_ledger(clock))
            update.step("Listing of ledger copies", update.last_copy)
        # it can take long and has a lock of its own, so the next update or copy need not wait for it
        update.step(SCORES, lambda: update.score_registered(clock))
        update.step("Housekeeping", lambda: update.housekeeping(clock))
        return update.finish()
    except BlockingIOError:
        print("A daily update, a ledger copy or an ingest of daily series is already running for this instance. Nothing changed.")
        return 1


def cmd_daily(args) -> int:
    try:
        return run(resolve_instance(args.instance), dry_run=args.dry_run, clock=paper.now)
    except Exception:
        print("Could not start the daily update. Check the instance and its configuration.")
        return 1
