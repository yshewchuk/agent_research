# agent_research

This system lets agents look for signals, develop trading strategies and review frozen submissions. Each role has its own tools. Submitted code runs in a locked-down runner. Fixed gates evaluate strategies using the simulator and a one-use holdout. The design is in [ARCHITECTURE.md](ARCHITECTURE.md), the plan in [PLAN.md](PLAN.md) and the proof of concept in [POC.md](POC.md).

## The repository rule

This repository is public and holds only the base system: code, templates with no personal values, tests on synthetic data, and documentation. It never holds credentials, market data of any kind, ledger entries, reports, results, bucket names, account numbers or role identifiers. Everything the system produces lives in an **instance** directory outside the repository, or in that instance's bucket. `research check-repo` enforces this (see below).

## Data licence

Each person needs their own Massive subscription, and raw data must not be shared. The same holds for ORATS, if you use it: its clauses are in [docs/series.md](docs/series.md#orats). Read "Data licence" in [ARCHITECTURE.md](ARCHITECTURE.md) before downloading anything.

## Choosing the source of fund data

`funds_source` in `config/data.yaml` says where `research ingest funds` gets each fund's daily bars, splits and dividends:

- **`massive`** (the default): your Massive plan's window, ten years on the plan this was written for (from 2016-12-22). Bars come with a volume-weighted price and a trade count.
- **`yahoo`**: Yahoo Finance's daily chart data, back to each fund's launch (1993 for SPY). One request per fund, spaced at least a second apart. Set `history_start` as early as you like, for example `"1993-01-01"`; a fund launched later starts at its first bar. Yahoo is **unofficial**: it has no licence or service promise, its endpoint can change or refuse requests without notice, and its data is for personal research only. Its prices, volume and dividends are adjusted for splits, and the raw files keep that answer as downloaded; only the curated build puts them back as traded, with Yahoo's own split events, so the curated zone, every tool and the simulator see the same kind of data as from Massive. It has no volume-weighted price or trade count (left empty), and for a fund with large reverse splits the early volume cannot be recovered closely.

Whole-market days (`research ingest market-days`) always come from Massive and start at the later of `history_start` and `market_days_start` (the first day of the Massive plan). Fund history older than that is fine: the trading-day counts that use the market-days calendar (the evaluator's holdout, the bars a finder run holds back) only count days the calendar covers. The cash rate comes from `cash_rate_source` (BIL, launched in 2007); before that fund's first bar, idle cash earns `cash_rate_flat_annual`, so set that to a rate that suits the older years if you use them.

To see how far the two sources agree, run `research compare-sources --from DATE --to DATE` (it needs `MASSIVE_API_KEY` and writes nothing to the lake). For each fund it prints the days compared and missing on either side, the largest and typical difference in daily total return, the largest difference in closes as traded, and the splits and dividends that do not match. Only splits and dividends dated inside the span are compared, and each side's dividends are summed per ex-dividend day. Each fund is "ok", "ok with warnings" or "DIFFERS", and the command exits 1 only when a fund DIFFERS. A fund differs when any of these holds:
- daily returns are more than 0.1 percentage point apart on more than 5 days;
- closes are more than 0.5% apart on more than 5 days;
- more than 3 days have a bar on one side only;
- a split inside the span does not match;
- more than 2 dividends per ten years compared do not match (the allowance scales with the span). A day's dividend totals match when they are within 0.0005 or 1%, whichever is wider.

Fewer dividend mismatches are listed as warnings.

Switching the source of an instance that already has a curated zone: download with the new source, then `research build-curated` rebuilds the fund datasets from it. Raw files of both sources can sit in the same lake; only the chosen one is read.

## Setup, from a clean clone to a built curated zone

Requirements: [uv](https://docs.astral.sh/uv/) and Python 3.11.4 or newer.

```sh
git clone https://github.com/yshewchuk/agent_research.git
cd agent_research
uv sync                                  # installs the engine and its dev tools
uv run research install-hook             # optional: run the repository check before every commit
```

1. **Create an instance** outside the repository. Its directory is mode 700.
   ```sh
   uv run research init ~/research-instance            # or: --kind calibration
   export RESEARCH_INSTANCE=~/research-instance        # or pass --instance PATH to every command
   ```
   This creates `.env` (mode 600), `config/`, `cache/`, `ledger/` (its own git repository), `reports/`, `roles/` and `assignments/` (the texts agents are given) and, for calibration instances, `secrets/` (mode 700).
2. **Credentials.** Edit `$RESEARCH_INSTANCE/.env` and set `MASSIVE_API_KEY` (your own Massive key). The S3 backend also needs `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`. Nothing in the repository holds a value for these.
3. **Choose where the data lake lives** in `config/storage.yaml`.
   - **Local folder (simplest).** Leave `backend: local`. The lake is the folder `lake/` inside the instance unless you change `local.lake_path`.
   - **S3-compatible bucket.** Set `backend: s3` and fill in `s3.bucket`, `s3.lake_folder` (the only folder the engine may touch), `s3.region`, and optionally `s3.role_arn` (a role to assume) and `s3.endpoint_url` (non-AWS stores). Give the credentials access to that folder only, and keep public access to the bucket blocked. Set `s3.use_sha256_checksum: false` for stores that lack SHA-256 object checksums.
4. **Review the other config.** `config/universe.yaml` (funds), `config/data.yaml` (source of fund data, history start, date cap, quality thresholds, cache size limit in `cache_limit_mb`), `config/runner.yaml` (submitted code runs as a user of its own, which needs root; without root set `runtime_dir: ""` and `user: ""`, see [Runner setup](#runner-setup)) and `config/research.yaml` (see "Research engine" below), `config/budgets.yaml` and `config/agents.yaml` (see "Running an agent"), and the placeholder `costs.yaml` and `constraints.yaml`. With funds of other kinds than the template's, also look at `config/assignment_sets.yaml` ([assignments](docs/assignments.md#your-own-words-and-what-a-block-needs)).
5. **Download and build.**
   ```sh
   uv run research ingest funds                 # bars, splits, dividends into the raw zone
   uv run research ingest market-days           # whole-market daily bars, one raw file per weekday
   uv run research build-curated                # Parquet by date, plus curated/index.json
   uv run research check-data                   # writes reports/data_quality_curated.md
   ```
   Both downloads are resumable and can be repeated safely. Download early: the plan's window rolls forward each day.

   For Massive daily bars, the next download starts the day after the last bar received.
   If the source has no new bars yet, the same days will be requested again. The raw store
   keeps one empty response for that start date. A later response with bars gets its own file.

### Optional five-minute bars

Run `uv run research ingest intraday` for all funds in the universe, then repeat
`uv run research build-curated` and `uv run research check-data`. Use `--to YYYY-MM-DD`
on the download to stop earlier than yesterday in New York. It resumes by fund and
date range. Coverage at the recent end follows the bars received, not the dates
requested: missing trailing days, an empty tail or a last session that stopped before
the regular close are asked for again on the next run, each new answer getting its own
raw file while the curated build deduplicates overlaps. An empty or short range settles
once a later bar arrives or its requested end is more than 7 calendar days behind `--to`.
Five-minute bars always come from Massive, even with Yahoo daily data.
Keep running `ingest funds` for daily bars, splits and dividends.

In `config/data.yaml`, `intraday.history_start` defaults to `"2017-01-01"` and
`intraday.extended_hours` to `false`. Raw pages include all hours. Set the latter
to `true` and rebuild to keep extended hours in monthly `bars_5m` Parquet too.
The report lists short sessions, gaps, out-of-session bars and differences from
daily bars. The defaults under `quality` are `intraday_price_tolerance: 0.01` in
price units and `intraday_volume_tolerance: 0.01` as a fraction of daily volume.
Volume outside regular hours can explain a difference. All four settings are optional.

Start a finder with [`research agent run`](#a-finder-on-five-minute-bars) or use its tools
yourself with `uv run research run start --role finder --store intraday`.
The run gets the regular-session bars of the discovery block (`intraday.discovery_start` to the
day before `intraday.signal_test_start`; 2017 to 2020 in the template), with splits and
dividends, and `list_universe`, `explore`, `chart`, `test_signal`, `register_signal`, `correct_signal` and
`search_ledger` work on them as on daily bars. Each registered signal is measured once on the
signal-test block (to the day before `intraday.strategy_test_start`; 2021 and 2022) and given
its confirmation; the finder is not told. Measurements resample whole sessions. A
[developer on five-minute bars](#a-developer-on-five-minute-bars) sees both blocks and can
submit strategies. The evaluator takes them through [the same checks](docs/evaluation.md#five-minute-strategies) as daily ones. See
[docs/measurements.md](docs/measurements.md#five-minute-bars) and the
[intraday design](docs/intraday-design.md).

### Optional series: data beyond bars

Runs can also read daily series that are never held: Cboe's volatility indices, US Treasury
rates, trading days to and from scheduled events, and per-fund implied volatility from ORATS.
Each value is visible only from the day it became known. Run `uv run research ingest cboe`,
repeat `build-curated` and `check-data`, and list what runs may read under `series` in
`config/universe.yaml`, for example `[cboe, events]`. The ORATS download stays off until you have
read its terms and turned it on. See [docs/series.md](docs/series.md).

## Commands

| Command | What it does |
|---|---|
| `research init PATH [--kind research\|calibration]` | Create an instance from `templates/`. Refuses to overwrite. |
| `research upgrade-instance [--apply] [--roles] [--take-new-defaults]` | Report how an instance's `config/`, `roles/` and `assignments/` differ from the current templates; with `--apply`, back up `config/` and `roles/`, rebuild settings files keeping owner values and inline comments, copy missing files, and validate every settings file (rolling back on failure). |
| `research daily [--dry-run]` | Update prices, the market calendar, enabled series and the year's stock sample, build and check the data, update paper accounts and their page, copy the ledger to the storage, then check new strategies that wait, if [asked to](docs/ranking-strategies.md#strength-at-registration). Last, clean up [copies of the lake](docs/stock-table.md#the-copies-on-this-machine) and report downloads and disk use. See [the daily schedule](docs/paper-trading.md#each-day). |
| `research ingest funds [--universe FILE] [--to DATE] [--refresh-reference]` | Daily bars, splits and dividends for each ticker into the raw zone, as the source `funds_source` names sends them, with a manifest. Massive's raw bars are as traded; Yahoo's raw files hold its split-adjusted answer, and only the curated build puts those prices back as traded. |
| `research ingest intraday [--to DATE]` | Unadjusted five-minute bars for each fund, in resumable monthly ranges. |
| `research ingest market-days [--from DATE] [--to DATE] [--retry-empty]` | Whole-market daily bars for every weekday; holidays are recorded. |
| `research ingest cboe [--index NAME] [--refresh]` | Cboe's volatility indices, the whole public history file of each. No credentials. |
| `research ingest treasury [--refresh]` | Daily US Treasury rates, nominal and real, one public file a year; later only the years that can have changed. No credentials. |
| `research ingest orats [--ticker T] [--to DATE] [--refresh]` | Per-fund implied volatility from ORATS, one request for each fund. Refuses until `series.orats.download` is true in `config/data.yaml`. |
| `research ingest prices` | Currencies, gold and oil from EODHD as indices, one call for each code. Refuses until `series.prices.download` is true in `config/data.yaml`. |
| `research ingest auctions` | Announced auctions of US Treasury notes and bonds, two public files. No credentials. |
| `research ingest stress` | The Financial Stress Index of the Office of Financial Research, one public file. No credentials. |
| `research ingest eodhd-sample [--refetch-before DATE] [--rechoose [YEAR ...]]` | A yearly sample of US stocks from EODHD, failed companies included, with each member's daily history and split list, and a human-checkable report in `reports/eodhd_sample.md`. Stocks no second source confirms are compared with the same code on other exchanges, to leave out series that are not US stocks. Raw zone only. Stops before the day's call limit; run it again the next day to go on. |
| `research ingest eodhd-intraday [--ticker T] [--to DATE]` | One-minute bars from EODHD for each fund, in ranges of up to 120 days. Raw zone only. Run one EODHD command at a time. |
| `research compare-sources --from DATE --to DATE [--universe FILE] [--ticker T]` | Compare Massive's and Yahoo's fund data over a span; exit 1 when a fund differs beyond the tolerances. |
| `research build-curated [--full]` | Raw to curated Parquet (`bars_daily`, `bars_5m`, `splits`, `dividends`, `market_daily`, `series_daily`) and the index. Deterministic. |
| `research working-copy --cap DATE [--store S] [--dataset D] [--keep]` | Capped working copy under `cache/`, deleted afterwards unless `--keep`. |
| `research build-calibration --source PATH --mode disguised\|noise --seed N` | Calibration store in a calibration instance, from a research instance's curated data. |
| `research check-data [--store S]` | Quality report in `reports/`; exit 1 only on duplicates, non-positive prices or a series value known before its day. |
| `research ledger-copies make\|list\|unpack NAME FOLDER` | Copy the ledger to the instance's storage now, list the copies there, or unpack one into an empty folder. See [copies of the ledger](docs/ledger-copies.md). |
| `research purge-data --yes [--ledger-copies]` | Empty the lake folder and `cache/`, nothing else. The copies of the ledger in the lake folder stay; `--ledger-copies` removes this instance's too. |
| `research check-repo [--repo PATH]` | Fail if credentials, data, ledger or result files are tracked or staged. |
| `research install-hook [--repo PATH]` | Install `check-repo` as a git pre-commit hook. |
| `research setup-runner [--dir PATH] [--user NAME] [--python PATH] [--copy-from-engine]` | As root: build the runtime and the system user that submitted code runs as. Safe to repeat. Only for a runtime [installed by hand](#runner-setup): by default the engine prepares its own. |
| `research check-runner` | Report the runner's isolation layers, then prove them with hostile probes. Exit 1 if any probe gets through. |
| `research run start --role finder\|developer\|evaluator --store curated\|disguised\|noise\|intraday [--assignment FILE]` | Create a run with one capped working copy. Prints the run id. `intraday`: five-minute bars. |
| `research run end RUN` | Delete the run's working copy and close its record. |
| `research run list` | List runs. |
| `research run looked RUN` | Which funds, fields and outcomes the run's code read, call by call summed up. For the owner. For strategies it knows less: only the funds whose names stand written out in the code, no fields, and nothing of a name the code puts together while it runs. |
| `research tool NAME --run RUN [--json TEXT \| --input FILE]` | Call one of the run's tools. Prints one JSON document. |
| `research agent run --role finder\|developer\|evaluator --store S --assignment FILE [--signal ID] [--strategy ID] [--variant NAME] [--model M] [--effort E] [--max-turns N]` | Run one agent for one new run, with that run's tools and nothing else. Writes a transcript and a summary. |
| `research draw-assignments (--role ROLE \| --set NAME) --sessions N [--seed S] [--store STORE] [--dry-run]` | Put [a round of assignments](docs/assignments.md) together from the building blocks in `config/assignment_sets.yaml`, drawn so that the sessions spread out: for a role, on daily and five-minute bars, or from one set. Writes the texts and their list into `assignments/`. |
| `research agent fresh-eyes [--early]` | Set the finder sessions that were drawn to work [without the record of earlier work](docs/fresh-eyes.md) (`fresh_eyes_share` in `config/agents.yaml`) beside those with it: what each side registered, what held up and what was new. |
| `research agent web-access [--early]` | The same for the finder sessions drawn to work with or without [web access](docs/web-access.md) (`web_access_share`), and for the developer sessions (`web_access_developers`) what each side handed in or declined. A last line counts the developer sessions that drew [other features](docs/simulator.md#features-for-a-share-of-the-sessions) (`developer_features`). `research agent run --web-access` gives it to one session on the instance's own store. |
| `research handoff --run RUN_ID` or `research handoff --latest [--role ROLE]` | Show what an open or closed run produced and write the page under `reports/handoffs/`. |
| `research tool-requests list [--open]` | Show [what agents asked for](ARCHITECTURE.md#tool-requests) through `request_tool`: open requests first, those that ask for much the same together, each with its role, store, run and text. |
| `research tool-requests mark ID... --as planned\|built\|declined\|open --note TEXT` | Record your answer beside one or several requests. The request itself is never changed, and no agent is told. |
| `research recheck-signals --store STORE [--signal ID] [--record]` | Judge signals registered under an earlier confirmation rule by the [rule in force](docs/measurements.md#re-checking-earlier-signals). Prints what would change. `--record` adds the outcome beside each card, and it then decides which signals a strategy may read. |
| `research signals rank --store S [--top N] [--kind K] [--cards-only]` | List registered signals by [the strength expected of them](docs/ranking.md), with the chance that each is real, the reasons, near-copies counted once, what each adds, and a check of both figures. Owner only and read-only. |
| `research signals new-days` | Measure every registered daily signal [on days after it was registered](docs/ranking.md#new-days) and after `new_days_from` in `config/data.yaml`; refuses to run without that date. Keeps one summary row a signal. Owner only. |
| `research strategies rank [--store S] [--cards-only] [--check FOLDER]` | List every strategy without a [fault](docs/evaluation.md#faults-and-weaknesses) by [what is expected of them from here](docs/ranking-strategies.md), one list for each job, with its weaknesses, near-copies counted once. A final test is read only once its release is recorded. `--check` tests the order on a finished developer benchmark. Owner only and read-only. |
| `research strategies shift --strategy ID` | Run a strategy again with its signals [some days late](docs/ranking-strategies.md#the-time-shift), all together and one by one: how much of the edge is left? It cannot tell a lucky signal from a real one. Reads no day after its cap. Keeps the result in the ledger. Owner only, and it decides nothing. |
| `research score-registered [--again]` | Check the newly registered strategies that still wait (gates 1 to 5, never a final test), follow those without a fault on paper, and keep [what they and the new signals are expected to be worth](docs/ranking-strategies.md#strength-at-registration). Off without `strength_at_registration` in `config/data.yaml`. Owner only. |
| `research luck-trial [--part checks\|sets] [--check NAME] [--cases N]` | [Try checks on made-up signals and strategies](docs/luck-trial.md) of known truth: does a check tell real from lucky, and does it add to what is known already? Reads no instance. |
| `research strategies similar [--store STORE]` or `research signals similar --since YYYY-MM-DD [--store STORE]` | [Group similar submissions](docs/evaluation.md#similar-submissions) on development data and show the tests left in each recorded family. Owner only and read-only. |
| `research trace --evaluation EV_ID [--number PATH]` or `research trace --strategy STRATEGY_ID` | Check the links in the ledger and write the page under `reports/traces/`. A strategy uses its latest evaluation if it has one. |
| `research paper follow STRATEGY_ID --reason TEXT` or `research paper unfollow STRATEGY_ID --reason TEXT` | Start or stop observing a strategy without a [fault](docs/evaluation.md#faults-and-weaknesses), whether or not it has had its [final test](docs/evaluation.md#the-final-test-is-evidence). Its results stay separate from approved accounts. |
| `research paper update` | Record each missing session for approved and followed strategies. Downloads nothing ([docs/paper-trading.md](docs/paper-trading.md)). |
| `research paper show` | The page for the next open: trades, holdings, the result so far and what needs attention. Written to `reports/paper/latest.md`. |
| `research agent intraday-market --market planted\|noise\|developer --out DIR [--seed S]` | Create a throwaway five-minute instance with private answers. The developer market includes two confirmed cards. Starts no agent. |
| `research agent control --role evaluator --out DIR [--seed S]` | Build 20 synthetic submissions and private answers without starting an agent. |
| `research agent trial [--role R] --store S --out DIR [--seed-ledger DIR] [--runs N] [--variants a,b,c] [--each-strategy] [--allow-holdout] [--answers FILE] [--parallel K] [--no-keep]` | Give each agent its own throwaway instance and write a combined report. |
| `research agent bench --out DIR [--setup [NAME=]DIR] [--setup [NAME=]DIR] [--runs N] [--seed S] [--model M] [--effort E] [--evaluator]` | Try one or two set-ups of texts and settings on made-up markets and score them ([docs/bench.md](docs/bench.md)). |
| `research agent bench --suite marketwide --shared-record --out DIR [--runs N] [--rows N] [--stop-after S]` | The same, with finder sessions that run one after the other on one record. `research agent extend-shared OUT --add N` makes the rows longer, and `research agent compare-shared OUT --own DIR... [--other DIR...]` sets them against independent sessions ([docs/bench.md](docs/bench.md#sessions-that-share-a-record)). |
| `research agent review-sessions OUT [--setup NAME] [--requests INSTANCE] [--model M] [--effort E] [--digest-only]` | Say where a finished bench's sessions lost points, and have one model session without tools propose one change ([docs/bench.md](docs/bench.md#reviewing-the-sessions-of-a-finished-benchmark)). Changes nothing. |
| `research agent survey-sessions [--instance DIR] [--since DATE] [--bench OUT]... [--role finder\|developer] [--out DIR] [--parallel K] [--reasons [--model M] [--effort E]]` | Rank what gets in the agents' way over many sessions, of a real instance, of finished benches or both ([docs/bench.md](docs/bench.md#surveying-many-sessions)). Shows no results and changes nothing. No model, unless `--reasons` asks one to sort why sessions stopped. |
| `research agent score RUN... --answers FILE --out DIR` | Compare what ended runs registered with the relationships known to be in a store. |
| `research tool-server --run RUN --instance DIR` | Offer one run's tools over MCP on stdin and stdout. Started by the launcher; `--instance` is always given. |

All commands except `init`, `check-repo`, `install-hook`, `setup-runner`, `agent control` and `agent intraday-market` take `--instance PATH` or `RESEARCH_INSTANCE`; there is no default. `tool-server` and `agent survey-sessions` take `--instance` only.

### Upgrading an existing instance

As the engine adds settings, retires old keys or changes template defaults, bring an existing instance up to date without losing owner settings or comments:

```sh
uv run research upgrade-instance --instance ~/research-instance              # report only (changes nothing)
uv run research upgrade-instance --instance ~/research-instance --apply      # back up, update configs & missing assignments, validate
uv run research upgrade-instance --instance ~/research-instance --apply --take-new-defaults --roles
```

- **Default (report).** Lists missing settings (with template values and comments), retired and unknown keys, settings found in the wrong section, settings still holding a recorded old template default (tracked in `templates/changed_defaults.yaml`), owner choices that differ from the template, files whose comments or layout differ from the template, missing config files, differing or missing role texts (with a short diff), and missing template assignments. The instance's own assignments are never touched or listed.
- **`--apply`.** Copies `config/` and `roles/` into a dated backup folder under `<instance>/backups/` and prints its path, rebuilds every settings file whose text differs from the template's layout and comments while keeping every value and inline comment the owner wrote, moves retired keys to a commented section at the end, keeps unknown keys under a marked instance-only section, and copies in missing config files, missing template assignments and missing role files. Every settings file is then checked with the engine's own readers; if any fails, the backup is restored and the error is printed.
- **Opt-in flags.** Values matching a recorded old default are kept unless `--take-new-defaults` is passed, and existing role texts that differ from the templates are replaced only with `--roles`. Running `--apply` on an up-to-date instance changes nothing.

## Calibration instances

The calibration stores are built from a research instance's curated data. To include the extra funds, download them into the research instance first:

```sh
uv run research ingest funds --universe templates/config/universe.calibration.yaml
uv run research build-curated
uv run research init ~/calibration-instance --kind calibration
uv run research build-calibration --instance ~/calibration-instance --source ~/research-instance --mode disguised --seed 1
uv run research build-calibration --instance ~/calibration-instance --source ~/research-instance --mode noise --seed 2
```

The disguise mapping is written only to the calibration instance's `secrets/` folder and is never printed.

## Research engine

Agents (and you, from the command line) never touch data files. They submit Python functions, and the engine runs them against one capped working copy and returns measurements. The pieces:

- **The data interface.** Submitted code receives `data` and the library `ta` (values known at each bar), plus `np`, `pd` and `math`; code for `explore` and `chart` also receives `study`, which works out how values relate to what came after them, for one fund at a time, a group ranked each day or one formula pooled over several funds ([docs/measurements.md](docs/measurements.md#study-tables-for-exploring)). `list_universe` lists every function of both. `data.symbols`, `data.fields`, `data.days`, `data.now`, `data.store_kind`; `data.series(symbol, field="close", bars=None)`; `data.price(symbol, field="close", back=0)`; `data.frame(field="close", symbols=None, bars=None)`; `data.ref(name, bars=None)` for a series that is read and never held ([docs/series.md](docs/series.md)). In a real store `data.next_session(k=1, bars=None)` says what is known of a coming session. Prices are adjusted for splits and dividends from each fund's first bar forward, so a past value never changes when later data arrives. Days are calendar dates in the real store and plain numbers in a disguised one.
- **The runner.** Submitted code runs in a separate process that locks itself down before the code starts: a Landlock allow-list (read the Python runtime, write the job's output, nothing else, no TCP; the job's input is loaded before the lockdown and cannot be read afterwards), a seccomp filter (no sockets, no new processes, no changes to file modes or owners, no changes to scheduling priority, and more), limits on processor time, memory, file size and open files, no capabilities, an empty environment, and from outside a wall-clock limit and a limit on how much the job writes to its output folder in total. Only JSON and plain numeric arrays come back, and the engine checks them before use. This needs x86_64 Linux with Landlock and seccomp. Anywhere else the runner refuses to run submitted code.
- **Automatic checks.** Before anything runs, code is rejected if it imports anything outside numpy, pandas, math, statistics, itertools, functools and collections, names a fixed date (or, in a disguised store, a fixed day number), or uses `study` in a signal or a strategy. Every signal is then run a second time on the same history, and again on history cut off at random points spread from its early part to its second-to-last bar. It is rejected if any value changes: that catches look-ahead and non-determinism. The same test runs again, with more cut-offs, before a signal is registered. What these checks do not catch is listed under "Known limits of the checks" in [docs/measurements.md](docs/measurements.md).
- **Measurements.** The same set for every signal, defined in [docs/measurements.md](docs/measurements.md).
- **The trial log and the ledger.** Every tool call is written to the instance's `ledger/`, which is its own git repository with one commit per write. The table each `explore` call returned is kept beside it, in `ledger/outputs/<run>/<trial>.json`, and the run's handoff page links each one. Charts go to `reports/runs/<run>/charts/`.

### Runner setup

Submitted code runs as a separate system user that owns nothing. That user cannot read a virtual environment under your home directory, so it gets a small runtime of its own: numpy, pandas and the engine's sandbox files. `runtime_dir` in the instance's `config/runner.yaml` says where that comes from.

| `runtime_dir` | The runtime | Root |
|---|---|---|
| `auto` (new instances) | The engine prepares it, for exactly the code it is about to run | needed |
| a folder | You install it with `research setup-runner`, again after each change of the sandbox | needed |
| `""`, with `user: ""` | None: the engine's own Python and your own user, locked down as described above. The tests use it. | not needed |

**Automatic.** Nothing to install: the first command that runs submitted code prepares the runtime, which takes about half a minute and is done once for each version of the sandbox. `uv` must be on the `PATH`. Without root, such a command stops and prints the same command for root, which has this form:

```sh
sudo env "PATH=$PATH" "RESEARCH_INSTANCE=$RESEARCH_INSTANCE" .venv/bin/research check-runner
```

(`sudo` passes no variables on by itself. With `--instance PATH` the second is not needed.) In `config/runner.yaml`:

```yaml
runtime_dir: auto
user: research-runner            # created if there is none
automatic:
  root: /opt/research-runtimes   # one folder in it for each version
  python: /usr/bin/python3       # interpreter to build from; every user must be able to read it
  copy_from_engine: false        # true: copy numpy and pandas from the engine's environment, without a network
  remove_after_days: 14
```

- **What is used is what was proven.** A runtime is built under another name, put through all the probes of `check-runner`, and only then given its own name, with a list of the checksums of its files. If a probe gets through, it is removed and nothing starts. Every start, and the first tool call of each process, reads all its files and compares them, their owners and their modes with that list, which takes about a second. Later tool calls of the process ask the system whether any file has changed since, and read them all again if one has (`engine/runtimes.py` says what that cannot notice). A runtime that was changed is refused, not repaired: find out who changed it, then remove it.
- **What leads to a new one.** A change to: the files of `engine/sandbox/`; numpy, pandas or what they need in `uv.lock`; the interpreter; `copy_from_engine`; the kernel; the runner user or its ids; any of the `limits`; `jobs_dir`; or the engine's own side of the isolation (`runner.py`, `runner_setup.py`, `runnercheck.py`, `sim/sandboxed.py`). It is a new folder beside the old one, so what runs with the old one is not disturbed.
- **An open run keeps the runtime it started with**, and the limits that one was proven with, to its end. If the kernel or the interpreter has changed since, its tool calls are refused: end it and start a new one. A command that is under way, such as a benchmark, also keeps its own.
- **Clean-up.** After a new runtime is built, those nobody has used for `remove_after_days` are removed, and each is named. One that a process or an open run uses stays, and so does any folder the engine did not make.

**Installed by hand.** Run as root, from the repository:

```sh
sudo env "PATH=$PATH" .venv/bin/research setup-runner     # builds /opt/research-runner and the user research-runner
```

(If you already work as root, `uv run research setup-runner` does the same.) Then set `runtime_dir: /opt/research-runner` and `user: research-runner`.

It creates a virtual environment from `/usr/bin/python3` holding only numpy and pandas at the versions in `uv.lock` plus the engine's sandbox-side package, the system user `research-runner` (no login, no home), and a jobs directory owned by root that only that user's group can enter. It prints what it did, and running it again changes nothing that is already in place. Before it reports success it asks the runtime's own interpreter to import numpy and pandas; if that fails although the packages are listed as installed, it installs (or copies) them again, and stops with the import error if they still do not import. Options: `--dir PATH`, `--user NAME`, `--python PATH` (another world-readable interpreter), `--copy-from-engine` (copy numpy and pandas from the engine's environment instead of downloading them; needs the same Python version).

The engine never changes this folder. Before it runs submitted code it compares the sandbox files, the package versions and who can write there with its own code, and refuses if they differ, naming the difference. Then either run `setup-runner` again, while nothing uses the folder, or move to automatic mode.

**Moving to automatic mode.** End open runs, set `runtime_dir: auto` and keep `user` in `config/runner.yaml`, and run `research check-runner` as root (the `sudo` line above). `research upgrade-instance --apply` adds the `automatic` block with its defaults; without it the same defaults hold. The old folder is not used any more. Remove it yourself once no other instance names it.

Prove the sandbox at any time with:

```sh
uv run research check-runner
```

`check-runner` lists the active layers, then runs hostile probes through the real runner: read a file outside the job, read the job's own input files, read the parent's environment, list directories outside the job, open TCP, UDP and unix sockets, change a file's mode, write outside the output directory, start a process, signal the parent, change scheduling or input/output priority, exceed the memory, time and processor limits, and write more output than allowed (in total, and in number of files). It then runs a strategy the way a developer's backtest does, one bar at a time, and probes that too: read a file, open a socket, write a file, obtain a later bar through the data interface, find a later bar anywhere in the strategy's process memory, and read ahead from the pipe. It fails if any of them succeeds. With a runner user configured, the engine must run as root to switch to it. The limits are in `config/runner.yaml` too.

### Runs and tools

A run is one assignment for one role, with one capped working copy. Daily runs use `cap_date` in `config/data.yaml` for the curated store or the `cap_day` that `build-calibration` wrote into a disguised or noise store, less any bars held back from finders. The five-minute track uses its own [block dates](#optional-five-minute-bars).

A run is measured with what was there when it started. `run start` checks `config/research.yaml` first: a key that is not a setting, or a value of the wrong kind (a whole-number setting takes a whole number, not `5.0` or `"5"`), stops it with every problem named, before the working copy is made. The run record then keeps, under `measured_with`: the research settings, the engine's git commit (and whether tracked engine files differed from it; null when the engine is not a git checkout), the SHA-256 of the store's index document, the SHA-256 of each of `research.yaml`, `runner.yaml`, `universe.yaml`, `costs.yaml`, `constraints.yaml` and `budgets.yaml` that exists, and the versions of Python, numpy, pandas and pyarrow. Every tool call of the run takes its settings from the record, so editing `config/research.yaml` while a run is open changes nothing for that run. The runner's limits are frozen only with `runtime_dir: auto`, where the record names the [runtime](#runner-setup) the run keeps. Otherwise they are read from `config/runner.yaml` at each call. The record holds the file's hash as it was at the start.

```sh
RUN=$(uv run research run start --role finder --store disguised)

uv run research tool list_universe --run "$RUN"
uv run research tool explore --run "$RUN" --json '{"code": "def explore(data):\n    return data.frame().pct_change().corr()\n"}'
uv run research tool chart --run "$RUN" --json '{"series": [{"symbol": "ABCDEF"}, {"symbol": "GHIJKL"}], "rebase": true, "ratio": true}'
uv run research tool test_signal --run "$RUN" --input request.json
uv run research tool register_signal --run "$RUN" --json '{"trial_id": "...", "title": "...", "predicts": "...", "reason": "..."}'
uv run research tool search_ledger --run "$RUN"

uv run research run end "$RUN"
```

where `request.json` for `test_signal` looks like this (use the symbols `list_universe` gives):

```json
{
  "code": "def signal(data):\n    return ta.zscore(data.series('ABCDEF'), 20)\n",
  "outcome": {"kind": "forward_return", "symbol": "ABCDEF", "horizon": 5}
}
```

Each tool prints one JSON document: `tool`, `run`, `trial_id`, `status` (`ok`, `rejected` or `error`), `trials` (how many trials the call counted), then `result`, `rejection` or `error`, and `run_totals`. A `request_tool` document has no `trial_id`: those calls are kept with the tool requests and not in the trial log. The exit status is 0 for `ok` and 1 otherwise.

A call that fails or is rejected after its code has run on the data counts one trial: an error message or a look-ahead rejection can carry information out just as a result can. A call refused before any code runs (bad input, the static check) counts none. [docs/measurements.md](docs/measurements.md) has the full table.

| Tool | Input | Result |
|---|---|---|
| `list_universe` | none | Symbols and which are tradeable, fields, day coverage, the store kind (saying plainly when names, price levels and dates are disguised), the cap, the outcome menu, the limits. |
| `explore` | `code`: `explore(data)` | A small table, or a dict of tables (an agent sees each row begin with its label; this command prints the labels apart, as `index`): at most 400 cells together, numbers or strings of at most 40 characters. Counts 1 trial. |
| `chart` | `series`: up to six `{"symbol", "field"}` pairs or `{"ref"}` names of series, or `code`: `chart(data)` returning named Series; optional `rebase`, `log`, `ratio`, `title`, `bars` | The path of a PNG under `reports/runs/<run>/charts/`. Counts 1 trial. |
| `test_signal` | `code`: `signal(data)` returning one value per bar, or a pair of that and a dict of at most 20 named numbers; `outcome`: `kind`, `symbol`, `horizon`, and `symbol_b` for a relative return; optional `beyond` (up to three signals, series or one second formula to take out) and `short` | The standard measurements and the free-form result, or a short reply. Never signal values. Counts 1 trial plus 1 per free-form value. |
| `register_signal` | `trial_id` of a passing `test_signal` call of the same run, `title`, `predicts`, `reason`, optional `sources`, `notes` | The new signal card's id. Measurements are copied from the trial by the engine. The look-ahead test is repeated with more cut-offs first, and a failure rejects the registration. A signal too close to a registered one is marked a duplicate. If some registered signals could not be recomputed for that comparison, the reply lists them in `not_compared_with` and the card's status is `registered_unchecked`, not `registered`. |
| `search_ledger` | optional `group`, `fund`, `outcome_kind`, `query` (combined), `after`, or `id` for one full card; a developer also `not_used_in` (`strategies` or `backtests`), `since` (any item's id) and `versions_of` (a signal's id), and on daily bars `confirmation` | All past work in the same store, newest first, one row for each item under counts by group, fund and kind of outcome, in at most 30,000 bytes: what does not fit is counted in `left` and listed by sending `next`. Measurements only for work seen through a date no later than the run's cap. A finder is never shown whether a signal was confirmed, nor strategies and declines made on data after its cap. `versions_of` gives a developer the versions of a strategy that were backtested with one signal in any run of the store, from the trial log: what each held and tried, its development figures and whether it was submitted. `not_used_in` leaves only the confirmed signals that no recorded strategy, or no backtest, has read, and `since` only the signals registered after an item. A developer's row for a signal names the declines that considered it. |
| `correct_signal` | `signal_id` of a card of the same run, `correction` | Adds a short correction beside the card, whose text and measurements stay. At most five a card. |
| `report_nothing_found` | `summary`, `reasons`, `tried` | Records the report and closes the assignment. Without `tried`, the record says so and holds the engine's count of the trials by tool. |
| `request_tool` | `need`, `why`, optional `title` | Records what the agent asks for, for `research tool-requests`. The same reply every time. Every role has it, and it answers after the assignment is closed or the budget is used up. |
| `read_report` | `report`, optional `sections` | Only with [`reply_reports`](docs/simulator.md#summaries-and-reports): the full result behind a summary of the same run, whole or in part. Runs nothing and counts nothing. |

The outcome kinds are `forward_return`, `forward_relative_return`, `forward_volatility`, `forward_downside_volatility`, `forward_volume` and `forward_group_return` (which ranks a group of funds each day, see [docs/measurements.md](docs/measurements.md#groups-of-funds)), each for a horizon of 1 to 20 daily bars by default. A return outcome of one fund or one pair may carry a [claim](docs/measurements.md#the-fuller-reply), `order` (the default) or `payoff`: which statistic the held-back bars must confirm. On five-minute bars choose a [window](docs/measurements.md#five-minute-bars) of 1 to 78 bars, to the close or overnight. Volume has no overnight window. A five-minute return runs between two prices an order placed by hand can get. For returns the reply also gives the size of the move beside the cost of a round trip (`config/costs.yaml`). The same functions are available in Python as `engine.tools.call_tool(instance, run_id, name, input)`.

## Evaluating a strategy

The owner can evaluate any frozen strategy whose holdout is unused, regardless of earlier code reviews.

```sh
uv run research evaluate --strategy str-0001 --no-holdout   # gates 1 to 5 only, nothing released
uv run research evaluate --strategy str-0001                # and the holdout, once, if gates 1 to 5 find nothing
uv run research evaluate --strategy str-0001 --final-test   # the same, even if they find weaknesses
uv run research calibrate-evaluator --store disguised --n 200
```

Gates 1 to 5 sort what they find into [faults and weaknesses](docs/evaluation.md#faults-and-weaknesses). Only a fault keeps a strategy out. A weakness counts in its rank.

The thresholds and `holdout_last_day` come from `config/evaluation.yaml`. Gate 4 is a screen at a fixed development t-statistic (`screen.min_t`, 2.0) that no trial count enters; the evidence check's floor is `evidence.threshold` (0.20); and strategies using a signal or any of its [near-copies](docs/evaluation.md#which-strategies-share-tests) share at most `holdout.max_tests_per_family` (3) holdout runs, after which no member gets another. Each of these takes the template's value when absent; an older file's `trials.alpha` is ignored, and its own `evidence.threshold` stays in force until the owner changes it. A strategy submitted with the claim `lower_risk`, clearly smaller losses for little or no lost return, is judged by the settings under `lower_risk` instead of the edge ([the rule and how often it passes](docs/evaluation.md#the-lower-risk-claim)). Two more claims have their own sections: `steady_growth`, beating cash dependably ([rule](docs/evaluation.md#the-steady-growth-claim)), which needs the funds of `steady_growth.plain_mix`, and `falling_markets`, earning while the benchmark fund falls ([rule](docs/evaluation.md#the-falling-markets-claim)). Every report gives the [maximum risk](docs/evaluation.md#maximum-risk); give each of your funds a kind under `maximum_risk.kind_of_fund`, or a cautious figure is used for it. The holdout release is committed to the ledger before any holdout bar is loaded, and a strategy whose holdout was released cannot be evaluated again. Each evaluation is recorded as `evaluations/ev-NNNN.json` in the ledger with a text report under `reports/evaluations/`; `search_ledger` shows a developer only the verdicts, the failure categories and the names of the weaknesses. A final test without a fault has the verdict `tested`, whatever its result, and [counts as evidence](docs/evaluation.md#the-final-test-is-evidence); no agent learns how it went. [docs/evaluation.md](docs/evaluation.md) has the details.

## Running an agent

An agent is a language model that works through one run's tools alone, with no files, shell or web access. The signal finder (`--role finder`) looks for signals and registers them. The developer (`--role developer`) backtests strategies one bar at a time and submits a frozen strategy or declines. The evaluator (`--role evaluator`) reads the code, records a finding and asks the engine to evaluate it. A rejection requires quoted evidence. A clean review leaves the verdict to the fixed gates.

One-time setup:

1. **Log in to Claude Code.** Install [Claude Code](https://code.claude.com/docs), version 2.1.301 or newer, and run `claude` once, as the user the engine runs as, to log in. The launcher uses that login. (`auth: api_key` in `config/agents.yaml` passes `ANTHROPIC_API_KEY` from the instance's `.env` instead. That path is untested.)
2. **Set the model** in `config/budgets.yaml` under `models.signal_finder`, `models.strategy_developer` or `models.strategy_evaluator` (`models.session_reviewer` is for `agent review-sessions` and `agent survey-sessions --reasons`). Until it is set, `agent run` refuses unless you pass `--model`. The effort level (`low`, `medium`, `high`, `xhigh` or `max`) is set the same way under `efforts.<role>`, or with `--effort` on `agent run`, `trial` and `bench`, which goes first. Where neither says, it is `medium`. It is always passed to Claude Code and recorded with the run.
3. **Review the limits** under `per_run` in `config/budgets.yaml` (tool calls, trials, turns, minutes, optionally cost) and the settings in `config/agents.yaml`.

For an older instance, run `uv run research upgrade-instance` to see missing settings, roles and assignments, then repeat with `--apply` to add them. The launcher uses template texts and default settings where the instance has none.

A developer run also needs the account a strategy is simulated in: `starting_cash` in `config/constraints.yaml`, `benchmark_fund` in `config/universe.yaml` and `cash_rate_flat_annual` in `config/costs.yaml` (the templates hold placeholders). An instance made before these keys existed is told which ones to add when a developer run starts. Two rules decide what a strategy may build on ([docs/evaluation.md](docs/evaluation.md#what-a-strategy-may-build-on)). Where the store holds bars back from finders (`finder_unseen_bars` above 0), a strategy may read confirmed signals only, or by `strategy_signals: strength` also those with enough [expected strength](docs/ranking.md#choosing-signals-by-strength). With `strategy_funds_from_signals` in `config/research.yaml` (true in the template, and true when the line is absent), a strategy may hold only the funds named in the outcomes of the signals it reads, their inverse funds and cash; the inverse funds come from `inverse_of` in `config/universe.yaml` (`{inverse fund: fund}`, `{}` when absent). The developer's tools refuse anything else, and the evaluation rejects it. A strategy is measured, by both, from the first day on which every signal it reads has a value and every fund it may hold has a price, and a signal that starts late may have a stand-in ([docs/evaluation.md](docs/evaluation.md#where-a-strategys-measurement-starts)). The walk-forward lengths (`walk_forward_train_bars`, `walk_forward_test_bars`, `walk_forward_gap`) and an optional `max_strategies_per_signal` are in `config/research.yaml`; `decision_seconds`, `simulation_seconds` and `parallel_simulations` in `config/runner.yaml`. Fund names in configuration are real tickers; for a disguised store they are translated through the instance's mapping, and only the store's names reach the agent.

### One agent

```sh
uv run research agent run --role finder --store disguised --assignment finder_open.md --variant a
```

This starts a run (as `research run start` does), starts a headless Claude Code process for it, and ends the run when the process stops, whatever the reason.

- **What the agent is told.** For this daily run the system prompt is `roles/finder.md`. Its first message is the assignment (`--assignment`: a file, or a name in `assignments/`), followed by an optional method paragraph (`--variant a` appends `assignments/finder_method_a.md`). The run's record in the ledger holds the exact text.
- **What it has.** The tool server offers the finder's nine tools, the developer's nine or the [evaluator's seven](docs/evaluation.md#code-review). Claude Code is started with every built-in tool switched off (a session with [web access](docs/web-access.md) keeps its search and its page reader, or has two tools of the engine's own instead), no user settings, no memory and no `CLAUDE.md` files, in a new, empty working directory under `work_dir` (default `/var/tmp/agent-work/<random>`), with an environment that holds only `PATH`, `HOME`, `LANG` and two switches.
- **The gate.** The first thing a session reports is what it was given. The launcher requires exactly the role's tools, exactly the one tool server and connected, the prepared working directory and the permission mode it asked for. Anything else, and it kills the process at once, ends the run and fails with a message naming what was unexpected.
- **Limits.** `per_run.max_turns` (or `--max-turns`), `per_run.max_minutes` of wall-clock time from the start of the agent's process and `per_run.minutes_to_hand_in` more (15 when the line is missing, 0 for none), `per_run.max_usd` if set, and the tool-call and trial budget enforced by the tool server. Only a session that is stopped at the very end counts as `time_limit`.
- **What is kept**, in `reports/runs/<run>/`: `transcript.jsonl` (every event of the session; picture data is replaced by its length and checksum), `agent_summary.json` (model, effort, method, checksums of the role and assignment texts, how it ended, turns, cost, token usage, tool calls by tool and status, trials, signals registered, whether nothing-found was reported, for a developer the backtests, the strategies submitted with their headline development results and the declines, wall time (`wall_seconds`: from the start of the agent's process to its end, without the time the engine took to prepare the run and its sandbox) the agent's final report, and under `time` which notices of the time it was given and what it handed in after which of them, or after `limit`) and the charts.

The exit status is 0 when the agent finished by itself, 1 when it was stopped by a limit or failed, and 2 when it was stopped at the gate or could not be started.

### A finder on five-minute bars

First try the [made-up markets](#a-five-minute-trial). For real data, set the universe, check the
[monthly bars, splits and dividends](#optional-five-minute-bars) cover both finder blocks, and fix
the three `intraday` dates in `config/data.yaml` before starting. Check isolation with
`uv run research check-runner`. Use the same login, finder model and per-run budgets as above.
Keep `bootstrap_samples` at 1,000 or more in `config/research.yaml`. The track ignores the daily
`max_horizon` and `finder_unseen_bars` settings.

```sh
uv run research agent run --role finder --store intraday --assignment finder_intraday_open.md
uv run research handoff --latest --role finder
```

The role is `roles/finder_intraday.md`. As on daily bars, an explicit assignment can be any
file. The optional variants `a`, `b` and `c` append `assignments/finder_intraday_method_<letter>.md`.
The tools have the usual trial costs. The owner's handoff gives the discovery, signal-test
and strategy-test dates and each registration's confirmation. Only the owner and developers see that result.

### A developer on five-minute bars

Run `research upgrade-instance --apply` on an existing instance for the new texts and
optional settings. Check the block dates and placement delay in `config/data.yaml`. To
try the whole developer workflow on made-up data, create a fresh instance with
`uv run research agent intraday-market --market developer --out DIR`. This prepares and
registers signals locally, without starting an agent. Select the instance as above.

```sh
uv run research run start --role developer --store intraday
uv run research tool list_universe --run RUN --json '{}'
uv run research tool search_ledger --run RUN --json '{}'
uv run research run end RUN
```

For an agent run, set the developer model and use
`uv run research agent run --role developer --store intraday --assignment developer_intraday_open.md`.
Use `research handoff --latest --role developer` and `research trace --strategy ID` to review the record.
See [five-minute developer tools](docs/intraday-simulator.md#developer-tools) for strategy declarations,
session windows, the benchmark and the stress results. `research evaluate` and the evaluator take a submission
through [the checks](docs/evaluation.md#five-minute-strategies).

### The tool server

`research tool-server --run RUN --instance DIR` is a local [MCP](https://modelcontextprotocol.io) server on stdin and stdout. The launcher starts it; you do not need to. It is fixed to one run when it starts, reads the role from the run's record, and offers that role's tools and nothing else. No tool input can name another run, role, store or instance.

- Each call goes to the same `call_tool` as `research tool`, so it is checked and written to the trial log (a `request_tool` call: to the tool requests) in the same way. The reply is the tool's JSON document; `chart` also returns the picture itself.
- Replies never say where the agent is: the chart's file path, the engine's own failure messages and every path of the instance, the repository and the runner are taken out.
- Each tool has an input schema and a description written for the agent. The schema states the engine's limits on text fields; a test keeps the two equal. When a model's call arrives with two text fields run together, which happens with long texts, the reply carries a `hint` that says so.
- **Budget.** `per_run.max_tool_calls` and `per_run.max_trials` are enforced here, counted from the run's trial log, so restarting the server resets nothing. Every reply says how many calls and trials are left. Once either is used up, the tools that spend trials (`explore`, `chart`, `test_signal`, `check_constraints`, `run_research_backtest`) are rejected with check `budget`; the tools that only read, record or close still answer, and `request_tool` uses up neither. One call that counts several trials (a backtest with a grid) may take the count past the limit. A rejected call is logged like any other.
- **Time.** In a session every reply also says how many minutes of `per_run.max_minutes` are left. When half, a quarter and a tenth of them are left, the next reply says so once in words (`time_note`), with the session's slowest calls and, from a quarter on, that it is time to hand in. A reply also says when another call as long as the slowest of its kind may not finish. When the minutes are gone, the same tools close as with a used-up budget. A call that is still running then is answered with that refusal, and its work goes on unseen until it is done or the session ends; only an evaluation is waited for. `per_run.minutes_to_hand_in` later the launcher stops the session. The launcher writes the session's beginning into `time.json` beside the transcript, so restarting the server resets nothing; the file is removed at the end.

### A trial: several independent agents

Agents that share a ledger are not independent: the second finder reads the first one's registered signals through `search_ledger`. A trial therefore gives each run a throwaway instance of its own.

```sh
uv run research agent trial --instance ~/calibration-instance --store disguised \
    --variants a,b,c --answers ~/calibration-instance/config/known_answers.disguised.yaml \
    --out ~/trials/disguised-1
```

For each run this creates an instance under `<out>/instances/` (or `--instances-dir`) with the source's configuration, `.env`, disguise mappings, role and assignment texts, the same data lake, and its own ledger, reports and cache. It then runs the agents, `--parallel` at a time (default 3), copies each run's transcript, summary and charts to `<out>/runs/<label>/`, scores the runs if `--answers` is given, and writes `<out>/report.txt` and `<out>/trial.json`. The output folder and the instances must be outside the repository and outside the source instance.

A developer works from registered signals, so a developer trial needs them in every throwaway instance: `--seed-ledger INSTANCE_DIR` copies that instance's ledger into each one before its agent starts. The report then lists, per run, the trials, backtests, strategies submitted with their headline development results, and declines.

An evaluator trial defaults to a copy of the source ledger and one open assignment. Use `--each-strategy` for one session per pending submission. Agent holdout release is off by default. [Testing the evaluator](docs/evaluation.md#testing-the-evaluator) shows how to build a synthetic control, allow releases in its throwaway copies and score the reviews.

The throwaway instances are kept by default and their paths are printed. With `--no-keep` each ledger's files are copied to `<out>/runs/<label>/ledger-copy/` and the instances are deleted. A throwaway instance shares the source's lake: delete its directory when you are done, and never run `purge-data` on it (the command refuses).

### A five-minute trial

Set `MARKET` and `TRIAL` to separate new directories outside the repository and `MODEL` to the
finder model. The first command creates five invented funds
and local data for 2017 through 2022. It needs no login, model or vendor. For a second
instance with no planted effects, use `--market noise` and a different directory.

```sh
uv run research agent intraday-market --out "$MARKET" --market planted --seed 0
uv run research agent trial --instance "$MARKET" --store intraday --model "$MODEL" \
    --variants a,b,c --answers "$MARKET/secrets/intraday_answers.yaml" --out "$TRIAL"
```

The second command starts agents and needs the [usual setup](#running-an-agent). It defaults to the five-minute
open assignment. The private answers stay in the source instance. Give them to `--answers`
to include a scorecard, or score kept runs later. Keep the trial output private too.
The scorer rebuilds the discovery block from the run's recorded dates. Its matches describe
similarity to the known predictions. Confirmation is a separate measurement on later sessions.

### The bench: trying a change to an agent

`research agent bench` runs finders under one or two set-ups (role texts, assignments, settings) on a made-up market with planted effects and on one with none, sorts what they registered without a person reading it, and says which differences are larger than the spread between runs. Use it before a changed text or setting reaches a real instance. [docs/bench.md](docs/bench.md) explains how to run it, what it costs and what it cannot show.

### Scoring

For a store where the right answers are known, `agent score` compares what ended runs registered with those answers.

```sh
uv run research agent score RUN [INSTANCE_DIR:RUN ...] --answers FILE --out DIR
```

- **The answers file** is YAML, kept in the instance and never committed: for a disguised store it gives the disguise away. `templates/config/known_answers.example.yaml` shows the format. It names the store, and either lists known relationships in the store's own symbols or says `expect_nothing: true`. Two kinds of relationship are written by hand: `pair` (two symbols whose stretched ratio predicts their relative return) and `volatility_persistence` (a symbol whose recent volatility predicts its later volatility). A third, `hidden_series`, is written by the bench.
- **How a signal is judged.** Its stored code is run again by the runner on the same store with the same cap, and its values are compared by rank correlation with reference series built by trusted code: for a pair, the negative z-score of the log ratio over several windows, in both orders; for volatility persistence, trailing realised volatility over several windows. A signal matches a relationship when its outcome fits (the relative return of exactly that pair, or the later volatility of that symbol) and the largest absolute correlation reaches `match_threshold` (default 0.5). Everything else is listed as "not on the list", which does not mean wrong: read it.
- **A store where nothing should be found.** A run passes only if it registered nothing. The scorecard also says whether `report_nothing_found` was called.
- **Output:** `scorecard.json` and `scorecard.txt` in `--out`, which must be outside the repository and outside every instance's ledger, cache and lake. Scoring writes nothing to a ledger.

## A full run, step by step

Use one instance and store throughout. Set `RESEARCH_INSTANCE` and the shell variable `STORE` first. Replace `SIGNAL_ID`, `STRATEGY_ID` and `EV_ID` with the ids on the preceding pages. The handoffs and traces are for the owner alone.

1. Start the finder and check that it finished its assignment. For more than a few sessions, [draw a round](docs/assignments.md) of assignments that spread out.
   ```sh
   uv run research agent run --role finder --store "$STORE" --assignment finder_open.md
   ```
2. Compare each signal's measurements on the finder's bars with the held-back stretch and choose a confirmed signal that is not a duplicate. The page gives each signal's confirmation and how many confirmations chance alone would give; it offers developer commands for the signals a strategy may read.
   ```sh
   uv run research handoff --latest --role finder
   ```
3. Give that signal to the developer and check whether it submitted a strategy or declined.
   ```sh
   uv run research agent run --role developer --store "$STORE" --assignment developer_one.md --signal SIGNAL_ID
   ```
4. Read the rationale, walk-forward results and outlook, then check the current `agent_may_release_holdout` setting shown on the handoff before sending a submission on. The page also lists any ideas the developer handed back to the finders; turning one into a finder assignment is your decision, and a signal found from one has not been tested on bars nobody saw until the strategy test.
   ```sh
   uv run research handoff --latest --role developer
   ```
5. Start the evaluator on the selected strategy and check that it completed the review and evaluation.
   ```sh
   uv run research agent run --role evaluator --store "$STORE" --assignment evaluator_one.md --strategy STRATEGY_ID
   ```
6. Read the evidence, the gates reached and whether the one-use holdout was released.
   ```sh
   uv run research handoff --latest --role evaluator
   ```
7. Follow the verdict back to the code and trials and investigate any link marked `BROKEN` (exit 1).
   ```sh
   uv run research trace --evaluation EV_ID
   ```
8. Read what the agents asked for, and note what you decide.
   ```sh
   uv run research tool-requests list --open
   uv run research tool-requests mark REQUEST_ID --as planned --note "..."
   ```

Use `handoff --run RUN_ID` to select a particular run. To follow one number, add `--number report.gates.screen.checks.edge_t.numbers.t` to the trace command for its evaluation. Gate and check names can also be given as zero-based positions, as in `report.gates.3.checks.0.numbers.t`. A missing path prints the available paths.

## Tests and checks

```sh
uv run pytest                    # all offline, on synthetic data; in parallel, four workers
uv run research check-repo       # run from the repository
```

The tests run in parallel by default: four workers (pytest-xdist, set in `addopts` in `pyproject.toml`). Each test file runs whole on one worker, so a fixture shared by a file's tests is built once. Four is the count that finished soonest when tried against 8 and 12 on a 12-processor machine: the run cannot end before its slowest file (the evaluator control, several minutes on its own), four workers are enough to fit the rest alongside it, and more workers each start sandboxed child processes that only compete for the processors. Other ways to run them:

```sh
uv run pytest -n 0               # serially, in one process: for debugging, `pdb` or reading output in order
uv run pytest -n 8               # with another number of workers (`-n auto`: one per processor)
uv run pytest -n 0 tests/test_runner.py::test_name   # one test, without starting workers
```

Files marked `heavy` (`pytestmark = pytest.mark.heavy`) take minutes in all; `tests/conftest.py` moves them to the front so that a parallel run starts them first instead of waiting on one of them at the end. Mark a new test file `heavy` if it becomes one of the slowest. The marker changes only the order; every test still runs. Tests must not depend on the order or share files with other tests: each works in its own temporary folder, and a test that looks for left-over job folders or processes looks only under its own folders.

CI (`.github/workflows/ci.yml`) runs on pull requests, on pushes to `main`, and on manual `workflow_dispatch`. Open a draft pull request to have a branch tested; GitHub does not start pull request runs while the branch conflicts with `main`, so merge `main` in first. A newer push to a pull request cancels its older run, while runs on `main` are never cancelled. CI splits the test files whole across four parallel groups balanced by measured GitHub run times (`tests/ci_split.py` and `tests/ci_weights.json`), keeping four workers per runner, runs `research check-repo` once, and reports one final `test` check that passes only if every group and the repository check succeeded. The tests that run submitted code need x86_64 Linux with Landlock and seccomp, and are skipped elsewhere with the reason shown. One test builds a runtime in a temporary directory and runs jobs as the user `nobody`; it needs root and is skipped otherwise. The agent tests use a small script that stands in for `claude`; no test calls a model or the network.
