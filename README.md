# agent_research

Base system for agent-driven investment research: a data lake, quality checks, calibration stores and the research engine (a locked-down runner for submitted code, automatic checks, standard measurements, the signal finder's tools and the trial log) today, with strategies and agents to follow. The design is in [ARCHITECTURE.md](ARCHITECTURE.md), the plan in [PLAN.md](PLAN.md) and the proof of concept in [POC.md](POC.md). This is milestone 2 (research engine).

## The repository rule

This repository is public and holds only the base system: code, templates with no personal values, tests on synthetic data, and documentation. It never holds credentials, market data of any kind, ledger entries, reports, results, bucket names, account numbers or role identifiers. Everything the system produces lives in an **instance** directory outside the repository, or in that instance's bucket. `research check-repo` enforces this (see below).

## Data licence

Each person needs their own Massive subscription, and raw data must not be shared. Read "Data licence" in [ARCHITECTURE.md](ARCHITECTURE.md) before downloading anything.

## Setup, from a clean clone to a built curated zone

Requirements: [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer.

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
   This creates `.env` (mode 600), `config/`, `cache/`, `ledger/` (its own git repository), `reports/` and, for calibration instances, `secrets/` (mode 700).
2. **Credentials.** Edit `$RESEARCH_INSTANCE/.env` and set `MASSIVE_API_KEY` (your own Massive key). The S3 backend also needs `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`. Nothing in the repository holds a value for these.
3. **Choose where the data lake lives** in `config/storage.yaml`.
   - **Local folder (simplest).** Leave `backend: local`. The lake is the folder `lake/` inside the instance unless you change `local.lake_path`.
   - **S3-compatible bucket.** Set `backend: s3` and fill in `s3.bucket`, `s3.lake_folder` (the only folder the engine may touch), `s3.region`, and optionally `s3.role_arn` (a role to assume) and `s3.endpoint_url` (non-AWS stores). Give the credentials access to that folder only, and keep public access to the bucket blocked. Set `s3.use_sha256_checksum: false` for stores that lack SHA-256 object checksums.
4. **Review the other config.** `config/universe.yaml` (funds), `config/data.yaml` (history start, date cap, quality thresholds, cache size limit in `cache_limit_mb`), `config/runner.yaml` and `config/research.yaml` (see "Research engine" below), and the placeholder `costs.yaml`, `constraints.yaml` and `budgets.yaml`.
5. **Download and build.**
   ```sh
   uv run research ingest funds                 # bars, splits, dividends into the raw zone
   uv run research ingest market-days           # whole-market daily bars, one raw file per weekday
   uv run research build-curated                # Parquet by date, plus curated/index.json
   uv run research check-data                   # writes reports/data_quality_curated.md
   ```
   Both downloads are resumable and can be repeated safely. Download early: the plan's window rolls forward each day.

## Commands

| Command | What it does |
|---|---|
| `research init PATH [--kind research\|calibration]` | Create an instance from `templates/`. Refuses to overwrite. |
| `research ingest funds [--universe FILE] [--to DATE] [--refresh-reference]` | Unadjusted daily bars, splits and dividends for each ticker into the raw zone, with a manifest. |
| `research ingest market-days [--from DATE] [--to DATE] [--retry-empty]` | Whole-market daily bars for every weekday; holidays are recorded. |
| `research build-curated [--full]` | Raw to curated Parquet (`bars_daily`, `splits`, `dividends`, `market_daily`) and the index. Deterministic. |
| `research working-copy --cap DATE [--store S] [--dataset D] [--keep]` | Capped working copy under `cache/`, deleted afterwards unless `--keep`. |
| `research build-calibration --source PATH --mode disguised\|noise --seed N` | Calibration store in a calibration instance, from a research instance's curated data. |
| `research check-data [--store S]` | Quality report in `reports/`; exit 1 only on duplicates or non-positive prices. |
| `research purge-data --yes` | Empty the lake folder and `cache/`, nothing else. |
| `research check-repo [--repo PATH]` | Fail if credentials, data, ledger or result files are tracked or staged. |
| `research install-hook [--repo PATH]` | Install `check-repo` as a git pre-commit hook. |
| `research setup-runner [--dir PATH] [--user NAME] [--python PATH] [--copy-from-engine]` | As root: build the runtime and the system user that submitted code runs as. Safe to repeat. |
| `research check-runner` | Report the runner's isolation layers, then prove them with hostile probes. Exit 1 if any probe gets through. |
| `research run start --role finder --store curated\|disguised\|noise [--assignment FILE]` | Create a run with one capped working copy. Prints the run id. |
| `research run end RUN` | Delete the run's working copy and close its record. |
| `research run list` | List runs. |
| `research tool NAME --run RUN [--json TEXT \| --input FILE]` | Call one of the run's tools. Prints one JSON document. |

All commands except `init`, `check-repo`, `install-hook` and `setup-runner` take `--instance PATH` or `RESEARCH_INSTANCE`; there is no default.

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

- **The data interface.** Submitted code receives `data` and the indicator library `ta`, plus `np`, `pd` and `math`. `data.symbols`, `data.fields`, `data.days`, `data.now`, `data.store_kind`; `data.series(symbol, field="close", bars=None)`; `data.price(symbol, field="close", back=0)`; `data.frame(field="close", symbols=None, bars=None)`. Prices are adjusted for splits and dividends from each fund's first bar forward, so a past value never changes when later data arrives. Days are calendar dates in the real store and plain numbers in a disguised one.
- **The runner.** Submitted code runs in a separate process that locks itself down before the code starts: a Landlock allow-list (read the Python runtime, write the job's output, nothing else, no TCP; the job's input is loaded before the lockdown and cannot be read afterwards), a seccomp filter (no sockets, no new processes, no changes to file modes or owners, no changes to scheduling priority, and more), limits on processor time, memory, file size and open files, no capabilities, an empty environment, and from outside a wall-clock limit and a limit on how much the job writes to its output folder in total. Only JSON and plain numeric arrays come back, and the engine checks them before use. This needs x86_64 Linux with Landlock and seccomp. Anywhere else the runner refuses to run submitted code.
- **Automatic checks.** Before anything runs, code is rejected if it imports anything outside numpy, pandas, math, statistics, itertools, functools and collections, or names a fixed date (or, in a disguised store, a fixed day number). Every signal is then run a second time on the same history, and again on history cut off at random points spread from its early part to its second-to-last bar. It is rejected if any value changes: that catches look-ahead and non-determinism. The same test runs again, with more cut-offs, before a signal is registered. What these checks do not catch is listed under "Known limits of the checks" in [docs/measurements.md](docs/measurements.md).
- **Measurements.** The same set for every signal, defined in [docs/measurements.md](docs/measurements.md).
- **The trial log and the ledger.** Every tool call is written to the instance's `ledger/`, which is its own git repository with one commit per write. Charts go to `reports/runs/<run>/charts/`.

### Runner setup

With no setup, the runner uses the engine's own Python and the engine's own user. That is already locked down as described above, and it is what the tests use.

For the full setup, submitted code also runs as a separate system user that owns nothing. That user cannot read a virtual environment under your home directory, so it gets a small runtime of its own. Run once, as root, from the repository:

```sh
sudo env "PATH=$PATH" .venv/bin/research setup-runner     # builds /opt/research-runner and the user research-runner
```

(If you already work as root, `uv run research setup-runner` does the same. `uv` must be on the `PATH` the command sees: it installs the packages.)

This creates a virtual environment from `/usr/bin/python3` holding only numpy and pandas at the versions in `uv.lock` plus the engine's sandbox-side package, the system user `research-runner` (no login, no home), and a jobs directory owned by root that only that user's group can enter. It prints what it did, and running it again changes nothing that is already in place. Before it reports success it asks the runtime's own interpreter to import numpy and pandas; if that fails although the packages are listed as installed, it installs (or copies) them again, and stops with the import error if they still do not import. Options: `--dir PATH`, `--user NAME`, `--python PATH` (another world-readable interpreter), `--copy-from-engine` (copy numpy and pandas from the engine's environment instead of downloading them; needs the same Python version).

Then set, in the instance's `config/runner.yaml`:

```yaml
runtime_dir: /opt/research-runner
user: research-runner
```

and prove it:

```sh
uv run research check-runner
```

`check-runner` lists the active layers, then runs hostile probes through the real runner: read a file outside the job, read the job's own input files, read the parent's environment, list directories outside the job, open TCP, UDP and unix sockets, change a file's mode, write outside the output directory, start a process, signal the parent, change scheduling or input/output priority, exceed the memory, time and processor limits, and write more output than allowed (in total, and in number of files). It fails if any of them succeeds. With a runner user configured, the engine must run as root to switch to it. The limits are in `config/runner.yaml` too.

### Runs and tools

A run is one assignment for one role, with one capped working copy. The cap is not chosen by the caller: for the real store it is `cap_date` in `config/data.yaml`, and for a disguised or noise store it is the `cap_day` that `build-calibration` wrote into the store.

A run is measured with what was there when it started. `run start` checks `config/research.yaml` first: a key that is not a setting, or a value of the wrong kind (a whole-number setting takes a whole number, not `5.0` or `"5"`), stops it with every problem named, before the working copy is made. The run record then keeps, under `measured_with`: the research settings, the engine's git commit (and whether tracked engine files differed from it; null when the engine is not a git checkout), the SHA-256 of the store's index document, the SHA-256 of each of `research.yaml`, `runner.yaml`, `universe.yaml`, `costs.yaml`, `constraints.yaml` and `budgets.yaml` that exists, and the versions of Python, numpy, pandas and pyarrow. Every tool call of the run takes its settings from the record, so editing `config/research.yaml` while a run is open changes nothing for that run. The runner's limits are not frozen: they are read from `config/runner.yaml` at each call, and the record holds the file's hash as it was at the start.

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

Each tool prints one JSON document: `tool`, `run`, `trial_id`, `status` (`ok`, `rejected` or `error`), `trials` (how many trials the call counted), then `result`, `rejection` or `error`, and `run_totals`. The exit status is 0 for `ok` and 1 otherwise.

A call that fails or is rejected after its code has run on the data counts one trial: an error message or a look-ahead rejection can carry information out just as a result can. A call refused before any code runs (bad input, the static check) counts none. [docs/measurements.md](docs/measurements.md) has the full table.

| Tool | Input | Result |
|---|---|---|
| `list_universe` | none | Symbols and which are tradeable, fields, day coverage, the store kind (saying plainly when names, price levels and dates are disguised), the cap, the outcome menu, the limits. |
| `explore` | `code`: `explore(data)` | A small table: at most 400 cells, numbers or strings of at most 40 characters. Counts 1 trial. |
| `chart` | `series`: up to six `{"symbol", "field"}` pairs, or `code`: `chart(data)` returning named Series; optional `rebase`, `log`, `ratio`, `title`, `bars` | The path of a PNG under `reports/runs/<run>/charts/`. Counts 1 trial. |
| `test_signal` | `code`: `signal(data)` returning one value per bar, or a pair of that and a dict of at most 20 named numbers; `outcome`: `kind`, `symbol`, `horizon`, and `symbol_b` for a relative return | The standard measurements and the free-form result. Never signal values. Counts 1 trial plus 1 per free-form value. |
| `register_signal` | `trial_id` of a passing `test_signal` call of the same run, `title`, `predicts`, `reason`, optional `sources`, `notes` | The new signal card's id. Measurements are copied from the trial by the engine. The look-ahead test is repeated with more cut-offs first, and a failure rejects the registration. A signal too close to a registered one is marked a duplicate. If some registered signals could not be recomputed for that comparison, the reply lists them in `not_compared_with` and the card's status is `registered_unchecked`, not `registered`. |
| `search_ledger` | optional `query` | Titles, outcomes and statuses of all past signals and nothing-found reports in the same store. Measurements only for work seen through a date no later than the run's cap. |
| `report_nothing_found` | `summary`, `reasons`, `tried` | Records the report and closes the assignment. |

The outcome kinds are `forward_return`, `forward_relative_return`, `forward_volatility` and `forward_volume`, each for a horizon of 1 to 20 bars. The same functions are available in Python as `engine.tools.call_tool(instance, run_id, name, input)`.

## Tests and checks

```sh
uv run pytest                    # all offline, on synthetic data
uv run research check-repo       # run from the repository
```

CI (`.github/workflows/ci.yml`) runs both. The tests that run submitted code need x86_64 Linux with Landlock and seccomp, and are skipped elsewhere with the reason shown. One test builds a runtime in a temporary directory and runs jobs as the user `nobody`; it needs root and is skipped otherwise.
