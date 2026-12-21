# agent_research

Base system for agent-driven investment research: a data lake, quality checks and calibration stores today, with the research engine and agents to follow. The design is in [ARCHITECTURE.md](ARCHITECTURE.md), the plan in [PLAN.md](PLAN.md) and the proof of concept in [POC.md](POC.md). This is milestone 1 (data).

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
4. **Review the other config.** `config/universe.yaml` (funds), `config/data.yaml` (history start, date cap, quality thresholds, cache size limit in `cache_limit_mb`), and the placeholder `costs.yaml`, `constraints.yaml` and `budgets.yaml`.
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

All commands except `init`, `check-repo` and `install-hook` take `--instance PATH` or `RESEARCH_INSTANCE`; there is no default.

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

## Tests and checks

```sh
uv run pytest                    # all offline, on synthetic data
uv run research check-repo       # run from the repository
```

CI (`.github/workflows/ci.yml`) runs both.
