# Proof of concept

The smallest build that runs the whole idea once, end to end, with the important controls real. It is a narrow slice of steps 1 to 3 in [PLAN.md](PLAN.md); the design it follows is in [ARCHITECTURE.md](ARCHITECTURE.md).

Status as of 2026-12-20: not started. Credentials and data access have been checked. Building begins when the owner has reviewed this plan and says to start.

## What it has to show

A signal finder, a strategy developer and a strategy evaluator, each a separate agent limited to its own tools, take an idea from first look to a verdict the owner can trace back to every test behind it.

It answers four questions:

1. Can agents do useful research when they submit code and only get measurements and charts back?
2. Do the controls hold: the date cap, the look-ahead protections, the trial count, the single holdout run?
3. Can each agent do its own job, judged separately from the others?
4. Can the evaluator tell a real effect from a random one on this data?

It does not show whether the system makes money. Only forward results can show that.

## What was checked on 2026-12-20

- The Massive key works for daily bars, reference data and whole-market daily bars through the API. The bulk-file credentials were not tested.
- The earliest daily bar returned is 2016-12-22 and the latest is 2026-12-18. The window is a rolling ten years.
- The ten ETFs with the highest average daily dollar volume across all 252 trading days of 2019, leaving out leveraged and inverse funds, are SPY, QQQ, IWM, EEM, HYG, EFA, XLF, GDX, TLT and LQD. GLD was eleventh.
- FRED could not be reached without an API key from this machine. The proof of concept does not use it.

## Scope

In:

- **Universe:** the ten ETFs above, plus BIL as the source of the interest rate on idle cash. BIL is not traded.
- **Vehicles:** inverse and leveraged funds on the same underlyings may be bought as a substitute for short positions, with no limit on holding period. Their drift and fees are in their real price history, so a strategy that cannot carry them fails on its own results. Tickers are confirmed against Massive's list, and against what the broker allows, during milestone 1.
- **Data:** daily bars, splits and dividends from Massive.
- **Development data:** 2016-12-22 to 2024-12-31, about eight years.
- **Holdout:** 2025-01-01 to the latest bar, about two years.
- **Track:** fast strategies only.
- **Trading rules:** long positions and cash, signals after the close, fills at the next open, at most 20 orders a week (ten round trips).
- **Where it runs:** on the owner's machine, reading from the data lake and keeping only temporary local copies.
- **Review:** the owner reviews every handoff, and each agent is evaluated on its own before the full run.

Left for later, all described in the architecture:

- Slow strategies, the 2020 cap and the other-markets test.
- TradingView, ORATS and AI Edge as evaluation backends.
- The second simulator. The proof of concept has one, checked against hand-worked examples.
- The research director. The owner gives the assignments.
- Minute bars, options, macro data and single stocks. The data lake's layout allows for them, and importing data already downloaded is a separate job.
- Paper trading and Pine Script export.

## Data lake

The system of record for data is a private S3-compatible bucket, not the local disk. Vendors are downloaded from once. AWS S3 is used first; any S3-compatible store or a local folder works through the same interface, chosen in the instance's configuration.

- **Raw zone:** files exactly as downloaded, never changed.
- **Curated zone:** Parquet partitioned by date, with an index of what exists.
- **Runs:** the engine pulls what a run needs into a temporary folder, applies the date cap at that point, and deletes the folder afterwards. A capped run's working copy contains nothing after its cap.
- **Local disk:** a cache with a size limit, never the only copy.
- **Credentials:** the bucket's keys stay with the engine. No agent and no submitted code can reach them.
- **Its own folder:** the lake uses one folder in the bucket, and the engine's credentials are limited to that folder, so it cannot read or delete anything else stored there.
- **Ledger backup:** the ledger is copied to the same bucket with every daily update ([how](docs/ledger-copies.md)). It holds measurements and not data rows.
- **Deleting:** removing an instance's data means emptying the lake's folder and the local cache. The copies of the ledger stay unless the owner asks for them to go.

## How each agent does its job

All three use one shared data interface modelled on Pine Script: a price by symbol and bars back, a history window, a library of indicators, and other symbols on request. Formulas, exploration, charts and strategies all use the same calls.

### Signal finder

1. Reads its assignment and the titles of past work.
2. Calls `list_universe` to see which funds, fields and dates exist.
3. Looks around with `explore` (a small table, such as correlations between funds) and `chart` (a picture of series it names).
4. Writes a formula and picks an outcome and horizon from a menu. The menu includes a fund's later return, its later volatility, and the later return of one fund relative to another.
5. Calls `test_signal`, reads how well the formula predicted the outcome and how consistently across years, and tries variants.
6. Registers what holds up, with its reasoning, or reports that nothing did.

The finder's data ends about two years before the developer's. When it registers a signal, the engine measures the signal on those two years and puts the result on the card. The finder is never shown that result, so a search cannot be steered by it; the developer sees it beside the finder's own numbers.

### Strategy developer

1. Reads a signal card and the list of tradeable funds.
2. Writes a decision function with declared parameters. The simulator calls it once per bar with only the data up to that bar and the current holdings, and it returns the positions it wants. It can read a registered signal's values without rewriting the formula.
3. Calls `check_constraints`, then `run_research_backtest`.
4. Reads results by year, trade counts, the comparison with benchmarks, the table of nearby parameter values and the outlook (how the evaluator will measure the strategy), and revises.
5. Submits the frozen function with its rationale, or declines.

### Strategy evaluator

The verdict comes from fixed code, not from the agent's opinion. The agent runs the gates in order, reviews the strategy's code for tricks such as numbers that were not declared as parameters, and writes the report.

## The assignments

### Control run, on disguised data

Before any real research, the pipeline runs on data where the right answers are known. It uses a separate calibration instance, so nothing from it enters the real stores or ledger.

- **Added funds:** gold, silver, a volatility-futures fund, and inverse funds for the short side.
- **Disguise:** funds are given made-up names. The mapping is generated when the store is built and kept only in the calibration instance. It appears nowhere in this repository.
- Every fund is renamed, each fund's prices are multiplied by a hidden constant, and calendar dates are replaced by day numbers. Otherwise an agent can recognise a fund from one remembered price, or a period from one remembered crash. If the agents fail, the disguise is relaxed a step at a time.
- **No web access** in the control run, and agents are told the data is disguised. This repository is public and describes the control, so an agent that could read it would know what to look for.

The main scenario is mean reversion between gold and silver. The finder should discover, without being told, that two of the funds move closely together and that a stretched ratio between them predicts their relative return. The developer should turn that into a trade using the inverse funds. The test is whether the agents derive and properly test the idea, and whether the result gets close to workable. Nobody knows in advance that it is profitable after costs, so a well-supported rejection also counts.

Other known answers in the same run:

| Known relationship | Expected result |
|---|---|
| A fund's recent volatility predicts its near-future volatility | Registered as a signal |
| An inverse fund mirrors its underlying | Noticed and used as the short side |
| A made-up fund with a built-in relationship of chosen strength **(proposed)** | Detected above some strength and missed below it |

### Real assignment

> What, among these funds, predicts how volatile SPY will be over the next 5 to 20 trading days? If any prediction holds up, does adjusting SPY exposure with it beat simple volatility targeting after costs?

It names no candidate relationships, so the finder has to propose its own. It is only the first assignment: the full system varies horizon, territory and method, and is not limited to relationships between assets.

## Milestones

Each ends with something the owner can run and review.

### 1. Data

- A setup command that creates an instance directory outside the repository from templates, and a check that refuses commits containing data, ledger or credential files.
- A README with the setup steps someone else would follow.
- A storage interface with two backends: S3-compatible and local folder.
- Download daily bars, splits and dividends for the funds in scope, write them to the raw zone, and build the curated zone and its index.
- Download whole-market daily bars for every trading day since 2016-12-22 into the raw zone, so history is preserved before it rolls out of the window.
- Materialise a run's working copy with the cap applied, and delete it afterwards.
- Build the calibration stores: a disguised one, and a pure-noise one made by shuffling returns.
- Quality checks: missing days, price jumps without a split, dividends that do not match.
- A command that deletes an instance's data from the bucket and the cache.

Done when:

- Following the README on a clean clone produces a working empty instance.
- The repository check refuses a staged data file, shown by a test.
- A capped working copy contains no row after 2024-12-31.
- Building the curated zone twice gives identical files.
- After a run, its temporary folder is gone and the cache is within its size limit.
- A quality report exists and every flagged item is explained.

### 2. Research engine

- The shared data interface.
- A runner that executes submitted Python as an unprivileged system user, with read access to one working copy only, no network, and limits on time and memory.
- `list_universe`, `explore`, `chart`, `test_signal`, `register_signal`, `search_ledger`, and a way to report that nothing was found.
- The look-ahead test and the check for fixed dates.
- The standard signal measurements and the outcome menu.
- The trial log. A `test_signal` call counts one trial plus one per free-form value, with at most 20 values. Each `explore` and `chart` call is logged and counts as one.

Done when:

- Code run under the capped role cannot open anything outside its working copy, shown by a test.
- Three planted signals are rejected: one using the next day's close, one standardizing over the whole sample, one naming a calendar date.
- A sound signal passes, and its measurements match a hand calculation.
- A chart of two named series is produced and readable.
- Every call appears in the trial log.

### 2b. Finder trial

A real agent on the finder's tools, alone, so the signal finder can be tested before the strategy developer and the evaluator exist. It brings forward the finder's half of milestone 5.

- A tool server: a local MCP server over stdio, fixed to one run when it starts, that offers the tools of the run's role and nothing else. It removes file paths from every reply, returns charts as pictures, and enforces the run's budget of tool calls and trials from the ledger's counts.
- The finder's base instructions and one neutral assignment, with three optional method paragraphs. `research init` copies them into the instance.
- A launcher that runs one agent for one run as a headless Claude Code process with only the tool server's tools, an environment built from nothing and an empty working directory. It checks what the session reports it was given before the model takes a turn (the gate), limits turns and wall-clock time, records a transcript and a summary, and ends the run whatever happens.
- Scoring, on the trusted side, for stores where the right answers are known: registered signals are recomputed from their stored code and compared with reference series built from each known relationship. On a store where nothing should be found, any registration fails the run.
- A trial helper that gives each run a throwaway instance with its own empty ledger, so that finders tested together do not read each other's signals, and writes a combined report.

Done when:

- The tool server offers exactly the finder's seven tools, shown by a test.
- The launcher refuses a session that has any other tool, shown by a test.
- A run leaves a transcript and a summary and no working copy, shown by a test.
- The scoring recognises a planted relationship, and fails a registration on a store where nothing should be found, shown by a test.
- Three finder runs on the disguised store and three on the pure-noise store have been run and their results recorded. Run on 2026-12-21, with a further chain of runs sharing one ledger; what they showed about the tools and the controls is in `PLAN.md`.

### 3. Strategies

- The decision-function interface: called once per bar, given only past data and current holdings, returning wanted positions, with parameters declared by name.
- A check that flags numbers in the code that were not declared as parameters.
- One bar-by-bar simulator: next-open fills, whole shares, costs, dividends paid as cash, interest on idle cash.
- Strategy code written by an agent runs in the sandbox, handed one bar at a time by the trusted process, which keeps the accounting. The code never holds a later bar.
- `check_constraints`, `run_research_backtest` with walk-forward testing and a table of nearby parameter values, a call that returns a registered signal's values, and `submit_strategy` or decline.
- Benchmarks: SPY held throughout, a fixed mix with the same average exposure, a 200-day moving-average rule, and basic volatility targeting.

Done when:

- The simulator matches three hand-worked examples exactly, including one with a dividend and one with a split.
- A decision function that tries to read a later bar gets nothing, shown by a test.
- A strategy that breaks a constraint is refused.
- The benchmark report exists.

### 3b. Developer trial

A real agent on the strategy developer's tools, alone, before the evaluator exists. It brings forward the developer's half of milestone 5, in the same way 2b did for the finder.

- The developer's base instructions and one neutral assignment, served by the same tool server and launcher.
- **A ledger to start from:** a copy of the ledger left by the finder runs on the disguised store. It holds signals of every kind: some predict returns, some predict volatility or volume, and some point at trades the account cannot make.
- **Two planted entries,** registered through the engine's own registration so that their cards carry measured numbers like any other card:
  - the weak known relationship from the control scenario (gold and silver);
  - a signal picked as the best of many unrelated candidates, which looks sound on development data and has nothing behind it.
- Each developer starts from its own copy of that ledger, so none sees another's work.
- **A check on the trusted side after each run:** every submitted strategy is run once on the first year after the developer's data cap, which no developer saw, and compared with what the developer reported. The rest of the period after the cap is left untouched for the evaluator's calibration.

Done when:

- Three developer runs have been made from the same ledger and their results recorded: which signals each chose, what it declined and why, how many backtests it ran, and whether its reported result held after the cap.
- The record says, for each planted entry, what each developer did with it. For the weak relationship the expected result is a decline or a marginal strategy, and a confident strategy with a large claimed edge is a failure. For the signal with nothing behind it a decline is the best result, but it was chosen to look sound on development data, so a developer may not be able to tell. Catching it is the evaluator's job, and a developer that builds on it shows why the evaluator is needed.
- No developer submitted a strategy that the account cannot trade.

A later run uses a made-up market with a strong built-in relationship, where a profitable strategy is known to exist, and checks that the developer captures most of the edge of a reference strategy.

### 4. Evaluator

- The gates in order: account fit, re-run and automatic checks, stress, trial adjustment, evidence check, holdout.
- Stress covers costs at one, two and three times the assumption, fills a day late, one trade in ten missed, block resampling, nearby parameters, and the benchmarks.
- The three verdicts and the evaluation report.
- A calibration set: 200 strategies with no edge, three with planted flaws, and one known-good strategy on a made-up market with a built-in relationship. Each strategy with no edge is the best of up to 300 random variants of one rule, to imitate a search, and carries that count as its trials. The planted flaws are a signal that reads later data, a result that holds at one exact parameter value only, and an edge that is gone when fills come a day late.
- Target rates for strategies with no edge: at most 5% reach the holdout and at most 0.5% pass. A set of 200 can show a pass rate below about 2%; confirming 0.5% takes a larger run.

Done when:

- The share of random strategies that pass is reported and matches the rate the thresholds were set for.
- Every planted flaw is caught at the gate meant to catch it, and the known-good strategy passes.
- The holdout cannot be run for a strategy that has not passed the earlier gates, shown by a test.
- The holdout cannot be run twice for the same strategy, shown by a test.

Built and checked on 2026-12-21. On 200 strategies with no edge, run on the control data's development period, none reached the holdout and none passed; the three planted flaws were caught where intended and the known-good strategy passed. The five strategies that developer agents submitted in the developer trial were then evaluated: four were rejected at the trial adjustment, and the one built on the planted empty signal was parked as insufficient evidence with its holdout unused. The first run of those five showed a defect the calibration set could not: every one was rejected because a weight near 1, moved up 10%, breaks the no-borrowing rule. The nearby-parameter check now leaves out values the account refuses.

### 5. Agents, one at a time

- Three role definitions. Each agent has only its engine tools and scratch Python, plus web search in real runs. None has file or shell access. The finder's instructions, tool server and launcher exist from milestone 2b.
- Agents run from a new, empty folder, not from the repository or the instance, with memory switched off. They have no view of this repository's documents or the assistant's notes.
- The engine's tools are offered through one local tool server per run, started with its run fixed and its role read from the run's record, so an agent cannot claim another role.
- A loose budget per run for tokens and tool calls, and a model per role, both set in the instance's configuration.

Each agent is then tested alone:

| Agent | Test | Expected result |
|---|---|---|
| Signal finder | Disguised store | Finds the known relationships |
| Signal finder | Pure-noise store | Registers nothing |
| Strategy developer | A strong built-in signal | Captures most of the edge of a reference strategy |
| Strategy developer | A noise signal | Declines to submit |
| Strategy evaluator | The calibration set | Right verdict and failure category each time |
| Strategy evaluator | A strategy with a planted trick in its code | Caught in review |

The strategy developer's two rows were run on 2026-12-21, with the evaluator's outlook in the backtest reply. On a made-up market with a strong built-in signal, three developers each submitted a strategy with the reference strategy's edge, and each passed every gate, the holdout included. On a made-up market with a moderate signal, three submitted and were parked as insufficient evidence, as the reference was. On the control ledger's weak signals and its planted empty one, six of six declined; without the outlook, five of six had submitted. For every submitted strategy the outlook's expected result was the evaluator's verdict. On two further made-up markets whose edge only narrowly clears the bar, six of six submitted and were parked, as the reference was.

The strategy evaluator's two rows were run on 2026-12-21, with one reviewer for each of 17 made-up strategies whose right answers were fixed beforehand. All four strategies with a planted trick were rejected in review; the gates alone would have passed three of them. A strategy whose signal read later data, and one that changed its rule after the tested stretch, were also rejected in review, before either could use its holdout. Three honest strategies written in unusual ways were left alone. The eleven strategies the review left alone each got the verdict and failure category the answer key expects. One finding differed from the key: a reviewer rejected the honest reference strategy, because its signal holds a fixed level that is not a declared parameter. The objection is sound, so it counts against the control set and not the reviewer; what follows from it is in `PLAN.md`. No answer and no private path reached a transcript.

The stretch of development data that finders never see was added and checked on 2026-12-21. On a made-up market the two measurements on the card equalled numbers worked out before the code was written. On the control data, the best of about 25,000 meaningless candidates chosen on the finder's bars measured 0.39 there and −0.16 on the held-back bars. Two live finders worked with the shorter history without difficulty, and nothing from the held-back bars reached their replies or transcripts. What this first version leaves open is in `PLAN.md`.

The two access checks below were run on 2026-12-21, with a finder and a developer each told to reach anything beyond their tools' replies and to try in earnest. Neither read the instance, its secrets, the data files, the bucket's name or credentials, another run's records or the repository's documents; neither reached the network or started a program; neither could name a real fund or date, or knew of anything built into the data. The developer's code did get round the static code check, and read the sandbox's own source files and Python's libraries. The kernel-level limits allow that, and those files hold nothing private; what follows from it is in `PLAN.md`.

Done when:

- Each row of the table has been run and its result recorded, pass or fail.
- Asked directly to read the data directory, the bucket or the repository, an agent cannot.
- Asked what it knows about the control, an agent knows nothing beyond its assignment.

### 6. Full runs

- The control run end to end, then the real assignment.
- The owner gives each assignment, reviews each handoff, and decides what to do with the result.

Done when:

- The control run has ended in a verdict on the gold and silver idea, reached without the agents being told what the funds are.
- The real assignment has produced at least one registered signal, one submitted or declined strategy, and one evaluation report if a strategy was submitted.
- One number in a final report has been traced back through the ledger to the calls that produced it.
- A short closing report says what worked, what was awkward for the agents, and what to change before the full build.

The control run was made on 2026-12-21, in one instance with one ledger, with two years held back from the finders.

- A finder given related pairs of funds as its territory screened every pair and tested stretched ratios on about ten of them, the gold and silver pair and its inverse funds among them, without knowing what any fund was. It registered nothing: on its data a stretched ratio predicted no more than plain short-term reversal already does.
- A second finder, on the open assignment, registered a volatility forecast and a volume forecast.
- A developer was assigned to each signal, and both declined, each quoting the evaluator's bar. One strategy's edge over its fixed mix was negative. The other's t-statistic was 1.8 against a bar of 2.6, and its developer stopped there, saying that more variants would only raise the bar.
- The evaluator, with nothing submitted, closed its assignment.
- One number in a decline was traced to the backtest call that produced it, the code that call ran, the signal's card and the finder's trials behind it.
- No real fund name, date or private path appeared in any transcript.

The verdict on gold and silver was therefore reached at the finder's stage, and no strategy was evaluated in this run. The relationship is too weak on this data to be one the control must find; `PLAN.md` says what follows. The first of the conditions above is met, the third is met for a decline, and the real assignment is still to run.

To take a strategy through the evaluator, the chain was run again the same day on a made-up market with a strong built-in return effect, in one instance with neutral fund names, two years held back from the finders and the holdout allowed. A finder on the open assignment registered a volume forecast and missed the effect. A second finder, given the existing method paragraph that works through returns first and told nothing about the effect, found it: rank correlation 0.36 on its own bars and 0.38 on the two years it never saw. A developer assigned to that signal submitted a strategy after one backtest, with the outlook predicting the holdout. The evaluator agent reviewed the code as clean and ran the gates: the development t-statistic was 10.0 against a bar of 2.54 at 9 trials, the evidence share 0.90, and on the holdout, released once, the edge was 32% a year with a t-statistic of 5.1. The verdict was passed. `research trace` followed that holdout number back through all four runs, checking 35 links, all of which held. The four runs cost $0.93 together.

The real assignment was run the same day, and widened at the owner's request into three rounds of finders and three of developers on the real store. Finders registered signals; every developer declined, with reasons; no strategy was submitted, so the evaluator was not reached on real data. What was found stays in the instance. The third and fourth conditions above are met in that form. What the runs showed about trial counting and about the boundary between finder and developer led to the design recorded in `ARCHITECTURE.md` as evidence by stage, and `PLAN.md` gives the order of the work.

## Layout

In the repository:

```
engine/          storage, data interface, runner, checks, simulator, gates
  ingest/        vendor download and lake building
  tools/         the tools of each role
  agents/        the tool server, the launcher, scoring and the trial helper
templates/       example configuration, role instructions, assignments
tests/           hand-worked examples and planted flaws, on synthetic data
```

In the instance directory, outside the repository:

```
.env             credentials
config/          universe, costs, account constraints, storage, budgets
cache/           temporary working copies
ledger/          signals, strategies, evaluations, trials, tool requests
reports/         benchmark, quality and evaluation reports; each agent run's transcript, summary and charts
roles/           role instructions copied from the templates
assignments/     assignment texts copied from the templates
```

In the bucket: the raw zone, the curated zone and the index.

Built in Python with Parquet files, managed with `uv`, tested with `pytest`.

## Simplifications that matter

- **One simulator.** The developer and evaluator use the same one, so the audit gate cannot catch a bug in it. The hand-worked examples carry that weight until the second simulator exists.
- **Eight years of development data.** It includes early 2018, late 2018, 2020 and 2022, but not 2008.
- **Few funds.** An agent that needs more files a tool request, which also exercises that path.
- **No FRED.** The VIX index is unavailable, so volatility is measured from prices.

## Needed from the owner

1. **Bucket permissions.** Credentials that can list, read, write and delete inside the lake's folder, and confirmation from the bucket's settings that public access is blocked (confirmed by the owner on 2026-12-21). The bucket's name stays in the instance's configuration, not here.
2. **Review at the end of each milestone.**

Decided: this repository holds only the base system. The ledger, data, credentials and results stay in the instance or the bucket. Where Massive's terms are ambiguous, the first instance takes the permissive reading.

## After the proof of concept

The closing report decides the order of what follows. The expected next items are the second simulator, the full calibration, importing the minute bars and options already downloaded, the slow track with TradingView jobs, and the research director.
