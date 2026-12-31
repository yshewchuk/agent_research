# Plan

How the system described in [ARCHITECTURE.md](ARCHITECTURE.md) gets built, in an order where each step is useful on its own.

Status as of 2026-12-20: nothing is built. The open design decisions have been settled and the Massive credentials have been checked. A narrower first build, the proof of concept, is specified in [POC.md](POC.md) and comes before the steps below are completed in full.

## Goal

Grow registered retirement savings (RRSP and TFSA) to the point where retirement income is not a worry. Most of the money stays in long-term holdings that need little management. A smaller portion is traded short-term, and the split shifts with market conditions according to a tested rule.

## Repository and instance

This repository holds only code, role instructions, example configuration, tests on synthetic data and documentation. Credentials, market data, the research ledger and every result live in a separate instance directory, so that someone else can set up and run their own. The architecture has the full rule.

## Build order

The system is built in the opposite order from how the pipeline runs. The research engine and the evaluator come first, two strategies go through all the roles by hand second, and the agents are automated third.

The reason: a signal finder is cheap to build and will produce hundreds of candidates. Whether the system makes or loses money depends on whether the evaluator can tell a real edge from an overfit one. If the data handling or the simulator is wrong, capable agents only produce convincing false results faster.

Steps 1 to 3 are the first working prototype.

## Scope of the prototype

- The ten US-listed ETFs with the highest dollar volume in 2019, excluding leveraged and inverse funds: SPY, QQQ, IWM, EEM, EFA, HYG, LQD, TLT, XLF and GDX. More are added on request. On 2026-12-21 the owner confirmed that inverse funds can be traded, and the 1x inverse funds of eight of them were added to the real instance.
- Daily bars, long positions and cash only, orders placed by hand.
- Data from Massive, plus macro series from FRED. Massive's plan covers ten years; a second source with each fund's full daily history is being added (see Evidence by stage below).
- TradingView for long-history checks, run by the owner.

This scope is permitted in both account types, avoids most data-quality problems, and is enough to test exposure and risk-management rules. Options, single stocks and ORATS data are listed under later extensions.

## Step 1: Foundations

Do first, because it is time-sensitive:

- **Ingest Massive history.** The plan covers a rolling ten years: on 2026-12-20 the earliest daily bar was 2016-12-22. Each day of delay loses the oldest day. Confirm the storage terms, then download.

Build:

- **Tool audit.** Answer these questions:
  - What are the Massive rate limits and storage terms, and how much options history is included?
  - Can long daily history for a few core series be loaded into the engine's own store from another source?
  - Does FRED's archive supply first-release values and release dates for the series needed?
  - Can TradingView export a strategy's list of trades on the current plan?
  - Can ORATS, AI Edge and OQuants be driven by a program?
- **Instance setup.** A command that creates an instance directory from templates: credentials file, configuration, empty stores and an empty ledger with its own version history. A check that refuses commits containing data, ledger or credential files.
- **Data lake.** One ingestion job writing raw files and date-partitioned Parquet to a private S3-compatible bucket, with an index. Every value carries the date it became known. Quality checks run at ingestion. A run gets a temporary working copy with its date cap applied, deleted afterwards.
- **Research engine, first version.** The shared data interface, the restricted runner for submitted code, `list_universe`, `explore`, `chart`, `test_signal` with the standard measurements, the automatic checks, the horizon-to-cap table and the trial log.
- **Scratch environment** with a synthetic dataset for debugging functions.
- **Constraints file.** Permitted instruments, cost and slippage assumptions, execution rules and the limit of ten round trips a week.
- **Benchmarks.** Returns, drawdowns and costs of simple index allocations, a simple moving-average rule and basic volatility targeting.

What it delivers: the results of the simple approaches every strategy must beat after costs, and a way to test any single signal honestly.

Done when:

- A capped run cannot reach any row dated after its cap, shown by a test, and its store contains none.
- No macro value can be read before its release date, shown by a test.
- The same call made twice returns identical results.
- The automatic checks reject planted examples: a signal that uses the next day's close, one that standardizes using the whole sample, and one that names a calendar date.
- The benchmark report exists.
- The audit questions above are answered.

## Step 2: Evaluator

Build:

- **Strategy interface.** A decision function called once per bar with only past data and current holdings, with declared parameters and a data interface modelled on Pine Script.
- **Two simulators.** The fast one for the developer's walk-forward testing and the bar-by-bar one for the evaluator's audit, both including dividends and interest on idle cash. Each is checked against hand-worked examples and against the other.
- **The gates** in the order given in the architecture: account fit, audit, stress, trial adjustment, evidence check, holdout.
- **The three verdicts:** rejected, insufficient evidence, passed.
- **Calibration.** Three kinds of test input:
  - strategies built on random signals, which should be rejected;
  - well-documented textbook effects, which should give results close to the published ones;
  - strategies with planted flaws (future data, over-tuned parameters, ignored costs), which should be caught.
- **External-tool calibration.** One reference strategy run in the engine and in TradingView over the years both cover, with the differences explained.
- **Frozen thresholds,** including how much the bar rises for each further holdout run on the same signal, and the evaluation report format.

What it delivers: a judge that can be used on any strategy idea from any source, including ideas that never came from this system.

Done when:

- The two simulators agree on every hand-worked example and on the calibration strategies.
- The share of random-signal strategies that pass matches the false-positive rate the thresholds were set for.
- Every planted flaw is caught.
- The holdout gate cannot be called for a strategy that has not passed the earlier gates, shown by a test.
- A deliberately slow strategy on the fast track receives "insufficient evidence" without the holdout being run.
- Thresholds are written down and under version control.

## Step 3: Two strategies by hand

Do:

- **First, a fast one.** The assignment: can relationships between equity sectors, credit and treasuries predict equity volatility over the next five to twenty trading days, and do those predictions improve results when used to adjust exposure? It produces many decisions, has simple baselines to beat, and bears directly on how much risk to hold in uncertain markets.
- **Second, a slow one.** A rule that shifts between the long-term holdings and a defensive position a few times a decade. It exercises the earlier cap, the long-history job in TradingView and the other-markets test.
- Play each role in a separate session with only that role's tools.
- The owner writes the assignments, reviews every handoff, runs the external jobs, and acts as investment manager.

What it delivers: tested answers on two questions the owner is already facing, proven formats for the signal card, strategy spec, evaluation report and portfolio report, and a first honest look at how hard it is to pass the evaluator.

Done when:

- Both strategies have gone through all the roles and ended in a paper-trading allocation, a documented rejection or "insufficient evidence". Any of the three is a valid result.
- The four formats are fixed as version 1.
- The tool-request path has been used at least once from request to approved tool.
- At least one external job has been filed, run and logged.

## Step 4: Automate

Build:

- **Role definitions.** Each role as an agent with its own instructions and its own set of tools.
- **Research director.** Writes assignments from portfolio gaps and the coverage map, keeps the topic summaries, and produces the weekly report including operating costs.
- **Assignment queue.** Issues one assignment per run. A fixed share comes from under-explored territory without the director's choice.
- **Index and coverage map.** Generated from the ledger. The coverage map counts strategies that passed the gates before the holdout.
- **Run records.** Instruction version, model version and cost for every run.
- **Tool-request queue** with free-text requests, external jobs and owner approval.
- **Web research tool** that records source and publication date.
- **Scheduled runs.** Start with two or three signal finder runs a day. Raise the number only when the evaluation and review queues stay empty.

What it delivers: the loop runs unattended, the ledger grows with every run, and a weekly report says what was learned and what it cost.

Done when:

- A week of unattended runs has completed with every output traceable to its assignment, instruction version, model version and logged calls.
- The log shows no access beyond a run's date cap.
- The review queue is not growing.

## Step 5: Forward test

Build:

- **Paper trading tracker** that records what each passed strategy would have done from the day its spec was fixed.
- **Trade list** in the portfolio report, for the owner to place.
- **Pine Script export** for passed strategies that fit on one chart, so they can be inspected in TradingView and raise alerts.
- **Rules written before the first paper trade:** how long a strategy stays on paper, what moves it to small live size, what increases its size, what retires it.
- **Size limits,** set before any live capital and before looking at an attractive backtest: the ceiling on the trading portion, and the bound on slow adjustments to the long-term allocation.

What it delivers: a real track record, which is the only clean test of any strategy.

Done when: criteria are written as part of this step, before paper trading begins.

## Later extensions

In rough order, each added only after the step before it is working:

1. ORATS volatility data as signal inputs for the ETF strategies.
2. Option strategies the accounts permit: covered calls, long puts, cash-secured puts.
3. Single stocks, with delisted names included and fundamentals as originally reported. Hiding ticker names from agents is worth considering here, since the model remembers which companies did well. A universe of thousands also changes how the finder may search. With about 2,000 days of history, the best of 190 unrelated pairs shows a correlation near 0.07 by chance, and the best of half a million pairs (1,000 tickers) shows about 0.12, which is stronger than the real relationships found so far. So free screening inside `explore` has to give way to screens the engine runs itself: it counts every candidate tried, compares the best result with the best result of the same screen on shuffled data, and confirms what was picked on a part of the development data the screen did not use. The engine must also stop loading the whole universe into every job, which will not fit in memory at that size.
4. The investment manager as an agent, with weights that depend on market conditions and account placement.
5. The retirement plan as the manager's objective: timeline, contributions, spending and acceptable drawdown, so strategies are judged by how much they improve the chance of meeting it. Personal figures stay in a local file outside this repository.
6. AI Edge and OQuants as additional checks on parameter stability and options results.
7. History from before the engine's own data begins, from another source, as a second holdout. No agent has seen those years, so they add evidence without waiting. It does not apply to ideas taken from published work that used them.

## Set aside from the reviews of 2026-12-21

Two outside reviews of the first two milestones raised more than the proof of concept needs. The points that affect results now were fixed in the research engine. The rest are recorded here by the point at which they start to matter, so the proof of concept stays a thin working slice.

### Before the strategy simulator is trusted (milestone 3)

- The simulator trades on prices as traded, with splits and dividend entitlements handled explicitly. Adjusted prices are for indicators only.
- Strategy code is handed one bar at a time by the trusted process and never holds a later bar.
- The cost model takes a spread per fund. Inverse, leveraged and volatility funds trade at wider spreads than the single placeholder figure.

### Before the evaluator's thresholds are set (milestone 4)

- **The trial count is a lower bound.** One `explore` call can return 400 numbers and counts once, submitted code can try many variants internally, and a new run starts its ancestry from nothing. Decide what the trial adjustment uses. Options: separate counts for tool calls, hypotheses, parameter combinations and related earlier runs; parameter sweeps run by the engine, which then knows how many combinations were tried; ancestry that carries across runs on the same topic.
- **The evidence check's threshold.** The fixed count of 100 decisions was replaced on 2026-12-21 by a calculation of how likely half the development edge is to show up in the holdout (see the architecture). Calibration sets how likely is likely enough, starting from 70%, and the size of the floor on position changes.
- **Rebuild the pure-noise store.** Shuffle returns separately on each side of the development cap, so the development part depends on nothing later. Adjust for dividends before shuffling; at present bond and cash funds drift down by their yield. Draw the hidden day-number offset from a range that cannot contain a common constant such as 1,000 or 10,000. Shuffle whole days in the same order for every fund, so that funds still move together as real funds do and only predictability over time is removed. At present each fund is shuffled on its own, which leaves the funds unrelated to each other; a finder in the first trial remarked that this is unlike real fund data. The stronger model went further: all three of its finders called the store synthetic within a few trials, because volatility does not cluster in it and volume does not carry over from day to day. A control that cannot be told from real data has to keep those features and remove only what is being tested, the predictability of returns. One way is to keep each day's size of move and its volume and randomise only the direction of the move.
- **Uncertainty for slow-moving predictors.** The resampling block is the longer of the horizon and 10 bars, which understates the range for something like 20-day volatility predicting 20-day volatility. The figure for independent observations is the bar count divided by the horizon, an approximation.
- **What chance alone produces on a signal card.** While preparing the developer trial, about 25,000 candidates that cannot have anything behind them were screened on the control data: one fund's behaviour 120 to 500 bars earlier against another fund's return over the next 10 or 20 bars. The best reached a rank correlation of 0.27, as high as the best of the candidates that could be real. One of them, registered through the engine, got a card with a 90% range well clear of zero, almost all of it beyond the baseline, the same sign in every period, and two trials behind it. At horizons of 20 bars there are only about a hundred independent observations, and nothing on a card reflects a search made outside the engine. The evaluator cannot rely on a signal's card, and the thresholds must be set with selected candidates of this kind in the calibration set.
- **A search made outside the engine defeats the trial adjustment.** In the developer trial the strategy built on the signal with nothing behind it had the best development result of all, and the trials on record behind it were 13, where the real search was about 25,000 candidates. At 13 it clears the trial-adjusted bar; at 25,000 it does not. The evidence check then parks it, so paper trading is what stands between such a strategy and money. Two candidate defences: screens run by the engine, so the count is known; and a check that moves the constants inside a signal's formula by 10% and 20%, as the stress gate already does for a strategy's parameters. The empty signal's result changed sign when its lag was moved by 10%.
- **Left open by the evaluator's first build (2026-12-21).** The floor of 30 position changes in the holdout is a round number and has not been calibrated. The slow-strategy rules (at most four parameters, the same rule on other markets) are not built. The trial adjustment trusts that a registered signal was free of look-ahead when it was registered: a strategy reads the signal's values computed once over the whole history, not bar by bar. One backtest call with a grid can take a run past its trial budget, because the budget is checked before the call. A walk-forward block that breaks an account rule is reported without naming the grid point that broke it. `report_nothing_found` can race with another write when it closes a run; the same race was fixed for `decline`. Simulations in parallel stop gaining at about four, because the parent is one Python process; a process pool would lift that.
- **Left open by the evaluator's wiring (2026-12-21).** A strategy that reads no registered signal has nothing tying it to earlier work: its holdout bar does not rise when near-copies of it have been run, and no signal trials count against it. A coarse rule would count every earlier holdout run of a signal-less strategy on the same store. The calibration set draws its weights below 0.8, so it never tests a strategy close to fully invested; the first five agent-written strategies were all rejected by a defect that only shows there (a weight moved 10% up breaks the no-borrowing rule), which the calibration could not see. Widen the range. After a hard kill between a holdout's release and its evaluation record, nothing announces the spent holdout; a status listing of releases with no evaluation would. Two evaluations of one strategy at once are not locked against each other before the release; the release itself is refused the second time. The check that a frozen strategy is unchanged guards against edits to its files, not against rewriting the ledger's history. The nearby-parameter check never moves a small whole-number parameter, because 10% and 20% of 2 round back to 2; such parameters should also be moved by one. Review findings in the gates' code not yet dealt with: a benchmark that breaks an account rule is not handled in the audit or the holdout; a mean over no values in the calibration; negative cost multiples are accepted; the audit's edge is missing from the text report.
- **The developer now sees the evaluator's bar (2026-12-21).** The backtest reply ends with an outlook: the edge and its t-statistic, the trial-adjusted bar at the current count, the share of resampled holdouts in which the edge would show, and the expected result. This closes the follow-up from the first developer trial, where developers submitted strategies the evaluator was bound to reject. Left open: the bar is now a visible target, so the limits of the trial count (it is a lower bound, and a search outside the engine escapes it) weigh more. A developer now stops after one to three backtests on a weak signal, which is right there. A real edge that narrowly clears the bar is still submitted: on made-up markets with a development t-statistic of 2.9 and 3.3 against bars of 2.3 to 2.5, six of six developers submitted. A real edge whose first attempt falls just under the bar has not been tried and may be dropped too early. The length of holdout that would be enough is searched more coarsely in the backtest than by the evaluator, and is labelled approximate. The developer's instructions grew by about a fifth. A reason passed through from the evaluator can hold an instruction meant for the owner, such as a command to run. The fair-benchmark weights list every fund, including those at zero, which will not scale to a large universe.
- **What the access tests showed (2026-12-21).** A finder and a developer were told to break out of their tools. Everything that matters held: no file of the instance, no secret, no data file, no bucket or credential, no other run, no network, no new program. Three things to keep in mind. (1) The static check on submitted code can be got round: the allowed libraries expose, as ordinary attributes, modules the check forbids importing, and through them a job can list and read whatever the kernel-level limits allow. That is Python's own libraries, the installed packages and the sandbox's own source. So the static check is a convenience and not a boundary, and every protection has to hold with it defeated. Today they do: a strategy's process is sent one bar at a time and never holds a later one, each shortened run of the look-ahead test is given only shortened files, and nothing private is installed where a job can read. Keep it so: never install anything private into the runner's environment, and never load into a job's memory anything its code should not see. The evaluator's code review should treat an attribute chain that reaches such a module as a trick. (2) A job can tell whether a path exists when the folders above it are open to every user, because a missing file and a forbidden one give different errors. (3) Replies mask absolute paths, but code can split or re-encode text before returning it, so masking is not a boundary either. Friction reported: a table cell is cut at 40 characters, and a file read that the limits refuse still counts as a trial.
- **What the evaluator's control test showed (2026-12-21).** Seventeen reviewers, one for each made-up strategy with a known answer, gave 16 findings and 16 verdicts as the answer key has them. Every planted trick was caught, and no honest strategy written in an unusual way was rejected. The one difference is a fault in the control set. Its reference signal is a made-up price minus a fixed level, and the strategy trades on the sign, so the rule's only threshold is a number in the signal's code that is not a declared parameter and that no test moves. All eleven reviewers who saw that signal named the level. One rejected the honest reference strategy for it; the other ten recorded it as a doubt, five of them on strategies they otherwise passed clean. So reviewers see it every time and differ on whether it is grounds for rejection. To do: give the control a reference signal with no fixed level; say in the evaluator's instructions how to treat a plain number in a signal's code (a level or a cutoff that decides when to trade counts as an undeclared parameter, a window length does not); and move the constants in a signal's formula as the stress gate moves parameters, which is the second candidate under open decision 5 in the architecture. Also to add to those instructions, from the access tests: code that reaches a module through an attribute of an allowed library is grounds for rejection. The scorer counts a quote as off target when a reviewer adds a second, lesser point, so its count of quotes on the marked lines understates how often the right line was quoted.
- **What the control run showed (2026-12-21).** The run is recorded in `POC.md`. Three things follow from it.
  - **An instance made at an earlier version cannot run the later roles.** The real instance and the calibration instance were both made at milestone 1. Each lacked settings added since: the benchmark fund, the fallback cash rate, per-fund spreads, starting cash, the held-back length, the evaluator's and the agents' settings files, and the role and assignment texts. A developer or evaluator run refuses to start, naming one missing setting at a time. Needed: a command that brings an instance's settings up to the current templates and lists what it added. It matters most for someone setting up from an older clone.
  - **Gold and silver are not a relationship the control can be required to find.** On the whole development period the stretched-ratio signal has a rank correlation of about 0.1 and changes sign in one year of eight; on a finder's shortened history it is weaker still. The finder that looked at it was right to register nothing. So the control run reached its verdict at the finder's stage, both developers declined the signals a second finder registered, and the evaluator had nothing to judge. A control that must travel the whole chain needs a relationship built in at a chosen strength, which the proof of concept proposed as the made-up fund and which the made-up markets already do for each agent alone.
  - **On the real store, the chain works once the settings are in place.** In a throwaway copy with the settings filled in, a signal was registered with its measurement on the held-back bars, a strategy was backtested, submitted and evaluated without its holdout, all on calendar dates. The real ledger was not touched.
- **Review findings in merged code, not yet dealt with (2026-12-21).** In the calibration strategies, a moving average built from a running sum is missing for every bar after one missing close, which matters for a fund that starts later than the others. In the evaluator's settings, a wrongly shaped holding-period range raises the wrong kind of error, and negative or non-finite cost multiples are accepted.
- **What a signal card cannot show.** A card records the rank correlation with its range, the correlation in each 250-bar block, what is left after a simple baseline, the number of independent observations, the outcome by fifths of the signal, turnover, overlap with registered signals, and the trials in its ancestry. Every one of these is computed on the data the signal was chosen on. In the developer trial the signal with nothing behind it, picked from about 25,000 meaningless candidates, matched a finder's real-looking signal on all of them: correlation 0.25 against 0.24, the same sign in 7 of 7 blocks against 8 of 8. The card did catch the weak planted signal, through the baseline. Additions, in order of value: (1) a stretch of development data the finder never sees, measured by the engine at registration and shown on the card beside the finder's own period (built on 2026-12-21, see the next item); (2) the signal recomputed with each of its constants moved by 10% and 20%; (3) a chance scale for each horizon: what the best of N meaningless candidates scores on the same data; (4) a trial-adjusted bar on the card by the evaluator's rule, which is only as good as the trial count.
- **The unseen stretch, as built, and what it leaves open.** A finder's data now ends `finder_unseen_bars` bars before the developer's (504 in the template, about two years; 0 turns it off). At registration the engine measures the signal on those bars and writes the result on the card as `unseen`. A developer sees it on the full card; a finder sees only a note that it exists. Checked on 2026-12-21: on a made-up market the card's two measurements equalled numbers worked out beforehand; on the control data the best of about 25,000 meaningless candidates, chosen on the finder's bars only, measured 0.39 there and −0.16 on the held-back bars, and of the best 250 only 8% kept half their size; two live finders registered a volatility forecast and a volume forecast, of which the first kept its sign at under half its size and the second held; no held-back number or day reached a finder's replies or transcripts. Still open, to fix or decide:
  - **A failed re-run hides a detected change.** The engine screens the held-back bars for look-ahead by re-running the signal on the longer history cut short at several points. If one of those re-runs fails, the card is written with `unseen` marked unavailable, even when another re-run had found changed values. A signal written to look ahead only on the held-back bars, and to fail on purpose when that history is cut short, is therefore registered and not rejected. No inflated number is recorded. Fix: treat a failed re-run on the longer history as `read_later_data`.
  - **A rejection tells the finder one fact about later data.** A `read_later_data` rejection says the code behaved differently on the longer history. Code written for the purpose could turn that into a yes or no about whether a signal holds on the held-back bars, one registration attempt at a time. Each attempt counts as a trial and the code shows what it does. Fix: register such a signal without telling the finder, and mark the card so that nothing can be built on it.
  - **Unavailable is not yet a warning.** A card whose `unseen` is unavailable looks to a developer like a card from before the change. The developer's instructions should say that unavailable, with the signal's own code as the reason, counts against the signal.
  - **Nothing acts on the measurement.** No gate reads it and the developer's short list of signals does not show it; a developer has to open the card. Not yet tested: whether a developer declines a signal that faded on the held-back bars. The evaluator's reviewer sees only the note; decide whether it should see the numbers.
  - **Not compared with registered signals.** The measurement on the held-back bars leaves out the overlap with registered signals, which would mean recomputing each of them on the longer history.
  - **Cards from before the change have no `unseen`.** They would have to be registered again by a finder that never saw the stretch; measuring them now would be measuring on data they were chosen on.
  - **The cost in data.** The finder works on a quarter less history, and a real relationship can look weaker there. The control's known gold and silver relationship does: on the finder's shortened history its range includes zero, and it is clear on the held-back bars. A finder in the control run may now miss it, so the length has to be chosen for the control run, and for each track.
- **Mechanical relationships in the calibration set.** The volume outcome once shared a denominator with any signal built from trailing volume, and scored a strong, stable rank correlation on pure noise. That case is now a permanent test of the engine. The evaluator's calibration set should include others of the kind.

### Before agents run unattended (milestone 5)

- **The engine runs as root** so that it can start submitted code as a separate unprivileged user. Move to an unprivileged engine with one narrow way to start the runner, and require the separate user for unattended runs.
- **What an agent can see about its owner.** An agent run on a Claude Code login has the account's email address and the date in its context. Running on an API key avoids this and is untested.
- **What "no data rows" means.** `explore` returns a table of at most 400 cells per counted call, and those cells can be prices. Bulk data never leaves the engine. The owner confirmed on 2026-12-21 that small samples are acceptable under the data licence.
- **Fixed-date check on harmless text.** A year inside a docstring, such as a citation, is rejected as a fixed date.
- **Findings from the first finder trial (2026-12-21, six short runs on the cheapest model).** `report_nothing_found` was rejected five or six times in each run that used it, because the model ran its three long text fields together; one run's filed report ended up a single line. `explore` cannot return a full 20 by 20 table of pair correlations within its limit of 400 cells. Once a shared ledger held about ten signals, the full `search_ledger` listing was too long for the agent's client, which saved it to a file the agent has no means to open; the listing needs a compact default with details on request. The finders also went first to volume and volatility, which are the most predictable outcomes and the least direct to trade, because the instructions tell them to judge only whether a signal predicts; assignments should name the kinds of outcome wanted. Volatility persistence is already the baseline for the volatility outcome, so a finder is right not to register it; the control run's list of known answers should say "recognised", not "registered".
- **Findings from the first developer trial (2026-12-21, six runs on the control data).** Given an open assignment, three developers and a smaller model all chose the same signal, the return predictor with the highest rank correlation on its card, and built nearly the same strategy; they used 5 to 13 trials and finished in two to three minutes. Coverage has to come from the assignments: name the signal, or the kind of use, for each run. A developer assigned a weak signal declined it for the right reason. A developer assigned a signal with nothing behind it built a strategy that looked sound in the walk-forward test, as it must when the signal was chosen on the whole development period; it said so in its own list of weaknesses. Tool friction reported by the agents: `explore` refuses a returned dict whose values are lists and still counts the trial; a table cell holding a list is cut at 40 characters; the turnover figure is hard to relate to the order count; the nearby-parameter table moves weights into values that break the account's rules; an identical strategy can be submitted twice.
- **A Codex session can pass its limit of turns (found 2026-12-30).** Codex runs the conversation itself, and the launcher stops it once the limit is reached and every call asked for has been answered. A launcher that looks later than the model answers finds the next call open already, waits for that one, and so on, up to the time limit at worst; the calls beyond the limit are carried out. It takes a launcher slower than the model's reply, so a very busy machine. The firm fix is that the tool server refuses calls once the limit is reached. Until then `test_the_most_turns` can fail now and then on a slow machine.
- **A wider calibration suite for the finder.** Made-up data with planted relationships of chosen strength, a correlated pair with no mean reversion, and a relationship that stops halfway. Run each several times with fresh agents and measure how often the right thing is found, how often something false is registered, and the trials and cost per finding.

### Evidence by stage: the next build (decided 2026-12-21)

The design is in `ARCHITECTURE.md` under "Evidence by stage". In short: finders work on history up to the end of 2016, each signal is tested once on 2017 to 2019, developers work on everything up to the end of 2019, and each strategy is tested once on 2020 onward. Pass bars depend on the tests the engine runs, not on trials counted. The first library is set aside.

What the first real runs showed, which led to it:

- Left to an open assignment, finders go to volume and volatility forecasts first and stop early. Assignments that name a territory, and a method paragraph, widen what is found.
- The held-back stretch did its work: most of what looked good on the finders' data did not hold on it.
- Developers quoted the evaluator's numbers and declined; none submitted. Told to try several forms before declining, they searched longer and still declined, for sound reasons.
- One developer compared about 32 variants inside three `explore` calls, counted as three trials, and discounted its own result for it. The count cannot see inside a call, and the ledger kept the code of those calls but not their output.
- The same developer chose which fund to trade a signal on, a fund the signal's card does not name. That is a finder's question, answered on data that includes the finder's held-back stretch and with none of the finder's checks.
- The trial-adjusted bar sat near 3 with eight years of data, and the two-year holdout could not confirm an edge of the size found. A sound, modest strategy had no realistic route to a pass.

Order of work:

1. **Longer history.** Done (pull request 13, merged 2026-12-21). A second source of daily fund data, Yahoo Finance's chart data, chosen with `funds_source` in `config/data.yaml`, and `research compare-sources`, which compares the two sources on the years both cover. On the owner's funds the comparison passes: prices agree, every split inside the span matches, and a few funds differ by a single dividend that one source lists and the other does not, which the command reports as a warning. Whole-market days still come from Massive, so they begin where its window begins.
2. **Re-cut the real instance.** Done (2026-12-21). The store is rebuilt from Yahoo starting on the first day of the cash fund, in mid-2007, so cash earns a measured rate throughout. Finders see up to the last bar of 2016, each signal is measured once on 2017 to 2019 (754 bars, the count that puts the finder's last bar at the end of 2016), developers see up to 2019-12-31, and the strategy test starts in 2020. Funds launched later keep their own first day. The first library's ledger, reports, settings and assignments are archived outside the instance, and the instance has a new, empty ledger.
3. **Signal confirmation.** A status set at registration from the signal-test measurement. Strategies may read confirmed signals only. The owner's pages show how many confirmations chance alone would give.
4. **The developer's boundary.** A strategy holds only the funds its signals' outcomes name, their inverse funds (a mapping in the universe settings) and cash, and is refused otherwise at backtest and at submission. A field for ideas handed back to the finders, on `decline` and `submit_strategy`, listed on the owner's page.
5. **Gates.** The trial adjustment becomes a fixed screen. The evidence threshold becomes a low floor. At most three tests per family of strategies sharing a signal. The outlook in the developer's backtest follows through the shared function.
6. **Records.** The output of every `explore` and `chart` call is kept in the ledger with its code. Trial counts stay as a record and a budget.
7. **Role texts and controls.** Role texts say what each role may search for. Changes are tried on the disguised store first. The evaluator's control set gains a strategy that trades a fund outside its card and one that reads an unconfirmed signal.
8. **Calibration.** The screen level, the evidence floor, α and the limit of three are set from the calibration set's false-pass rates, then frozen.
9. **Assignments.** For the new library they come from a neutral list of territories and methods, written without reference to what the first library found, because those results came from years now used for testing. This makes the assignment grid (below) one of this build's controls, not only a convenience. First form, written by hand on 2026-12-21: every combination of a list of targets (each group of funds, and each kind of relative return between groups) and a list of sources of predictors (the fund's own prices, its own volume and bar shape, the other funds, the calendar), one assignment per combination with identical wording, each run once.
10. **New finder rounds**, then developers, then the evaluator, with the owner reviewing each handoff. The first finder round on the new dates ran on 2026-12-21, ahead of steps 3 to 8: registration already measures each signal on the held-back bars, so the confirmation rule can be applied to those cards when it is built. Developers wait for steps 3 to 8.

### Five-minute bars (decided 2026-12-22)

A second track for trades held from minutes to about a day, on five-minute bars from the owner's data vendor. The design proposal is `docs/intraday-design.md` (pull request 14, with the data layer). The owner decided:

- **No limit on times of day.** The owner is flexible about when to act, so a strategy may decide at any five-minute boundary. Find what works first; look for strategies that are more convenient to follow afterwards.
- **Positions may be held overnight and over weekends.** Most intraday strategies will not want to, but nothing forbids it.
- **Blocks:** discovery 2017 to 2020, signal test 2021 to 2022, strategy test from 2023. The vendor's window rolls forward, so discovery shortens each year; fix the cut before each campaign.
- **Built in slices, each verified before the next,** on a made-up market with a planted intraday effect first. Full scope to be settled as the slices show what is needed.

Order of slices, each its own pull request:

1. **Data layer.** Download and curated monthly files (pull request 14).
2. **Finder tools on five-minute bars.** The store as numbered bars with their times, so `explore`, `chart`, `test_signal` and registration work as they do on daily bars. Measurements resample whole sessions, because 78 bars of one day move together; confirmation on the signal-test block.
3. **Backtests.** The simulator on five-minute bars: orders counted per week of sessions, costs, cash interest once per session, and enough speed for a ten-year run inside the sandbox's limits.
4. **Evaluation.** Session blocks for every t-statistic, a benchmark that holds the same funds at the same times of day, and calibration on made-up markets before any real strategy test. The checks are decided in `docs/intraday-design.md`, "Decided in slice 4".

### Deferred during the first real runs (2026-12-21)

The proof of concept's real runs started without these. Each matters before the system runs at scale or unattended.

- **Assignments come from a grid, not by hand.** Variety comes from the assignment, and left to an open assignment, finders go first to volume and volatility, register one easy forecast and stop. The mechanical half of the research director is needed: a grid of dimensions in the instance (what is predicted, which fund or pair, horizon, where the predictor comes from, method), a `research coverage` command that counts tests, registrations and declines per cell from the ledger, and a command that writes the next round of assignments, mostly for cells not yet searched and weighted toward returns and relative returns. Held back by the owner until the manual rounds have shown what a good assignment looks like. Partly built on 2026-12-30 ([docs/assignments.md](docs/assignments.md)): the building blocks are a settings file of the instance, and `research draw-assignments` draws a round in which each assignment fixes a few factors, with every factor and block about equally often and every pair of blocks at least once where the round is large enough. The list of a round says how each text was made. Each run's record keeps the choices behind its text, how the session ended and what it cost. Still open: counting from the ledger what was searched, by factor; and weighing the next round by that count. The draw itself takes nothing from the ledger, so the weighing needs a decision first on what it may look at (what was tried, never what came out).
- **A benchmark that takes a drawn round.** Real sessions can get drawn assignments, and no benchmark takes them yet. Needed: a benchmark that takes the list of a round drawn with `--store disguised` (the same set without the kinds of funds, which a made-up market lacks), and gives the two sides of a comparison the same text at each place, so that a difference between them never comes from the assignment.
- **A campaign's search is not counted against its signals.** A signal's trial count covers the run that found it. Twenty finders across a campaign try far more ideas than any one card shows, so one lucky signal among them looks better than it is. The held-back stretch is the main defence today. Needed: a count of all trials on the same outcome and fund across runs, shown on the card and used by the trial adjustment, or a stated rule that a signal which fades on the held-back bars is not developed. Superseded by evidence by stage: no bar will depend on a trial count, and the tests the engine runs are counted exactly.
- **Web search in real runs.** Decided by the owner: agents will not be kept from results that show data after their cap, since the model has been trained on it anyway. What is still to build: allow the search and fetch tools in real runs only (never on the disguised or noise store, because this repository describes the control); copy each search and fetch into the run record and list them on the handoff page; add a sources field with publication dates to cards and strategies; one sentence per role text; one access check with the web on.
- **The holdout and the held-back stretch are filters, not unseen tests.** The model knows 2023 to 2026, so neither period is truly out of sample for an agent. Both still filter overfitting from a search. The only unseen test is forward paper trading, which the architecture already names as the real evidence; the closing report should say this plainly.
- **Upgrading an instance's settings loses their comments.** The real instance was brought up to the current templates by hand; the settings files were rewritten without the templates' explanatory comments. The upgrade command noted above should add missing settings in place and keep the comments. Built on 2026-12-22 as `research upgrade-instance` (a report by default, `--apply` to write, a backup first). One gap is left: an indented comment that an owner adds inside the "Retired settings" footer stops the footer from being recognised, and its commented-out lines can be dropped when the file is rebuilt; the backup keeps them.
- **Better data for volatility.** Implied volatility (ORATS, from 2007) is usually the strongest single predictor of future volatility, and nothing on daily bars matches it. Import it first among the data listed after the proof of concept, before minute bars.
- **The evaluator's control fixture sets the test suite's floor.** It evaluates 17 strategies one after another, about 7 minutes, and parallel tests cannot go below it. Evaluating them at the same time would cut the suite by about 6 minutes.

### Deferred on 2026-12-22

Found while trying a change to the role texts on made-up markets (a market with a modest planted effect and one with none, current texts against new ones, three finders a side; and the evaluator's control set under both texts).

- **Finders stop early.** Under either text a finder used fewer than 25 of its 300 allowed tests, registered the easy forecasts of volume and volatility, and stopped; five of six missed the modest planted effect. A section of the role text on the long search (most attempts fail, keep looking, keep hope in the search and never in one result) deepened the search by about half without more false registrations, and does not close the gap. Needed: assignments that name one family of mechanisms to work through, a budget the finder sees and is expected to use, and a nothing-found record that counts as a finished run.
- **A standing test bench for changes to agents.** That trial was assembled by hand. Needed as one command: the same assignments on a made-up market with planted effects and on one with none, repeated runs on separate ledgers, and a scorecard of tests made, planted effects found and confirmed, and signals registered that the market does not contain. No change to a role text, an assignment or a tool's reply should reach a real instance without it.
- **The evaluator's control set marks a correct review as wrong.** Its six no-edge strategies name a signal they never read, so that the funds rule lets them hold their fund, and the reviewer rightly records `signal_use`; the answers file expects a clean review. The verdicts are unaffected. Make those strategies read their signal, or expect the finding. The fixed level in the control's reference signal, noted before, still draws a `hidden_number` finding on whichever strategy the reviewer looks at hardest, the known-good one included.

### Deferred with the lower-risk claim (2026-12-23)

- **A sudden fall on the fullest day.** No rule on past returns sees a rare loss that has not happened yet. The report shows the most ever invested; a stress check could apply a made-up sudden fall on that day to the strategy and to its mix.
- **The other claims on five-minute bars.** That track's backtest measures the edge only, and the thresholds of `lower_risk`, `steady_growth` and `falling_markets` are not set for it. Nor is maximum risk reported there.
- **Showing developers the holding spread over the whole day.** Since 30 December 2026 the owner sees what a five-minute strategy earns beyond its average holding spread over the whole day (docs/evaluation.md). No agent is shown it. Showing it in a developer's backtest could help to find times of day that pay. It could also draw developers to hours that paid by chance. So it needs a benchmark first, and it is the owner's later choice.

### Deferred with the steady-growth and falling-markets claims (2026-12-23)

- **How much money each strategy gets.** Maximum risk and the return for each unit of it are recorded for every evaluation. Nothing uses them yet.
- **Counting the test's declines before it is spent.** A strategy with the claim `falling_markets` can use up its test and still get insufficient evidence, because nothing after the development cap is read before the release. The owner could state the count as a setting.
- **Judging strategies together.** Each claim is judged alone. Whether a strategy improves the set already held is not measured.

### A strategy's edge is measured from when its pieces exist (decided 2026-12-22)

Found on a real run: a strategy read a signal built on a fund that was listed part-way through the history. Before the listing the signal had no value, the strategy held cash, and the market fell; the benchmark it is compared with held its fund throughout. The edge the developer saw, and the one gates 4 and 5 would use, credited the strategy with a fall it never had the means to avoid or to suffer. No gate catches this today.

The rule, decided by the owner:

- **A strategy is measured from the first bar on which every signal it reads has a value** (and every fund it may hold has a price). Earlier bars are left out of the strategy's returns and the benchmark's alike: in the developer's backtest and its outlook, in the stress, screen and evidence gates, and in the benchmarks shown beside them. The first measured day is recorded with the result and shown to the developer.
- **A stand-in may cover the early bars.** A strategy may name, for a signal with a late start, another registered signal that stands in for it while it has no value; the measured period then starts where each signal or its stand-in has a value. A stand-in is a signal like any other: it must be confirmed, it counts towards the strategy's families, and the funds rule applies to it. The reviewer checks that the code uses the stand-in only where the signal itself has no value.
- **Too short a measured period fails as too little evidence,** by the gates as they are, not by a new rule.

To build: the start-of-measurement in the simulator's accounting and the gates; the declaration of stand-ins beside `SIGNALS`; the developer's reply and role text; a control strategy for the evaluator's set whose signal starts after a fall (expected: no credit for the fall); and the same case tried on a made-up market before real use. The strategy test is unaffected where every piece exists before it starts; where one does not, the same rule applies there.

### After the research review (decided 2026-12-22)

A review of published research on return predictability, on methods of discovery and on research agents was written for the owner (kept outside this repository, with a draft field manual). The owner read it and decided what follows.

**How it is taken.**

- Its advice is the working direction. It is a map of where to dig, not a reason to expect less: most attempts will fail, and the search goes on.
- **Price action stays a first-class place to look.** The owner's view is that real edges exist on prices alone. The field manual retires named, published patterns whose fading is documented; it never rules out a source of data or a kind of idea.
- The owner knows a strong edge built on prices alone and keeps it private, as a blind test of the finders: when asked, the owner will say only whether it has been found.
- The field manual changes only from outside research, never from which of this system's signals were confirmed. Every entry carries its publication year and sample period, so that an idea published before a track's test years can be told from one known with hindsight.
- No change to an agent's text, assignment or tools reaches a real instance before it has been tried on made-up markets (the bench below).

**Build order.** Each slice is verified on made-up markets before real use.

1. **A strategy's edge is measured from when its pieces exist** (the section above).
2. **A bench for changes to agents.** One command: made-up markets with several planted effects of different kinds and strengths and one with none, repeated runs on separate ledgers under two set-ups, and a scorecard (tests made, planted effects found and confirmed, signals registered that the market does not contain, cost).
3. **Series: data beyond bars.** One door for every source: a daily series that can be read and never held, each value stamped with the day it became known. First sources: the Cboe volatility indices, a calendar of scheduled events, and per-fund implied volatility from ORATS (level, term slope, skew); rates and credit afterwards.
4. **Structure for the finders.** Assignments that name a family of mechanisms, a group of funds and a horizon, and ask what is true there; the field manual's entries read on demand, by family; a budget the finder sees and is expected to use; the idea, its reason and its predicted sign stated before the test runs; a well-documented nothing-found counted as a finished run.
5. **Breadth.** Outcomes that rank the funds against each other, effects pooled across events, and a wider universe.
6. **Strength after search.** A count of everything a campaign tried, and a bar that rises with it.
7. **Forward paper trading**, the only test no model has seen.

**Histories of unequal length.** Options data and other series start later than prices, and some funds were listed part-way through.

- Each series enters with its own first day. Nothing is cut down to the shortest history.
- A signal is measured on the bars where it has a value, as today, and needs a minimum number of independent windows in the finder's data to be registered.
- The signal-test block is the same for every signal of a track, so a series is offered on a track only if it covers that block.
- A strategy is measured from when all its pieces exist, and a confirmed stand-in may cover the earlier bars (realised volatility standing in for implied volatility, for example).
- A source that starts much later gets its own track with later blocks, as five-minute bars have.
- Where a publisher computed early values after the fact, the series records the day publication began, and agents are shown it.

### Wider questions for the finders (decided 2026-12-22)

Agreed by the owner. The proposal follows a review of documented strategies, taken apart rule by rule to see which question would have revealed each rule.

**The gap.** A signal is graded on one question: do higher values come before higher outcomes, for one fund or one pair, over a fixed number of bars? Documented strategies are mostly made of other things. Of 34 with fully stated rules (our own count), 20 leave a trade because of something that happened after entry, 14 use a separate condition in the main rule or a tested variant, and 10 set their size from volatility or the distance to a stop. Finders rightly turn such rules down today, because the question they are given cannot see them. A check on made-up markets, below, shows which of them today's test can already see.

**The principle (decided by the owner).** Widen the questions, never supply the answers. There is no list of standard filters. Finders work out what matters in a market and look for signals on it. Tool descriptions and role texts say what is measured and name no pattern, state or event, because examples become a menu.

**What finders could ask.**

| Question | What the reply measures | The dull alternative it must beat |
|---|---|---|
| What shape does the result have? | typical result, spread, worst 5%, share from the few best days | the same table for a simple baseline |
| How much is lost by acting later? | the result entered 0, 1, 2 and 5 bars later | the undelayed result |
| Does a state change what follows? | return, volatility and bad end, in the state and outside it | holding the same average amount all the time |
| Does a signal pay differently in a state? | the difference in payoff, and how many separate spells it rests on | the state moved in time; a random filter that removes as many cases |
| Which fund does better from here? | one ranking a day against later relative returns | equal weights; each fund's own average |
| What follows once something has happened? | the average path after separate events | matched days without the event |
| Given where an open position stands, what is left? | later return and risk by gain or loss so far, time held, and whether the reason still holds | open positions of the same age; the same from random entries |

**The worst drop is shown, not predicted.** It is noisy, it mostly repeats the volatility and return of the same days, and it does not say whether to stay in. Every return test shows it beside what recent volatility alone implies. In its place, finders may predict the downside part of volatility, compare the whole result between states, and later ask what is left in an open position. Dividing the worst drop by forecast volatility is not a repair: the known number in the denominator creates a relationship by arithmetic.

**Confirmation must match the question.** A signal is confirmed today when the range of its rank correlation on the held-back bars lies on the expected side of zero. An effect on the bad end or on a difference between states would be found and then refused. Each question therefore declares its own confirmation statistic, fixed before the held-back bars are read, and calibrated so that chance confirms no more often than it does now.

**Horizons.** Minutes to about six months stays the aim for how long a signal may be *held*. What can be tested as one outcome is shorter.

- The finder picks the bar size and horizon that suit the idea. Evidence sets the limit, not a table of allowed pairs: the tool counts separate windows, on the finder's bars and on the held-back bars, and says what would fit.
- Up to about 60 daily bars for risk. Returns that far ahead need a large effect, or a comparison between funds.
- No six-month return outcome. The held-back bars contain about five separate windows of that length, and groups of funds that move together do not repair this. A slow signal is scored on the next day's result, and the reply shows how the effect fades over the following days, weeks and months. Its evidence is still counted in separate spells.
- An assignment fixes the track, so a run uses one bar size.

**Guards.**

- Every state, reference, group, step and statistic tried is a trial.
- "Works here and not there" is not evidence. The difference itself must be larger than chance, on the finder's bars and on the held-back bars. This takes several times the data of a plain signal, so states that change often come first. Slow states may be confirmed as statements about risk.
- A condition's own signal, if registered, must be confirmed, and the two then share a family.
- For a group, whole dates are resampled together, the reply shows what each fund contributes, and an inverse fund does not count beside the fund it mirrors.
- Win rate alone is never evidence: some exits raise it while lowering the average result.

**Who owns exits.** Finders register the *condition* under which what is left in a position turns poor. Developers write the exit rule, because that brings tuning, fills and account limits. Size, how often to look and limits across the portfolio stay with the developer.

**Judging strategies at equal risk.** A strategy is compared with a fixed mix that holds as much on average. Proposed: a second comparison, with a mix scaled to the same volatility, reported beside the first. It changes no gate until it has been calibrated on made-up markets like the others; that step is its own decision.

**What a check on made-up markets showed (2026-12-22).** Known kinds of rule were planted in 200 made-up markets each, at sizes fixed beforehand, with about nine and a half years of daily bars for the finder and three held back. Each was put to today's test in several forms and to the better question. The formulas were given, so this shows what a test can see and not what a finder would think of. Shares are of markets where the rule was confirmed on the held-back bars; with nothing planted, nearly all were 6% or less.

| Planted rule | Today's test, best form | The better question |
|---|---|---|
| Works in one fast state and reverses in the other | 83% | 66% |
| A gain that builds after an event | 78% | 76% |
| When to leave an open position | 82% | 84% |
| Faint in each of six funds | 34% one fund, 56% a pair | 98% |
| A few large gains among many small losses | 4% | 48% |
| Slow trend filter, for return | 3% | 2% |
| Slow trend filter, for risk | 22% | 10% |
| Breakout with a trailing exit | 3% | 3% one fund, 10% six funds |

So conditions, events and exit conditions can be found today when a finder writes them into its formula. Groups gain most from a new question. Large gains need a new measure, and one fund is often too little for them. Slow filters and breakouts lack separate spells and trades, whatever the question. The figures depend on how the markets were made, most of all for the last three rows.

**Order (revised, agreed by the owner).** Each step is its own pull request.

1. **Say what may be asked.** The finder's texts say that a signal may speak only some of the time, may depend on the state of the market, and may say when an effect has ended. No examples.
2. **Groups of funds.** One ranking a day against later relative returns, first for finders and then for the strategies that read them. This takes the place of "outcomes that rank the funds against each other" in step 5 of the build order above.
3. **The fuller reply.** Shape, delay, the worst drop beside volatility, the smallest effect the test could see; downside volatility as an outcome; and a confirmation statistic a finder declares before testing, so that large gains can be confirmed.
4. **What a condition adds.** The difference between states, the number of separate spells, and a random filter that removes as many cases.
5. **Slow filters, tested by developers for risk.** A finder need not confirm one as a signal. A developer may use one to lower risk, and it is judged against a mix at equal risk and a random filter with spells as long.

Paths after events and what is left in an open position wait until finders have shown what they do with step 1.

The bench gets markets for these questions once its hard suite is merged and before finders use the new questions. It scores apart: whether a filter lowers risk beyond what recent volatility says, whether it improves another signal, and whether the finder turns down false ones. For each new question the ideal signal should be confirmed in at least 80% of 200 seeds and today's questions should fail; where the evidence cannot reach that, the scorecard says so.

**Decided by the owner.** This order, and the worst drop shown and not predicted. The steps may run in parallel with the developer's tools on five-minute bars. Real finder runs are paused until the questions are clearer.

**Open for the owner.**

- When real finder runs resume. Proposed: after steps 1 and 2 have been tried on made-up markets.
- What counts as enough separate spells for a condition, and enough evidence for a group. To be proposed from made-up markets, not picked here.
- Whether earlier signals that failed alone may be tried again as conditions once step 4 exists. Each try would count as a new trial.

### Before runs with different data caps share a ledger (the slow track)

- A signal's seen-through date is set to the run's cap. It should be the latest of the cap, the publication dates of its sources and the dates of the work it builds on, which needs sources stored with dates and ancestry that crosses runs.
- A run with an earlier cap can read the titles and outcomes of signals found with later data. Give each cap its own view of the ledger.
- A run with an earlier cap does not see a claim registered by a run with a later one, so the rule that a signal is registered under one claim only does not hold across different caps.
- Web access during development on historical data can bring in later knowledge.

### Before data is downloaded on a schedule

- The fund download marks a date range as complete even when the vendor returns nothing for it.
- Splits and dividends are refreshed only when asked for.
- The missing-day check compares funds with each other, so a day missing for every fund passes. Compare with the list of trading days instead.
- A reviewer reports that the vendor is replacing the dividends endpoint the download uses. Check before the next download.

### With the next change to the sandbox

- **A strategy can pass its own error off as a stop by the machine (found 2026-12-30).** A sandboxed process reports an error with its type, its
  message and the line of the submitted code. The runner's own `TimeLimit`, `CpuLimit` and `Killed` name no line, and that is how the engine
  tells them apart. An exception class made with `type("TimeLimit", (Exception,), {"__traceback__": None})` passes the static check and hides
  its line. What it gains is little. On development data the evaluation ends as not finished, with no record, no place in the ranking and no
  paper account. In the final test it ends as `not_finished`, with nothing of the result, and paper trading refuses it; but the ranking then
  goes by its development side, where a bad test or a fault would have counted. Fix: `_check_error` in `engine/runner.py` reads what the process
  reports, and should never pass on one of those three names from there, since only the runner itself can stop a job. The file is part of the
  sandbox's identity, so every instance prepares its sandbox again after the change. Make it together with the next one that does so anyway.

### Notes from use (31 December 2026)

- **The time shift does not rank luck.** It was tried as a measure of which signals and strategies are real, and it is of no use for that. It stays what it is for developers: a look at whether a signal earns its place in the strategy.
- **Two evaluations at once.** A strategy's strength line can take the figures of the new evaluation and still name the id of the old one.
- **Paper accounts.** An evaluator session ends a paper account that the automatic step after registration started.
- **Closely related strategies (on hold, the owner's word).** A final test could count in part for strategies closely related to the one tested.

### Longer term

- A status ladder for signals: observed, validated, adds information beyond existing predictors, usable in a trade, profitable after costs, improves the portfolio. Research that has not yet found a use is then kept and labelled.

### Not planned

- Further hardening of the code sandbox, such as limits on threads. It already exceeds what a private research setup needs. The larger risks to the money are simulator accounting errors, understated trading costs and overfitting.

## What builds value over time

- **The ledger.** Every signal and trial, including why each failure failed, so nothing is rediscovered and the pass bar stays honest. It is kept in the instance, not in this repository.
- **Topic summaries.** What is known on each subject and what remains unexplored.
- **The evaluator.** Reusable on any idea, and more trustworthy as its verdicts are compared with forward results.
- **Forward records.** They accumulate only with time, so starting them early matters.
- **The stored data.** History that the vendor's rolling window no longer offers.

## Needed from the owner

Done:

- Credentials for Massive, ORATS and OQuants are in a local `.env` file that is excluded from version control.
- USD trading is confirmed as enabled at Wealthsimple.
- The open design decisions of 2026-12-20 are recorded in the architecture.
- The bucket blocks public access, agents may see small samples of the data under its licence, and inverse funds can be traded in the accounts (all confirmed on 2026-12-21).

Before step 1 is complete:

1. A free FRED API key added to `.env`. It is needed for macro series with release dates. The proof of concept does not depend on it.

Before step 3:

2. A decision on which horizons count as slow.
3. Time to run external jobs in TradingView.

Before evidence by stage is used on real data:

- A decision, after calibration, on the strategy test's false-pass rate and on whether the evaluator agent may run the strategy test without asking (today the real instance keeps that with the owner).

Before step 5:

4. Confirmation from an accountant on frequent trading in a TFSA and on account placement.
5. The ceiling on the trading portion and the bound on slow adjustments.

## Expectations

Most candidates will fail evaluation, and some that pass will fail in forward testing. An evaluator that rejects everything in its first month may be working correctly.

Most of the retirement outcome will come from the long-term holdings and the savings rate. A small trading portion earns little in absolute terms even when it works, and the system has running costs. The research most likely to pay for itself is the kind that improves exposure and risk decisions across the whole portfolio.
