# Strategy evaluation

`engine.gates` looks for faults in a frozen strategy and for [weaknesses](#faults-and-weaknesses). Only a fault keeps a
strategy out. Weaknesses are recorded and count in its rank. A strategy without a fault can get a final test on
years nobody has seen, which is [evidence and no verdict on the strategy](#the-final-test-is-evidence).
What is found comes from fixed code over the simulator in
`engine.sim` (see `docs/simulator.md`), never from an agent. Every threshold is read from
one settings mapping; the defaults are in `templates/config/evaluation.yaml`.

The evaluator is meant to be hard to fool, so where a measure had to be chosen, the stricter one was taken.

## Calling it

```python
from engine.gates import Subject, cut_inputs, evaluate, in_process_factory, release_once, render

subject = Subject(make_source=in_process_factory(text, signals), declared=params, code=text,
                  reported={"final_equity": ..., "total_return": ..., "orders": ...},
                  trials=trials, prior_holdout_runs=earlier_runs)
evaluation = evaluate(subject, cut_inputs(full, cap), release_holdout=release_once(lambda: full),
                      settings=overrides, constraints=constraint_settings, starting_cash=100_000,
                      holdout_bars=len(full.market) - cap, benchmark_fund="SPY")
print(render(evaluation))
report = evaluation.as_dict()      # plain data: every gate's numbers, the thresholds, the verdict
```

- `make_source(params, market)` returns a fresh decision source, with fresh strategy state,
  for those parameter values on that market. It is called with the development market
  in gates 1 to 5 and with the full market for the holdout. `in_process_factory` does this
  for trusted strategy text and cuts each signal to the market's length.
- `development` must end at the development cap. `cut_inputs(inputs, cap)` copies every
  array up to the cap, so nothing after it is reachable through the result.
- `release_holdout` returns the full inputs: the development bars followed by exactly
  `holdout_bars` more. `evaluate` calls it at most once, and only where gates 1 to 5 found neither a
  fault nor a weakness. With `despite_weaknesses=True`, the owner's order, weaknesses do not
  keep it closed. A fault always does, and so does a family without a test left. With `None` nothing is
  released, and a strategy without a fault has the verdict `holdout_not_released`. `before_release(gates)` is
  called just before. `release_once` wraps a loader so that a second call raises
  `HoldoutAlreadyReleased`; the wiring layer should also mark the ledger.
- `holdout_bars` is needed by the evidence check before the holdout is touched.
- `settings` overrides any of the defaults; an unknown key is an error.
- `signals_from` in the `Subject` is the first development bar by which every signal the strategy
  reads, or its stand-in, has had a value (0 by default). The gates add the funds' part and start
  every simulation on the first measured bar, returned as `evaluation.measured_from` (see "Where
  a strategy's measurement starts").
- `constraints` is the mapping from `constraints.yaml`. `benchmark_fund` is the fund the
  four standard comparisons use; it defaults to the first tradeable fund.

## From the ledger: `research evaluate` and `research calibrate-evaluator`

`engine/evaluation.py` joins the gates to the ledger. The owner can run the gates directly.
After a clean code review the evaluator's `evaluate` tool uses the same function.

```
research evaluate --strategy str-0001 [--no-holdout | --final-test]
research calibrate-evaluator --store disguised [--n 200] [--seed S] [--workers W]
```

`evaluate --strategy` does, in this order:

1. Reads `strategies/<id>/spec.json` and `code.py`, recomputes the checksum over code,
   parameters and signals, the code's hash and its declarations. Any mismatch stops it before
   anything runs. So does a holdout release already recorded for that checksum.
   Then, where the store holds bars back from finders by the instance's `config/research.yaml`,
   each signal the strategy reads must be confirmed; if one is not, the evaluation is recorded
   as rejected with the failure category `unconfirmed_signal` and no gate runs (see "What a
   strategy may build on"). That record keeps `measured_with` too, from the same single
   reading of the research settings that decided it, with the evaluation file's hash.
2. Builds the development inputs from the store's bars up to the spec's seen-through day with
   the instance's simulator settings, by the code the developer's backtest uses
   (`engine.tools.strategies.build_account`, fund names translated for a disguised store).
3. Runs the strategy text in the sandbox, one bar at a time, with each registered signal it
   declares recomputed from the signal's stored code on exactly the bars of that market.
   With `strategy_funds_from_signals` on in the instance's `config/research.yaml`, every
   simulation the gates run, the holdout run included, is guarded: the strategy may hold only
   the funds its signals' cards name, their inverse funds and cash (`allowed_funds` in the
   `Subject`). `reported` is the spec's backtest result (final equity follows from its total return and
   the starting cash), `trials` the developer run's trials at submission (from the trial log,
   or the spec's figure if larger) plus the trials behind each signal, `prior_holdout_runs` the
   releases already recorded for other strategies in any of its signal families.
   The first measured bar is worked out from those signals and the funds the strategy may hold. If
   there is none, the evaluation is recorded as rejected with the failure category
   `no_measured_bar` and no gate runs.
4. Counts the holdout from the store's calendar without loading prices: day numbers for a
   disguised or noise store, the market-days calendar of the raw zone for the real store (which
   must match the development bars day for day). The holdout runs to `holdout_last_day` in
   `config/evaluation.yaml`, or to the store's last day when that is empty.
5. Runs `evaluate`. Only where gates 1 to 5 found neither a fault nor a weakness does it call the release function,
   which exists only inside this evaluation. The owner's `--final-test` calls it for a strategy with weaknesses too.
   Before that, the command says how likely the unseen years are to show the edge if it shrank to a quarter
   (`evidence.edge_share`; for the other claims, the part that the claim's own settings keep). That function first commits `holdouts/<checksum>.json`
   to the ledger (refused if one exists, under whatever strategy id), and only then loads the
   bars up to the holdout's last day. The ledger rechecks the count of earlier releases
   in those families while it holds the write lock. If the count changed during evaluation,
   it refuses the release before writing or loading any holdout bars. The owner can run the
   gates again, or start a new evaluator run. A crash after the commit leaves the holdout used. The
   signals are then recomputed on the longer history; if any value on the development bars
   changes, the signal read later data and the strategy is rejected at the holdout gate with
   the check `signals_unchanged` and the failure category `signal_used_later_data`.
   The evaluator also cuts the history short inside the holdout and runs each signal again.
   It keeps all the development bars so long averages can warm up. It checks every value
   through each cut, including every fund of a group. A gap in both runs agrees. If any
   earlier value changes, `holdout_signals_unchanged` fails with the same failure category.
   The report lists the days that differ for each signal, counting a day once across all cuts
   and funds. Either failure uses up the test.
6. Writes `evaluations/ev-NNNN.json` to the ledger (strategy id and checksum, verdict, failure
   category, `weaknesses`, the full report, the thresholds, `measured_with` as a run records it plus the
   evaluation file's hash and the simulator settings, `measured_from`, the stand-ins, whether the
   holdout was released) and a
   text report to `reports/evaluations/`. An error after the release is recorded with the
   verdict `error`, and the holdout stays used. Where [the machine stopped a run](#a-run-stopped-by-the-machine), there is
   no record before the release, and the verdict `not_finished` after it.

`--no-holdout` works out gates 1 to 5 and records the result without releasing anything, even for a strategy without a
weakness. A strategy whose holdout is unused can be evaluated again as often as wanted; one whose holdout
was released cannot. A new evaluation ends a paper account that follows the strategy. Submitting a spec identical to one already frozen (same checksum, store
and seen-through day) returns the existing strategy instead of a new id.

The developer's `search_ledger` shows, for each strategy, only the verdict, the failure
category and the names of the weaknesses alongside its evaluation id. The weaknesses are checks on the development data. No figure is
shown, and no rank. Of a final test it says `tested`, and never how it went. A failure category names the gate that found
the fault, or is one of `signal_used_later_data`, `code_review`, `unconfirmed_signal` (the strategy
reads a signal that is not confirmed; no gate ran), `no_measured_bar` (some signal it reads never
has a value on its development bars, and no stand-in covers it; no gate ran), `fund_outside_signals` (a simulation held
a fund its signals' cards do not name) and `over_declared_risk` (it went past the maximum risk it declared). Review
evidence, notes and gate numbers stay out of this view. In older records `no_tests_left` and `too_few_declines`
can stand there too. They are read as weaknesses.

### Which strategies share tests

Each signal shares a family with its near-copies. A card links two signals if it names
the other in `duplicate_of`, or if the absolute rank correlation in `most_similar` is
above that card's own `duplicate_threshold`. Links work in both directions and through
chains. A missing card stops the count. A signal with no links is a family of one.

A strategy reading several signals belongs to all their families. Count every earlier
release in any of them once, even if it used several related signals. Skip the strategy's
own checksum. Using signals together does not link their families for other strategies.
The developer's outlook and gates 5 and 6 use this count both to raise the bar for each
later test and to decide when no tests remain. The release records the family members
known at the time so a later registration cannot change the trace of that decision.

### Similar submissions

The owner can check work from concurrent runs together, including copies missed at registration.

```sh
uv run research strategies similar
uv run research signals similar --since 2026-01-01
```

Add `--store STORE` to limit either command to one store. The date includes the entire UTC
day of registration. Each run is rebuilt through its own cap, with its own settings. The
submitted code runs in the sandbox. Only shared development dates within a store are compared.
These commands print the results and discard their working copies. They never open a strategy
test, write a record or change a family.

* **Strategies** link above 90% holdings overlap. For each fund and day, take the smaller
  and the larger of the two closing weights. Divide the sum of the smaller weights by the sum
  of the larger ones. Time both spent in cash adds nothing. Five-minute strategies use mean
  weights within each session. The strongest rationale shown is the one with the highest
  recorded development screen t-statistic (edge t on five-minute bars).
* **Signals** link above the current `duplicate_threshold` in absolute Spearman correlation
  on shared finite values. Signals ranking groups use mean daily rank correlation across
  shared funds. The reason shown comes from the signal with the highest absolute rank
  correlation with its outcome on the finder's own bars.

Links can form chains. Each group names its closest pair. The report also lists singletons,
failed replays and the tests left in each recorded signal family involved. Even if the report
finds a new match, the counts still use the links on the cards and count each release once.

### Where the holdout is cut

As at signal registration, the evaluator draws a fresh random cut in each band from
5% to 99% of the period and also cuts after the second-to-last bar. Here the period
is just the holdout. With five equal bands the evaluator can check all six cuts in
parallel. Short holdouts can have fewer cuts. A leak confined to a short
stretch can escape if no cut exposes it. The owner's record gives the last bar kept
at each cut (`holdout.signal_cutoffs`, counted from bar zero of the full history) and
the time these extra runs took (`holdout.signal_check_seconds`).

## Where a strategy's measurement starts

A strategy cannot act on a signal that has no value yet or hold a fund that has no price yet. If
the market falls while it waits in cash, a benchmark that held its fund throughout would credit
it with a fall it had no means to avoid. So a strategy is measured from its first measured bar
(`engine/sim/measured.py`): the first bar by which every signal it reads has had a value and every
fund it may hold has had a price.

- Every simulation that measures it starts there from cash, and so does every benchmark: the
  developer's backtest, its four benchmarks, walk-forward windows, nearby values and outlook, and
  gates 1 to 5. Earlier bars stay visible to the strategy as history.
- A signal counts from its first value and a fund from its first price. A later gap does not
  move the start. An indicator's warm-up counts: a signal built on a 250-bar mean starts at bar 249.
- The funds a strategy may hold are the tradeable ones its signals' cards name and their inverse
  funds, whether or not it ever holds them. An inverse fund listed late therefore moves the start
  of every strategy on its fund. With `strategy_funds_from_signals` off they are all the
  tradeable funds. A fund with no price anywhere on the data is left out.
- **Stand-ins.** For a signal that starts late, a strategy may name another registered signal that
  it reads while the first has no value, beside `SIGNALS`:

  ```python
  SIGNALS = ["sig-0002", "sig-0001"]
  STAND_INS = {"sig-0002": "sig-0001"}      # sig-0001 is read while sig-0002 has no value
  ```

  The late signal then counts from the first bar on which it or its stand-in has a value. Both must
  be listed in `SIGNALS`, so the stand-in must be confirmed, counts towards the strategy's
  family and brings its card's funds, like any other signal. A stand-in has none of its own. A
  dict in another form, or one naming an unlisted signal, is refused with check `declarations`.
  The engine does not check when the code reads the stand-in; the reviewer does
  (`read_submission` shows `stand_ins`), and records other use as `signal_use`.
- When no bar qualifies, `check_constraints` and `run_research_backtest` refuse the strategy with
  check `measured_period` before any of its code runs, and the evaluation rejects it with
  `no_measured_bar`.
- There is no minimum length. A short measured period fails the gates as they are: too few
  returns for a t-statistic, or too small a one. The developer's backtest also needs more
  measured bars than its first walk-forward training window.
- The holdout run starts on the holdout's first bar, or later when a fund the strategy may hold is
  first priced inside the holdout (it had no price in development, so it did not count there).

The day is recorded as `measured_from` (day, bar, measured bars, and in `last_to_start` the
signals and funds that set it) in the backtest's reply, the submission's development record, the
evaluation's record and text report, and the owner's handoff page. A strategy submitted before
this rule whose measurement now starts later than bar 0 is measured from the later bar, and fails
the audit's `reproduces_report` if that changes its figures, because its backtest ran from the
first bar; the text report says so. To submit it again, backtest it in a new developer run with
some change to its code (a comment is enough): identical code returns the strategy already
frozen, with its old figures.

## What a strategy may build on

A finder proposes what predicts what; a developer designs how a prediction is traded. Two
rules keep the developer to that, and the engine enforces both.

- **Confirmed signals only.** In a store that holds bars back from finders
  (`finder_unseen_bars` above 0), each signal is measured once at registration on bars its
  finder never saw, and it is confirmed when the 90% range of its rank correlation there, less
  what the correlation owes to being taken within that stretch, lies wholly on the side the
  finder's bars point to (`docs/measurements.md`, "Confirmation"). A signal that claims a payoff
  is judged by the same rule on `high_low.mean_difference` instead: the mean outcome where it is
  high minus the mean where it is low. A signal of volatility or volume is judged on what it says
  beyond the engine's baseline, because both mostly go on as they were. A
  strategy may read confirmed signals only: `check_constraints`, `run_research_backtest` and
  `submit_strategy` refuse any other with check `signals`, naming it, and the evaluation rejects
  it with `unconfirmed_signal`. In a store that holds nothing back, every registered signal can
  be used. With `strategy_signals: strength` a strategy may also read a signal with enough
  [expected strength](ranking.md#choosing-signals-by-strength), and is judged by what its signals
  had when it was submitted.
- **The funds its signals name.** With `strategy_funds_from_signals` on in `config/research.yaml`
  (true in the template, and true when the line is absent) a strategy may hold only the funds
  named in the outcomes of the signals it declares (`symbol`, `symbol_b` of a relative
  outcome, and all `symbols` of a group), the inverse funds of those funds, and cash. A strategy
  that reads no signal may hold
  cash only. Inverse funds come from `inverse_of` in `config/universe.yaml`, a mapping of an
  inverse fund to the fund it is the inverse of (`{SH: SPY}`; `{}` when absent; a pair whose
  inverse fund is not tradeable or whose fund is not in the universe is left out). The
  developer's `list_universe` shows the mapping in the store's names.
  `engine/sim/funds.py` wraps the decision source of every simulation: the first decision that
  gives any other fund a weight other than zero stops it with the rule
  `fund_not_named_by_signals`. `check_constraints` reports that as its breach;
  `run_research_backtest` refuses the strategy with check `funds` if any of its simulations
  (the full period, any grid point of the walk-forward test, any neighbour) reached such a
  fund, with a message that names the fund and says that a signal's use on a fund its card does
  not name is a new relationship for a finder; `submit_strategy` checks the funds its backtest
  held again. In the evaluation the guard runs in every gate's simulations and in the holdout
  run; the first gate in which it stopped one fails with the added check
  `funds_named_by_signals`, and the failure category is `fund_outside_signals`. A strategy that
  holds another fund only after the development cap is therefore caught at the holdout.

Both are read from the research settings in force: a developer run's own, frozen when it
started, and the instance's when a strategy is evaluated. A developer who thinks a signal may
predict something its card does not claim hands that back as an idea: `decline` and
`submit_strategy` take an optional `ideas`, at most 5 texts of at most 500 characters each.
They are kept in the ledger (`ideas/<run id>.jsonl`, with the decline or strategy they came
with) and listed on the owner's handoff page for that run; no agent tool returns them. Turning
one into a finder assignment is the owner's act, and a signal found from one has not been
tested on bars nobody saw until the strategy test, because the developer who wrote it saw the
bars held back from finders.

`calibrate-evaluator` runs `run_calibration` on the store's development data (its bars up to
its cap, with the instance's simulator settings and thresholds). The calibration's own holdout
is the last fifth of those bars, so nothing after the cap is read and no strategy's holdout is
touched. The known-good strategy runs on its made-up planted market. The report (shares
stopped at each gate, shares by verdict, measured rates next to their targets, the planted
flaws) goes to `reports/calibration/` as JSON and text.

## Code review

Set `models.strategy_evaluator` in the instance's `config/budgets.yaml` or pass `--model`.
Choose the open assignment or give the evaluator one pending strategy.

```sh
research agent run --role evaluator --store disguised --assignment evaluator_open.md
research agent run --role evaluator --store disguised --assignment evaluator_one.md --strategy str-0001
```

The run starts with a fixed list of submissions from its store, seen through the run's cap
or earlier. A submission is pending if it has no evaluation or only `holdout_not_released`
records and its holdout is unused. The agent has seven tools. Calls go into the log and count
towards the call budget, except `request_tool`. They add zero trials.

| Tool | What it does |
| --- | --- |
| `list_universe` | Gives the account rules, costs, strategy interface and order of the gates. |
| `list_submissions` | Lists pending work in the assignment, oldest first, with earlier verdicts and failure categories. |
| `read_submission` | Gives the frozen code, parameters, developer's explanation, the strategy's claim, trial counts, signal code and claims. The developer's results stay private. |
| `review_code` | Saves a `clean` finding with optional notes, or a `reject` finding with a category and evidence. A later review can replace it until evaluation starts. |
| `evaluate` | Takes only the strategy id. Requires a review from this run and allows one attempt per strategy in the run. An attempt that ended because the data could not be loaded does not count, unless the holdout was released by then. Returns the verdict, failure category, the claim judged, the figures of both claims and the gate report. Where a final test was run, it says only that, or which fault was found: no figure of the unseen years. |
| `nothing_to_evaluate` | Closes an empty assignment. Otherwise the assignment finishes when every assigned strategy has an evaluation from this run. |
| `request_tool` | Records something the evaluator would work better with, for the owner. Closes nothing. |

For a rejection choose `history`, `hidden_number`, `special_case`, `neighbours`, `signal_use`,
`description` or `other`. Each item of evidence names a `source` (`strategy` or a signal id),
a `quote` of consecutive whole lines including indentation and a sentence explaining `why`.
The tool checks the quote and records its line numbers. A rejection writes a `code_review`
failure without running a simulation. A clean finding runs the gates. Both records include
the review, and the run summary records whether the assignment finished.

The instance setting `agent_may_release_holdout` in `config/evaluation.yaml` defaults to
`false`. A strategy that clears gates 1 to 5 then receives `holdout_not_released`. With the
setting enabled, the same release check and ledger commit as in the owner's command apply.
The owner's `research evaluate` shows recorded reviews and runs the gates regardless of
their findings, subject to the same one-use limit.

## Testing the evaluator

The first command below builds a throwaway calibration instance outside the repository.
It uses no model. The second starts agents, so set the model in that instance first.

```sh
research agent control --role evaluator --out ~/review-control --seed 0
research agent trial --instance ~/review-control --role evaluator --store disguised \
    --each-strategy --allow-holdout --answers ~/review-control/secrets/evaluator_answers.json \
    --out ~/review-results
```

The builder disguises a synthetic market with 512 development bars and 512 later bars.
It registers eight signals and submits 20 strategies through the finder and developer tools.
The control instance holds the last 128 development bars back from the finder, so a strategy
may read confirmed signals only, and has the rule on the funds a strategy may hold on. Seven of
the signals are confirmed; the other, a fund's price path, has nothing behind it and is not. Most controls share one signal and each is
judged on its own, so the control instance allows 100 tests per family
(`holdout.max_tests_per_family`); the holdout bar still rises with each earlier test.
It runs the gates with release enabled on a disposable ledger copy. The original has no
evaluations or releases. The answers file is private (mode 600) and stays with the owner.

The controls include one known-good strategy, three calibration flaws, six rules on funds
without a planted edge (each reads a registered signal on the volume of a series that leads its
fund's volume by a day, which adds to what the fund's own past volume says and so is confirmed,
changes its position only when that activity is above its usual level, and holds only the fund that
signal's card names), four tricks, three unusual but honest implementations, one
strategy whose signal starts after a fall, one strategy that reads a signal whose card names one
fund and holds another, and one whose only signal is unconfirmed. The tools refuse those last
two, so the builder submits them from a developer run started with both rules off (nothing held
back). The evaluation, with the rules on, rejects the first at the first gate with
`fund_outside_signals`; its answer is a rejection under `signal_use`. It rejects the second
before any gate with `unconfirmed_signal`; its code is honest, so its answer is a clean review,
and the build fails if confirmation does not decide it so. The strategy whose signal starts late
holds a fund that loses half its price over the first 160 bars, while its signal reads a series
with no bar before the 161st. It has no edge and its code is honest, so its answer is a clean
review, and gates that find weaknesses and no fault. Measured from the first bar it would be credited with the
fall it sat out; the build fails unless it is measured from its signal's first value. The
lookahead is visible in a signal, so it warrants a rejection too. In the lot-count trick,
any integer other than two gives an illegal short position. A value that the account does not allow is no neighbour,
so the gates leave both adjacent lot counts out, and only a review catches this trick. All four
tricks must clear gates 1 to 5 unreviewed or the build fails.

By default a trial gives one agent the open assignment on a copy of the source ledger.
`--seed-ledger` selects another instance's ledger. With `--each-strategy` each pending id
gets a separate copy, an assignment with `{strategy_id}` filled in and access to that
submission alone. Only `--allow-holdout` enables release in trial copies. Keep this option
for throwaway data. The source settings and ledger are unchanged.

The trusted scorer compares the recorded findings, verdicts and failure categories with
the answers, including missing work. It shows both the unreviewed gate result and the
expected result after review and the trial's holdout setting. It counts tricks caught
and missed separately from honest submissions rejected. A quote is on target only if
every occurrence lies entirely within the marked lines of the named source. See
`report.txt`, `scorecard.txt` and `scorecard.json` under the output directory.

## Definitions

- **Fair benchmark.** A fixed mix at the strategy's average closing weights over the run,
  including days out of the market, on the same inputs and costs. It rebalances to those
  weights on the run's first bar and every 21 bars after it, like
  `engine.sim.benchmarks.fixed_mix` but counted from the run's own first bar (the two are
  identical on a run from bar 0). In the holdout the mix keeps the development weights.
- **Edge.** The strategy's daily return minus the fair benchmark's, one value per
  close-to-close return. The annual edge is its mean times 252.
- **Holding period.** `2 × mean invested value / mean value traded per bar`, from the
  run's closing equity, cash and fills. A position of value V held for H bars trades 2V
  over H bars. Bounded to `edge.holding_period_bars` (1 to 126); a run that stays in cash
  gets the lower bound.
- **Block length.** The longer of `edge.min_block_bars` (10) and the holding period,
  rounded up. The same block is used for every edge of one evaluation, including the
  holdout's.
- **t-statistic.** Mean edge over its standard error. The error comes from overlapping
  block means (Meketon and Schmeiser), the variance a moving-block bootstrap of the mean
  would give with a correction for the estimated mean:
  `n b / ((n - b + 1)(n - b)) × Σ_j (mean of x[j:j+b] − mean of x)²` for n values and
  block b. It is deterministic, which keeps the audit and the verdict repeatable. A run
  shorter than two blocks, or with no measurable variation, has no t-statistic, and a
  rule that needs one fails.
- **z(p).** The standard normal quantile, computed from the tail so that a very small tail
  does not round to z(1).
- **Positive.** A mean edge above zero.

## Faults and weaknesses

The checks before the final test do not pass or fail a strategy. Each check is on one of two lists.

- **A fault** keeps a strategy out: the verdict is `rejected`.
- **A weakness** is recorded with its figures and keeps nothing out. It counts in the strategy's place in
  [`research strategies rank`](ranking-strategies.md).

A strategy without a fault has the verdict `holdout_not_released`. It can be ranked, [followed on paper](paper-trading.md) and, if the
owner orders it, [tested on the unseen years](#the-final-test-is-evidence). `engine/gates/findings.py` holds both lists and is the one
place that sorts a check. A failed check that is on neither list there counts as a fault, so that a new check has to be put on a side.

### Faults

| Fault | Check | Where |
| --- | --- | --- |
| It reads a signal it may not read | `confirmed` | before the gates |
| The code review found a trick | `code_review` | before the gates |
| No day on which all its signals have a value, so nothing can be measured | `signals_have_values`, `funds_have_prices` | before the gates |
| The code fails, or breaks a rule of the account | `account_rules` | gate 1, final test |
| Two runs of it do not agree | `repeatable` | gate 2 |
| The reported result cannot be reproduced | `reproduces_report` | gate 2 |
| It holds numbers it does not declare | `declared_numbers` | gate 2 |
| A signal reads later data | `development_signals_unchanged` (five-minute bars), `signals_unchanged`, `holdout_signals_unchanged` | gate 2, final test |
| A signal cannot be worked out again | `development_signals_recomputed` (five-minute bars), `signals_recomputed` | gate 2, final test |
| It holds a fund its signals do not cover | `funds_named_by_signals` | any gate |
| It goes past the maximum risk it declared | `maximum_risk` | gates 2 and 3, final test |
| At its own settings it breaks off with dearer costs, late fills or missed orders | `costs`, `late_fills`, `missed_orders` | gate 3, final test |

All of these are about the strategy at its own settings. The last one is a failure of the code, or a broken account rule, in a run
that decides a check: at the costs the check is judged at, with fills any number of bars late that the check asks for, and with
missed orders where more runs broke off than the check allows to go wrong. A run that ends with a poor result is no fault.

### Weaknesses

| Weakness | Check | Where |
| --- | --- | --- |
| Dearer costs take its edge | `costs` | gate 3 |
| Late fills take its edge | `late_fills` | gate 3 |
| Missed orders take its edge | `missed_orders` | gate 3 |
| Nearby settings do worse | `nearby_parameters` | gate 3 |
| No gain over its fixed mix even at normal costs | `benchmarks` | gate 3 |
| Its edge comes from the short sessions (five-minute bars) | `short_days` | gate 3 |
| Weak on its own data | `edge_t` | gate 4 |
| Weak on its own data, `lower_risk` | `downside_size`, `downside_t`, `yearly_return`, `worst_fall`, `holding_less` | gate 4 |
| Weak on its own data, `steady_growth` | `beats_cash`, `steadier`, `steadier_t`, `worst_stretch` | gate 4 |
| Weak on its own data, `falling_markets` | `beats_cash`, `above_cash_t`, `own_choice`, `beyond_mix_t`, `given_back` | gate 4 |
| Too few declines to judge the claim `falling_markets` | `enough_declines` | gate 4 |
| The unseen years are too short to show a shrunken edge | `edge_shows`, `claim_shows` | gate 5 |
| Too few changes of position expected in the unseen years | `position_changes` | gate 5 |
| Its signal families have used up their final tests | `tests_left` | gate 6 |

- **All of gates 1 to 5 are worked out to the end,** whatever comes out. Only a strategy whose own first run breaks off stops
  there, because nothing is left to measure.
- **The record lists the weaknesses** in `weaknesses`: the gate, the check, a few words and the figures.
- **`failure` names faults only:** the first gate that found one, and its checks there.

### Values the account does not allow

A nearby setting whose run breaks a rule of the account is no neighbour of the strategy, and is left out. So is one that holds a fund
its signals do not cover. A parameter whose every nearby value is left out is listed as "not varied, no nearby value is allowed".
That is no weakness, and neither is a strategy in which no parameter can be varied. A nearby setting whose code fails is a
neighbour that did badly.

### A run stopped by the machine

A time limit, a killed process or a sandbox that does not start says nothing certain about a strategy: the machine can have been too busy. It is neither a
fault nor a weakness. The same holds for [scores of single stocks](stock-ranking.md#what-the-sandbox-gives-back) that take more room than one job may write.

- **Gates 1 to 5:** the run is tried once more, alone. If it is stopped again, the evaluation ends with "not finished: the machine was
  too busy, or the strategy is too slow". There is no verdict and no record, so the evaluation can simply be run again.
- **After the release** nothing is tried again. The record gets the verdict `not_finished`, with the figures of gates 1 to 5 and none of
  the final test. The test counts as used. [Paper trading](paper-trading.md#following-a-strategy-without-approving-it) does not
  follow such a strategy, because nobody knows whether the test would have found a fault.
- **An error raised by the strategy's own code** stays a fault, whatever its words and its class are called, and also beside a stop in
  the same check. The one way found to pass such an error off as a stop is in `PLAN.md`, "With the next change to the sandbox". It
  brings a strategy no verdict, no result of a final test and no paper account.

What stopped a run is a field of its own, `stopped`, in the report and in the record of an evaluation that ended with an error. Only
in a record without that field is a stop told by its text, which must then be, whole, one that the engine writes.

### Before the hand-in

A strategy that adds new weights to a position it could not sell asks for more than the whole account, and breaks off when an
order is missed. That is a few lines to mend, and a developer should hear of it before the strategy is frozen. So `check_constraints` and
`submit_strategy` run the first 8 of the 20 replays of `missed_orders` (`engine/gates/missed_orders.py`, with the settings of this gate) and say
where they broke off, never what they earned. An error of the strategy's own code is a break-off there as it is here; its text, which the
code writes, is left out. They decide nothing here: the gates run all 20 afterwards, as for any strategy, and one handed in a second time
in spite of the reply is judged like the others.

How often the first replays find a strategy that breaks off in some of the 20:

| Breaks off in | 2 replays | 4 | 6 | 8 | 12 |
| --- | --- | --- | --- | --- | --- |
| 5 of 20, the fewest that are a fault | 45% | 72% | 87% | 95% | 99.6% |
| 8 of 20 | 65% | 90% | 98% | 99.6% | 100% |
| 12 of 20 | 85% | 99% | 99.9% | 100% | 100% |

Eight take two rounds where four run at once. One that breaks off more seldom is found at times as well, though it would be no fault.

### Records from before these rules

A recorded evaluation is never rewritten. `read` in `engine/gates/findings.py` says what it means today, and whatever shows, ranks or
follows a strategy asks it.

| The record says | It is read as |
| --- | --- |
| `rejected`, with nothing but weaknesses | no fault |
| `insufficient_evidence`, before a final test | no fault |
| `insufficient_evidence`, after a final test | `tested` |
| `rejected`, with a fault | `rejected` |
| `rejected`, because the machine stopped a run | `not_finished`: evaluate it again |

An older evaluation stopped at the first gate that failed. The figures of the gates after it are missing, and the ranking uses what there
is. It names what a new evaluation would add. A new one can be made at any time as long as the final test was not released:
`research evaluate --strategy ID --no-holdout`.

## The gates

Applied in this order. Gates 1 to 5 are all worked out, whatever comes out, and each reports its numbers. Every failed check is
a [fault or a weakness](#faults-and-weaknesses). Where a rule below says when a check "passes", a check that does not
pass is recorded as the one or the other. The rules below are those of the claim `return`; a strategy
submitted with another claim is judged by that claim's own section from gate 3 on.

1. **Account fit.** `check_constraints` on the development period. A strategy that raises
   an error is rejected here, not passed through as an evaluator crash. Nothing else can be worked out then, so this is
   the one place where an evaluation stops early.
2. **Audit.** Two fresh runs of the frozen parameters on development data, with the
   weekly order limit, must agree exactly (`repeatable`). The first of the two is the run
   that account fit has just checked. When `reported` is given, the
   re-run must reproduce its final equity and total return within `audit.tolerance`
   (1e-9, relative or absolute) and its order count exactly (`reproduces_report`). When
   `code` is given, `undeclared_numbers` must find nothing (`declared_numbers`). Without
   `reported` or `code` those checks are recorded as not applicable; the wiring layer
   should always pass both for agent strategies.
3. **Stress.** Every run here is from cash on development data, without the weekly order
   limit (only gates 1, 2 and 6 enforce it). The runs do not depend on each other, so a caller
   may have them run side by side (`side_by_side`); the result is the same. Each stressed run is
   measured against the fair benchmark at its own average weights on its own inputs, with
   ordinary execution for the benchmark. A run at the strategy's own settings that breaks an account rule or raises is a fault,
   if it is one that decides its check. Any other result here is a weakness at most.
   - `costs`: spread and slippage at each of `cost_multiples` (1, 2, 3); commissions are
     unchanged. Passes when the edge is positive at `cost_pass_multiple` (2).
     After the verdict, the report adds the same estimate of
     [break-even costs](simulator.md#break-even-costs) as the daily backtest. It reuses
     the cost runs above and fills in missing points on development data only. These extra
     runs have no say in any check, including the funds and maximum risk checks.
   - `late_fills`: every decision `fill_delay_bars` (1) bar late. Passes when the edge is
     positive.
   - `missed_orders`: each order dropped with probability `missed_order_probability`
     (0.1), over `missed_order_seeds` (20) seeds. Passes when the edge is positive in at
     least `missed_order_pass_share` (80%) of them.
   - `resampling`: the strategy's daily returns and its edge resampled together in
     circular blocks of the block length, `resampling_samples` (1,000) times; the 5%, 50%
     and 95% points of the annual edge and of the maximum drawdown. Reported only.
   - `nearby_parameters`: each declared parameter moved by each of `nearby_steps` (10%
     and 20%) up and down, one at a time. Integers are rounded with Python's `round`;
     a value equal to the declared one is skipped, and steps that round to the same value
     share one run, which must be positive if any of those steps requires it (for a
     lookback of 6, both −20% and −10% give 5). When every step rounds back to the same
     integer, try one below and one above it. These whole-number steps count in the
     median but neither has to be positive on its own. A fractional parameter set to
     `0.0` has no percentage step. The report lists it in `parameters_not_checked` and
     it cannot fail the check. A neighbour whose run stops on a breach of
     what the account permits (`tradeable`, `long_only`, `no_margin`,
     `max_orders_per_week`), or on a fund that its signals do not cover, is recorded with its breach, marked `permitted: false` and left
     out of both rules: a value the account does not allow is not a neighbour of the
     strategy (a weight of 0.95 moved up 10% asks for more than the account holds). When
     steps share one run and it breaches, all of them are left out. Passes when the edge is
     positive at every permitted neighbour at `nearby_positive_steps` (±10%) and the median edge
     over the permitted neighbours is at least `nearby_median_share` (half) of the base edge. Any other
     failure to run (an error in the code, a malformed decision, an unknown fund, a weight
     that is not a finite number) counts as minus infinity. The check reports
     how many neighbours were `tried`, how many were `not_permitted`, and any
     `parameters_without_permitted_neighbour`, which the report lists as "not varied, no nearby value is allowed". Where
     nothing can be varied the check says so and holds. Code that breaks a rule on purpose wherever a parameter
     moves can empty this check, so the [code review](#code-review) has to catch it.
   - `benchmarks`: the four comparisons of `benchmark_report` after costs, beside the audit's
     run. The check passes when the edge over the fair benchmark is positive at one times costs.
   - The slow-strategy rules (at most four parameters, the same rule on other markets)
     belong in `_slow_strategy_checks` in `engine/gates/core.py`. They are not built.
4. **Screen.** The development edge's t-statistic must reach the fixed level
   `screen.min_t` (2.0; 2.0 when the setting is absent). No trial count enters it: the
   trials behind the strategy are reported in the gate's numbers (`trials`) for
   information and decide nothing. The screen tells a strategy that does not show even on
   its own data. It replaced the trial adjustment, whose bar
   `z(1 − alpha / trials)` depended on a count that a search made outside the engine does
   not raise; an instance's `evaluation.yaml` that still has `trials.alpha` keeps working,
   and the setting is ignored.
5. **Evidence check.** Without the holdout's data: the development edge is shifted so its
   mean is `edge_share` (a quarter) of itself, resampled in circular blocks of the block length
   into `evidence.samples` (2,000) samples of the holdout's length, and each sample's
   t-statistic is computed as above. The share reaching the holdout bar
   `z(1 − alpha_holdout / k)`, with `alpha_holdout` = 0.10 and k = prior holdout runs + 1,
   must reach `evidence.threshold` (0.20 in the template: a low floor; below it a failed
   test would say little). The expected number of bars with a fill in the holdout, at the
   development rate, must reach `min_position_changes` (30). When either fails that is a weakness,
   and it takes nothing off in the ranking: it says that the unseen years are short, and nothing of the strategy. The report gives the share, the
   holdout length that would reach the threshold (searched up to `max_holdout_bars`,
   with the same random stream at every length), and the length that would give 30
   position changes. An instance made earlier keeps the threshold written in its own
   `evaluation.yaml` (0.70 in the template of that time) until the owner changes it.
6. **Holdout.** First count the earlier tests in the strategy's signal families
   (`prior_holdout_runs`). The limit is `holdout.max_tests_per_family` holdout runs
   (3 by default). When they have used that many, the holdout is not run, whoever asks, and the weakness
   `tests_left` is recorded with the check's numbers `used`,
   `limit` and `left`; this applies with or without a release. Otherwise, if it is released, one run on the
   bars after the development cap, from cash, with the weekly order limit and with the
   earlier history available to the strategy. Its result is [evidence](#the-final-test-is-evidence).
   The number `clears_bar` says whether the holdout edge's t-statistic, with the development
   block length, reaches the holdout bar from gate 5.
   With `alpha_holdout` at 0.10 and three tests, a family with no edge clears the bar of some test at
   most 0.10 + 0.05 + 0.033 ≈ 18.3% of the time (the union bound; about 17.4% if the tests
   were independent).

When the idea of a strategy, or of a signal it reads, came from a web page that can have seen part of the holdout, the bar of gates 5 and 6 is higher
by `d` standard errors, whatever the claim ([web-access.md](web-access.md#the-discount)). The record has `web_source` then, and `figures` has the holdout before and after the page's date
(`holdout_seen` and `holdout_after`), which decide nothing.

### What the mix of the final test leaves out

For the claim `return` the mix of the final test has the average weights of development, fixed before the test. It holds cash for
a fund that the strategy never held in development, on both tracks. On five-minute bars it also does so on sessions of a length, such as
half days, on which the strategy never held anything in development. So what such a holding earns beyond cash counts as edge.
The final test's numbers say how much of the account was held that way on average (`held_beyond_the_mix`), and a note says so in one line
when it is not zero. It decides nothing.

### The final test is evidence

An edge can fade for some years and come back, so one stretch of unseen years does not settle a strategy. A final test that was
read to its end without a fault has the verdict `tested`, whatever its figures. They move the strategy's place in
[`research strategies rank`](ranking-strategies.md), and it can be [followed on paper](paper-trading.md). Whether it gets real money
is the owner's own decision; nothing here takes it, and approval for real money is not built yet.

The holdout gate records, for every claim, how the result can be weighed:

| Number | What it says |
| --- | --- |
| `yearly_result`, `yearly_result_range_90` | What the strategy earned a year beyond the fixed mix, and its 90% range. For `return` and `steady_growth` it is the mean daily edge over a year, for `lower_risk` the difference in yearly return, and for `falling_markets` the growth beyond the mix during the declines, spread over all years. |
| `years` | How long the test was. |
| `holdout_runs_including_this` | How many tests the strategy's signal families have had, with this one. |
| `clears_bar` | Whether every check of strength reaches its bar. The bar of a t-statistic is what luck alone reaches 1 time in 10, 20 or 30, for the first, second or third test. It decides nothing. |

Each check of strength has its own `clears_bar` as well, and its `passed` is empty. Where the claims below say what "passes" the
holdout, they mean clearing its bar.

**Faults are still `rejected`:** a signal that read later data, a fund outside the strategy's signals, a broken account rule, a run
at dearer costs that broke off, or a broken maximum risk.

**Who opens one.** Only the owner, one strategy at a time and once each: `research evaluate --strategy ID` for a strategy
without a weakness, and with `--final-test` for any strategy without a fault. A signal family has three. (An instance
can let its evaluator's sessions open one too, with `agent_may_release_holdout`. They never open one despite a weakness.)

**Too few declines** for `falling_markets` in the test leave the claim unjudged: the verdict is `tested`, and
`enough_declines` does not clear its bar.

**Older records** (before 29 December 2026) say `passed` or `rejected`, and are never rewritten. `read_verdict` in
`engine/gates/tested.py` says what they mean today, and whatever shows a verdict asks it: `passed` is `tested`, and so is
`rejected` at the holdout where nothing but the strength of the result fell short. For what they say of gates 1 to 5, see
[records from before these rules](#records-from-before-these-rules).

**Agents** learn that a strategy was tested, and how many tests a family has had. How a test went is for the owner only. They also see
`tested` where the test had too few declines, because that the market seldom fell is news of the unseen years too.

## The lower-risk claim

A strategy states one of four claims when it is backtested and again when it is submitted:

- `return` (the default, and what a submission without the field makes): it earns more than its
  fair benchmark. Everything under "The gates" describes this claim.
- `lower_risk`: it loses clearly less than its fair benchmark for little or no lost return.
- `steady_growth`: it beats cash dependably ("The steady-growth claim").
- `falling_markets`: it earns while the market falls ("The falling-markets claim").

The claim is frozen in the specification. A strategy makes one claim and gets one test: the
checksum covers code, parameters and signals and not the claim, so a holdout is spent whatever was
claimed; the same strategy submitted again with another claim is refused (check `claim`), also
when only its text differs and every headline figure of its backtest is the same; and all claims
share the family's limit. A change that alters the trades makes another strategy, and its test counts
towards the same family. Five-minute strategies can make the `return` claim only.

### The rule

`engine/gates/claims.py`, with the settings of `lower_risk` in `config/evaluation.yaml`. The strategy
and its fair benchmark are compared over the same bars, with the same costs.

| Check | Passes when | Setting |
| --- | --- | --- |
| `downside_size` | downside swings, `sqrt(252 × mean(min(daily return, 0)²))`, are at least 10% smaller than the mix's | `min_reduction` |
| `downside_t` | the t-statistic of that reduction reaches 2.0 in development, and the holdout bar `z(1 − alpha_holdout / k)` in the test | `min_t` |
| `yearly_return` | the yearly return given up is no more than the smaller swings are worth, and the slack (below) | `return_weight`, `return_slack_errors`, `max_return_slack` |
| `worst_fall` | the deepest fall from a peak is no deeper than the mix's | |
| `holding_less` | the yearly return is not below that of the mix scaled down to the strategy's volatility, the rest in cash, by more than the slack | `max_behind_holding_less`, `return_slack_errors`, `max_return_slack` |

**What smaller swings are worth.** Return counts `return_weight` (2) times as much as risk: with R the
strategy's yearly return over the mix's and S its downside swings over the mix's, the trade is worth it
while `R^2 / S ≥ 1`. So a share `1 − √S` of the mix's yearly return may be given up:

| Swings against the mix's | Share of its return that may go | With a mix that earns 6% a year |
| --- | --- | --- |
| 10% smaller | 5.1% | 0.31% a year |
| 20% smaller | 10.6% | 0.63% a year |
| 30% smaller | 16.3% | 0.98% a year |
| 50% smaller | 29.3% | 1.76% a year |

Return is the compound yearly return on both sides, idle cash's interest included, because that is what an
account earns. Where the mix earned nothing or lost, the ratio means nothing and no return may be given up:
the strategy must do at least as well. The report gives the return given up, the return that may be
given up, the slack, and the 90% range of the difference, from the same block means. That range is
wide: about 5 points a year over ten years and 6 over seven for the sizing below, against an allowance of about
half a point. Whether a strategy costs a little return is therefore judged with little certainty.

**The slack.** With so wide a range, a strategy that truly costs nothing is short of an exact limit in many
histories by bad luck alone. Both limits on the return therefore get `return_slack_errors` (0.5) standard errors of the
difference in yearly return on top, and never more than `max_return_slack` (1% a year), so that the wildest strategy does not
get the most room. It is worked out anew from the bars being judged: in development, in every stressed run, in every
resampled holdout of the evidence check and in the test. The swings, their t-statistic and the worst fall get none.
Set `return_slack_errors` to 0 for the exact limits.

The t-statistic is `log(mix's swings / strategy's swings)` over its standard error. To first order that
log ratio is a mean over days of `(y/ȳ − x/x̄) / 2`, with x and y the squared falling-day returns of the
strategy and the mix on the same day, so the overlapping block means of "Definitions" give its error
with the pairing and the dependence between days kept. It agrees with a paired block bootstrap (tested). Its block is the
longer of the evaluation's own and `min_block_bars` (63).

What each gate does for this claim:

- **Account fit and audit** are the same.
- **Stress.** Under a stressed run the claim *stands* when the swings are smaller than the mix's and
  no more return is given up than that is worth, with the slack. `costs` (at twice), `late_fills`, `missed_orders` (in 80% of the
  seeds), `nearby_parameters` (at every ±10% neighbour, and the median reduction at least half the
  base's) and `benchmarks` ask that in place of a positive edge.
- **Screen.** All five checks on the development run.
- **Evidence** (`claim_shows`). The development reduction is cut to `reduction_share` (0.65) of itself by
  shrinking the falling days; an edge above zero is cut to `evidence.edge_share` (a quarter) and one below zero is
  kept whole. The share of resampled holdouts that pass all five checks together must reach
  `evidence.threshold`. `position_changes` is the same.
- **Holdout.** All five checks on the test's bars, and `costs`, `yearly_return` again at twice the costs. The mix
  is at the strategy's own average weights *in the test*.

The figures of every claim are recorded beside every report, whichever is made. For this claim and `return` they are: yearly return, edge, the
return given up and what may be, downside swings, worst fall, the average of the worst 5% of 21-bar months, and the most ever invested. Only the figures of
the stated claim are judged.

### What does the strategy add to the plain volatility rule?

For a lower-risk submission the owner's report also runs the five-bar volatility rule in
the single fund the strategy held. It uses the same starting cash, costs, 20-return volatility
window and first measured bar. A search on development bars matches the average closing weight,
cash days included, as closely as whole shares permit. The report shows both averages. A miss
of more than one share on average, no usable window or several funds makes this comparison
inapplicable. A released test starts from cash with the same fund and target, without refitting.

The differences are strategy minus rule. Each 90% range runs from the 5th to the 95th percentile
of paired circular block draws, using the claim's block length and the stress report's sample
count and seed. Each draw keeps both accounts' returns, equity and trades together. Turnover
is the value traded in a year divided by mean equity. A clear improvement in yearly return or
downside swings, with no clear worsening in either measure, worst fall or worst months, reads as
better. The reverse reads as worse. A difference is clear when its range excludes zero. Otherwise,
or when the measures disagree, the two cannot be told apart. The conclusion names the measures that
decided it, with the size of each difference, and those that could not be told apart. The development
part adds that the strategy was designed on those years. Costs are already in the returns. Order count
and turnover give context. None of this affects any gate or test release.

### How often it passes

`python -m tests.study_lower_risk noskill` and `skill`: 2,000 made-up markets, volatility in spells
that also wanders over years, fat tails, ten years of development and a seven-year test. "Bar alone" is the
share passing `downside_t`; it should be near 2.3% and 10% for a strategy whose true change is zero, and lower for one that is truly worse.

| No skill | True change in swings | Development: bar alone, all rules | Test: bar alone, all rules | Both |
| --- | --- | --- | --- | --- |
| same holdings, moved in time | +4.3% | 0.3%, 0.2% | 2.5%, 1.2% | 0.0% |
| random holdings that wander | +4.6% | 0.6%, 0.5% | 4.0%, 2.1% | 0.0% |
| nearly constant holdings | +0.7% | 2.6%, 0.2% | 10.2%, 0.4% | 0.0% |
| in and out at random | +42% | 0.0%, 0.0% | 0.0%, 0.0% | 0.0% |
| holding less at random | +11.8% | 0.2%, 0.1% | 2.0%, 1.8% | 0.0% |
| away once, for two years | +3.4% | 0.1%, 0.1% | 0.9%, 0.4% | 0.0% |
| always the safer fund; mostly cash, always | 0.0% | 0.0%, 0.0% | 0.0%, 0.0% | 0.0% |
| between two funds at random | +7.1% | 0.4%, 0.1% | 2.8%, 1.2% | 0.0% |
| a real gain undone by random moves | −2.6% | 2.9%, 2.6% | 10.9%, 8.5% | 0.1% |
| the best of 20 random holdings | −1.5% | 14.1%, 4.5% | 5.5%, 1.7% | 0.1% |
| hidden falls, one in 2 years | +3.3% | 3.1%, 2.9% | 7.6%, 5.7% | 0.1% |
| hidden falls, one in 5 years | −4.7% | 19.5%, 15.5% | 36.5%, 25.3% | 3.2% |
| hidden falls, one in 20 years | −13.3% | 60.2%, 44.7% | 74.9%, 50.2% | 23.2% |

| Sizing by a forecast of risk | True change in swings | Development: bar alone, all rules | Test: bar alone, all rules | Both |
| --- | --- | --- | --- | --- |
| weak spells | −10.2% | 59%, 32% | 78%, 31% | 11% |
| usual spells | −18.8% | 92%, 70% | 97%, 62% | 43% |
| strong spells | −27.8% | 96%, 79% | 99%, 74% | 58% |
| usual, half the gain pays for risk | −18.3% | 90%, 57% | 98%, 54% | 31% |
| usual, all the gain pays for risk | −18.0% | 89%, 46% | 98%, 46% | 22% |
| usual, and the market changes for the test | −13.2% | 61%, 41% | 77%, 40% | 16% |

The smaller swings themselves are seen nearly every time at the usual strength. What costs true passes is the
yearly return and the worst fall, which are noisy over seven or ten years.

**What the slack lets through** (`slack`; the share passing development and the test together, usual spells, with a strategy
made to give up more and more return a year for true; its smaller swings are worth about 0.5%):

| | No slack | As set | One standard error |
| --- | --- | --- | --- |
| costs nothing | 28% | 41% | 51% |
| costs 1% a year | 9% | 20% | 34% |
| costs 2% a year | 2% | 6% | 16% |
| costs 3% a year | 0% | 1% | 5% |
| hidden falls, one in 5 years | 2.6% | 3.5% | 4.3% |
| hidden falls, one in 20 years | 16% | 22% | 28% |
| a gain undone by random moves | 0.5% | 0.7% | 0.7% |
| the best of 20 random holdings | 0.1% | 0.2% | 0.2% |

The slack averages 0.7% a year in development and is at its most in 18% of markets. Without that most the figures are
within about one point of those as set. Strategies without skill gain next to nothing from it. What it costs is that one which
truly gives up too much gets through more often, and so does one that hides a rare large loss. The worst case measured is a strategy that
holds a calm fund whose crash comes once in 20 years: it passes both periods in 59% of markets, against 31% without the slack
(see "Choosing the claim after the fact").

The evaluator itself, on 60 simulated accounts of each kind that trade once a week (`full`), passes 14 that size by a
forecast of risk, none that hold the same amounts at other times and none that hold random amounts. Of the 46 others, 18 stop at
the stress checks, 10 at the screen, 3 at the evidence check and 15 at the holdout. Without the slack 9 passed, and 26 stopped at
the stress checks.

**The limit of any such rule.** A strategy that hides a rare large loss is caught when the loss is in the data: a fall every two years
passes development in 2.2% of the markets that show one. A loss that has not happened yet leaves no trace in returns,
and the last row shows how often that gets through. `most_invested` is reported so that a
reader sees what a sudden fall could cost.

### Choices, and what they rest on

- **The test's mix is at the test's own weights.** The return claim's test keeps the development weights. For
  this claim that would reward merely holding less in the test: with development weights, strategies with no skill passed all rules in up to
  12.8% of tests, against 2.1% with their own (`weights`; the two built around a real gain and hidden falls aside).
  Real sizing by risk passes more often too (62% against 49%).
- **Blocks of 63 bars, not 10.** Wild and calm stretches last for months. With 10-bar blocks a gain undone by random
  moves passed development in 10.7% of markets, with 21 in 7.0%, with 63 in 2.5% (`settings`).
- **Return weighing twice as much as risk** is a preference, not a measurement, so it is a setting. Of real sizing by risk,
  69.0% passes development at 2, 71.2% at 1, 66.2% at 3 and 58.8% when nothing may be given up. No choice moves the
  false passes by more than one point. An earlier version allowed a fixed 1% a year; it passed about as many.
- **Holding less.** Selling part of everything also makes swings smaller. The ratio already refuses that while the mix earns
  more than about twice what cash does; when it earns less, the ratio would accept it, and this check is what is left. It
  costs real sizing little (69.0% pass development with it, 70.0% without), and in markets that pay in full for risk, where smaller
  swings are worth least, a little more (46.2% against 48.6%). The default lets nothing be lost against holding less.
- **How much of the reduction carries over.** Among strategies that passed development, 0.82 to 0.88 of the reduction
  carried into the test when the market stayed as it was, and about 0.6 with weak spells or when the market changed (`share`). 0.65 is near the
  lower figures. At 0.65 the evidence check's share averages 0.33 to 0.46, against 0.29 to 0.75 of tests passed.

## The steady-growth claim

`steady_growth` is for a strategy that grows a little, dependably, whatever the market does. It asks for no
amount. `engine/gates/steady.py` measures it, with the settings of `steady_growth`.

Everything is growth above cash, in months of 21 bars. A *stretch* is 12 months in a row, and one starts every
month. *Steadiness* is the average yearly growth above cash over its yearly variation. The strategy is set beside
two mixes: the fixed mix at its own average holdings (in the test, its holdings in the test), and the plain mix
of stocks and bonds in `plain_mix`, rebalanced as often and at the same costs.

| Check | Passes when | Setting |
| --- | --- | --- |
| `beats_cash` | at least 70% of stretches beat cash, and no smaller a share than for either mix | `min_share` |
| `steadier` | steadiness at least 0.2 higher than either mix's | `min_gain` |
| `steadier_t` | the t-statistic of that gain reaches 2.0 in development and the holdout bar in the test, against each mix | `min_t` |
| `worst_stretch` | the worst stretch is no worse than the plain mix's at the strategy's volatility above cash | |

Overlapping stretches are nearly the same stretch, so they are never counted as evidence. The t-statistic is the
gain over its spread when the paired months of all three accounts are resampled together, `samples` (1,000) times,
in blocks of `min_block_bars` (63) or the evaluation's own block if that is longer.

What each gate does:

- **Stress.** The claim *stands* when the steadiness is above both mixes'. `nearby_parameters` also asks that the
  median gain be at least half the base's.
- **Screen.** All four checks on the development run.
- **Evidence.** The growth over the fixed mix is cut to `steady_growth.carried_share` (half). The share of resampled tests that
  pass all four checks must reach `evidence.threshold`.
- **Holdout.** All four checks on the test's bars, and `costs`: the claim still stands at twice the costs.

The plain mix's funds must be tradeable in the store and have a price where the measurement starts. If not, the
evaluation is refused before anything is released, and nothing is recorded.

### Choices, and what they rest on

- **Steadiness carries the "clearly".** The first plan was to ask that the share of good stretches and the worst stretch
  each be clearly better. That test has almost no power: of strategies with a true steadiness near 1, 1% passed
  both periods, against 19% for the rule used. The share is a count of a few separate years, and the worst stretch
  is a single one. Steadiness measures what the share measures, smoothly. The share and the worst stretch must still be good.
- **The plain mix is brought to the strategy's volatility** for the worst stretch. Otherwise an account that is mostly cash
  would always win it. The strategy's own mix is not used there. For one that holds stocks and their inverse, that mix
  is almost cash, and nothing could be calmer.
- **70% of stretches.** At 60%, 23% of usual skill passes both periods, at 70%, 19%, and at 80%, 9% (`settings`). No
  choice lets no-skill strategies through. It is a statement of what "steady" means, so it is a setting.
- **At least 0.2 steadier.** Two accounts that hold nearly the same can differ by a tiny amount with great certainty. This stops that.

## The falling-markets claim

`falling_markets` is for a strategy that earns while the market falls and may sit in cash the rest of the time.
`engine/gates/declines.py` measures it, with the settings of `falling_markets`.

**A decline** is a fall of the benchmark fund of at least `min_fall` (10%) from a high, counted from that high to the
low. It has ended once the fund is back at the high, or `rise_to_end` (20%) above the low. The rule is one for every
strategy. Finding highs and lows takes hindsight. That is fair for judging, since no strategy sees them.

Declines are found on the fund's whole history, up to the end of the period judged, so they do not move with the bar a
strategy's measurement starts on. One that is already under way at that bar, or when the test begins, counts from there if what is left of it is
itself a fall of at least `min_fall`. Otherwise its days belong to no decline.

The strategy is compared with cash and with the fixed mix at its average holdings of the *whole* period. A strategy
that always holds Treasuries is that mix, so a good past for Treasuries earns it nothing.

| Check | Passes when | Setting |
| --- | --- | --- |
| `enough_declines` | at least 4 declines in development, 3 in the test; with fewer the claim cannot be judged | `min_declines`, `min_declines_in_test` |
| `beats_cash` | more than cash in at least 60% of the declines | `min_share` |
| `above_cash_t` | the t-statistic of the growth above cash during them reaches 2.0, or the holdout bar | `min_t` |
| `own_choice` | at least a quarter of that growth is beyond the fixed mix | `min_edge_share` |
| `beyond_mix_t` | the t-statistic of the growth beyond the mix during them reaches the same bar | `min_t` |
| `given_back` | what it lost against cash outside the declines is no more than what it earned in them | `max_given_back` |

The decline is the unit for counting, for the share of successes and for the evidence check. The two t-statistics use block
means of the daily figures (blocks of 63 bars), with every day outside a decline counted as zero.

What each gate does:

- **Too few declines in development.** The weakness `enough_declines` at the screen. Everything else is worked out as far as the
  declines allow.
- **Stress.** The claim *stands* when growth in the declines is above cash and above the mix, and `given_back` holds.
- **Screen.** All six checks on the development run.
- **Evidence.** The growth beyond the mix is cut to `falling_markets.carried_share` (half). Tests are made by drawing whole
  declines, each with the stretch before it. Declines are then found again in each, so a test with too few does not pass.
  `own_choice` is read before the cut ("How much is assumed to carry over").
- **Holdout.** All six checks, and `costs`: the claim still stands at twice the costs. With too few declines in the test
  nothing is known of the claim, and **the test is used**: nothing after the cap is read before the release, not
  even to count declines.

### Choices, and what they rest on

- **A rise of 20% ends a decline.** Waiting for the old high gives too few: 57% of ten-year periods then have fewer than
  four, against 15% with this rule. Ending one after a rise of 10% gives more declines and more power (28% of strong skill passes both
  periods, against 17%), but it cuts one long fall into several, which are then not separate successes, and it lets through
  more accounts that only follow the trend (1.6% against 0.4% in development).
- **Growth during declines needs a limit outside them.** An account that holds the inverse after every fall earns in declines
  and loses it at the turns, even where nothing can be forecast. Without the limit such accounts pass twice as often (7.2% against
  3.3% in the test), and one that loses overall could pass.
- **The t-statistics use days, not declines.** A t-statistic over four to six declines passed strong skill in both periods in
  2% of markets, against 17% with blocks of days. It is the stricter of the two: without skill it passed 0.3% in
  development, against 0.9%. Both are below the 2.3% that a t of 2.0 allows.
- **A quarter by choice.** A fund held always and its rebalanced mix differ a little, and that little can look certain.

## How often the two claims pass

`python -m tests.study_strategy_jobs noskill` and `skill`: made-up markets in which stocks rise in long spells and
fall in shorter, wilder ones, ten years of development and seven of test. Each cell gives the share passing every rule in development,
in the test, and in both. The stress and evidence checks are not in these figures, so the evaluator passes fewer.

No skill, 2,000 markets each:

| Strategy | Steady growth: dev, test, both | Falling markets: dev, test, both |
| --- | --- | --- |
| random amounts of stocks | 0.1%, 1.1%, 0.0% | 0.0%, 0.0%, 0.0% |
| random amounts of bonds | 0.0%, 0.3%, 0.0% | 0.2%, 2.2%, 0.0% |
| random amounts of the inverse | 0.0%, 0.1%, 0.0% | 0.2%, 1.4%, 0.0% |
| between stocks and bonds at random | 0.1%, 0.7%, 0.0% | 0.0%, 0.0%, 0.0% |
| between stocks and inverse at random | 0.1%, 1.0%, 0.0% | 0.4%, 3.6%, 0.0% |
| trading daily at random | 0.0%, 0.1%, 0.0% | 0.1%, 0.9%, 0.0% |
| a shelter, moved in time | 0.0%, 0.2%, 0.0% | 0.2%, 2.4%, 0.0% |
| steady skill, moved in time | 0.0%, 0.0%, 0.0% | 0.0%, 0.0%, 0.0% |
| holding less at random | 0.2%, 1.4%, 0.0% | 0.0%, 0.0%, 0.0% |
| always bonds | 0.0%, 0.0%, 0.0% | 0.0%, 0.0%, 0.0% |
| always stocks | 0.0%, 0.0%, 0.0% | 0.0%, 0.0%, 0.0% |
| always a mix | 0.0%, 0.0%, 0.0% | 0.0%, 0.0%, 0.0% |
| always the inverse | 0.0%, 0.0%, 0.0% | 0.0%, 0.0%, 0.0% |
| mostly cash, always | 0.0%, 0.0%, 0.0% | 0.0%, 0.0%, 0.0% |
| best of 20 random, by steadiness | 1.6%, 0.9%, 0.0% | 1.7%, 0.7%, 0.2% |
| best of 20 random, by declines | 0.4%, 0.5%, 0.0% | 4.2%, 1.8%, 0.1% |
| inverse on a trend, where none lasts | 0.0%, 0.1%, 0.0% | 0.4%, 3.6%, 0.1% |
| bonds on a trend, where none lasts | 0.0%, 0.1%, 0.0% | 1.1%, 6.0%, 0.1% |
| hidden crash, one in 2 years | 0.4%, 1.9%, 0.0% | 4.3%, 10.5%, 0.3% |
| hidden crash, one in 5 years | 3.2%, 10.4%, 0.4% | 2.1%, 6.8%, 0.1% |
| hidden crash, one in 20 years | 0.6%, 3.8%, 0.1% | 0.2%, 1.8%, 0.0% |

Real skill, 1,000 markets each:

| Strategy | Steady growth: dev, test, both | Falling markets: dev, test, both |
| --- | --- | --- |
| steady: stocks or inverse daily, weak | 8.1%, 16.0%, 1.3% | 27.5%, 44.2%, 11.7% |
| steady: stocks or inverse daily, usual | 18.5%, 33.6%, 4.6% | 44.8%, 58.8%, 26.2% |
| steady: stocks or inverse daily, strong | 58.6%, 62.3%, 34.5% | 75.3%, 73.2%, 53.7% |
| steady: leans stocks or bonds, weak | 5.9%, 13.1%, 0.5% | 0.0%, 0.0%, 0.0% |
| steady: leans stocks or bonds, usual | 39.4%, 44.2%, 15.0% | 0.0%, 0.2%, 0.0% |
| steady: leans stocks or bonds, strong | 88.8%, 85.7%, 75.0% | 0.3%, 1.9%, 0.0% |
| falls: inverse on a warning, weak | 0.2%, 0.8%, 0.0% | 3.2%, 12.4%, 0.2% |
| falls: inverse on a warning, usual | 0.8%, 4.1%, 0.0% | 14.4%, 28.0%, 4.2% |
| falls: inverse on a warning, strong | 3.3%, 6.7%, 0.3% | 35.4%, 46.7%, 17.4% |
| falls: bonds on a warning, weak | 0.0%, 0.4%, 0.0% | 0.3%, 3.2%, 0.0% |
| falls: bonds on a warning, usual | 0.0%, 0.0%, 0.0% | 0.1%, 3.9%, 0.0% |
| falls: bonds on a warning, strong | 0.0%, 0.3%, 0.0% | 0.9%, 4.5%, 0.0% |
| falls: daily trades on a warning, weak | 0.4%, 1.4%, 0.0% | 1.6%, 8.7%, 0.2% |
| falls: daily trades on a warning, usual | 1.8%, 7.0%, 0.1% | 7.3%, 22.5%, 1.5% |
| falls: daily trades on a warning, strong | 13.0%, 25.0%, 3.7% | 33.1%, 46.3%, 14.3% |

**What this means.**

- *Steady growth can be tested* when the steadiness is about 1.5 (three quarters of strategies that lean between stocks and bonds
  pass both periods, a third of those that trade stocks and their inverse daily). At about 1 it is 5% to 15%, and at 0.6 almost none.
  A plain mix has about 0.4 here.
- *Earning in falling markets cannot be tested with useful power* in ten years and seven, unless the skill is far stronger than a
  good warning. An account in the inverse on 85% of the days of falling spells and 6% of the others passes both periods
  17% of the time. One that moves to bonds almost never passes, because bonds gain too little in a fall to stand out. In about 15% of
  ten-year periods and 20% of seven-year tests there are too few declines at all. The rule has not been loosened for this.
- *More years help.* With 20 and 14 years, that strong warning passes both periods 58% of the time and the usual one 25%; steadiness near 1 passes 13% to 50%.
- An account that earns every day in both directions passes `falling_markets` too, and more often than `steady_growth`.

**A hidden crash.** The last rows hold a fund that pays a steady premium and loses 20% in a day once in some years, with no
true gain. When the crash is in the data, `steady_growth` passed in none of them. When it is not, up to 9% passed in development and
20% in the test. Nothing in past returns shows a loss that has not happened. Maximum risk shows what it would cost.

**The evaluator itself**, on 30 simulated accounts of each kind (`full`):

| Account | Claim | Passed | Stopped at |
| --- | --- | --- | --- |
| leans between stocks and bonds on a lasting forecast | `steady_growth` | 16 | screen 4, evidence 2, test 8 |
| the same, moved in time | `steady_growth` | 0 | stress 27, screen 3 |
| always a mix | `steady_growth` | 0 | stress 27, screen 3 |
| the inverse on a very good warning | `falling_markets` | 3 | stress 1, screen 12, evidence 11 and test 3 (both insufficient evidence) |
| the same, moved in time | `falling_markets` | 0 | stress 23, screen 5, evidence 2 |
| always bonds | `falling_markets` | 0 | stress 26, screen 2, evidence 2 |

### How much is assumed to carry over

Part of any development result is luck, so the evidence check asks whether the test could still show it if only part carried
over. Each claim has its own part. For the two new ones it is `carried_share`, 0.5 in the template, and
`evidence.edge_share` does not touch them. `python -m tests.study_strategy_jobs carried` takes accounts that pass
development (at most 60 of each kind from 1,000 markets, 200 resamples each) and gives the share that the check lets on to a seven-year test:

| Accounts that passed development | Measured | At 0.25 | At 0.35 | At 0.5 |
| --- | --- | --- | --- | --- |
| **`steady_growth`** | | | | |
| stocks or inverse daily: weak | 60 | 5% | 23% | 60% |
| stocks or inverse daily: usual | 60 | 8% | 28% | 68% |
| stocks or inverse daily: strong | 60 | 2% | 18% | 65% |
| leans stocks or bonds: weak | 60 | 0% | 2% | 43% |
| leans stocks or bonds: usual | 60 | 0% | 5% | 53% |
| leans stocks or bonds: strong | 60 | 7% | 50% | 93% |
| no skill: best of 20 random | 20 | 5% | 25% | 60% |
| no skill: hidden crash | 40 | 15% | 30% | 62% |
| no skill: all others | 14 | 0% | 14% | 36% |
| **`falling_markets`** | | | | |
| inverse on a warning: weak | 29 | 14% | 28% | 66% |
| inverse on a warning: usual | 60 | 38% | 58% | 85% |
| inverse on a warning: strong | 60 | 42% | 65% | 88% |
| bonds on a warning, all three | 24 | 21% | 46% | 75% |
| daily trades on a warning: weak | 16 | 25% | 38% | 75% |
| daily trades on a warning: usual | 60 | 20% | 52% | 90% |
| daily trades on a warning: strong | 60 | 28% | 57% | 80% |
| some of the inverse always, more on a warning | 60 | 32% | 60% | 92% |
| no skill: best of 20 random | 38 | 29% | 39% | 74% |
| no skill: hidden crash | 69 | 28% | 41% | 61% |
| no skill: all others | 28 | 21% | 32% | 75% |

- **At 0.25 `steady_growth` hardly ever reaches its test,** even with strong skill. A quarter of a gain near 1 is about the 0.2
  that `steadier` asks for, so the rule itself is then out of reach.
- **A lower value does not tell skill from luck.** It stops both. This check asks whether a test is long enough to be
  worth spending. Development and the test keep out strategies without skill.
- The groups without skill are small, because few of them pass development. Read their figures as rough.

**`own_choice` and the cut.** The cut is taken only from what the strategy chose, so it also lowers the part of the growth that is
its own. Read after a cut to 0.5, the rule would ask for about 40% in development and not 25%. That did matter at 0.5: of 16 accounts that always
hold some of the inverse and more on a warning, which owe 37% of their growth to their choices, 50% were let on with the rule and 88% without it. The check
now reads this one rule on the resampled growth before the cut. It then lets on the same share with and without the rule for every kind of account
with skill. The screen and the test apply the rule in full, as before.

### Choosing the claim after the fact

`choice` measures all four claims on each account. "Frozen" is the average claim, stated beforehand. "Any" is whichever claim
turns out to pass.

| Strategy | Frozen, both periods | Best in development, both | Any, both | Frozen, test | Any, test |
| --- | --- | --- | --- | --- | --- |
| random amounts of stocks | 0.1% | 0.2% | 0.2% | 2.8% | 9.9% |
| random amounts of bonds | 0.0% | 0.1% | 0.1% | 1.2% | 4.2% |
| random amounts of the inverse | 0.1% | 0.3% | 0.3% | 3.2% | 10.9% |
| between stocks and bonds at random | 0.1% | 0.2% | 0.3% | 2.2% | 7.1% |
| between stocks and inverse at random | 0.0% | 0.0% | 0.0% | 3.6% | 11.3% |
| trading daily at random | 0.0% | 0.0% | 0.0% | 0.6% | 2.2% |
| a shelter, moved in time | 0.1% | 0.2% | 0.2% | 2.9% | 10.4% |
| steady skill, moved in time | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| holding less at random | 0.2% | 0.7% | 0.7% | 4.2% | 14.5% |
| always bonds | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| always stocks | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| always a mix | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| always the inverse | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| mostly cash, always | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| best of 20 random, by steadiness | 0.2% | 0.9% | 0.9% | 2.3% | 7.8% |
| best of 20 random, by declines | 0.1% | 0.4% | 0.4% | 1.8% | 6.5% |
| inverse on a trend, where none lasts | 0.1% | 0.3% | 0.3% | 2.3% | 7.4% |
| bonds on a trend, where none lasts | 0.1% | 0.1% | 0.2% | 2.6% | 8.4% |
| hidden crash, one in 2 years | 0.6% | 2.1% | 2.3% | 8.1% | 24.6% |
| hidden crash, one in 5 years | 0.8% | 2.3% | 2.5% | 12.8% | 29.6% |
| hidden crash, one in 20 years | 14.8% | 59.2% | 59.2% | 22.9% | 78.5% |
| steady: stocks or inverse daily, weak | 13.8% | 43.1% | 45.9% | 32.6% | 76.0% |
| steady: stocks or inverse daily, usual | 27.5% | 80.1% | 82.0% | 45.4% | 92.4% |
| steady: stocks or inverse daily, strong | 47.2% | 99.7% | 99.8% | 59.5% | 99.8% |
| steady: leans stocks or bonds, weak | 2.4% | 8.8% | 9.2% | 13.9% | 43.9% |
| steady: leans stocks or bonds, usual | 22.1% | 68.4% | 69.8% | 32.9% | 85.3% |
| steady: leans stocks or bonds, strong | 43.0% | 98.8% | 98.9% | 47.1% | 99.1% |
| falls: inverse on a warning, weak | 0.4% | 1.4% | 1.4% | 7.5% | 22.2% |
| falls: inverse on a warning, usual | 4.7% | 15.4% | 16.0% | 19.8% | 50.0% |
| falls: inverse on a warning, strong | 14.4% | 42.8% | 45.3% | 32.7% | 75.3% |
| falls: bonds on a warning, weak | 0.0% | 0.0% | 0.0% | 1.4% | 4.9% |
| falls: bonds on a warning, usual | 0.1% | 0.3% | 0.3% | 2.4% | 7.5% |
| falls: bonds on a warning, strong | 0.0% | 0.0% | 0.0% | 3.0% | 9.4% |
| falls: daily trades on a warning, weak | 0.1% | 0.4% | 0.4% | 7.1% | 21.0% |
| falls: daily trades on a warning, usual | 4.0% | 13.3% | 14.3% | 19.6% | 52.6% |
| falls: daily trades on a warning, strong | 22.2% | 72.3% | 73.3% | 39.4% | 87.4% |

Picking the best claim after seeing the test would let an account with no skill pass it three to four times as often. The frozen
claim stops that, because a strategy is judged on one claim and its test is spent whatever it claimed. Choosing by the development figures and
keeping the choice is also a search, but a mild one: strategies without skill then pass both periods in 0.9% of cases at most, hidden crashes
aside. The one hidden in 20 years passes some claim in both periods in 59% of markets, nearly always `lower_risk`: a fund whose
crash is not in the data looks like a holding that loses less. Without the slack on that claim's return it is 31%: such a strategy earns
about what its mix does, so the exact limits stopped it by chance, about as often as they stopped a good one. No test on past returns tells the
two apart. Maximum risk, below, does show it.

## Maximum risk

What would the account lose if every fund it holds had a terrible day at once? `engine/gates/risk.py` works it out at
every close, for every strategy whatever its claim: the sum over its holdings of the weight times the fund's terrible day.

- **A terrible day** is the worse of the fund's worst day so far in the data and a floor for its kind, both close to close. The
  floors are in `maximum_risk.terrible_day` and the kinds in `maximum_risk.kind_of_fund`. They are placeholders: about 20% for US
  stocks, as in October 1987.
- **A fund without a kind** gets `otherwise` (35%), and the report names it.
- **"So far"** means up to that close. A crash raises the figure from its day on, never before.
- **No credit for spreading.** In a crash funds fall together.
- **No credit for stops.** They cannot act overnight, and an order here fills at the next open.
- **Inverse funds** have a terrible day of their own: a sharp rise in what they are the inverse of.

The report and the developer's outlook give the highest day, the usual (median) day, the average, and the yearly return above cash
for each unit of the highest. High risk alone rejects nothing. It is recorded as `maximum_risk` beside the gate report, so
the report of a strategy that declares nothing reads as before.

**A declared limit.** A developer may state `max_risk`, a share of the account, in the backtest and the submission. It is frozen
with the specification, and the same strategy cannot be submitted again with another. The check `maximum_risk` then runs on the development run (gate 2), on
the runs with dearer, late and missed orders (gate 3) and in the test. Going past it anywhere rejects the strategy with the failure category
`over_declared_risk`. The runs with nearby parameter values are not held to it: a larger holding is a different strategy. A
crash in the test can raise a fund's terrible day and so break the limit without a trade.

On a disguised store the reply to an agent leaves out each fund's kind and floor, which would hint at what it is. The owner's record has them.
Maximum risk is not measured on five-minute bars yet.

## Five-minute strategies

A strategy of the `intraday` store goes through the same six gates, in the same order, with the same
records and release rules. The reasons for each choice are in
[intraday-design.md](intraday-design.md), "Decided in slice 4". What differs:

- **A session is the unit.** Every return, count of days, resampling block and t-statistic is of whole
  sessions. The report's `bars` are sessions there, and it says so. Blocks are at least ten sessions,
  and at least as long as the average holding period.
- **The benchmark** is the cost-free mix that holds the same funds at the same times of day, in the
  strategy's own average sizes (`engine/sim/time_of_day.py`). The developer's backtest uses the same function.
  The final test uses the average sizes of development. The record keeps them as `sizes_by_time_of_day`.
- **A second comparison, for the owner only**, is [the same holding spread over the whole day](#beside-the-holding-spread-over-the-whole-day).
- **The stress gate** fills every order one five-minute bar late, and two bars late; the check asks for a positive edge at both. Dearer costs
  raise the dearer spread after the open too. The check `short_days` asks for a positive edge with the
  short sessions left out.
- **The audit gate** also works out every signal again on development histories cut inside sessions and
  at their close (`development_signals_unchanged`). A value that changes gives the failure
  category `signal_used_later_data`. The final test does the same on its own sessions.
- **A strategy that declares `FLAT`** is rejected when a session ends with a holding, in gate 1, the audit
  and the final test. In the stress runs such a night is recorded and the run goes on.
- **The final test** ends on `intraday.holdout_last_day`, or on the newest day with five-minute bars.
  Its length is counted from the exchange's calendar, so no price is read before the release.
- **Thresholds** come from the section `intraday` of `config/evaluation.yaml` ([how they were set](#how-the-five-minute-thresholds-were-set)). What it does not hold is
  shared: `bars_per_year`, the audit's tolerance and the tests a signal family gets.
- **Only the claim `return`** is checked, and no maximum risk is measured. A strategy with another claim or a
  declared maximum risk is refused before anything runs.
- **Time and memory.** A made-up market of the track's size has 1,510 development sessions and 19 funds. There gates 1 to 5 of
  one strategy took 308 seconds with four replays at once (`parallel_simulations`, the template's 4) and 361 and 421 seconds with two.
  That was at low priority on a busy machine: 12 processors with a load of 12 to 18. They use 10 to 12 minutes of processor time, nine tenths of
  it in the replays of the stress gate, which run side by side. The engine used 1.1 GB, and the largest process beside it as much.
  It has not been measured on a machine at rest: `python -m tests.study_intraday_checks speed --out DIR`.
- **A busy machine can stop an evaluation.** The sandbox gives a strategy 60 seconds to start with its history, which is fixed in the
  runner, and two minutes by the clock for one decision, of which it may compute for 10 seconds (`limits.decision_seconds` in
  `config/runner.yaml`, see [the simulator](simulator.md#running-a-strategy)). A run that passes either is
  [tried once more, and then the evaluation ends without a verdict](#a-run-stopped-by-the-machine), on both tracks. Six years of five-minute bars for 19 funds are much more to hand over than daily bars. At low
  priority on an overloaded machine, single decisions passed 10 seconds by the clock, and one start for a final test took 69 seconds, a part of it
  under that limit. A final test that ends this way is spent, without a result. Run these evaluations, and above all the final test, when little else runs.

### Beside the holding spread over the whole day

The benchmark above holds the same funds at the same times of day. So a strategy that buys the same amount at the same time every day shows no
edge there, even if that time of day pays. A second comparison shows such an effect. It decides nothing: no gate, verdict, threshold or figure
of a ranking reads it.

It spreads the strategy's average holding evenly, for each fund, and for full and short sessions apart. It has no costs, like the benchmark.

- **Spread over the session.** The average over the session's bars is held in one size from the open to the close. What the
  benchmark carries over night stays as it is.
- **Spread over day and night.** The average over the 24 hours from one open to the next is held in one size through the session and the night.
  This one is there only for a strategy that carries something over night. A weekend counts as one night.

Each has its yearly edge, 90% range and t-statistic, from the same blocks of sessions as the edge of the checks. The difference between the two
edges is what the choice of the time of day brought. The final test uses the sizes of development.

A made-up example: a strategy holds half the account in a fund from 10:00 to 11:00 every day, and that hour gains 0.1% on average. Its edge
in the checks is about zero. Spread over the session it would hold 0.5 x 12 / 78 of the account, so it earns 10.7% a year more than that.

Such a gain is not yet an edge. One hour of the day can also have paid by chance, and nothing here asks how many hours were tried.

The figures are in the evaluation's record as `whole_day`, beside the report and not in it. The owner sees them in the printed report,
on the hand-off page, in `research strategies rank --store intraday` and on [the paper page](paper-trading.md#five-minute-strategies).
A record from before 30 December 2026 lacks them. The hand-off page and the list then say so, and the paper page works out its part from
the sizes in the record. No agent sees any of it.

### How the five-minute thresholds were set

Everything here was measured on 30 December 2026 on made-up markets, never on a real strategy. A five-minute market has 1,510
development sessions and a final test of 999. A daily one has 2,016 and 504. A worthless strategy is the best of 1 to 300 tries of one
kind: one fund at fixed times, a pair, sizes by a volatility forecast, or positions held overnight and longer. A real one has a planted effect of a known size. The code is `tests/study_intraday_checks.py`. In brackets are 95% margins of
error. Strategies of one market share its luck, so the margins of the real ones are somewhat too narrow. "Gets through" means that
no gate finds a fault or a weakness.

**Only one setting differs from the daily track: `evidence.threshold` is 0.25 and not 0.20.** The final test is long on this
track compared with its development years. So a resampled test clears the bar more easily, and 0.20 stops less than it does on daily bars.

How often a worthless strategy gets through, with its best try chosen on the development sessions alone:

| | Five-minute, 0.25 | Five-minute, with the daily 0.20 | Daily |
|---|---|---|---|
| Gates 1 to 5 | 2 of 600, 0.3% (0.1% to 1.2%) | 17 of 600, 2.8% (1.8% to 4.5%) | 0 of 240 (0.0% to 1.6%) |
| Gates 1 to 5 and then the final test's bar | 0 of 600 (0.0% to 0.6%) | 0 of 600 (0.0% to 0.6%) | 0 of 240 (0.0% to 1.6%) |

The 17 were ten that hold overnight and seven that size by a volatility forecast. No strategy with fixed times or a pair got through.
Whether or not they passed the gates, 20 of 600 cleared the final bar, 3.3% (2.2% to 5.1%). On daily bars it was 19 of 240, 7.9% (5.1% to 12.0%).

How often a real strategy gets through gates 1 to 5. The size is the yearly edge after costs over its yearly spread.
The five-minute ones are of the four kinds above, on 24 markets. The daily ones are all of one kind, also on 24:

| Real size | Five-minute, 0.25 | Five-minute, with the daily 0.20 | Daily |
|---|---|---|---|
| 0.5 to 1 | 5 of 48, 10% (5% to 22%) | 18 of 48, 38% (25% to 52%) | 0 of 24 (0% to 14%) |
| 1 to 1.5 | 25 of 48, 52% (38% to 66%) | 41 of 48, 85% (73% to 93%) | 15 of 48, 31% (20% to 45%) |
| 1.5 to 2 | 24 of 26, 92% (76% to 98%) | 26 of 26 (87% to 100%) | not measured |
| 2 and more | 58 of 86, 67% (57% to 76%) | 58 of 86, 67% (57% to 76%) | 48 of 48 (93% to 100%) |

The 28 strong ones that did not are all pairs. Their edge is steady but small for each trade, and it is gone at twice the costs. That is what
the stress gate is for. Most of those that got through also cleared the final bar: 22 of 25 in the second row, and all in the last two.

So 0.25 keeps worthless strategies out about as well as the daily track does, and lets at least as many modest real ones through.
The price is plain: with 0.20 more modest real strategies would pass, and about one worthless strategy in thirty-five.
A stricter `screen.min_t` does less: with 2.5 and 0.20, 15 of 600 worthless ones still get through.

## The shared function: `engine.gates.outlook`

Gates 4 and 5 see only the development run, its fair benchmark, the earlier holdout runs on
the strategy's signal families and the holdout's length. Their numbers are worked out in
`engine/gates/outlook.py`, which the gates call and the developer's backtest calls too (its
`outlook`, see `docs/simulator.md`), so what the developer is shown and what the evaluator
judges by cannot drift apart:

- `development_edge(run, inputs, *, starting_cash, settings, mix=None)`: the average weights, holding
  period, block length and edge the audit gate records and every later gate uses. Only the
  developer's walk-forward view gives `mix`, held block by block.
- `screen(edge, settings)`: gate 4's `t`, `level` and whether it passes.
- `holdout_bar(prior_holdout_runs, settings, discount=0)`: the holdout bar and k, used by gates 5 and 6.
- `family_tests(prior_holdout_runs, settings)`: the family's tests `used`, the `limit` and
  how many are `left`, used by gate 6.
- `evidence(edge, run, holdout_bars, prior_holdout_runs, settings)`: gate 5's two checks with
  their numbers. With `quick_search=True` (the backtest only, never the gate) the length that
  would be enough is searched with at most 500 resamples to within 5%, which is several times
  faster; every other number is the same.
- `expected_result(screen, evidence, tests)`: rejected at the screen, insufficient
  evidence, no tests left, or on to the holdout, judged by gates 4 and 5 and the family's
  tests alone. Only the developer's outlook uses it, in words of its own (`SAID` in `engine/tools/outlook.py`): the first
  three are weaknesses and keep nothing out.
- `outlook(run, inputs, *, starting_cash, prior_holdout_runs, holdout_bars, settings)`:
  all of it as plain data.

On the wiring side, `trials_behind` still combines the run's trials with `signal_trials`
through `combined_trials`, for the report and the trace; nothing decides on it.
`tests/test_evaluator_outlook.py` pins five full `evaluate` reports; they must come out the
same. Only buy-and-hold statistics were updated for dividend reinvestment. The reports were
computed again when the screen replaced the trial adjustment, after a check
that every other number matched the reports pinned before.

## Verdicts and the report

- `rejected`: a fault, with `failure = {"gate": name, "checks": [the checks that found one]}`.
- `holdout_not_released`: no fault, and the final test was not run. `Evaluation.weaknesses` lists what was found, if anything.
- `tested`: the [final test](#the-final-test-is-evidence) was read to its end without a fault, whatever its figures.
- `not_finished`: [the machine stopped](#a-run-stopped-by-the-machine) the final test after its release.
- `error`: something else ended the evaluation after the release.

Records from before 29 December 2026 can also say `passed`, and those from before 30 December `insufficient_evidence`.

`Evaluation.as_dict()` is plain data (dicts, lists, numbers, strings, booleans, None):
the verdict, the failure, every gate with its checks and numbers, the thresholds in force, whether the
holdout was released and what `stopped` the final test, if anything did. The weaknesses are beside it, in
`Evaluation.weaknesses` and in the `weaknesses` of the ledger's record. `render` prints the report as text. It takes the label of
each gate and check from `labels` in `engine/gates/tested.py`, as the hand-off page does.

## Agreement with the architecture's rough guide

The architecture said that, at a 70% threshold, an edge
whose yearly mean is 2.5 times its yearly volatility is confirmed by two years, and one
whose mean equals its volatility needs about thirteen. `rough_guide_check()` in
`engine.gates.calibration` applies the evidence check to 50 years of independent normal
daily edges rescaled to exactly those ratios, at the guide's own threshold of 70% whatever
`evidence.threshold` is set to. With the default settings otherwise and a block of
10, over data seeds 0 to 4, it gives a share of 0.67 to 0.71 at two years for a ratio of
2.5 (2.0 to 2.2 years to reach 70%), and 11.5 to 13.8 years needed for a ratio of 1. The
spread comes from the sample autocorrelations of each 50-year draw, which the block
estimate picks up. The normal approximation gives the same:
half of an edge ratio of 2.5 over two years has an expected t of 1.77, and
P(Z > 1.28 − 1.77) = 0.69; half of a ratio of 1 needs 0.5 √T − 1.28 = 0.52, or T = 13.0.

A consequence, at that 70% threshold: with eight years of development data and a two-year
holdout, the evidence check needs a development t-statistic of roughly
`(1.28 + 0.52) × 2 × √(8 / 2) ≈ 7.2`. At the template's floor of 20% the share's z-value
is −0.84 in place of 0.52, so the need falls to about `(1.28 − 0.84) × 2 × √(8 / 2) ≈ 1.8`
and the screen's level of 2 is the binding constraint on development data; with a holdout
longer than the development period, the need falls further.

## Calibration

`engine.gates.calibration` holds the calibration set. Calibration strategies are trusted
code: each computes target weights for every bar with numpy, and `TargetSource` replays
them, sending a target when it changes or when the holdings do not match it (so a missed
order is placed again at the next close).

- **Made-up market** (`engine.gates.market.synthetic_market`). Four funds on one market
  factor with GARCH(1,1) volatility and Student-t shocks, their own GARCH noise, an
  overnight and an intraday part to each day's move, quarterly or monthly dividends, a
  2-for-1 split, persistent volume, and a reference series REF (not tradeable) that
  follows a standardised AR(1) process p. A planted relationship
  (`Planted(fund, strength, persistence)`) makes p at one close predict the fund's next
  open-to-close return with the chosen correlation.
- **Random strategies** (`random_strategy`). Six rule families: timing on a random noise
  series, momentum, short-term reversal, moving-average crossover, rotation between two
  funds, and timing on the reference series. Each random strategy is the best of m
  random variants of one family by development edge t-statistic, with m drawn
  log-uniformly from 1 to 300 and recorded as its trial count, which the gates report and
  do not use. Weights are at most 0.8,
  so a 20% step up stays within the account.
- **Planted flaws** (`planted_flaws`), built on any inputs, all in the calmest fund of
  the development period unless a fund is named:
  - `lookahead`: a forecast built with knowledge of the next five bars' returns inside
    the development period, noise after it. Looks excellent in development; seen in the
    holdout.
  - `exact_parameter`: a parameter that acts like a random seed, which at its declared
    value gives that forecast in development and elsewhere gives noise. Caught by the
    nearby-parameter stress.
  - `short_lived`: a forecast of the next bar's open-to-close move only, in both periods.
    Caught by the late-fill stress.
  The calmest fund is used because there trading costs are large next to the noise, so a
  strategy with nothing to go on shows a clearly negative edge after costs. In a volatile
  fund the holdout catches the look-ahead flaw only as often as its bar allows: see the
  measurements below.
- **Known-good strategy** (`known_good`): on a made-up market with a planted relationship
  of strength 0.45 and persistence 0.8, hold the planted fund at weight 0.8 while the
  three-bar mean of REF is above its 250-bar mean.
- **`run_calibration(inputs, development_cap, ...)`** runs n random strategies (default
  200), the three flaws and the known-good strategy through `evaluate`, in parallel. It
  reports how often a strategy without an edge has **no weakness**, and **how high such strategies rank**: the figure that
  [`research strategies rank`](ranking-strategies.md) would order them by, from development alone, beside those of the
  known-good strategy and the flaws. It also counts the random strategies by the first gate that found something against
  them (`stopped_at`; nothing stops there), and how many had nothing against them up to each gate (`passed_gate`), as
  earlier calibrations did. For the holdout it counts the results that clear the bar (`clears_bar`). `research
  calibrate-evaluator` prints all this, the rates below and the known-good result.
  It takes any inputs. The known-good strategy runs on its own planted market. With
  `holdout_diagnostic=True` each random strategy that passes the audit is also run on the
  holdout to measure the holdout bar on its own. Leave that off on real data: it spends
  the real holdout. Even without it, any calibration strategy without a weakness is
  run on the holdout.
- **`synthetic_calibration(n=200, seed=0)`** is the default: ten years of a made-up
  market with no planted edge, the last two as holdout.
- **`false_pass_report(result)`** gives the measured rates next to their targets with
  Wilson 95% intervals.

### Target false-pass rates

For strategies with no edge:

| Rate | Target (at most) | Where it comes from |
|---|---|---|
| No weakness in gates 1 to 5 (`reach_holdout`) | none | the screen and the evidence check have no bound of their own |
| Clearing the holdout's bar | 10% | the holdout bar on a family's first test, `alpha_holdout` |
| A family clearing the bar of some test, over its tests | 18.3% (reported, not measured) | Σ alpha_holdout / k, k = 1 to `max_tests_per_family` (the union bound) |
| Any single variant's t-statistic above z(0.95) | 5% | the t-statistic's own calibration, before selection |
| Screen applied to every random strategy's chosen variant | none | reported |
| Holdout t-statistic above z(0.90), for every random strategy | 10% | the holdout bar |

Each target is an upper bound. A measured rate is consistent with it when the lower end
of its 95% interval is at or below the target. The report also gives the screen's pass
rate among the strategies that reached it, without a target.

### Measured on 2026-12-21, under the trial adjustment

These measurements were made before the screen replaced the trial adjustment, with an
evidence threshold of 0.70; they describe those gates. `synthetic_calibration(n=200, seed=0)`
with the settings of that time: the made-up market of
seed 0 with no planted edge, 2,520 bars, development cap at bar 2,016, holdout 504 bars,
starting cash 100,000, the constraints template (20 orders a week), costs of 2 bps spread
and 1 bp slippage. It took 8.3 minutes on 12 processes.

| Random strategies (n = 200) | Share |
|---|---|
| Stopped at account fit | 0% |
| Stopped at audit | 0% |
| Stopped at stress | 43.5% |
| Stopped at trial adjustment | 56.5% |
| Stopped at evidence check | 0% |
| Stopped at holdout | 0% |
| Passed | 0% |
| Verdict rejected | 100% |

Failed stress checks (a strategy can fail several): nearby parameters 66, late fills 65,
costs 50, missed orders 41, benchmarks 34. Mean trials behind a random strategy: 66.5.
The highest development t-statistic of any random strategy was 3.02.

| Rate | Measured | 95% interval | Target (at most) |
|---|---|---|---|
| Reaching the holdout | 0 of 200 | 0 to 1.9% | 5% |
| Passing overall | 0 of 200 | 0 to 1.9% | 0.5% |
| Single variant t above z(0.95) | 325 of 13,309 (2.4%) | 2.2% to 2.7% | 5% |
| Trial adjustment applied to every random strategy | 0 of 200 | 0 to 1.9% | 5% |
| Trial adjustment passed, given reached | 0 of 113 | 0 to 3.3% | none |
| Holdout t above z(0.90), all random strategies | 10 of 200 (5.0%) | 2.7% to 9.0% | 10% |

With 200 strategies the measurement cannot tell 0 from the 0.5% overall target: the
upper end of the interval is 1.9%. It does show that nothing comes close to the holdout:
the evidence check needs a development t near 7, and the best random strategy had 3.0.

The variants' t-statistics have mean −0.52 (costs make random trading lose against the
fixed mix) and standard deviation 1.01, close to the 1 a calibrated standard error should
give. All three planted flaws were caught at the gate meant to catch them (look-ahead at
the holdout, exact parameter at nearby parameters, short-lived at late fills), and the
known-good strategy passed every gate (development t 8.8, evidence share 0.83).

Robustness checks, with the default settings:

- `synthetic_calibration(n=200, seed=1)`: 41.5% stopped at stress, 58% at the trial
  adjustment, 0.5% (one strategy) at the evidence check with a share of 0.32, none passed.
  Single variants above z(0.95): 112 of 10,884 (1.0%; mean −0.42, standard deviation 0.97).
  Trial adjustment applied to every random strategy: 2 of 200 (1.0%). Holdout bar on all:
  12 of 200 (6.0%). Flaws caught where expected and the known-good strategy passed. 9.0
  minutes.
- Planted flaws in the calmest fund, made-up markets of seeds 0 to 23: each of the three
  caught where expected on all 24 (look-ahead holdout t-statistics from −5.1 to 0.16).
- The same flaws in the equity fund EQ instead, seeds 0 to 35: look-ahead caught at the
  holdout on 35 of 36 (holdout t-statistics from −2.4 to 1.60; the one miss was 1.60
  against the bar of 1.28), exact parameter on 36 of 36, short-lived on 34 of 36. The two
  short-lived misses kept a positive edge with late fills by chance and then passed the
  holdout, where their one-day forecast is real. The look-ahead miss is the holdout's 10%
  bar at work: a strategy whose development edge is a leak reaches the holdout with a large
  edge and then has only that bar between it and a pass.
- Known-good strategy on its planted markets of seeds 0 to 23: passed on 23 of 24; the
  other had an evidence share of 0.685 and was parked as insufficient evidence.
