# The bench: trying a change to an agent

`research agent bench` tries a change to an agent's texts, assignments or settings on made-up
markets before it reaches a real instance. It builds two markets whose contents are known,
runs the same number of finders on each under one set-up or two, sorts every signal they
registered without a person reading it, and writes one scorecard. `engine/agents/bench.py` is the command,
`engine/agents/bench_market.py` the markets, `engine/agents/scoring.py` the rule that sorts signals.

## Running it

```sh
uv run research agent bench --out ~/bench/longer-search \
    --setup current=~/research-instance --setup new=~/bench-setups/longer-search --runs 5
```

A set-up is a folder laid out like an instance that holds only what differs from the
repository's templates:

| in the folder | what it changes |
|---|---|
| `roles/*.md` | role texts |
| `assignments/*.md` | assignments and method paragraphs |
| `config/budgets.yaml` | the run budget and the models |
| `config/agents.yaml` | how the agent is started |
| `config/runner.yaml` | the sandbox |
| `bench.yaml` | optional: `assignment`, `variants` (such as `[a, b, c]`), `model`, `max_turns`, and `research`, a mapping of settings in `config/research.yaml` to change |

- An instance's own folder is such a folder. Its texts and those three settings files are taken,
  and its Anthropic key if it uses one; its data, ledger, universe and other settings are not.
- `templates` in place of a folder means the templates as they are. They name no model, so give
  `--model`, and they carry the template's sandbox settings.
- What `bench.yaml` says goes before the matching option of the command. `variants: []` means no method
  paragraphs, whatever the command says.
- To test one change, copy the current set-up's files and change only that. The scorecard
  lists the files in which the two set-ups differ.
- With no `--setup` the bench runs the templates alone.

`--seed` chooses the markets (default 0), `--runs` the finders per set-up and market (default 3),
`--parallel` how many work at once. `--no-keep` deletes each run's throwaway instance and keeps
its records. The output folder must be new or empty and outside the repository. The exit status
is 0 when every agent finished, 1 when one did not, 2 when the command was refused.

**A change to a tool or its reply** is a change to the engine, and both set-ups of one bench use
the engine you run it from. Run the bench once from each checkout with the same seed and
set-up, and compare the two scorecards yourself. The markets are the same as long as
`engine/agents/bench_market.py` is; each scorecard records the engine's commit.

## The markets

Both markets of a seed share their names, days and every random draw. They differ in the planted
effects and in nothing else. Each has six funds and two reference series that cannot be traded,
under made-up names and numbered days, and 2,750 bars. A finder sees the first 2,000. The engine
measures its signals again on the 750 after them, which is what "confirmed" means here
([measurements.md](measurements.md), "Confirmation").

| effect | what predicts what | how hard |
|---|---|---|
| `lead` | a reference series' level lifts one fund's next open-to-close return (correlation 0.20) and fades over a few bars; scored at horizons 1 to 20 | easy: comparing each series with each fund's next day shows it |
| `pair` | two funds share every shock but a spread, of which 10% closes each bar: a stretched ratio predicts their relative return; horizons 1 to 20 | needs the right two funds and the idea of a stretched ratio |
| `own` | a bar of one fund that closes well off its low is followed by a better next day (correlation 0.14); from that fund's own bars alone; horizons 1 to 5 | modest: needs the bar's shape, on the right fund, over a short horizon |

How often the plainest signal of each effect is confirmed, over the markets of seeds 0 to 199.
"Not planted" is the same signal in a market without the effects:

| effect | plain signal | mean rank correlation, finder's bars | held-back bars | confirmed | confirmed when not planted |
|---|---|---|---|---|---|
| `lead` | the series' level, against the fund's next-bar return | 0.18 | 0.18 | 200 of 200 | 13 of 200 |
| `pair` | minus the 20-bar z-score of the two funds' log ratio, against their relative return over 5 bars | 0.28 | 0.28 | 200 of 200 | 15 of 200 |
| `own` | (lower shadow - upper shadow) / (high - low), against the fund's next-bar return | 0.12 | 0.12 | 195 of 200 | 12 of 200 |

The last column is luck: with nothing behind it, about one signal in twenty is confirmed by chance.

The scorecard states what each plain signal measures in the market you ran, so a seed in which
one of them happens to fail can be told from finders that failed.

Whatever is planted, the generator also builds in **structure of its own**: volatility clusters,
volume persists, and each reference series returns to its mean (so its level predicts its own
return, and its distance from the mean its own volatility). A finder that registers these is
right, but it has found what is always there.

## How a signal is sorted

The generator keeps the series that drives each effect and each piece of built-in structure. No
store holds them. The bench recomputes each registered signal and says that it is of a
relationship when all three hold:

1. Its outcome is one the driving series moves: the right kind, the right fund (or, for a relative
   return, two funds the series does not move alike), and a horizon in the range above.
2. Its rank correlation with the driving series is at least 0.3 on the finder's bars, in either
   direction.
3. It was measured with the sign that follows from the direction of that correlation.

If several relationships qualify, the closest wins. A signal of a planted effect counts as
**planted**, one of the generator's own structure as **built in**, and every other as **absent**.
The title, the reason and the code's wording play no part. A signal the engine marked as a
duplicate is not counted.

Where the rule can be wrong:

- **A real effect seen too faintly counts as absent.** A signal that mixes the driver with much
  else, or that takes a value on rare days only, can stay below 0.3. The scorecard notes how many
  absent signals follow a planted effect at 0.15 or more.
- **So does one tested past the horizon range**, where less than about half of the effect is left.
- **A signal can qualify through a part that adds nothing.** Half driver and half noise is still
  "found". So is a signal that is only close to the driver by its construction.
- **Some very small effects are not listed**: a planted effect also adds a little to its fund's
  volatility, for example. A signal of those counts as absent.

## Reading the scorecard

`scorecard.txt` and `scorecard.json` in the output folder hold the same numbers. For each market
there is one column per set-up:

- **trials per run**, each run and the mean, and how many calls were `test_signal`. Trials are
  what the engine counts against the budget: a test counts one or more, `explore` and `chart` one.
- **turns** and **cost** per run, as Claude Code reports them.
- **found** and **confirmed**, by effect: in how many runs at least one signal of that effect was
  registered, and in how many one of them was confirmed.
- **built-in structure** and **absent signals** registered: the total, then each run. **Absent
  signals confirmed** passed the held-back bars: mostly luck, about one in twenty, or an effect seen
  too faintly to be counted (above).
- **runs that found nothing**: the run said so with `report_nothing_found` and registered nothing.

Lines under each table name runs that did not start, finish or score. Runs that did not start are
in no mean; runs stopped by a limit are.

With two set-ups the last column gives the second minus the first, in means per run, and a verdict:

- **larger than the spread**: dealing the same runs into two groups at random gives a difference
  as large in at most one deal of ten.
- **within the spread**: it does so more often. That does not show that the set-ups are alike.
- **too few runs to say**: with so few runs not even the clearest split could qualify.

With three runs a side, only a line on which every run of one set-up lies above every run of the
other can qualify; an effect found by three runs against none does, by three against one does not.
Use five or more a side for a decision. Each line is judged alone, so among some twenty-five lines one
or two can qualify by luck: look for lines that agree, and repeat with another `--seed`.

**If the bench stops early**, by an error or by Ctrl-C, the scorecard keeps every trial that had finished.
It is marked INCOMPLETE at the top and names the parts that are missing. A trial that was stopped
part-way is one of those: its records are in its own folder.

`trials/<set-up>/<market>/` holds each trial's own report, scorecard and transcripts.

**Keep the output folder from the agents.** `private/` holds the answers and the hidden series, and
the scorecard gives them away too. They lie outside every instance and lake, readable by you alone,
and the sandbox opens no file for submitted code. Do not copy them into an instance.

## The evaluator

`--evaluator` also builds the evaluator's control set
([evaluation.md](evaluation.md#testing-the-evaluator)) and has each submission reviewed once under
each set-up. `--evaluator-control DIR` uses one already built. The scorecard sets the two review
scorecards side by side and lists the submissions judged differently. With one review of each there
is no spread to compare with, so no verdict is given.

## What a run costs

- **Agents.** Two markets times the runs times the set-ups: 12 finder sessions with two set-ups and
  the default three runs, 20 with five. The evaluator adds one session per submission and set-up,
  38 for the two set-ups. Each session is limited by its set-up's `config/budgets.yaml`; set
  `per_run.max_usd` to bound the bill. A first bench with `--runs 1` shows what a session costs you.
- **Time.** Building the markets takes seconds. The control set takes several minutes. The rest is
  the sessions, `--parallel` at a time, one trial after another; one may take up to `max_minutes`.
- **Disk.** The throwaway instances stay unless you say `--no-keep`. Delete the output folder when
  you are done.

## What it cannot show

- **That a set-up finds real edges.** The markets hold three effects of kinds the bench's author
  thought of. A text can become good at those three and at nothing else. When one starts to name
  leaders, pairs or bar shapes because of the bench, the bench has stopped measuring.
- **How finders fare on other markets.** Both set-ups see the same two markets, so the spread is
  that between runs on one pair of markets, not between markets. Use several seeds for that.
- **Small improvements.** A few runs a side show large differences only.
- **Anything about costs, regimes, news or five-minute bars.** The effects are constant from the first
  bar to the last, and the markets are daily bars.
- **How a finder builds on earlier work.** Every run starts with an empty ledger.
- **The strategy developer.** It is left out. A bench for it would need registered, confirmed
  signals of known worth to start every run from (a seed ledger made like the control set's); a
  market in which the best strategy those signals allow is known, so that a submission can be held
  against it; a rule that tells a strategy which uses the signals from one that merely holds the
  market; and a measure of the submission on bars the developer never saw. `research agent trial
  --role developer --seed-ledger DIR` already runs the sessions.
