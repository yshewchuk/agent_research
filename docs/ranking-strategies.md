# Which strategies deserve most from here

`research strategies rank` lists the strategies of an instance by what is expected of them from here. It helps the owner choose
which one gets a final test, and which has earned more trust on paper. It is for the owner only. No agent tool shows it, no gate
reads it, and it decides nothing. By a setting that is off, developers see [the figure of a strategy](#the-figure-that-developers-see), worked
out from what they may know, and never its place.

    research strategies rank                    # the real store
    research strategies rank --store intraday   # the five-minute track
    research strategies rank --cards-only       # run nothing: near-copies and worst days are then not known
    research strategies rank --check FOLDER     # does the order hold up where the truth is known? (below)

Every strategy without a [fault](evaluation.md#faults-and-weaknesses) is listed, in one list for each job it claims. Those with a fault, and
those without an evaluation, are counted. The **weaknesses** that the evaluator found stand beside each strategy in a few words. Those that
say something of its result (dearer costs, late fills, nearby settings) count in its figure through the weakest result, below. Unseen years
too short to show its edge, or a family without a final test left, take nothing off.

The near-copies and the worst days take a run of every strategy listed, so a first list can take long: most of that is the strategies' own
code, one decision a day. `--parallel N` (default 3) runs that many side by side. What each held and its worst day are then kept in the
instance's `cache/strategy_holdings/` (`engine/ranking/kept_runs.py`), and the next list runs only what is new. A kept run is used again only
for the same strategy, signals, cap, data, costs, account rules, sandbox and engine code: after a change of any of them the strategy is run
anew. The list is the same either way.

## The expected result

    expected = (w x development sum - picked + unseen sum + support) / (w x development years + unseen years + caution)

A *sum* is a yearly result times its years. The formula is the one behind the expected strength of [a signal](ranking.md), with a
strategy's own measures. Under each figure stand its parts, which add up to it.

| Part | What it is |
|---|---|
| **development** | the weakest of four results after costs: as built, at the dearer costs the evaluator judges by (twice the normal ones), filled one bar late, and the median of its nearby settings. The same for every strategy. A year counts `w` |
| **picked** | taken off, because the best of many tries looks good by luck. It is a share of what the best of so many lucky tries would show. The tries are those of the developer's session and those behind its signals |
| **its signals** | the start a strategy has before its own years count. It is expected to reach a share of what its signals could earn together: the root of the sum of their squared [expected strengths](ranking.md). So strong signals start it higher, two independent ones higher than one, and near-copies count as one |
| **final test, paper** | every unseen year at full weight, as one running total. The final test counts only where its release is recorded |

**The weakest result.** A strategy whose edge hangs on cheap fills, on speed or on one exact setting shows it in one of the four, and that one
counts. The median stands for the settings of the evaluator's nearby-parameters check, so one odd neighbour decides nothing. A setting whose
run broke off counts as the lowest among them. For lower risk each of the four is the return and the worth of the swings together. For
return the swings are recorded as built only.

**Beside the holding spread over the whole day.** A five-minute strategy has one more line: what it earned in development beyond
[its average holding spread over the whole day](evaluation.md#beside-the-holding-spread-over-the-whole-day). It is no part of the figure or
the order.

**Older evaluations.** Until 30 December 2026 an evaluation stopped at the first check that failed. The ranking then uses what is there: the
weakest of the results on record. The list names what is missing, and the command that adds it:
`research evaluate --strategy ID --no-holdout`. A new evaluation ends a paper account that follows the strategy, which then
[starts again](paper-trading.md#following-a-strategy-without-approving-it). A strategy whose evaluation was
[stopped by the machine](evaluation.md#a-run-stopped-by-the-machine) has no place until it is evaluated again. If that happened in its final
test, it is ranked by its development side.

`caution` is the number of years that the start is worth. It keeps a strategy with a short record close to its start. The start knows
nothing of costs: a signal that is real but too dear to trade starts a strategy too high, until its own years pull it down.

A strategy gets nothing for being old or for a good recent stretch, and no rule drops one. One that fades loses its place by itself.

**What is measured** is what the evaluator compares for the job, as a yearly return. Lower risk is the one exception, below:

| Job | Result |
|---|---|
| return | the return over the fixed mix at the strategy's own average holdings |
| lower risk | the yearly log growth over that mix's, mostly near 0. What counts is the worth of its smaller swings |
| steady growth | how much steadier it is than the harder of the two mixes, times its own yearly volatility |
| falling markets | the growth over the fixed mix during the declines, spread over all years. Unseen days count by the declines in them, so a stretch without one says nothing |

For lower risk the list uses yearly log growth (the daily log returns added up, over the years) on development, final test and paper
alike, while the gates judge the difference of the two compounded yearly returns. Compounding would raise a strategy's first days on paper
to a full year and move its place far too much. Where an evaluation lacks one of the two yearly returns, or one of them is
-100%, no growth can be worked out: the strategy is then named with the reason and gets no figure.

**Risk.** For return and lower risk, what the strategy's swings are worth beside the mix's is worked out by the same formula and added.
The price is the evaluator's own: swings at *S* of the mix's are worth a share 1 - S^(1/2) of its yearly return, so return counts twice as
much as risk (`return_weight`). Swings come back year after year and profits much less so, so this part needs less caution
(`risk_caution`). The other two jobs already hold their risk in what they measure. Signals about returns support the return, and
signals about volatility or volume support the risk. Where such a card has no judgment by today's rule, its strength [may read too high](ranking.md#what-is-read). They reach the risk part only,
where the start is worth one year.

Beside the figure stand all four development results, the worst fall, the worst day, and how much the strategy trades. The last three do not
move it. The worst day is that of development and paper, since a final test records none. You can set a limit on three of them in `config/data.yaml`. A strategy beyond a limit is listed apart, and so is one whose
figure is not known. The defaults hold no limit.

**Near-copies** stand together and count once, by their average, with the largest number of tries among them. The development result is
then the average of each copy's weakest one, and the list says so. Near-copies are found as
[`research strategies similar`](evaluation.md#similar-submissions) finds them, by what they hold, inside one job. The same strategy at half
the size holds different weights, so it is not found.

**The share of the money** is what each strategy would get if money were split by expected result inside its job. It only illustrates how
far apart they stand. It knows nothing of how strategies move together, and it is not advice.

## The years of the final test stay unread

The days after a strategy's cap are held back for its final test. The list reads nothing that comes from them until the ledger records the
release of that strategy's own test:

- One function reads a final test (`final_test` in `engine/ranking/strategy_evidence.py`), and it asks the ledger for the release first.
- Older evaluations hold no block of figures: their test is read from its one check, which has the same return over the mix but not the
  swings, so nothing is counted for the risk (about 0.8 points a year, for a mix that earns 8% and swings a fifth larger or smaller than its
  own). For another job than return such a record lacks the figure, and the strategy is named apart with that reason.
- Of an evaluation, only the first five gates and the development figures count. Its verdict does not, since a test decides it. A fault that
  the final test found takes the strategy off the list, once the release is recorded.
- Strategies are run again only on their session's own copy of the data, which ends at the cap. What is kept of a run comes from that copy
  alone, and so does its name.
- A strategy's signals are ranked beside those that were measured on no later day than its cap. Their [new days](ranking.md#new-days) count
  only if `holdout_last_day` in `config/evaluation.yaml` is set and lies before all of them. Without it a coming test would run through
  those days. The list says so. A signal that could not be measured has no new days and is passed over.

Paper days count as they are recorded, against the fixed mix. For steady growth that is one mix and not the harder of two, since a paper
account follows no plain mix. [Paper trading](paper-trading.md) starts them after the sealed years, and leaves out a period that
a later test overlaps.

`tests/test_rank_strategies.py` holds the proof. An evaluation without a release gets sealed results that would change the list: the list
stays the same to the letter, and the test fails if a sealed field is so much as touched. Prices after the cap are changed, and a signal
that was measured on later days is added: again the same. Once the release is recorded, the same results count.

## How far to believe it

Very few strategies ever get a final test, so an instance's own record cannot teach the settings. At first **only the order is to be
trusted**, and the head of the list says so.

The figures may be read as sizes once two things hold:

1. **There is enough to go by.** Each strategy with unseen years is forecast without them. The unseen years must be enough to show, in 8 of
   10 cases, that forecasts are better than nothing, if they are right.
2. **They came out right.** What came, set against what was forecast, has a 90% range that holds 1 and lies above 0.

Strategies that share a signal count as one here, since they rise and fall together. With small expected results this takes many
strategy-years, and the head says how much of it is there.

## Checking the order

`--check FOLDER` reads a finished developer benchmark (`research agent bench --suite developer`). Its strategies were made on made-up markets
and measured on 5,000 later days, so what came later is known. The command ranks them from what their sessions knew, with your settings, and
says for each job:

- how well the order agrees with what came later (rank correlation), and what the best third did over the last third;
- the same for two simple orders: the development result alone, and the evidence check's figure alone;
- whether this list is better than each, worse, or cannot be told from it.

Ranges come from drawing whole markets again, since strategies of one market share its luck. With fewer than 12 strategies on 5 markets it says
nothing of a job. The benchmark holds no final test and no paper account, so the check covers only the development side of the formula.
Nothing in the folder is changed.

**What it said on 120 made-up markets with simulated developers** (`tests/study_rank_strategies.py bench`, two seeds, no model), when it still counted the average of the settings: the list did
not beat the simple orders. Rank correlation with what came later, 90% ranges in brackets:

| | This list | Development alone | Evidence check alone |
|---|---|---|---|
| return, all 84 handed in | 0.80 (0.72 to 0.84) | **0.83** (0.76 to 0.87) | 0.81 (0.74 to 0.84) |
| return, the 35 that passed | 0.41 (0.14 to 0.64) | 0.47 (0.24 to 0.67) | 0.28 (0.00 to 0.53) |
| steady growth, all 24 | 0.58 (0.25 to 0.77) | 0.51 (0.20 to 0.73) | 0.62 (0.34 to 0.82) |
| falling markets, all 16 | 0.73 (0.40 to 0.91) | 0.64 (0.28 to 0.85) | 0.02 (-0.37 to 0.43) |

Over all return strategies the list is worse than the development result alone by 0.03 (0.01 to 0.06). Among those that passed, which is what the
list held then, no difference can be told from luck. The gap comes mostly from the price of the risk, since what came later is the return
alone here: without it the list is about level (0.83). The start from the signals makes no difference for return (0.80 without it). For
steady growth and falling markets the order is lower without it (0.52 and 0.60), on too few strategies to be sure. Effects do not fade in these
markets, development is long and few versions are tried, so the development result is about as good as it can be. The settings were left as
they are: they are not to be fitted to the markets of one benchmark.

**Before and after 30 December 2026** (`tests/study_rank_strategies.py weakest`, no model). Until then the list held only strategies that passed
every check, and its development result was the average of the submitted and the nearby settings. Now it holds every strategy without a
fault, by the weakest result. Simulated developers handed in 127 return strategies on 51 made-up markets. They went through the real
gates 1 to 5 and were then measured on 5,000 later days. 56 were worthless: they earned nothing over their mix there, or less. 90% ranges in brackets:

| | Now: weakest result | Before: average of the settings | Difference |
|---|---|---|---|
| order, all 127 | **0.77** (0.66 to 0.83) | 0.68 (0.53 to 0.77) | +0.09 (0.01 to 0.20) |
| order, the 59 that passed every check | 0.51 (0.33 to 0.66) | 0.52 (0.34 to 0.68) | -0.01 (-0.05 to 0.03) |
| the first ten of each list, a year later on | +9.0 points | +9.0 points | 0.0 (-0.8 to 1.1) |
| worthless ones among those ten | 0 | 0 | 0 |

So the order is not worse, although the list now holds the worthless ones too: 4 of the 59 that passed every check were worthless, and 52 of the
other 68. They stand low: 3 of the 56 are in the upper half of the list, where the average put 6. The gain over the average comes from
strategies that are too dear to trade, which the average could not tell. The 14 with the weakness "dearer costs" lost 2.6 points a year
later on, and the other 113 gained 3.1. The markets have the same limits as above: effects do not fade, and few versions are tried.

For the other jobs nothing can be said yet. 30 more markets gave 12 lower-risk strategies on only 6 markets. All 12 were calmer than their mix later
on, and neither list put them in the order of how much calmer: -0.52 (-0.94 to 0.37) now, -0.49 (-0.87 to 0.46) before. The difference is
-0.03 (-0.25 to -0.01), on too few markets to go by. Steady growth and falling markets were not measured.

## The time shift

    research strategies shift --strategy ID

How much of a strategy's edge is left without the timing of its signals? The strategy is run again and again on the same market, with the same code, settings and costs, and its signals'
values some days late (`engine/tools/time_shift.py`): all of them together and, with two to four signals, each one by itself while the others stay on time. Only
the tie of the late ones to what happened next is gone. The result is a plain figure for each view:

    Without the timing of sig-0001, 80% of the edge is left (90% of the delayed versions lie between 65% and 95%).

Developers asked for this and rebuilt it by hand. They can ask a backtest for it in a session with `backtest_time_shift` ([the simulator](simulator.md#the-time-shift)). The
command gives the owner the same views. **It cannot tell luck from a real edge** ([the figures](#what-it-can-and-cannot-tell)), and neither this list nor a gate reads it. It gives statistics
and no verdict on a signal: what they mean for a strategy is for its reader to work out. Each result of the command is a
line in `time_shifts/` of the ledger, with every delayed version, which no tool for agents reads. It runs on a copy of the data that ends at the strategy's own cap,
so nothing of a final test or of paper is in it.

**How to read it.** What is left with *all signals* late comes from the way the rule holds, mostly from prices that it reads itself. What is left with *one* late says what that
one's timing was worth, in the tested years, to this rule. Where the own result on these days is below zero or less than one standard error above it, no share is given.

| Claim | What the share is of |
|---|---|
| `return` | the yearly return beyond the version's own fixed mix |
| `lower_risk` | by how much its falling days are smaller than its own fixed mix's |

`steady_growth` and `falling_markets` are refused: they rest on a few long stretches and declines, too few to compare delayed versions by. So are
strategies with fewer than 756 measured days or without a signal. With more than four signals they are only late all together.

**What it does not say.** The reply, the option's description and the command's output all say this too:

- It cannot tell a lucky signal from a real one. Signals and rules were chosen on these same years, and one that was lucky in them loses its money when it is late, as a real one does.
  So it says nothing about whether the edge will last.
- The 90% range shows how much the result varies between the delays. It does not say how sure the answer is.
- Of two signals that say much the same, each can look as if the strategy could do without it, because the other steps in, or as if the strategy rested on it, although one would do. To
  learn whether a signal can go, run the strategy without it and compare.

A late signal still steers its part of the rule, only badly, so the share left is not what the strategy would earn if it were built without that signal. And what the code takes from
prices, the calendar or other series by itself does not move.

**Nothing later gets in.** The [shuffle of a single signal](ranking.md) moves values round, so its first days get values from much later. A
rule that acts on such a value would trade on prices still to come: an average over a year holds the days after the one it is used on. Here a value
is only ever used *later* than it was known. The first quarter of the measured days has no value for the most delayed version, so it is left out for
all versions, the strategy's own among them. A test does both on prices without any pattern, with signals of a year's memory and longer: moved
round they earn by looking ahead, moved late they earn nothing.

**The delays.** 20, one drawn from each of 20 equal stretches between 20 days (or the longest horizon of its signals) and a quarter of the days, always the same ones and the same in
every view. On 148 made-up strategies the share left was off by 4 to 6 points from that of every delay there is. That makes 21 simulations with one signal, 61 with two, 81 with three
and 101 with four. In the sandbox one took about 2.3 seconds on 2,500 days, on a busy machine and with a small strategy: for two signals about two and a half minutes one after
another, or 50 seconds with three side by side.

**On five-minute bars** the signals speak late by whole sessions, at the same time of day: what a strategy reads at 10:00 is a value of 10:00 of an earlier session. Moved by bars, the
check would mix what a signal says with the time of day at which it says it. The other rules hold with sessions for days: the delays, the first quarter left out and the
756 that are needed. The mix is the one [by time of day](intraday-simulator.md#comparisons-and-stress).

- **Half days.** Where the earlier session closed at 13:00, the afternoon has the value of the last session before it that was open at that time. So a value is sometimes
  older than the delay, never newer, and never from another time of day. A strategy that decides some bars before the close reads on a half day what the signal said
  at that hour of the clock on a full day.
- **Missing bars.** Every scheduled bar has its place, traded or not. Where the signal gave no value it gives none when it is late, and nothing is put there. So a delayed version has about as many
  gaps as the strategy itself.
- **A late start.** The measured sessions begin with the first one that is measured from its open.
- **The horizon** counts in sessions and is never more than one, so the delays always begin at 20.
- **Rules of the account.** Each version keeps those of the backtest: the limit on orders, the time an order takes to place, and the promise to end each session flat where the strategy makes
  one. A strategy that makes it and sells by a signal can break it when that signal is late. Such versions are left out and counted under `failed`, and with fewer than 15 of the 20 left there is no share.

In the sandbox a simulation took about 5.4 seconds on 1,500 sessions with two decisions each, on a busy machine: about 2 minutes with one signal and 9 with four, one after another.
A quarter of that starts the locked-down process and half goes into asking the strategy at each decision. Both are each version's own, so the versions share nothing.

A small trial (`tests/study_time_shift_sessions.py`, with its plan written before the first run) looked whether it shows the signal that did nothing. 20 made-up markets for each of three pairs: a
signal that says nothing, beside a useful one that has a new value on every bar, or one value for the whole day, or a level that falls over the day.

- **The signal that did nothing had the larger share left in all 60**, 20 of 20 for each pair (so in at least 86% of such cases). On average 96% to 100% of the edge was left without its
  timing, and the useful signal never looked like it. Nothing was chosen on these years, neither signals nor settings, which makes this easier than a real strategy.
- With the useful signals and the idle one all in one strategy, the effects had been set too weak: 13 of 20 strategies had too small a result of their own for a share. In the other 7 it was the
  idle one each time.
- **Late signals cost money.** The plan expected that about nothing is left with all signals late. It was -75% to -95% on average: these strategies trade about 570 times a year whatever their
  signals say, and pay for it. Without costs, tried on one market, the late versions earned nothing and lost nothing. So a share far below zero is what a strategy that trades often gets once its signals
  say nothing. It does not mean that a signal is worth more than all of the edge, or that it should be used the other way round.

### What it can and cannot tell

**It cannot tell luck from a real edge.** Beside a useful signal, one that was only lucky was picked out in 53% of cases, a coin toss. Of strategies on two lucky signals, 66% looked as if they
rested on both, much like the 71% of those on two useful ones. What it does show is a signal that did nothing for the rule in the tested years: that was the one with the
larger share left in 95% of cases.

`tests/study_which_signal.py` holds the plan, written before the first run. 1,500 made-up strategies with two signals, 300 of each kind, with a rule that holds a part for each signal or the
fund only while both say so. To count right and wrong the study needed a yardstick, and read the figures in two ways. **The tool reports neither**:

- *picked*: of the two signals, the one with the larger share left (NAMED in the study);
- *does not stand out*: the strategy's own result does not stand out from the versions with that signal late, so 100% lies inside or below their 90% range (DISPENSABLE in the study).

90% ranges in brackets:

| The two signals | Left, one late / the other late (middle) | By the study's yardstick |
|---|---|---|
| one useful, one that did **nothing** | 2% / 88% | the useless one is picked in **95%** (92% to 97%); only the useful one does not stand out in 4% (2% to 5%) |
| one useful, one that was **lucky** | 43% / 48% | the useless one is picked in **53%** (48% to 57%), a coin toss; only the useful one does not stand out in 13% (10% to 16%) |
| both useful, and different | 47% / 44% | a useful signal does not stand out in 16% (14% to 18%), and in 14% (11% to 16%) of those that truly carry a fifth of the strategy or more; both stand out in 71% (67% to 76%) |
| two near-copies of a useful one | 43% / 50% | neither stands out in 5% (3% to 8%), both do in 71% (67% to 75%) |
| both lucky | 48% / 44% | neither stands out in 3% (2% to 5%), both do in **66%** (62% to 70%) |

- **Signals in a ledger have passed a finder's bar**, so a useless one among them is likely to be of the lucky kind, on which these figures say nothing. How many are of either kind is not known.
- **About one useful signal in six does not stand out.** A large share left is a reason to run the strategy without that signal and compare, not to drop it.
- **Of near-copies mostly both stand out.** That was not expected. With these rules a late copy spoils its own part, whatever the other says. Where either signal is
  enough for the rule, the other does step in, which a test shows. Either way the figures do not tell that one of the two would do.

### Does it add to this list?

No, by the measure fixed before the first run. This was the first question asked of it, with all signals late together and 40 delays, and read as a strength:

    strength = (own result - mean of the delayed versions) / their standard deviation

`tests/study_time_shift.py` holds the plan. 2,400 made-up strategies with known truth, 600 of each kind: with a *real* signal; with a
*lucky* one; and two whose signal says nothing to the rule and whose money comes from a pattern in prices, which is *there* or was *luck*. The order against the
truth, from the best mix of all that this list counts (its figure, the development edge and its t, the tries, the signals' strength), without and with the shift.
Rank correlations, 90% ranges in brackets:

| Strategies | Without | With | Difference | |
|---|---|---|---|---|
| real and lucky | 0.375 | 0.374 | -0.000 (-0.008 to +0.008) | adds nothing measurable |
| all four kinds | 0.445 | 0.448 | +0.002 (-0.002 to +0.006) | adds nothing measurable |
| real, lucky and *there* | 0.378 | 0.385 | +0.007 (-0.001 to +0.016) | adds nothing measurable |
| real, lucky and *luck* | 0.545 | 0.542 | -0.002 (-0.003 to -0.001) | a hair worse |

- **It does not tell real from lucky.** The average strength is 2.9 for real signals and 2.7 for lucky ones, and 85% and 79% of them reach 2. So a strength of 2 is
  no sign that an edge is real. A real one has the higher strength in 55% of pairs (52% to 58%). The t does better, with 62%.
- **It does tell where the money comes from**, which is why it is kept. The moved versions of a rule that goes by its signal keep nothing of its result, those of a rule that goes by prices three quarters of
  it, and their strengths are 2.8 and 0.9 on average. But that is no verdict: among these rules half of those *there* were worth something.
- **14 comparisons were made**, with those inside each kind and with the mean of the moved versions as one more figure. Ten added nothing measurable, two too little to be of use. One added something, inside the
  rules that live by prices *there*: +0.036 (+0.021 to +0.052). For *luck* there are too few cases to say: +0.016 (-0.000 to +0.033). In both a **higher** strength goes with a **worse** truth, the
  opposite of the real ones. The list does not know a strategy's kind, and over all kinds nothing of it is left. So the strength must not move a place in it by itself.
- **It is not a second finding beside what is counted.** Over all kinds it goes with the development t by a rank correlation of 0.72, inside the kinds that go by their signal by 0.58. With the
  shuffle of the signal by itself it goes by 0.21 where the rule follows its signal (0.28 for real ones, 0.10 for lucky ones) and by about nothing over all kinds. Both reward the same luck of the same
  years, so the two are never to be added up.

**On the real simulator** there are too few cases to say. 112 `return` strategies of simulated developers on 43 markets, judged by 5,000 later days, luck
included: 0.715 without the shift and 0.734 with it, +0.019 (-0.020 to +0.068). The list's own figure alone had 0.742. The shift went with the t by 0.85. This
does not confirm the first part and does not contradict it. What the strength of a `lower_risk` strategy adds was not tested at all.

*Looked at after the first reading, and so no part of the plan:* the price rules of this study have a much lower t (1.8) than the others (3.1), so the t told them apart as well as the shift did. Among
pairs with the same t the shift is higher for the real one in 80% (76% to 84%) and 77% (74% to 81%) of cases, and against a lucky one in 48% (45% to 51%). That is what it
is good for: a question about *how* a strategy earns, which the t cannot answer. Once the t is known, a higher strength goes with no better truth inside any kind.

## Strength at registration

With `strength_at_registration` in `config/data.yaml`, the engine keeps what each new signal and strategy is expected to be worth when it is
new. Without those lines nothing below happens. A trial, a benchmark and a made-up market never do it.

    research score-registered            # now, for all that still waits
    research score-registered --again    # also those whose check broke off as often as it is tried

`research agent run` starts that command as a process of its own once its session has closed and has registered something. The session's
result and exit code do not depend on it. `research daily` runs it at its end for what is left, after the copy of the ledger, so a day's last
lines are in the next copy. One line of the daily report says how many were done in the last 24 hours and how many wait.

What waits is every signal and strategy of the real store registered since the day in the setting, without a line of its own yet:

- **A strategy** first goes through gates 1 to 5, as with `research evaluate --no-holdout`. The final test is never opened from here, whatever
  the gates find. One that was evaluated before is not evaluated again, since that would end its paper account. Where no fault was found, a
  [paper account](paper-trading.md#following-a-strategy-without-approving-it) starts, unless there was one before. Then its figure is worked out by the list above, as with
  `--cards-only`: near-copies among the strategies are not looked for.
- **A signal** was measured on its unseen years when it was registered. Its [expected strength](ranking.md) is worked out from the cards alone.

Each gets one line in `strengths/log.jsonl` in the ledger, which is never changed:

| | |
|---|---|
| `strength`, `range_90` | the figure and its range: a yearly return for a strategy (0.01 is one point), t a year for a signal |
| `chance_above_zero` | the chance that goes with that range, if the settings are right. It is not the chance that a signal is real |
| `parts` | what the figure is made of: for a strategy the parts of the formula, for a signal its searched and unseen years |
| `why_none` | why there is no figure: a fault, or a result that cannot be read |
| `registered`, `written` | when it was registered, and when the figure was worked out |
| `engine_commit`, `engine_modified`, `settings` | the engine and the settings of the ranking it was made with |
| `evaluation_id`, `weaknesses`, `paper` | for a strategy: the evaluation behind the figure, what it found, and what became of the paper account |

The lines are for the owner only. No agent tool returns them or says that there are any. Developers do see the verdict and the weaknesses of an
evaluated strategy, as they always have, and now they see them sooner.

**One at a time.** An instance has one such step at work, and a session that closes meanwhile leaves its strategies to it. Before each check
there must be `least_free_gb` of free memory and at most `most_load` for each processor. After `wait_minutes` without that, the rest is left to
the next step. A check that breaks off leaves no evaluation and is tried again by the next step. After `tries` of them the daily report names
the strategy. What the step said is in `reports/strength_at_registration/log.txt`.

**Time.** A daily strategy on a made-up market of 13 years and four funds took two minutes, at low priority on 12 processors with a load of 14,
nearly all of it for the gates. A five-minute strategy takes [five to seven](evaluation.md#five-minute-strategies). The figures themselves took
less than a second beside 300 signals.

## The figure that developers see

With `strength_shown: true` in `config/research.yaml`, or in the sessions that [drew it](simulator.md#features-for-a-share-of-the-sessions), a
developer sees how strong its work looks while it can still make use of it (`engine/tools/how_strong.py`, `engine/ranking/for_developers.py`):

- **In a backtest**, as the last part of the reply, `expected_from_here`:

      {"claim": "return", "unit": "of the account a year beyond its own mix, with what smaller or larger falls are worth",
       "expected": 0.0926, "range_90": [0.0482, 0.1371], "chance_above_zero": 0.99,
       "moves_it_most": "What takes most off it, a year: orders filled one bar late (-2.3%), then the short time it could be measured, 3.0 of 4.0 years (-1.1%)."}

- **In `search_ledger`**, for each strategy that an evaluation has checked without finding a fault: `expected`, `expected_range_90` and
  `chance_above_zero` in the list, and `expected_from_here` in the record of one strategy.

**It is the figure of the list**, by the same formula and settings. A backtest has no evaluation, so it makes the runs that the evaluation will make
(`engine/gates/part_of_stress.py`): the dearer costs and the fills one bar late. The nearby settings are run by the backtest in any case, and only one that ended at the limit of
orders, which the evaluation does not hold it to, is run again. That is two runs more for most strategies, and no trial. `moves_it_most` works the figure out again without each thing that holds it back: the run that is weaker than the strategy as built,
the tries, and that it could not be measured on all years of the session.

**Where it differs from the owner's figure:**

- A backtest counts the tries up to that moment. Later tries of the session count in the evaluation, and a few more change little.
- A signal counts by its card. Its [new days](ranking.md#new-days) are left out, and so is a signal with anything measured after the session's last day. The owner's list
  takes the cards of its own day, a session those that are there when it asks.
- The owner's figure after a final test or days on paper holds those as well. The developer's never does.
- Settings of the evaluator or of the list that were changed in between.

**What it never shows.** Nothing of a final test, of paper trading, of signals' new days or of days after the session's last one. Of an evaluation only what it found on development days is
read, and one that was made without a final test is taken before a later one with it. So a strategy whose test is known has the figure it would have without. `tests/test_how_strong.py` compares
a ledger with and without such records, byte for byte. A search always said in `evaluations` that a strategy was tested, and still does. Nor is there a place, a rank or one of the owner's limits.

**What is kept.** The backtest's part goes into the trial's record and the strategy's, so that it can later be set beside what happened. Other developers do not
see it on a strategy's card: there the figure of its evaluation stands. If the figure cannot be worked out, `unavailable` says why and the backtest is not affected.

**Time.** On a made-up market of 13 years and four funds a backtest took 16 to 20 seconds without it and 19 to 22 with it, 3 of them for the figure. On two years of
five-minute bars it took 6.4 seconds without and 8.0 with it. A search of the ledger takes at most a fifth of a second longer beside 250 signals.

## The settings

They are under `strategy_ranking` in `config/data.yaml`. The defaults come from made-up records (`tests/study_rank_strategies.py defaults`), in
which finders keep the signals that look good, developers try versions of a strategy and hand in the best, and the true result is known. The
records differ in how many signals are real, how strong they are and how much of an effect is left later. The defaults are round numbers
from the middle of a flat stretch, not the best for one kind of record.

719 records of up to 40 strategies in 12 kinds of world, one setting changed at a time. *Order* is the rank correlation with the true result,
equal results sharing one rank.
*Off* is the usual distance from it and *too high* the average one, both in units of how far a strategy's result varies from one year to the next.
*In range* is how often the truth lies in the 90% range.

| | Order | Off | Too high | In range |
|---|---|---|---|---|
| **the defaults** | 0.39 | 0.21 | +0.03 | 95% |
| `development_year` 0.25 / 1 (default 0.5) | 0.39 / 0.38 | 0.21 / 0.23 | -0.03 / +0.09 | 95% / 88% |
| `caution` 5 / 20 (default 10) | 0.38 / 0.41 | 0.23 / 0.21 | +0.09 / -0.03 | 97% / 90% |
| `picked` 0 / 1 (default 0.5) | 0.40 / 0.37 | 0.23 / 0.21 | +0.11 / -0.06 | 94% / 93% |
| `support` 0 / 0.5 (default 0.3) | 0.35 / 0.41 | 0.22 / 0.22 | -0.07 / +0.09 | 92% / 95% |
| the development result alone | 0.34 | | | |
| the signals alone | 0.33 | | | |

- The order hardly depends on the settings. What helps it most is reading the development result and the signals together.
- `picked` does not improve the order. It is there for the size: without it the figures come out too high.
- The range is right on average and not in each kind of world: where the few real signals are strong and nothing fades, the figures are too low and
  the range holds the truth in about 85% of cases. Where half of an effect is lost later, they are too high by up to 0.17.
- `risk_caution` is 1 by judgement. These records hold no risk.
