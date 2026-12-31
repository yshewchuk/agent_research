# Which signals to expect most of

`research signals rank --store S` lists an instance's registered signals by the strength to be expected of them from here on, each
with the chance that its effect is real. `research signals new-days` measures the same signals on days that came after them. Both are
for the owner: no agent tool shows them, and they change no card, confirmation or test. By a setting that is off, developers
can [choose signals by a strength](#choosing-signals-by-strength) worked out in the same way from the cards alone. By another, finders are
told [how many earlier signals like theirs held up](#what-finders-are-told-of-earlier-signals).

`--kind volume` lists one kind alone, each signal at its place among all. The whole list says how many of each kind stand in its top
half, since one kind can fill it.

## What the list asks, and what it does not

It asks whether an effect is there and how strong it is, as evidence. **Strength is in *t* a year**: at +0.50, four more years are expected to
show a t of 1. Figures of different kinds compare as evidence and not as money: +1.00 on volatility need not earn more than +0.20 on returns.

No cost, turnover or possible profit is read, and a signal too weak to trade alone is not marked down for it, since it can still add to
others in a strategy. The list reads evidence about signals only: a backtest, a sweep or a failed strategy says something about a
strategy, and nothing here counts it for or against the signals in it.

## What is read

Two numbers are read from each card: the result on the finder's years and the result on the unseen years, each divided by
its standard error (its *t*). Both measure the same thing:

| Outcome | What is read |
|---|---|
| returns, relative returns, groups | what decides the card's confirmation: the rank correlation, or for a payoff claim the difference of the means |
| volatility, downside volatility, volume | what is left **beyond the outcome's own recent past**, from the judgment in force ([rule 3](measurements.md#confirmation)), of the latest re-check or of registration |

Calm follows calm. A signal that only repeats an outcome's recent past has a very high plain correlation with it, on the finder's
years and on the unseen ones. So what counts here is what the signal says beyond that past. From the judgment are read:

- on the unseen years `result_less_lean` and its range, which decide the status. The `result` beside it is a kinder figure and is not read;
- on the finder's years `finder_result`, the result beyond the baseline. The judgment has no range for it, so its error is that of the card's own measurement.

**A card without such a judgment, or with an unavailable one, may read too high.** It is read by `baseline.partial_rank_correlation` on both
sides. The baseline is one mixture of a few averages, and an average of the past over a length it does not hold still adds a little to it, on the
finder's years and on the unseen ones alike. The list marks these signals and says how many there are. The honesty check cannot see the fault, because both
sides share it. `research recheck-signals --record` gives such a card its judgment. On 720 made-up signals:

| | Without a judgment | With it |
|---|---|---|
| only restate the past (360): held up on the unseen years | 15% (volume 22%) | 4% (volume 5%) |
| lucky (120): held up | 3% | 2% |
| restate the past, finder's t above 1.645 (48): range of the strength above zero, though the true strength is zero | 33% | 4% |
| the same 48: mean chance | 48% | 49% |
| know more than the past, finder's t above 1.645 (127): range above zero | 74% | 47% |

The judgment mends the strengths and costs power. It does not lower the mean chance of signals picked for a high finder's t in this small set, most of which are real.

Returns are read as before. In a store with several kinds their figures still move a little when others are judged, since the kinds lean on each other: beside
90 judged volatility and volume signals the mean chance of 90 returns was 30% instead of 37%, and their mean strength 0.155 instead of 0.175 (true 0.143). On returns
alone it was 32% and 0.152.

Some older cards lack even the kinder figure on a stretch that needs it. They are never read by the plain one. The command works the figure
out from the stored code, on the card's own days, and uses it if the plain result comes out as on the card. With `--cards-only`, or if
that fails, the signal is listed apart as not measured beyond the baseline. A card from before the present baseline is measured
beyond the simpler one of its time.

Two more come from the days themselves: the [shuffle](#the-shuffle) of the finder's years, and what `new-days` has kept.

## The expected strength

A t over *n* years is t / √n a year, and t × √n is what those years add up to. With that:

                 searched year × searched sum − picked + unseen sum
    expected = ------------------------------------------------------
               searched year × searched years + unseen years + caution

| | |
|---|---|
| searched sum | from the finder's own days: a weighted sum of the finder's t and the shuffle, times √years. Without a shuffle the finder's t stands in |
| searched year | how much a year the finder searched counts beside one it never saw: at most as much |
| picked | what is taken off because the signal was chosen out of many, for each kind of outcome |
| unseen sum, unseen years | everything the finder never saw, each year at full weight: the years held back at registration, and the last run of `new-days`. The years kept for strategy tests are not in it |
| caution | years without any strength that every signal starts with, so a young one counts as weak until it has shown more. Each kind has its own |

This is the usual forecast of a strength that is drawn at random and seen through noise, so it comes with a range. The settings start
from beliefs in `config/data.yaml` under `ranking`, each with how unsure it is, and the instance's own unseen years move them. The head
of the list shows where each started and where it stands. The defaults are, rounded, the beliefs under which 65 made-up records are most
probable (found with one caution for all kinds, and kept).

**Each kind finds its own caution**, since kinds can differ several-fold in true strength. Where they do, one caution for all reads the weak kinds
too high and the strong ones too low. The kinds lean on a common level that is found with them, so a kind with few signals stays near it. To
start a kind elsewhere, and keep it from leaning on the others, name it under `caution_by_kind`. The weights are found for each kind as well. The searched year
is shared.

**`picked` is set and not learned.** Within one kind, picked and caution both make a strength smaller, and signals tell little about the first: after 100
signals of a kind 82% of its starting uncertainty was left, against 49% for caution. Learning it changed the error on made-up records by 1% or less in either
direction. An instance can still have it learned, by giving it an uncertainty above 0.

Searched year and caution are tried on a grid. Where the last value tried still counts, the grid reaches further. If it still counts at the furthest value,
the list says that the setting is not known, and prints no range.

Age earns nothing, and neither does a good recent stretch: only the sums count, in whatever order the years came. No rule drops a signal.
One that fades loses its strength as its new years come in.

**To add a piece of evidence** (results at nearby settings, or on related funds): a number in t's of the finder's days on `Pair`, a line in
`PIECES` (`engine/ranking/strength.py`), and a belief about its weight. The weight is then learned like the others.

Other parts of the engine get these figures from `expected_strengths(inst, signal_ids, store)` in `engine/ranking/listing.py`: for each id the
expected strength, its range and the chance. Near-copies share one figure, so do not add them up as if they were two.

### Ideas from the web

A signal whose idea [came from the web](web-access.md#where-an-idea-came-from) is read like one of our own that has no held-back years, as far as its source can have
seen them. The trading days of the held-back stretch on or before the date of the idea count as searched years, with the same share of what the stretch adds up
to. The rest stays unseen. Results on new days follow the same date. A stretch whose days are not on the card counts as seen. `picked` is taken off once, as for every
signal, and the [deduction](web-access.md#the-discount) of the confirmation is in no strength. The list says how many years this moved.

A stretch that the source had seen in part teaches the store nothing. A card has one result for all of it, so some of the luck the source picked is still in the rest.

**Whether this is the right size depends on how good web ideas are, which nobody knows.** From `uv run python -m tests.study_web_strength --records 200 --seed 7`: made-up records
of 60 signals of our own and 30 from the web, with 3 held-back years. Each cell is without the date → with it, in t a year. The 90% ranges are within ±0.012.

| Web ideas | Test seen | Came less expected | Came less what came of ours at the same expected strength |
|---|---|---|---|
| real as often as ours, picked as hard | all | -0.117 → -0.040 | -0.035 → -0.018 |
| | half | -0.065 → -0.032 | -0.017 → -0.011 |
| real as often as ours, picked harder | all | -0.403 → -0.091 | -0.170 → -0.065 |
| | half | -0.226 → -0.085 | -0.111 → -0.066 |
| best of 10 ideas, as in our sessions | all | -0.032 → +0.014 | +0.004 → +0.015 |
| | half | -0.018 → +0.008 | +0.001 → +0.006 |
| best of 93 ideas | all | -0.109 → +0.088 | +0.022 → +0.089 |
| | half | -0.049 → +0.056 | +0.032 → +0.062 |

- Where web ideas are real as often as ours, the date takes away most of what they were read too high, and not all of it. Of the -0.065 for a source that picked harder,
  -0.054 is there even when it had seen none of the test: `picked` is one constant, set for how hard our own sessions pick.
- Where a source that tries more ideas also finds more real ones, its signals did no worse than ours at the same strength even without the date, and with it
  they are read too low.

## Choosing signals by strength

A strategy may read confirmed signals only. With this in `config/research.yaml` it may also read any other whose expected strength is high enough:

    strategy_signals: strength      # confirmed, or no line at all: as before
    least_strength: 0.25            # in t a year; 0.25 when the line is absent

It can also be drawn for [a share of the developer sessions](simulator.md#features-for-a-share-of-the-sessions). What a session draws then takes the place of the
line, so what follows holds for the sessions whose own setting is `strength`, and for no others.

**What the least strength means.** At 0.25 t a year, four more years are expected to show a t of 0.5, and it takes sixteen to expect a t of 1. That is a
weak signal, and one that can still add to others. A higher figure offers fewer signals; 0 offers every one that is expected to go on at all in the
direction its finder found. An unconfirmed signal needs no rule of its own: what it lacked on the unseen years has lowered its strength already.

**What a developer sees.** `search_ledger` gives each signal's `strength` and `strength_range_90` beside its confirmation, which stays as a note.
`order: "strength"` lists the signals alone, the strongest of each kind of outcome first. The role text, the assignment and the tool descriptions tell of
this rule instead of the other (`engine/agents/strength_texts.py`). The chance and the workings of the list are not shown. Finders and evaluators see nothing new.

**How it differs from the list above.** The strengths are read from the cards, as with `--cards-only`: no shuffle, no results on new days, and only those near-copies
that the cards themselves name. So they can differ from the list's figures. In return they need no sandbox or prices and take a fraction of a second for 700 signals.
What the [honesty check](#are-the-figures-honest) says of the list with `--cards-only` holds for them; it is not run at a session's start.

**Nothing later than the session's last day counts.** A card on which anything was measured after that day is left out altogether, so it moves neither its own strength nor
what is learned from the store, and its signal cannot be read, as before. Results on new days, paper accounts, final tests and evaluations are not
on the cards and are never read.

**Frozen.** The strengths are worked out when the session starts and kept in its run record as `signal_rule`. A submitted strategy keeps, in its `spec.json`, the rule and
what each of its signals had: strength, range and confirmation. The evaluation judges by that, whatever the cards or the setting say by then. The owner's
handoff and trace pages of such a strategy show what each signal had and has now. One submitted when strategies could read confirmed signals only is judged by
that, whatever the setting says by then.

**One function decides**, `usable` in `engine/confirmation.py`: for `check_constraints`, the research backtest, `submit_strategy`, the evaluation, an assignment that
names a signal, and the handoff page that offers signals to developers. The five-minute track follows the same setting. There `search_ledger` lists only
what a strategy may read, and `explore` and `chart` read only that.

**Before switching it on**, run `research recheck-signals --record` on the store: a card of volatility or volume without a judgment [may read too high](#what-is-read) and
would be offered for it. An instance with its own copy of the developer's role text may have to take today's wording first; the launcher refuses to start a developer
whose role or method text still tells of confirmed signals only.

## What finders are told of earlier signals

A finder never sees how a signal did on the bars held back, and so cannot tell how far one good test carries. With `held_up_shown: true` in
`config/research.yaml`, or in the sessions that [drew it](simulator.md#features-for-a-share-of-the-sessions), the reply to `test_signal` has `earlier_signals`:

    {"t": 3.4, "held_up": "Of about 80 earlier signals on the return of one fund with a t from 3 to 4 here, about 15% held up later."}

`t` is the test's own result, the one that the claim is judged by, on the finder's bars. Held up means that the 90% range on the bars held back lies wholly on the claimed side.

- **By kind and strength only** (`engine/ranking/for_finders.py`). Never by fund, theme or signal, and never beside another kind: returns hold up less often than volatility and volume, and nobody is
  to be drawn to what is easy. The text says that a low share is normal for returns.
- **In bands** of a t up to 2, 3, 4, 5, 6 and above, joined until each holds at least 30 signals of the kind. They do not overlap. With fewer than 30 counted, the reply says that too few are known.
- **Counted once, as the session starts**, and kept in its run record as `held_up`. What the session registers changes nothing for it.
- **By tens.** The signals of a kind between two of those steps are counted in the order they were registered, ten at a time. Those after the last full ten wait. The share is told in steps of 5%, with
  "5% or fewer" and "95% or more" at the ends. The run record keeps how many of the counted ones held up, for the owner.
- **Near-copies** are the signals that the cards name as duplicates of another, as for the [strength at registration](ranking-strategies.md#strength-at-registration). They count once, by the first of them
  that has a result. Two signals that share most of their luck without being named so count as two here, and as one in [the owner's list](#near-copies). To find those, every signal is run again on
  all days, those held back among them: 25 to 31 seconds for 100 signals on 13 years of four funds, against a twentieth of a second from the cards.
- The signals are those of the same store that were measured by the end of the bars held back, so five-minute signals count by themselves.

**What is promised, and what is not.** A session never learns more during its own time. Two sessions whose notes are set side by side were told the same, or numbers that differ by whole tens of signals. So
registering one signal, a copy or a new one, never shows how it did. What two notes can tell is roughly how ten signals did together, and a session that registered most of a ten could read that as
its own average. A [re-check](measurements.md#re-checking-signals-under-the-rule-in-force) of cards on record, or other bars held back, makes the counts anew, and then the tens may be others.

It counts no trial, and a store that holds nothing back shows nothing. A session [without earlier work](fresh-eyes.md) sees it too.

## The chance that it is real

- **The kind of outcome** gives the start: how often signals of this kind have been real in this instance.
- **The finder's t** was picked for being high, so it is never taken at its word. The model learns from the instance's own
  signals how much a higher one has been worth, and may find that it is worth nothing.
- **The shuffle** looks at the same years as the finder's t in another way. It counts only for what it says beyond it.
- **The unseen t**, new days included, was not picked. It counts by how much likelier it is for a real signal than for a lucky one.

The kinds lean on each other where one has few signals. No single best fit is used: a chance is the average over every
combination on a coarse grid, weighed by how well it explains the instance's signals (`engine/ranking/model.py`). With few
signals that is mostly the starting assumption: about one registered signal in three is real, with a modest effect.

## The shuffle

On the finder's own days the signal's values are moved round in time against the outcomes: by 20 days, 21, 22 and so on, never by
less than the outcome's horizon. That breaks any tie between the two and keeps the memory of both, so the moved results show how
far luck alone gets with such a signal and such outcomes. The *strength* of the shuffle is the signal's own result less the average
of the moved ones, in units of how widely those spread. It uses the statistic of the table above, has the scale of a t, and goes on
rising for a strong signal, where a share of the moves would stop at all of them. Nothing of the unseen years is read.

It mostly says what the finder's t says (their correlation is 0.7 to 0.98 on made-up signals), so the two are not added up as if they were
two findings. In the **expected strength** they share the searched years: each has a weight in one sum. In the **chance** a line through the
instance's own signals gives the strength that a finder's t foretells. What counts is how far a signal lies from that line, in *steps*:
one step is one standard deviation of those distances, taken for returns and for volatility and volume apart, with at least ten signals each.

What a step adds to the log-odds of being real is one number for all kinds. It is learned from the instance's unseen results together
with the rest, starting from `shuffle_adds` and `shuffle_spread` in `config/data.yaml`.

The head of the list says what has been found, with its range, and each signal shows its own shuffle among its reasons.

**An instance learns this slowly.** With 120 made-up signals, where a step was worth about one unit of log-odds, the figure moved from 0 to 0.2 on
average. So the belief decides most of it for a long time, and one that is far too high does harm: with 1.0 set and a shuffle
that says nothing, signals given 91% came true 84% to 87% of the time. With 0.5 it was 87% to 90%.

`--cards-only` has no values to shuffle. It ranks without it and says so.

A finished strategy can be asked a question like it: [how much of its edge is left when its signals are read late](ranking-strategies.md#the-time-shift)? It reads partly the same
thing, so the two are not to be added up as two findings.

## Near-copies

Two signals whose results share most of their luck count as one piece of evidence, by the average of their results. The
list names them. Examples are one formula at 5 and at 10 days, or on two funds that move as one. Copies are joined in chains: if A is
like B and B like C, the three count once.

## What a signal adds

Beside the chance stands what is left of a signal's correlation once the signals ranked above it on the same outcome and
funds are taken out, and for volatility and volume the baseline too. This is shown and not used: it does not move a signal up or down.

## Are the figures honest?

The command checks this each time and prints the check. In every part a signal is judged with its whole session left out,
and near-copies from several sessions with all of these left out.

**The expected strength**, in thirds from the least to the most expected:

1. On the instance's own signals, the unseen yearly result is forecast from the finder's side alone and set against what came.
2. On made-up records laid out like the instance's, the final figure is set against the true strength.

Both are asked of the whole store and of each kind, since one kind that reads too high and one that reads too low make a store that looks
right. In every other made-up record the kinds lie several-fold apart, with a mean true strength of 0.1, 0.3 or 1.5 a year.

The head says not to read the strengths as sizes, of the store or of the kind it names, where

- a third misses by more than chance explains on the instance's own signals (halves for a kind with 12 to 23, nothing below 12), or
- a third of the made-up signals misses by more than 0.1 a year and more than 15%: of all, of this kind, or of made-up kinds about as strong as this one.

**An instance's own signals say little about one kind.** Its settings were found from those same signals, so what is still wrong is what they do not
show. On made-up records no rule told kinds that were off from kinds that were not: one that fired for 28% of the first fired for 25% of the second. Only a
gross error shows there. The made-up kinds carry most of this check.

On 31,680 fresh made-up signals whose kinds lie several-fold apart, in records of 60 to 300 (expected → true, in t a year):

| Mean true strength of the kind | | Lowest third | Middle | Highest | Range held the truth |
|---|---|---|---|---|---|
| 0.1 a year | one caution for all | -0.02 → +0.06 | +0.19 → +0.10 | +0.39 → +0.15 | 96% |
| | each kind its own | +0.05 → +0.06 | +0.13 → +0.10 | +0.28 → +0.14 | 94% |
| 0.3 a year | one caution for all | +0.11 → +0.15 | +0.33 → +0.28 | +0.56 → +0.46 | 91% |
| | each kind its own | +0.12 → +0.17 | +0.27 → +0.28 | +0.49 → +0.45 | 88% |
| 1.5 a year | one caution for all | +0.77 → +0.85 | +1.30 → +1.50 | +1.87 → +2.06 | 84% |
| | each kind its own | +0.74 → +0.83 | +1.36 → +1.51 | +2.03 → +2.07 | 90% |

What is left of the error is mostly in small records. With 60 signals in all, a weak kind reads 0.09 a year too high on average and a strong one 0.18 too low; with
300 it is 0.03 and 0.05. Where few signals are real and all of those weakly, the highest third is told too much: +0.20 → +0.09 with 60 signals, +0.14 →
+0.10 with 300. Where the kinds are alike, a caution for each did no harm: the squared error was 0.076 against 0.079.

**Does it order the signals better than the chance does?** That depends on how far apart they lie. Rank correlation with the truth, on those records and as
many whose kinds are alike:

| | Strength | Chance | Difference |
|---|---|---|---|
| within a kind, records with kinds alike | 0.377 | 0.386 | -0.009 ±0.004 |
| within a kind of 0.1 a year | 0.269 | 0.271 | -0.002 ±0.006 |
| within a kind of 0.3 a year | 0.449 | 0.454 | -0.004 ±0.005 |
| within a kind of 1.5 a year | 0.811 | 0.770 | +0.040 ±0.006 |
| the whole list, kinds alike | 0.405 | 0.440 | -0.035 ±0.006 |
| the whole list, kinds several-fold apart | 0.676 | 0.653 | +0.023 ±0.003 |

So the strength orders better where strengths differ a lot, and the chance where they are all small. What the strength adds in every case is a size with a
range. The shuffle helped its order where it says something (0.387 against 0.352 without it), and cost next to nothing where it does not (0.395 against 0.397).

**The chances:**

1. On the instance's own signals the truth is unknown, so only the forecast from the finder's side is checked: of the signals
   given a 30% chance to hold up on the unseen years, did about 30%?
2. On made-up records laid out like the instance's the truth is known, so the final chance is checked. In half of them the
   shuffle says nothing beyond the finder's t, in the others something, and the check gives the two apart.

Chances are shown only if there are at least 30 signals from 10 sessions with an unseen result, the first
check finds no error beyond chance, and no band in the second is off by more than 10 points. Otherwise they are left out, with
the reason.

**A chance is right on average, not in every case.** Some hundred signals cannot tell weak effects from none. The second
check averages over records with few and many real signals, weak and strong ones. If in truth few of an instance's signals
are real and all of those weakly, the high chances are too high. One such case was tried apart, on made-up prices and with
signals that went through the finder's bar (`research luck-trial --part sets`: a quarter real, every effect 0.3 a year).
There signals given about 67% came true 38% of the time in one sample (90% range 29% to 47%) and 52%
in another (44% to 59%). The printed check gives the two worst corners
their own lines.

The shuffle leaves the chances as honest as they were. On the same made-up records, three draws for each size, "said" and "came true"
without it and with it at the belief of the template:

| Signals | Without the shuffle | With it |
|---|---|---|
| 60 | 13→19, 29→37, 49→55, 69→71, 92→91 | 13→19, 29→37, 49→55, 69→71, 92→91 |
| 120 | 13→19, 29→36, 49→52, 69→69, 92→90 | 13→19, 29→36, 49→53, 69→70, 92→90 |
| 300 | 12→15, 29→35, 50→52, 69→68, 92→90 | 12→14, 29→35, 49→53, 69→69, 92→90 |
| 300, the shuffle says nothing | 12→15, 29→36, 49→52, 69→68, 92→89 | 12→15, 29→36, 49→51, 70→67, 92→88 |
| 300, it says something | 12→14, 29→35, 50→52, 69→68, 92→91 | 12→12, 29→34, 49→54, 69→71, 92→93 |

The starting assumption was itself chosen from about twenty on made-up signals, and then checked on fresh ones. The figures
here are from the fresh ones.

## New days

`research signals new-days` computes every daily signal of the real store again from its stored code and measures it on the
days from its start on. The start is the later of the day it was registered and `new_days_from` in `config/data.yaml`.

- Without that date the command refuses to run. It also refuses a date inside the days held back for final tests: up to the
  cap, up to `holdout_last_day`, and up to the last day of any test on record. It cannot know what else you mean to keep for
  a final test, so set the date to the day you decide to look, never earlier.
- The prices are cut at the start before any outcome is worked out. Earlier prices and volumes reach a signal's own formula and
  the baseline below, nothing else. When something fails, the output does not repeat the code's message, which could quote a price.
- If `holdout_last_day` is empty, a later final test may read the new days as well. That test stays valid for a strategy that
  was fixed before you looked. The ranked list counts new days, so a strategy chosen with its help afterwards has seen them too.
  Set `holdout_last_day` before the first run, and the two can never overlap.

The measurement is the one on the card, with one difference. For a return on one fund the card compares each outcome with
those of the finder's years. Here no earlier outcome may be used, so it is compared with zero.

**Volatility, downside volatility and volume are judged beyond a baseline**, as in the ranking. The card's own baseline cannot be used:
it learns the weights of its averages from all earlier outcomes, those of the held-back days among them. This one gives the
same averages of the recent past equal weights that never change. It reads earlier prices or volumes, and no outcome of an earlier
day. A card that does not say which way its signal goes beyond the baseline is listed as not measured.

It is easier to beat than the card's, so the ranked list marks such signals once they count new days. A copy of it holds up by luck only (2% to 6% of the time on made-up markets, where 5% is expected). But a
signal that is only a better average of the same past still gets something. The card's own baseline, tried as if it were a signal, held
up over a year and a half in 24% of cases for volatility and 97% for volume. So "held up" for these kinds can still mean a better average of the past.

**Read the groups.** They say whether the signals ranked high did better than those ranked low, and which kinds of outcome
held up, with near-copies counted once. A signal that has no rank, for want of a range on its card, is in the groups by kind. Signals move together, so a group's range comes from the days and not from the number
of signals: 600 signals over six weeks are still six weeks. A single signal's row is for the record. After six weeks a real
signal on returns, of the usual strength, is on the side it claimed in about 55% of cases, a lucky one in 50%.

Each time the command runs it keeps one summary row a signal in the ledger (`new_days/`), and no daily values. The ranked list counts
the last of these rows as unseen years. A signal that the last run could not measure, or not for long enough, has none: what an earlier run
said of it does not count any more, since the start may have moved. The groups on this page are ranked without any new day, since a place earned on those days would say
nothing about them. Five-minute signals are not measured.
