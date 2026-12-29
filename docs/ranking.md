# Which signals to expect most of

`research signals rank --store S` lists an instance's registered signals by the strength to be expected of them from here on, each
with the chance that its effect is real. `research signals new-days` measures the same signals on days that came after them. Both are
for the owner: no agent tool shows them, and they change no card, confirmation or test.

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

| Outcome | What is read on both sides |
|---|---|
| returns, relative returns, groups | what decides the card's confirmation: the rank correlation, or for a payoff claim the difference of the means |
| volatility, downside volatility, volume | what is left **beyond the baseline**: `baseline.partial_rank_correlation` and its range |

Calm follows calm. A signal that only repeats an outcome's recent past has a very high plain correlation with it, on the finder's
years and on the unseen ones, and its card is confirmed. The baseline is that recent past, so what counts here is what the signal
says beyond it. For these kinds "held up" can therefore differ from the card's `confirmed`. The card's status stands beside each signal.

**These three kinds may read too high.** The baseline is one mixture of a few averages. An average of the past over a length it does not
hold still adds a little to it, on the finder's years and on the unseen ones alike. On made-up markets, 360 signals that only restated the past
held up beyond the baseline 15% of the time (22% on volume), against 3% for 120 lucky ones. Among the 48 with a finder's t above 1.645 the mean
chance was 48%, and the range of the strength lay above zero for 38%, although their true strength is zero. The head of the list says so. The honesty
check cannot see it, because both sides share the fault. The remedy is a figure that takes averages over many lengths out of both the signal and the outcome.

Some older cards lack that figure on one of the two stretches. They are never read by the plain one. The command works the figure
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
probable.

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

## Near-copies

Two signals whose results share most of their luck count as one piece of evidence, by the average of their results. The
list names them. Examples are one formula at 5 and at 10 days, or on two funds that move as one. Copies are joined in chains: if A is
like B and B like C, the three count once.

## What a signal adds

Beside the chance stands what is left of a signal's correlation once the signals ranked above it on the same outcome and
funds are taken out, and for volatility and volume the baseline too. This is shown and not used: it does not move a signal up or down.

## Are the figures honest?

The command checks this each time and prints the check. In every part a signal is judged with its whole session left out.

**The expected strength**, in thirds from the least to the most expected:

1. On the instance's own signals, the unseen yearly result is forecast from the finder's side alone and set against what came.
2. On made-up records laid out like the instance's, the final figure is set against the true strength.

If a third misses by more than chance explains, or by more than 0.1 a year on the made-up records, the head says not to read the strengths
as sizes. On 13,800 made-up signals, in records of 60 to 300, the thirds came out like this (expected → true, in t a year):

| | Lowest third | Middle | Highest | Range held the truth |
|---|---|---|---|---|
| the shuffle says nothing beyond the finder's t | +0.04 → +0.07 | +0.18 → +0.14 | +0.54 → +0.53 | 91% |
| it says something | +0.04 → +0.07 | +0.17 → +0.14 | +0.43 → +0.40 | 92% |

Where few signals are real and all of those weakly, the highest third is told too much: +0.22 → +0.12 in records of 60 signals, +0.15 →
+0.09 in records of 300.

**The strength does not put signals in a better order than the chance does.** Within a kind its rank correlation with the truth was 0.39,
against 0.41 for the chance (0.017 ±0.006 lower), on those same records. On another set, where all signals had the same number of finder's
years, the two were level (0.41 to 0.43 against 0.39 to 0.43). What it adds is a size with a range, which the chance does not give. The shuffle did help the order where it says something (0.387 against 0.352 without it), and cost next to nothing where it does
not (0.395 against 0.397).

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

It is easier to beat than the card's. A copy of it holds up by luck only (2% to 6% of the time on made-up markets, where 5% is expected). But a
signal that is only a better average of the same past still gets something. The card's own baseline, tried as if it were a signal, held
up over a year and a half in 24% of cases for volatility and 97% for volume. So "held up" for these kinds can still mean a better average of the past.

**Read the groups.** They say whether the signals ranked high did better than those ranked low, and which kinds of outcome
held up, with near-copies counted once. Signals move together, so a group's range comes from the days and not from the number
of signals: 600 signals over six weeks are still six weeks. A single signal's row is for the record. After six weeks a real
signal on returns, of the usual strength, is on the side it claimed in about 55% of cases, a lucky one in 50%.

Each time the command runs it keeps one summary row a signal in the ledger (`new_days/`), and no daily values. The ranked list counts
the last of these rows as unseen years. The groups on this page are ranked without any new day, since a place earned on those days would say
nothing about them. Five-minute signals are not measured.
