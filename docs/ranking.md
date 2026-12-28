# Which signals are most likely real

`research signals rank --store S` lists an instance's registered signals by the chance that their effect is real, in the
direction that was claimed. `research signals new-days` measures the same signals on days that came after them. Both are
for the owner: no agent tool shows them, and they change no card, confirmation or test.

## What the list asks, and what it does not

It asks one question: is the effect there? A weak signal is not marked down. No cost, turnover or possible profit is read,
since a weak signal can still add to others in a strategy.

It also reads evidence about signals only. A backtest, a sweep or a failed strategy says something about a strategy, and
nothing here counts it for or against the signals in it.

## How a chance is made

Two numbers are read from each card: the result on the finder's years and the result on the unseen years, each divided by
its standard error (its *t*).

- **The kind of outcome** gives the start: how often signals of this kind have been real in this instance.
- **The finder's t** was picked for being high, so it is never taken at its word. The model learns from the instance's own
  signals how much a higher one has been worth, and may find that it is worth nothing.
- **The unseen t** was not picked. It counts by how much likelier it is for a real signal than for a lucky one.

The kinds lean on each other where one has few signals. No single best fit is used: a chance is the average over every
combination on a coarse grid, weighed by how well it explains the instance's signals (`engine/ranking/model.py`). With few
signals that is mostly the starting assumption: about one registered signal in three is real, with a modest effect.

## Near-copies

Two signals whose results share most of their luck count as one piece of evidence, by the average of their results. The
list names them. Examples are one formula at 5 and at 10 days, or on two funds that move as one. Copies are joined in chains: if A is
like B and B like C, the three count once.

## What a signal adds

Beside the chance stands what is left of a signal's correlation once the signals ranked above it on the same outcome and
funds are taken out. This is shown and not used: it does not move a signal up or down.

## Are the chances honest?

The command checks this each time and prints the check. In both parts a signal is judged with its whole session left out.

1. On the instance's own signals the truth is unknown, so only the forecast from the finder's side is checked: of the signals
   given a 30% chance to be confirmed on the unseen years, were about 30% confirmed?
2. On made-up records laid out like the instance's the truth is known, so the final chance is checked.

The numbers are shown as chances only if there are at least 30 signals from 10 sessions with an unseen result, the first
check finds no error beyond chance, and no band in the second is off by more than 10 points. Otherwise only the order is
shown, with the reason.

**A chance is right on average, not in every case.** Some hundred signals cannot tell weak effects from none. The second
check averages over records with few and many real signals, weak and strong ones. If in truth few of an instance's signals
are real and all of those weakly, the high chances are too high. One such case was tried apart, on made-up prices and with
signals that went through the finder's bar (`research luck-trial --part sets`: a quarter real, every effect 0.3 a year).
There signals given about 67% came true 38% of the time in one sample (90% range 29% to 47%) and 52%
in another (44% to 59%). The printed check gives the two worst corners
their own lines.

The starting assumption was itself chosen from about twenty on made-up signals, and then checked on fresh ones. The figures
here are from the fresh ones.

## New days

`research signals new-days` computes every daily signal of the real store again from its stored code and measures it on the
days from its start on. The start is the later of the day it was registered and `new_days_from` in `config/data.yaml`.

- Without that date the command refuses to run. It also refuses a date inside the days held back for final tests: up to the
  cap, up to `holdout_last_day`, and up to the last day of any test on record. It cannot know what else you mean to keep for
  a final test, so set the date to the day you decide to look, never earlier.
- The prices are cut at the start before any outcome is worked out. Earlier prices reach a signal's own formula and nothing
  else. When something fails, the output does not repeat the code's message, which could quote a price.
- If `holdout_last_day` is empty, a later final test may read the new days as well. That test stays valid for a strategy that
  was fixed before you looked.

The measurement is the one on the card, with one difference. For a return on one fund the card compares each outcome with
those of the finder's years. Here no earlier outcome may be used, so it is compared with zero.

**Read the groups.** They say whether the signals ranked high did better than those ranked low, and which kinds of outcome
held up, with near-copies counted once. Signals move together, so a group's range comes from the days and not from the number
of signals: 600 signals over six weeks are still six weeks. A single signal's row is for the record. After six weeks a real
signal on returns, of the usual strength, is on the side it claimed in about 55% of cases, a lucky one in 50%.

Each time the command runs it keeps one summary row a signal in the ledger (`new_days/`), and no daily values. Five-minute
signals are not measured.
