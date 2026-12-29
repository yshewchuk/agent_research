# Does a check tell a real effect from a lucky one?

`research luck-trial` answers that for any check someone proposes, on made-up markets where the truth is known. It reads no
instance and changes nothing. Run it before building a new check into the system.

    research luck-trial                                   # every check, then the sets of weak signals
    research luck-trial --part checks --check steady      # some checks only
    research luck-trial --cases 1200 --real 300           # narrower ranges, twice the time

## Signals and strategies are judged apart

A **signal** check asks whether an effect is there. It compares real signals with lucky ones.

A **strategy** check asks whether a strategy will pay for its trades in later years. It compares good strategies with lucky
ones, and the signal behind either may be real or lucky. Costs, late fills and sweeps belong here only: they say nothing
about whether an effect exists. A strategy's failure is not evidence against its signals.

Some checks can judge both and appear in both tables.

## What is made up

Each case has daily returns with spells of high volatility and a slow signal: six and a half finder's years, three unseen years, and
seven later years that only the truth is read from. In a real case the signal moves the next days' returns, with a strength of 0.3,
0.5 or 0.8 (the *t* it earns in a year). Lucky signals have nothing behind them.

**A lucky signal goes through the same selection as a real one.** Both must pass the finder's bar on its years
and be confirmed by the engine's own rule on the unseen ones (`--no-unseen` leaves that out). About one lucky idea in a thousand gets
through, and the check has to work on those. A check that tells real from *random* signals is easy; telling real from signals that
already look good is the question.

There are also cases in which only half or a quarter of a sweep's settings, or of the related funds, share the effect, and cases in
which the effect halves after the finder's years.

## Reading the tables

- **A share such as 0.70 ±0.03** is how often a real case scores above a lucky one. 0.50 is a coin toss. The range is 90%.
- **Lets through** is the share of lucky and of real cases that pass the check at its bar.
- **What it adds** is the figure that decides. A signal already has a finder's t and an unseen t. The two are combined as well as they
  can be, with and without the check, and the difference is what the check adds. A check that repeats them adds nothing, however good its
  own share looks. The verdict comes from the range: *adds something* if all of it is above 0, with *too little to be of use* if it also
  stays under 0.03; *adds nothing measurable* if it holds 0 and stays under 0.03; otherwise *too few cases to say*.
  It is an average over the made-up mix: half of the real signals have their full effect on the related funds too, a quarter of them
  half of it, and a quarter of them a quarter.

The second part, `--part sets`, asks which of several weak signals on one fund to combine: only the confirmed ones, the half with the
highest [chances of being real](ranking.md#the-chance-that-it-is-real), all of them, all weighted by their chance, or the truly real ones as the ceiling.

## What it said

600 lucky signals, and 150 real ones for each of 12 kinds. Ranges are about ±0.04 for signals and ±0.03 for strategies.

**Signals.** Columns: the true strength; half of the effect left after the finder's years; related funds with a quarter of it. The last
column is what the check adds to the two t's, over all kinds of real signals.

| Check | 0.3 | 0.5 | 0.8 | 0.5, half left | 0.5, quarter related | Lets through: lucky / real | Adds (90% range) |
|---|---|---|---|---|---|---|---|
| `finder_t` | 0.61 | 0.66 | 0.81 | 0.67 | 0.73 | 4% / 21% at 3 | (known already) |
| `unseen_t` | 0.54 | 0.64 | 0.70 | 0.57 | 0.62 | 43% / 65% at 2 | (known already) |
| `both_t` | 0.61 | 0.70 | 0.84 | 0.67 | 0.75 | 51% / 77% at 3 | (known already) |
| `signal_luck`: one signal shuffled | 0.55 | 0.60 | 0.71 | 0.59 | 0.65 | 93% / 95% | nothing: -0.002 to +0.004 |
| `search_luck_5`: a search of 5 ideas shuffled | 0.57 | 0.64 | 0.74 | 0.61 | 0.67 | 41% / 61% | too little: +0.001 to +0.013 |
| `search_luck_30`: of 30 | 0.58 | 0.63 | 0.75 | 0.63 | 0.70 | 8% / 23% | too little: +0.002 to +0.016 |
| `search_luck_200`: of 200 | 0.58 | 0.62 | 0.76 | 0.63 | 0.71 | 2% / 9% | too little: +0.002 to +0.017 |
| `weaker_half`: half against half | 0.59 | 0.62 | 0.80 | 0.62 | 0.69 | 95% / 96% | nothing: -0.001 to +0.000 |
| `steady`: quarter against quarter | 0.51 | 0.51 | 0.54 | 0.52 | 0.53 | 88% / 90% | nothing: -0.001 to +0.001 |
| `few_days`: without its best days | 0.56 | 0.64 | 0.85 | 0.63 | 0.67 | 100% / 100% | nothing: -0.002 to +0.003 |
| `related_t`: the same on related funds | 0.78 | 0.89 | 0.98 | 0.87 | **0.45** | 84% / 100% | **something: +0.040 to +0.065** |
| `related_beyond`: less this fund's own luck | 0.76 | 0.87 | 0.96 | 0.84 | **0.37** | 32% / 87% | **something: +0.036 to +0.061** |

**Strategies.** The best of up to 96 settings. Columns: how many of the settings share the effect, with related funds having as much of
it; half of the effect left.

| Check | All | Half | Quarter | Half left | Lets through: lucky / good | Adds (90% range) |
|---|---|---|---|---|---|---|
| `related_t` | 0.82 | 0.61 | 0.46 | 0.77 | 84% / 98% | **something: +0.027 to +0.049** |
| `related_beyond` | 0.81 | 0.58 | 0.42 | 0.77 | 27% / 75% | **something: +0.029 to +0.052** |
| `best_t` | 0.60 | 0.64 | 0.63 | 0.61 | 100% / 100% | nothing |
| `average_t`: all settings averaged | 0.60 | 0.44 | 0.36 | 0.61 | 99% / 99% | nothing: -0.001 to +0.007 |
| `best_stays`: best of one half in the other | 0.48 | 0.69 | 0.72 | 0.48 | 52% / 49% | nothing: -0.002 to +0.005 |
| `sweep_luck`: the whole sweep shuffled | 0.57 | 0.59 | 0.60 | 0.55 | 91% / 95% | nothing |
| `walk_forward` | 0.53 | 0.61 | 0.62 | 0.55 | 80% / 81% | nothing |
| `double_costs`, `late_fills`, `share_ahead`, `middle_t`, `few_days`, `steady`, `weaker_half` | 0.51 to 0.60 | 0.33 to 0.63 | 0.32 to 0.63 | 0.53 to 0.60 | 87 to 100% / 89 to 100% | nothing |

In short:

- **Shuffling adds nothing worth having** in these returns, which are [too tidy for it in one way](#are-these-returns-too-tidy-for-the-shuffle). Shuffling one signal is the weak form. Shuffling the whole search is stricter the more ideas
  it held, and tells no better: it is the finder's t with a higher bar. At 200 ideas and its
  usual bar of 95% it would turn away 91% of the real signals of strength 0.5.
- **Half against half adds nothing,** for a signal or for a choice of settings.
- **The same idea on related funds adds something,** the only check here that did. It is only as good as the assumption that they share the
  effect. Where they have a quarter of it the check points the wrong way (0.37 to 0.45): related funds share part of a lucky signal's
  luck, and that is more than they show of such an effect. So a failure on related funds
  is not evidence against an effect that has a reason to be this fund's own.
- **The average of a sweep is safer to hold, not a better test.** Where all settings share the effect it earned as much later as the best
  one, more steadily (t 1.38 against 1.04). Where a quarter of them do, it earned 0.5% a year against 2.8%.
- **Combining more than the confirmed signals paid.** On a fund with a dozen effects of 0.3, holding only the confirmed ones gave a yearly
  Sharpe ratio of 0.07, since more than half the funds had none. The half with the highest chances gave 0.21, all of them 0.21, and the truly
  real ones 0.38. Choosing by the chance was no better than holding everything registered. The order of the ranked list, which goes by
  the expected strength, was not tried.

A full run took 11 minutes on three processes of a busy machine; `--cases 300 --real 75` should take a little over half of
that, with ranges about 1.4 times as wide.

### Are these returns too tidy for the shuffle?

For the shuffle, yes, in one way. The returns here have spells of high volatility, but no days that hang together: each day's
direction is independent of the last. That was looked at apart, with signals that had passed the finder's bar only, 200 to 700 lucky and
300 to 500 real ones in each row. The last two columns say what one step of the shuffle (as [the ranked list](ranking.md#the-shuffle) counts it) adds
to the log-odds of being real: beyond the simple t of this trial, and beyond a t from resampled blocks of days, as on the cards.

| Made-up returns | Lucky ideas that pass, of 8,000 | Beyond the simple t | Beyond the resampled t |
|---|---|---|---|
| as in this trial | 212 | -0.02 ±0.10 | +0.15 ±0.09 |
| with longer and stronger calm and wild times | 222 | -0.14 ±0.09 | +0.23 ±0.09 |
| with days that hang together (a slow drift of 0.15 of a day's move) | 510 | **+0.26 ±0.07** | **+0.31 ±0.08** |
| with both | 720 | **+0.30 ±0.06** | **+0.41 ±0.06** |

(± is one standard error. The resampled t rested on 200 resamples where a card has 1,000. That makes it noisier, which flatters the
shuffle a little in the last column.) Where days hang together the finder's simple t is too high for slow signals, more than twice as many lucky ones pass, and
the shuffle sees part of that. Even there it is a small help: the share of real signals that score above a lucky one goes from 0.62 to 0.63,
and with both from 0.66 to 0.68. So the "nothing" in the table holds for returns whose days are independent, and cannot say how much
real ones hang together. That is why the ranked list learns it from the instance's own record.

## Adding a check

One function in `engine/luck/checks.py`:

    @check(SIGNAL, says="t of the weaker of its two halves", bar=1.0)
    def weaker_half(x) -> float:
        return ...                       # higher should mean more likely real

`x` holds the signal's values, the returns, the related funds, and the two t's. Use `STRATEGY` for a check of strategies, or both.

## What it cannot say

The made-up markets are simple: one effect at a time, always linear, with related funds that are equally alike. A check that needs
something else in the data (events, seasons, regimes) cannot show its worth here. The strengths are guesses about what real effects are
like.
