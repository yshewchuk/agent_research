"""What a developer reads where signals are chosen by strength (`strategy_signals: strength` in config/research.yaml, or drawn
for the session by features.py).

The role texts, the assignment and the tool descriptions are written for the default, under which a strategy may read
confirmed signals only. Where the other rule is in force, `by_strength` puts each passage of PASSAGES that a text holds
into its other wording. Under the default nothing is touched, so those texts stay as they are to the letter.

A role or method text of the instance's own may have worded such a passage in its own way. If it still speaks of confirmed signals as
the ones to use once this is done, the session is not started: it would be told a rule that does not hold.
"""
from __future__ import annotations

import contextlib
import re

from ..config import ConfigError, Instance
from ..confirmation import by_strength as chosen_by_strength
from ..runs import research_settings
from . import AgentError

MAY = "is confirmed or has an expected strength of at least {least} t a year"
ADD_UP = "Signals are pieces that add up: a weaker one that says something the others do not can still make a strategy better."
# how to read a strength, once, where every developer has it
READ = (
    "`strength` is what to expect of the signal from here on, in t a year (at 0.5, four more years are expected to show a t of "
    "1), with its 90% range (on a full card, `expected_strength`). It is an estimate from all of the signal's years, shrunk for "
    "luck and for having been picked; ranges are wide and neighbours in the list are often level; strengths of different kinds "
    "of outcome are evidence and not money, so compare within a kind. `order`: \"strength\" lists the signals alone, the "
    "strongest first within each kind. The strengths were worked out when this session began and stay as they are. A strategy "
    f"may read any signal that {MAY}.")

PASSAGES = (
    # roles/developer.md
    ("A signal that fades there, or changes sign, was probably fitted to chance.",
     "It is one stretch among the signal's years: a weaker result there lowers what to expect of the signal, and its expected "
     "strength has counted that already."),
    ("Build only on confirmed signals: those whose measurement on that stretch points the same way as on the finder's data, "
     "clearly enough to rule out zero. `search_ledger` shows each card's confirmation, and the tools refuse a strategy that "
     "reads any other.",
     "Choose signals by their expected strength, which `search_ledger` shows beside each one and can list with the strongest "
     f"first. A strategy may read any signal that {MAY}, and the tools refuse any other. Confirmed means that the measurement "
     "on that stretch points the same way as on the finder's data, clearly enough to rule out zero. It is a note beside the "
     f"strength, which has counted that measurement too. {ADD_UP}"),
    ("Most confirmed signals will not make a strategy worth trading,",
     "Most signals will not make a strategy worth trading by themselves,"),
    ("another confirmed signal can do its work until then", "another that a strategy may read can do its work until then"),
    ("Several confirmed signals that predict the same fund", "Several signals that predict the same fund"),
    # both role texts
    ("which confirmed signals nobody has used yet (`not_used_in`)",
     "which of the signals a strategy may read nobody has used yet (`not_used_in`)"),
    # roles/developer_intraday.md
    ("Read the confirmed signals in `search_ledger`.",
     f"Read the signals in `search_ledger`. It lists those a strategy may read: any that {MAY}. Choose by that strength, "
     f"which it can list with the strongest first; the confirmation is a note beside it. {ADD_UP}"),
    ("A confirmed prediction may have little value after costs.", "A strong prediction may still have little value after costs."),
    ("`SIGNALS` as a list of confirmed ids.", "`SIGNALS` as a list of ids that `search_ledger` lists."),
    ("If there were no confirmed cards,", "If there were no cards you may use,"),
    # assignments/developer_intraday_open.md
    ("Read the confirmed five-minute signal cards", "Read the five-minute signal cards"),
    # config/assignment_sets.yaml
    ("from the confirmed signals in `search_ledger`", "from the signals in `search_ledger`"),
    ("with confirmed signals that no strategy has used yet", "with signals that a strategy may read and none has used yet"),
    ("by combining confirmed signals that draw on", "by combining signals that draw on"),
    ("with confirmed signals of your choice", "with signals of your choice that a strategy may read"),
    # the tool descriptions (toolserver.py)
    ("Where signals are confirmed, a strategy may read confirmed signals only; one that declares an unconfirmed signal is "
     "refused before anything runs,",
     f"A strategy may read any signal that {MAY}; one that declares any other is refused before anything runs,"),
    ("if it reads an unconfirmed signal or holds a fund", "if it reads a signal it may not or holds a fund"),
    ("A strategy may read confirmed signals only.", READ),
    ("`not_used_in` lists the confirmed signals that no recorded strategy reads",
     "`not_used_in` lists the signals a strategy may read that no recorded strategy reads"),
    ("Only confirmed signals on this track may be read.", f"Of the signals on this track, any that {MAY} may be read."),
    ("Confirmed signals and earlier work on this track:", f"The signals a strategy may read, and earlier work on this track. {READ} The list gives"),
    (" Only confirmed signals may be read.", " Only signals that search_ledger lists may be read."),
    (" If no confirmed signals were available,", " If there were no signals you may use,"),
)
STILL = re.compile(r"\bconfirmed (?:[\w-]+ ){0,2}(?:signals?|cards?|ids?)\b", re.I)


def by_strength(text: str, least: float) -> str:
    """The text with each of its passages in the wording for signals chosen by strength."""
    for old, new in PASSAGES:
        text = text.replace(old, new.replace("{least}", f"{least:g}"))
    return text


def filled(inst: Instance, role: str, text: str, where: str, assignment: str = "", features: dict | None = None) -> tuple[str, str]:
    """A role or method text (from the file `where`) and the assignment as the settings of the session about to start have them
    read: this instance's, with what the session drew (`features`, features.py) in their place. A mistake in the settings file
    is left for the start of the run to report."""
    settings: dict = {}
    with contextlib.suppress(ConfigError):
        settings = research_settings(inst, features)
    if role != "developer" or not chosen_by_strength(settings):
        return text, assignment
    text, assignment = (by_strength(t, settings["least_strength"]) for t in (text, assignment))
    if wrong := still_the_default(text):
        raise AgentError(f"{where} still tells the developer to use {wrong!r}, and this session chooses signals by strength "
                         "(strategy_signals in config/research.yaml, or drawn by its share in config/agents.yaml). Take today's "
                         "template of that text (`research upgrade-instance`), or reword the passage")
    return text, assignment


def still_the_default(text: str) -> str | None:
    """Words by which the text still tells of confirmed signals as the ones to use, or None."""
    found = STILL.search(text)
    return found and found[0]
