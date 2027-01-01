"""Assignments put together from building blocks, and a round of them drawn so that the sessions spread out.

An assignment decides where an agent looks. A set in config/assignment_sets.yaml has one fixed text, the frame, and some
factors (what kind of strategy, which funds, where to begin), each with its blocks of words. An assignment fixes only a
few of the factors and says nothing of the others, so that the agent keeps room of its own. `draw` chooses which factors
each session of a round fixes, and with which block, from the set, the number of sessions and a seed alone. It reads no
ledger: no signal, strategy or result can shape a round. `draw_for` puts a round for a role together from several sets, those
on daily and on five-minute bars, each with its share. docs/assignments.md tells how to use it.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import os
import random
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from math import floor
from pathlib import Path

import yaml

from . import intraday, stock_groups, stock_ranking
from .agents.features import every_session_has
from .agents.launcher import NEEDS_RECORD, NEEDS_WEB
from .config import ConfigError, Instance
from .curated import load_index
from .instance import TEMPLATES
from .runs import ROLES, RunError, finder_cap, offered_series, research_settings, store_cap
from .series import MORE, SOURCES
from .sources import real_store
from .storage import open_storage
from .workingcopy import STORE_ROOTS

FILE = "assignment_sets.yaml"
STORES = (*STORE_ROOTS, intraday.TRACK)
STOCK_GROUPS = "stock_groups"
STOCK_RANKING = "stock_ranking"
REAL_MARKET = "real_market"                          # kinds of funds, and dates: a made-up market has neither
NEEDS = (*SOURCES, STOCK_GROUPS, STOCK_RANKING, REAL_MARKET)       # what a block may need: a source of series, or these
COLUMNS = ("order", "file", "role", "store", "set", "seed", "sha256")     # of the list of a round; its factors come after them
NOT_IN_SET = "n/a"                                   # in the list of a round from several sets: the session's set has no such factor
POINTS = "points"                                    # the place in the frame for the lines of the fixed factors
MARKS = {NEEDS_RECORD[1:-1], NEEDS_WEB[1:-1]}        # for `research agent run`, which takes them out before the agent reads the text
NAME = re.compile(r"[A-Za-z0-9_-]+")
PLACE = re.compile(r"\{([A-Za-z0-9_-]+)\}")


# ---------- the sets ----------

@dataclass(frozen=True)
class AssignmentSet:
    name: str
    role: str
    store: str
    frame: str
    factors: dict[str, dict[str, str]]               # factor -> block -> its words
    lines: dict[str, str]                            # factor -> its line under {points}; one without has a place in the frame
    always: frozenset[str]                           # factors that every assignment fixes
    others: tuple[int, int]                          # the fewest and the most of the other factors that one fixes
    leave_out: tuple[dict[str, tuple[str, ...]], ...]      # {factor: blocks}: no assignment has one of each
    needs: dict[tuple[str, str], str]                # (factor, block) -> what it needs, one of NEEDS
    shares: dict[tuple[str, str], float]             # (factor, block) -> its share of the sessions, where it has one of its own
    rewords: dict[tuple[str, str], dict[tuple[str, str], str]]     # (factor, block) -> what other blocks say beside it
    file: Path

    def text(self, blocks: Mapping[str, str]) -> str:
        """The assignment that fixes these factors, each with this block."""
        words = {factor: self.factors[factor][block] for factor, block in blocks.items()}
        for fixed in blocks.items():
            words.update({f: said for (f, b), said in self.rewords.get(fixed, {}).items() if blocks.get(f) == b})
        words[POINTS] = "\n".join(line.replace("{" + f + "}", words[f]) for f, line in self.lines.items() if f in words)
        return PLACE.sub(lambda m: words.get(m[1], m[0]), self.frame)

    def goes(self, blocks: Mapping[str, str | None]) -> bool:
        """Whether leave_out lets these blocks stand in one assignment."""
        return not any(all(blocks.get(factor) in ruled for factor, ruled in together.items()) for together in self.leave_out)

    def possible(self, others: int) -> Iterator[tuple[str | None, ...]]:
        """Every assignment that fixes so many of the factors that are not always fixed: a block or None for each factor."""
        for fixed in itertools.combinations([f for f in self.factors if f not in self.always], others):
            for row in itertools.product(*(b if f in self.always or f in fixed else [None] for f, b in self.factors.items())):
                if self.goes(dict(zip(self.factors, row))):
                    yield row

    def together(self) -> set[tuple[tuple[str, str], ...]]:
        """Every block, and every pair of blocks of two factors, that some assignment can have: tuples of one or two
        (factor, block), the factors in the order of the set."""
        fewest, most = self.others
        found = set()
        for n in range(fewest, max(fewest, min(2, most)) + 1):       # with more of them fixed, no other pair can meet
            for row in self.possible(n):
                fixed = [(f, b) for f, b in zip(self.factors, row) if b is not None]
                found.update(itertools.combinations(fixed, 1), itertools.combinations(fixed, 2))
        return found


def _read(inst: Instance) -> tuple[dict, Path]:
    """What config/assignment_sets.yaml holds, or the template's where the instance has no such file, and the file."""
    f = inst.config_dir / FILE
    if not f.is_file():
        f = TEMPLATES / "config" / FILE
    try:
        given = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
    except (yaml.YAMLError, UnicodeDecodeError) as e:
        raise ConfigError(f"{f} is not valid YAML: {' '.join(str(e).split())[:200]}") from None
    sets = given.get("sets") if isinstance(given, dict) else None
    if not isinstance(sets, dict) or not sets or set(given) - {"sets", "rounds"}:
        raise ConfigError(f"{f} must hold `sets`, with at least one set, may hold `rounds`, and nothing else")
    return given, f


def load_sets(inst: Instance) -> dict[str, AssignmentSet]:
    """The sets of config/assignment_sets.yaml, or the template's where the instance has no such file. Raises ConfigError
    for one that cannot be used. What a set needs is not looked at (`for_instance`): an instance may hold sets that are
    not for what it has. Nor is `rounds`, which only a round for a role needs (`load_shares`)."""
    given, f = _read(inst)
    return {name: _set(name, about, f) for name, about in given["sets"].items()}


def load_shares(inst: Instance, sets: Mapping[str, AssignmentSet], role: str) -> dict[str, Fraction]:
    """The sets that a round for this role is made of, each with its share of the sessions, from `rounds` in the same file.
    Raises ConfigError where they make no sense."""
    given, f = _read(inst)
    rounds = given.get("rounds")
    shares = rounds.get(role) if isinstance(rounds, dict) else None

    def need(condition, message: str) -> None:
        if not condition:
            raise ConfigError(f"{f}, rounds, {role}: {message}")

    need(isinstance(shares, dict) and shares, "this must say which sets a round for the role is made of, each with its share of the "
                                              "sessions, as the template's file does. --set draws from one set without it")
    for name, share in shares.items():
        need(name in sets, f"there is no set {name!r}; the sets are {', '.join(sets)}")
        need(sets[name].role == role, f"set {name} is for another role, {sets[name].role}")
        need(type(share) in (int, float) and 0 <= share <= 1, f"the share of {name} must be a number from 0 to 1, such as 0.25, and not {share!r}")
    shares = {name: Fraction(str(share)) for name, share in shares.items()}
    total = sum(shares.values())
    need(abs(total - 1) < Fraction(1, 10**9), f"the shares add up to {float(total):.10g}, and they must add up to 1 (thirds, for example, "
                                              "as 0.34, 0.33 and 0.33)")
    return {name: share for name, share in shares.items() if share}


def _set(name, about, f: Path) -> AssignmentSet:
    where = f"{f}, set {name}"

    def need(condition, message: str) -> None:
        if not condition:
            raise ConfigError(f"{where}: {message}")

    def named(x) -> None:
        need(isinstance(x, str) and NAME.fullmatch(x), f"the name {x!r} must be letters, digits, _ and - (in quotes where YAML "
                                                       "reads something else in it, as in \"on\" or \"5\")")

    named(name)
    must, may = ("role", "store", "frame", "factors"), ("always", "others", "leave_out")
    need(isinstance(about, dict) and set(must) <= set(about) <= {*must, *may},
         f"a set has {', '.join(must)}, may have {', '.join(may)}, and nothing else")
    role, store, frame, factors = (about[k] for k in must)
    need(role in ROLES, f"there is no role {role!r}; it must be one of {', '.join(ROLES)}")
    need(store in STORES, f"there is no store {store!r}; it must be one of {', '.join(STORES)}")
    need(isinstance(frame, str) and isinstance(factors, dict) and factors, "frame must be a text, and factors must name at least one factor")

    blocks, lines, needs, shares, rewords = {}, {}, {}, {}, {}
    for factor, has in factors.items():
        named(factor)
        need(factor not in (*COLUMNS, POINTS), f"a factor cannot be called {factor}, a word used for something else; give it another name")
        need(isinstance(has, dict) and "blocks" in has and set(has) <= {"needs", "line", "blocks"} and isinstance(has["blocks"], dict)
             and has["blocks"], f"factor {factor} must have blocks, each a short name and its words, and may have a line and needs")
        if "line" in has:
            need(isinstance(has["line"], str) and set(PLACE.findall(has["line"])) == {factor},
                 f"the line of {factor} must be a text with the place {{{factor}}} and no other")
            lines[factor] = has["line"].strip()
        blocks[factor] = {}
        for block, words in has["blocks"].items():
            named(block)
            what, kind = f"block {block} of {factor}", has.get("needs")
            if isinstance(words, dict):
                need("words" in words and len(words) > 1 and set(words) <= {"needs", "words", "share", "rewords"},
                     f"{what} must be its words, or have words and needs, share or rewords")
                kind = words.get("needs", kind)
                if "share" in words:
                    shares[factor, block] = words["share"]
                if "rewords" in words:
                    rewords[factor, block] = words["rewords"]
                words = words["words"]
            if kind is not None:
                need(kind in NEEDS, f"{what} needs {kind!r}; it must be one of {', '.join(NEEDS)}")
                need(kind != STOCK_RANKING or block == stock_ranking.BLOCK, f"{what} needs {STOCK_RANKING}, so it must be called "
                                                                            f"{stock_ranking.BLOCK}: a session is offered it by that name")
                needs[factor, block] = kind
            _check_words(need, what, words)
            blocks[factor][block] = words

    always = about.get("always") or []
    need(isinstance(always, list) and all(isinstance(x, str) and x in factors for x in always), "always must be a list of factors of this set")
    rest = [x for x in factors if x not in always]
    others = about.get("others", len(rest))
    others = [others, others] if type(others) is int else others
    need(isinstance(others, list) and len(others) == 2 and all(type(x) is int for x in others) and 0 <= others[0] <= others[1] <= len(rest),
         f"others must be a number, or the fewest and the most, such as [2, 3], of the {len(rest)} factors that are not always fixed")

    for (factor, block), share in shares.items():
        need(type(share) in (int, float) and 0 < share < 1, f"the share of block {block} of {factor} must be a number above 0 and below 1, "
                                                            f"such as 0.2, and not {share!r}")
    for factor in {factor for factor, _ in shares}:
        mine, most = [x for (f, _), x in shares.items() if f == factor], 1 if factor in always else sum(others) / 2 / len(rest)
        need(len(mine) < len(blocks[factor]) and sum(mine) < most, f"the shares of the blocks of {factor} must add up to less than {most:.3g}, the "
                                                                   "share of the sessions that fix it, and leave another block without one")
    for (factor, block), others_say in rewords.items():
        what, flat = f"rewords of block {block} of {factor}", {}
        need(isinstance(others_say, dict) and others_say and all(isinstance(x, dict) for x in others_say.values()),
             f"{what} must name other factors, each with blocks and the words that they have beside it")
        for other, said in others_say.items():
            for b, words in said.items():
                need(other != factor and other in blocks and b in blocks[other], f"{what} names {other}: {b}, and no other factor has such a block")
                _check_words(need, f"{b} of {other} in {what}", words)
                flat[other, b] = words
        rewords[factor, block] = flat

    # the frame and the factors must fit, whichever factors an assignment fixes
    places = set(PLACE.findall(frame))
    for factor in factors:
        if factor in lines:
            need(factor not in places, f"{factor} has a line, so the frame must not have the place {{{factor}}} as well")
        else:
            need(factor in places, f"the frame has no place {{{factor}}}, and {factor} has no line, so its blocks would not be told")
            need(factor in always, f"{factor} is not always fixed, so it needs a line: its place in the frame would stay empty")
    if lines:
        need(POINTS in places, f"the frame has no place {{{POINTS}}} for the lines of {', '.join(lines)}")
        need(others[0] or not lines.keys().isdisjoint(always), f"others may not be 0 here: {{{POINTS}}} could stay empty")
    unknown = sorted(places - set(factors) - ({POINTS} if lines else set()) - MARKS)
    need(not unknown, f"the frame has the place {', '.join('{' + x + '}' for x in unknown)}, and no factor of that name")

    leave_out = []
    need(isinstance(about.get("leave_out") or [], list), "leave_out must be a list of combinations")
    for together in about.get("leave_out") or []:
        need(isinstance(together, dict) and len(together) > 1, "each line of leave_out names blocks of two or more factors, such as "
                                                               "{job: falling_markets, funds: [us, intl]}")
        ruled = {factor: tuple(x) if isinstance(x, list) else (x,) for factor, x in together.items()}
        for factor, names in ruled.items():
            for block in names:
                need(factor in blocks and isinstance(block, str) and block in blocks[factor],
                     f"leave_out names {factor}: {block}, and the set has no such block")
        leave_out.append(ruled)
    s = AssignmentSet(name, role, store, frame, blocks, lines, frozenset(always), (others[0], others[1]), tuple(leave_out), needs, shares, rewords, f)
    _check_possible(s)
    return s


def _check_words(need, what: str, words) -> None:
    need(isinstance(words, str) and words.strip(), f"{what} must have words")
    need(MARKS.issuperset(PLACE.findall(words)), f"{what} has a place to fill in, which only the frame and the lines may have")


class NotOffered(ConfigError):
    """A sound set of which this instance's sessions are offered too little for a whole assignment."""


def _check_possible(s: AssignmentSet, error: type[ConfigError] = ConfigError) -> None:
    found = s.together()
    never = [f"{factor}: {block}" for factor, blocks in s.factors.items() for block in blocks if ((factor, block),) not in found]
    if never:
        raise error(f"{s.file}, set {s.name}: leave_out leaves no assignment with {', '.join(never)}")
    if none := [n for n in range(s.others[0], s.others[1] + 1) if next(s.possible(n), None) is None]:
        raise error(f"{s.file}, set {s.name}: leave_out leaves no assignment that fixes {none[0]} of the other factors")


# ---------- a set for one instance ----------

def on_store(s: AssignmentSet, store: str) -> AssignmentSet:
    """The set for another store than its own, such as that of a made-up market."""
    if (store == intraday.TRACK) != (s.store == intraday.TRACK):
        raise ConfigError(f"set {s.name} is for the {s.store} store, and {store} has bars of another length")
    return replace(s, store=store)


def for_instance(inst: Instance, s: AssignmentSet) -> tuple[AssignmentSet, list[str]]:
    """The set with only the blocks whose needs the instance's sessions are offered, without the factors that have no block
    left, and a word on each thing left out. Raises NotOffered where that leaves no set to draw from."""
    offered = _offered(inst, s) if s.needs else set()
    gone = {at: kind for at, kind in s.needs.items() if kind not in offered}
    if not gone:
        return s, []
    factors = {f: left for f, blocks in s.factors.items() if (left := {b: words for b, words in blocks.items() if (f, b) not in gone})}
    lost = {f: ", ".join(sorted({gone[f, b] for b in blocks})) for f, blocks in s.factors.items() if f not in factors}
    lines, always = {f: line for f, line in s.lines.items() if f in factors}, s.always & factors.keys()
    fewest, most = (min(n, len(factors) - len(always)) for n in s.others)
    if lost and (lost.keys() - s.lines.keys() or not (fewest or lines.keys() & always)):
        raise NotOffered(f"{s.file}, set {s.name}: no whole assignment is left without {', '.join(lost)}, which needs "
                         f"{', '.join(lost.values())}. Sessions on the {s.store} store of this instance are not offered that")
    # a share holds beside blocks without one: where none of those is left, the rest take turns
    shares = {(f, b): x for (f, b), x in s.shares.items() if b in factors.get(f, ()) and any((f, other) not in s.shares for other in factors[f])}
    left = replace(s, factors=factors, lines=lines, always=always, others=(fewest, most), shares=shares)
    _check_possible(left, NotOffered)
    return left, [*(f"{f} ({kinds})" for f, kinds in lost.items()), *(f"{b} of {f} ({kind})" for (f, b), kind in gone.items() if f not in lost)]


def _offered(inst: Instance, s: AssignmentSet) -> set[str]:
    """Which of NEEDS a session on this store is offered, by the rules that decide it when one starts (engine/runs.py)."""
    storage, settings = open_storage(inst), research_settings(inst)
    kinds = {REAL_MARKET} if real_store(inst, s.store) else set()
    try:
        if s.store == intraday.TRACK:
            blocks = intraday.blocks(inst)
            root, cap, last = "curated", blocks["finder_cap"], blocks["signal_test_end"]
        else:
            root, (last, days), held = s.store, store_cap(inst, storage, s.store), settings["finder_unseen_bars"]
            try:
                cap = finder_cap(storage, s.store, last, days, held) if held else last
            except RunError:
                if s.role == "finder":
                    raise
                cap = last                           # as `start_run` does: the others start without the held-back days
    except RunError:
        return kinds                                 # nothing downloaded or built yet: no session could start
    cap, last = (str(day) if root == "curated" else day for day in (cap, last))
    more = every_session_has(inst, s.role, s.store, MORE, settings)
    offered = offered_series(inst, storage, root, cap, (cap, last) if cap != last else None, more)["offered"]
    kinds.update(e["source"] for e in offered)
    if (s.role, s.store) == ("finder", "curated") and settings[STOCK_GROUPS] and stock_groups.available(load_index(storage), cap):
        kinds.add(STOCK_GROUPS)
    if (s.role, s.store) == ("finder", "curated") and REAL_MARKET in kinds and settings.get(STOCK_RANKING) and stock_ranking.available(
            storage, load_index(storage), cap):
        kinds.add(STOCK_RANKING)
    return kinds


# ---------- the draw ----------

PATIENCE = 4_000           # exchanges tried without a better round before the search ends


@dataclass(frozen=True)
class Round:
    rows: tuple[dict[str, str], ...]                 # the {factor: block} that each session fixes, in the order to run
    pairs: int                                       # pairs of blocks of two factors that can meet in an assignment
    never_met: int                                   # those that no session of this round has


def draw(s: AssignmentSet, sessions: int, seed: int) -> Round:
    """A round in which every factor is fixed about equally often, every block of a factor comes up about equally often,
    and every pair of blocks of two factors meets at least once where the number of sessions allows it. A block with a share
    of its own comes up in that share of the sessions, and the others of its factor share the rest evenly. The same set,
    number and seed always give the same round.

    It deals the factors and their blocks out evenly. Then two sessions exchange what they fix for as long as that lets
    more pairs meet, or lets them meet more evenly. An exchange never changes how often anything comes up in all."""
    if sessions < 1:
        raise ValueError("a round has at least 1 session")
    rng, names = random.Random(seed), list(s.factors)
    rows = _dealt(s, sessions, rng)
    met = {pair for pair in s.together() if len(pair) == 2}
    unmet = 10 * sessions                            # what a pair that never meets costs beside one that meets often
    ruled_out = 1_000 * unmet

    @lru_cache(maxsize=None)
    def counted(row: tuple) -> tuple[int, list]:
        """What the row costs in itself, and what is counted of it: its pairs, and the row as a whole."""
        fixed = [(f, b) for f, b in zip(names, row) if b is not None]
        return 0 if s.goes(dict(fixed)) else ruled_out, [*itertools.combinations(fixed, 2), row]

    times: Counter = Counter()

    def change(row: tuple, by: int) -> int:
        """Add a session (by 1) or take it away (by -1), and say by how much the round is worse for it."""
        cost, keys = counted(row)
        worse = by * cost
        for key in keys:
            fewer = times[key] if by > 0 else times[key] - 1          # without this session
            worse += by * (fewer or (-unmet if key in met else 0))
            times[key] += by
        return worse

    def improve() -> None:
        since = 0
        while since < PATIENCE:
            since += 1
            a, b = rng.randrange(sessions), rng.randrange(sessions)
            if (new := _exchanged(rows[a], rows[b], rng)) is None:
                continue
            old = rows[a], rows[b]
            worse = sum(change(row, -1) for row in old) + sum(change(row, 1) for row in new)
            if worse > 0:
                for row in new:
                    change(row, -1)
                for row in old:
                    change(row, 1)
                continue
            rows[a], rows[b] = new
            since = 0 if worse < 0 else since

    for row in rows:
        change(row, 1)
    improve()
    if wrong := [i for i, row in enumerate(rows) if counted(row)[0]]:
        for i in wrong:                              # leave_out stands in the way of an even round: other blocks for these,
            old = rows[i]                            # of the same factors where that is possible
            fits = list(s.possible(sum(b is not None for b in old) - len(s.always)))
            rows[i] = rng.choice([row for row in fits if all((x is None) == (y is None) for x, y in zip(row, old))] or fits)
            change(old, -1)
            change(rows[i], 1)
        improve()
    rng.shuffle(rows)
    return Round(tuple({f: b for f, b in zip(names, row) if b is not None} for row in rows), len(met),
                 sum(not times[pair] for pair in met))


def _dealt(s: AssignmentSet, sessions: int, rng: random.Random) -> list[tuple[str | None, ...]]:
    """A block or None for each factor of each session: how many are fixed, which, and the blocks, each dealt out evenly."""
    rest, (fewest, most) = [f for f in s.factors if f not in s.always], s.others
    how_many = [fewest + i % (most - fewest + 1) for i in range(sessions)]
    rng.shuffle(how_many)
    fixed: dict[str, list[int]] = {f: list(range(sessions)) if f in s.always else [] for f in s.factors}
    for i, n in enumerate(how_many):
        for f in sorted(rest, key=lambda f: (len(fixed[f]), rng.random()))[:n]:      # those fixed least often so far
            fixed[f].append(i)
    rows = [[None] * len(s.factors) for _ in range(sessions)]
    for at, (f, blocks) in enumerate(s.factors.items()):
        own = [b for b in blocks if (f, b) in s.shares]
        others = [b for b in blocks if b not in own]
        others = rng.sample(others, len(others))
        # Shares are laid end to end from a point that the seed chooses, as in `draw_for`, over the sessions that fix the factor:
        # each comes out rounded up or down, and up as often as it should be, so that many small rounds keep it too
        usual = sessions if f in s.always else sum(how_many) / len(rest)            # how many sessions fix it on average
        upto, dealt = rng.random() if own else 0.0, []
        for b in own if fixed[f] else ():
            start, upto = floor(upto), upto + s.shares[f, b] * sessions * len(fixed[f]) / usual
            dealt += [b] * (floor(upto) - start)
        dealt = dealt[:len(fixed[f])]                     # an instance that lacks other factors may fix this one less often
        for n, i in enumerate(rng.sample(fixed[f], len(fixed[f]))):
            rows[i][at] = dealt[n] if n < len(dealt) else others[(n - len(dealt)) % len(others)]
    return [tuple(row) for row in rows]


def _exchanged(a: tuple, b: tuple, rng: random.Random) -> tuple[tuple, tuple] | None:
    """Two sessions after they exchange what they fix of one factor. Where only one of them fixes it, they also exchange a
    factor that only the other fixes, unless one of them fixes one more than the other and they swap that. None: nothing to do."""
    at = [rng.randrange(len(a))]
    if a[at[0]] == b[at[0]]:
        return None
    more = sum(x is not None for x in a) - sum(x is not None for x in b)
    gives = (a[at[0]] is not None) - (b[at[0]] is not None)          # 1: only a fixes it, -1: only b does
    if gives and more != gives:
        back = [i for i in range(len(a)) if (a[i] is not None) - (b[i] is not None) == -gives]
        if not back:
            return None
        at.append(rng.choice(back))
    return (tuple(b[i] if i in at else x for i, x in enumerate(a)), tuple(a[i] if i in at else x for i, x in enumerate(b)))


def enough_sessions(s: AssignmentSet, r: Round, seed: int) -> int | None:
    """A number of sessions, that of `r` or more, whose round with this seed leaves no pair out while one session fewer
    leaves some. None if even a very large round leaves some out."""
    fixed = len(s.always) + s.others[1]
    low, high, left, step = len(r.rows), None, r.never_met, 1        # low leaves some out, high none
    if not left:
        return low
    while high is None or high - low > 1:
        # one more session brings at most fixed * (fixed - 1) / 2 new pairs
        n = (low + high) // 2 if high else low + max(step, 2 * left // (fixed * (fixed - 1)))
        if n > 100 * r.pairs:
            return None
        if left := draw(s, n, seed).never_met:
            low, step = n, 2 * step
        else:
            high = n
    return high


# ---------- a round for a role, from several sets ----------

@dataclass(frozen=True)
class WholeRound:
    name: str                                        # of its list and its texts, before the seed
    parts: tuple[tuple[AssignmentSet, Round], ...]   # what was drawn from each set
    order: tuple[tuple[AssignmentSet, dict[str, str]], ...]       # each session's set and what it fixes, in the order to run
    notes: tuple[str, ...]                           # what this instance or store left out


def draw_for(inst: Instance, role: str, sessions: int, seed: int, store: str | None = None) -> WholeRound:
    """A round for a role, from the sets that `rounds` names. Each gets its share of the sessions, to within one, and is then
    drawn by itself, as `draw` does. A set that no session could work on, such as five-minute bars where there are none or
    one that rests on data the instance lacks, is left out, and the others share the round. `store`: another one than the sets' own."""
    if sessions < 1:
        raise ValueError("a round has at least 1 session")
    sets, chosen, notes = load_sets(inst), {}, []
    shares = load_shares(inst, sets, role)
    for name in shares:
        s = sets[name]
        if not (reason := _no_session(inst, s, store or s.store)):
            try:
                chosen[name] = for_instance(inst, on_store(s, store or s.store))
            except NotOffered as e:
                reason = str(e).removeprefix(f"{s.file}, set {name}: ")
        if reason:
            notes.append(f"No session from {name}: {reason}.")
    if not chosen:
        raise ConfigError(f"no set is left for a round for the role {role}. {' '.join(notes)}")
    if notes:
        five = {s.store == intraday.TRACK for s, _ in chosen.values()}
        notes.append("The other sets share the whole round." if len(five) > 1
                     else f"The whole round is on {'five-minute' if five == {True} else 'daily'} bars.")

    # The shares laid end to end over the sessions, from a point that the seed chooses: each set gets its share rounded up
    # or down, and rounded up as often as it should be, so that many small rounds keep the shares too.
    rng, total = random.Random(seed), sum(shares[name] for name in chosen)
    at, parts, places = Fraction(rng.random()), [], []
    for name, (s, without) in chosen.items():
        upto = at + sessions * shares[name] / total
        n, at = floor(upto) - floor(at), upto
        if not n:
            continue
        if without:
            notes.append(left_out(s, without))
        parts.append((s, r := draw(s, n, seed)))
        # each of the n sessions somewhere in its own nth of the round, so that every set is spread over the whole of it
        places += [((i + rng.random()) / n, len(parts), s, row) for i, row in enumerate(r.rows)]
    return WholeRound(f"round_{role}", tuple(parts), tuple((s, row) for _, _, s, row in sorted(places, key=lambda p: p[:2])), tuple(notes))


def _no_session(inst: Instance, s: AssignmentSet, store: str) -> str | None:
    """Why no session of a round for a role can come from this set on this store, or None."""
    if (store == intraday.TRACK) != (s.store == intraday.TRACK):
        return f"the {store} store has bars of another length"
    if store != intraday.TRACK:
        return None
    if not real_store(inst, store):
        return "a round for a made-up market is on daily bars only"
    blocks = intraday.blocks(inst)
    first, last = (blocks[k].isoformat() for k in ("discovery_start", "finder_cap" if s.role == "finder" else "signal_test_end"))
    files = load_index(open_storage(inst))["files"]
    if not any(e["dataset"] == "bars_5m" and e["date_min"] <= last and e.get("date_max", last) >= first for e in files):
        return f"this instance has no five-minute bars from {first} to {last}"
    return None


def left_out(s: AssignmentSet, without: list[str]) -> str:
    return f"Left out, because sessions on the {s.store} store are not offered what they need: {', '.join(without)}."


# ---------- writing a round ----------

def files_of(s: AssignmentSet, r: Round, seed: int) -> list[str]:
    """The name of each session's text, in the order to run."""
    return _files(s.name, len(r.rows), seed)


def _files(name: str, sessions: int, seed: int) -> list[str]:
    digits = max(2, len(str(sessions)))
    return [f"{name}_{seed}_{n:0{digits}d}.md" for n in range(1, sessions + 1)]


def write_round(inst: Instance, s: AssignmentSet, r: Round, seed: int) -> Path:
    """Write a round that comes from one set (`write_sessions`)."""
    return write_sessions(inst, s.name, [(s, row) for row in r.rows], seed)


def write_sessions(inst: Instance, name: str, order: Sequence[tuple[AssignmentSet, dict[str, str]]], seed: int) -> Path:
    """Write the texts and then the list of the round into the instance's assignments/. Returns the list. Raises
    ValueError, with nothing written, when one of the files is there already.

    The list says how each text was made, for a program that has its file name or its checksum: the set, the seed, and the block of
    each factor that was fixed. It has a column for every factor of any of the round's sets, with NOT_IN_SET where the session's
    own set has no such factor. The checksum is that of the file. A run records its assignment's file name and the checksum of
    what the agent read, which is another one where the launcher rewords the text (agents/strength_texts.py)."""
    folder, files, factors = inst.path / "assignments", _files(name, len(order), seed), _factors(order)
    listed = folder / f"{name}_{seed}.csv"
    if there := [f for f in (*files, listed.name) if os.path.lexists(folder / f)]:
        raise ValueError(f"{folder / there[0]} is there already, and nothing is overwritten. Give another --seed, or none")
    folder.mkdir(exist_ok=True)
    lines = []
    for n, (file, (s, blocks)) in enumerate(zip(files, order), 1):
        text = s.text(blocks)
        with open(folder / file, "x", encoding="utf-8") as f:
            f.write(text)
        lines.append([n, file, s.role, s.store, s.name, seed, hashlib.sha256(text.encode()).hexdigest(),
                      *(blocks.get(x, "") if x in s.factors else NOT_IN_SET for x in factors)])
    with open(listed, "x", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([[*COLUMNS, *factors], *lines])
    return listed


def _factors(order: Sequence[tuple[AssignmentSet, dict[str, str]]]) -> list[str]:
    """Every factor of the sets of these sessions, once."""
    return list(dict.fromkeys(f for s, _ in order for f in s.factors))


def drawn_from(source: Path, text: str) -> dict | None:
    """The choices behind a text of a round, from the list beside it: {"set", "list", "seed", "factors": {each factor of the
    set: the block that was fixed, or None}}. None for any other text, and for one that was changed since its list was written. Any list in the
    form of `write_round` will do, one without a seed too."""
    digest = hashlib.sha256(text.encode()).hexdigest()
    for f in sorted(source.parent.glob("*.csv")):
        try:
            with open(f, newline="", encoding="utf-8") as lines:
                table = csv.DictReader(lines)
                names = table.fieldnames or []
                if tuple(names[:len(COLUMNS)]) != COLUMNS:
                    continue
                for row in table:
                    if (row["file"], row["sha256"]) == (source.name, digest):
                        return {"set": row["set"], "list": f.name, "seed": int(row["seed"]) if row["seed"] else None,
                                "factors": {x: row[x] or None for x in names[len(COLUMNS):] if row[x] != NOT_IN_SET}}
        except (OSError, ValueError, csv.Error):     # some other list of the owner's
            continue
    return None


def report(s: AssignmentSet, r: Round, seed: int) -> Iterator[str]:
    """The round for the owner: its list, how often each block comes up, and the pairs it leaves out."""
    n = len(r.rows)
    yield f"{n} session{'s' if n > 1 else ''} from {s.name} (role {s.role}, store {s.store}), seed {seed}, in the order to run:"
    yield ""
    yield from _table(["file", *s.factors], ([file, *(blocks.get(x, "-") for x in s.factors)] for file, blocks in zip(files_of(s, r, seed), r.rows)))
    yield ""
    yield from _spread(s, r, seed)


def report_whole(whole: WholeRound, role: str, seed: int) -> Iterator[str]:
    """A round from several sets for the owner: its list, and then for each set what `report` says of it."""
    n, factors = len(whole.order), _factors(whole.order)
    yield (f"{n} session{'s' if n > 1 else ''} for the role {role}, seed {seed}, in the order to run: "
           + ", ".join(f"{len(r.rows)} from {s.name} (store {s.store})" for s, r in whole.parts))
    yield ""
    yield from _table(["file", "set", *factors], ([file, s.name, *(blocks.get(x, "-") if x in s.factors else NOT_IN_SET for x in factors)]
                                                  for file, (s, blocks) in zip(_files(whole.name, n, seed), whole.order)))
    for s, r in whole.parts:
        yield ""
        yield f"{s.name}, {len(r.rows)} of the {n}:"
        yield from _spread(s, r, seed)


def _table(head: list[str], rows: Iterable[list[str]]) -> Iterator[str]:
    table = [head, *rows]
    widths = [max(map(len, column)) for column in zip(*table)]
    for row in table:
        yield "  " + "  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip()


def _spread(s: AssignmentSet, r: Round, seed: int) -> Iterator[str]:
    """How often each block of the set comes up in what was drawn from it, and the pairs that are left out."""
    for factor, blocks in s.factors.items():
        yield f"{factor}: fixed in {sum(factor in row for row in r.rows)}: " + ", ".join(
            f"{b} {sum(row.get(factor) == b for row in r.rows)}" for b in blocks)
    if r.never_met:
        enough = enough_sessions(s, r, seed)
        yield (f"{r.never_met} of {r.pairs} pairs of blocks are left out."
               + (f" {enough} sessions from this set with this seed would leave none out." if enough else ""))
    elif r.pairs:
        yield f"All {r.pairs} pairs of blocks come up at least once."
