"""Assignments put together from building blocks, and a round of them drawn so that the sessions spread out.

An assignment decides where an agent looks. A set in config/assignment_sets.yaml has one fixed text, the frame, and some
factors (what kind of strategy, which funds, where to begin), each with its blocks of words. An assignment fixes only a
few of the factors and says nothing of the others, so that the agent keeps room of its own. `draw` chooses which factors
each session of a round fixes, and with which block, from the set, the number of sessions and a seed alone. It reads no
ledger: no signal, strategy or result can shape a round. docs/assignments.md tells how to use it.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import os
import random
import re
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import yaml

from . import intraday, stock_groups
from .agents.launcher import NEEDS_RECORD, NEEDS_WEB
from .config import ConfigError, Instance
from .curated import load_index
from .instance import TEMPLATES
from .runs import ROLES, RunError, finder_cap, offered_series, research_settings, store_cap
from .storage import open_storage
from .workingcopy import STORE_ROOTS

FILE = "assignment_sets.yaml"
STORES = (*STORE_ROOTS, intraday.TRACK)
REAL_STORES = ("curated", intraday.TRACK)            # the others have names of their own for the funds
STOCK_GROUPS = "stock_groups"
KINDS_OF_DATA = ("cboe", "events", "orats", "treasury", STOCK_GROUPS)     # what a block may need: a source of series, or this
COLUMNS = ("order", "file", "role", "store", "set", "sha256")     # of the list of a round; its factors come after them
POINTS = "points"                                    # the place in the frame for the lines of the fixed factors
NAME = re.compile(r"[A-Za-z0-9_-]+")
PLACE = re.compile(r"\{([A-Za-z0-9_-]+)\}")
CAPITALS = re.compile(r"(?<!\w)[A-Z][A-Z0-9]+(?:[.-][A-Z0-9]+)*(?!\w)")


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
    needs: dict[tuple[str, str], str]                # (factor, block) -> the kind of data it speaks of
    not_funds: frozenset[str]                        # words in capitals that are no fund
    file: Path

    def text(self, blocks: Mapping[str, str]) -> str:
        """The assignment that fixes these factors, each with this block."""
        words = {factor: self.factors[factor][block] for factor, block in blocks.items()}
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


def load_sets(inst: Instance) -> dict[str, AssignmentSet]:
    """The sets of config/assignment_sets.yaml, or the template's where the instance has no such file. Raises ConfigError
    for one that cannot be used. The funds and the data are not looked at (`for_instance`): an instance may hold sets
    that are not for what it has."""
    f = inst.config_dir / FILE
    if not f.is_file():
        f = TEMPLATES / "config" / FILE
    try:
        given = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
    except (yaml.YAMLError, UnicodeDecodeError) as e:
        raise ConfigError(f"{f} is not valid YAML: {' '.join(str(e).split())[:200]}") from None
    if not isinstance(given, dict) or not set(given) <= {"sets", "not_funds"}:
        raise ConfigError(f"{f} may hold `sets` and `not_funds` and nothing else")
    not_funds, sets = given.get("not_funds") or [], given.get("sets")
    if not isinstance(not_funds, list) or not all(isinstance(w, str) for w in not_funds):
        raise ConfigError(f"{f}: not_funds must be a list of words, e.g. [US, ETF]")
    if not isinstance(sets, dict) or not sets:
        raise ConfigError(f"{f} has no sets")
    return {name: _set(name, about, frozenset(not_funds), f) for name, about in sets.items()}


def _set(name, about, not_funds: frozenset[str], f: Path) -> AssignmentSet:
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

    blocks, lines, needs = {}, {}, {}
    for factor, has in factors.items():
        named(factor)
        need(factor not in (*COLUMNS, POINTS), f"a factor cannot be called {factor}, a word used for something else; give it another name")
        need(isinstance(has, dict) and "blocks" in has and set(has) <= {"line", "blocks"} and isinstance(has["blocks"], dict)
             and has["blocks"], f"factor {factor} must have blocks, each a short name and its words, and may have a line")
        if "line" in has:
            need(isinstance(has["line"], str) and set(PLACE.findall(has["line"])) == {factor},
                 f"the line of {factor} must be a text with the place {{{factor}}} and no other")
            lines[factor] = has["line"].strip()
        blocks[factor] = {}
        for block, words in has["blocks"].items():
            named(block)
            what = f"block {block} of {factor}"
            if isinstance(words, dict):
                need(set(words) == {"needs", "words"}, f"{what} must be its words, or have needs and words")
                need(words["needs"] in KINDS_OF_DATA, f"{what} needs {words['needs']!r}; it must be one of {', '.join(KINDS_OF_DATA)}")
                needs[factor, block], words = words["needs"], words["words"]
            need(isinstance(words, str) and words.strip(), f"{what} must have words")
            need(not PLACE.search(words), f"{what} has a place to fill in, which only the frame and the lines may have")
            blocks[factor][block] = words

    always = about.get("always") or []
    need(isinstance(always, list) and all(isinstance(x, str) and x in factors for x in always), "always must be a list of factors of this set")
    rest = [x for x in factors if x not in always]
    others = about.get("others", len(rest))
    others = [others, others] if type(others) is int else others
    need(isinstance(others, list) and len(others) == 2 and all(type(x) is int for x in others) and 0 <= others[0] <= others[1] <= len(rest),
         f"others must be a number, or the fewest and the most, such as [2, 3], of the {len(rest)} factors that are not always fixed")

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
    # the two marks are for `research agent run`, which takes them out before the agent reads the text
    unknown = sorted(places - set(factors) - ({POINTS} if lines else set()) - {NEEDS_RECORD[1:-1], NEEDS_WEB[1:-1]})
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
    s = AssignmentSet(name, role, store, frame, blocks, lines, frozenset(always), (others[0], others[1]), tuple(leave_out), needs,
                      not_funds, f)
    _check_possible(s)
    return s


def _check_possible(s: AssignmentSet) -> None:
    found = s.together()
    never = [f"{factor}: {block}" for factor, blocks in s.factors.items() for block in blocks if ((factor, block),) not in found]
    if never:
        raise ConfigError(f"{s.file}, set {s.name}: leave_out leaves no assignment with {', '.join(never)}")
    if none := [n for n in range(s.others[0], s.others[1] + 1) if next(s.possible(n), None) is None]:
        raise ConfigError(f"{s.file}, set {s.name}: leave_out leaves no assignment that fixes {none[0]} of the other factors")


# ---------- a set for one instance ----------

def for_instance(inst: Instance, s: AssignmentSet) -> tuple[AssignmentSet, list[str]]:
    """The set with only the blocks whose data the instance offers, and a word on each of the others. Raises ConfigError
    when the set names a fund that the instance does not have."""
    _check_funds(inst, s)
    offered = _offered(inst, s) if s.needs else set()
    gone = {at: kind for at, kind in s.needs.items() if kind not in offered}
    if not gone:
        return s, []
    factors = {f: {b: words for b, words in blocks.items() if (f, b) not in gone} for f, blocks in s.factors.items()}
    if empty := [f for f, blocks in factors.items() if not blocks]:
        raise ConfigError(f"{s.file}, set {s.name}: every block of {', '.join(empty)} needs data that this instance does not offer")
    left = replace(s, factors=factors)
    _check_possible(left)
    return left, [f"{block} of {factor} (needs {kind})" for (factor, block), kind in gone.items()]


def _check_funds(inst: Instance, s: AssignmentSet) -> None:
    """A word of two or more capitals counts as a fund."""
    real = s.store in REAL_STORES
    known = {*s.not_funds, *(inst.all_tickers if real else ())}
    texts = [("the frame", s.frame), *((f"the line of {f}", line) for f, line in s.lines.items()),
             *((f"block {b} of {f}", words) for f, blocks in s.factors.items() for b, words in blocks.items())]
    for what, text in texts:
        found = dict.fromkeys(CAPITALS.findall(text))
        if missing := [w for w in found if w not in known and not known.issuperset(re.split("[.-]", w))]:
            why = "not in this instance's config/universe.yaml" if real else f"and the {s.store} store has names of its own"
            raise ConfigError(f"{s.file}, set {s.name}: {what} names {', '.join(missing)}, {why}. Change the words, or list "
                              "under not_funds what is no fund")


def _offered(inst: Instance, s: AssignmentSet) -> set[str]:
    """The kinds of data that a session on this store is offered, by the rules that decide it when one starts (engine/runs.py)."""
    storage, settings = open_storage(inst), research_settings(inst)
    try:
        if s.store == intraday.TRACK:
            blocks = intraday.blocks(inst)
            root, cap, last = "curated", blocks["finder_cap"], blocks["signal_test_end"]
        else:
            root, (last, days), held = s.store, store_cap(inst, storage, s.store), settings["finder_unseen_bars"]
            cap = finder_cap(storage, s.store, last, days, held) if held else last
    except RunError:
        return set()                                 # nothing downloaded or built yet: no session could start
    cap, last = (str(day) if root == "curated" else day for day in (cap, last))
    kinds = {e["source"] for e in offered_series(inst, storage, root, cap, (cap, last) if cap != last else None)["offered"]}
    if (s.role, s.store) == ("finder", "curated") and settings[STOCK_GROUPS] and stock_groups.available(load_index(storage), cap):
        kinds.add(STOCK_GROUPS)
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
    and every pair of blocks of two factors meets at least once where the number of sessions allows it. The same set,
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
        blocks = rng.sample(list(blocks), len(blocks))
        for n, i in enumerate(rng.sample(fixed[f], len(fixed[f]))):
            rows[i][at] = blocks[n % len(blocks)]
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


# ---------- writing a round ----------

def files_of(s: AssignmentSet, r: Round, seed: int) -> list[str]:
    """The name of each session's text, in the order to run."""
    digits = max(2, len(str(len(r.rows))))
    return [f"{s.name}_{seed}_{n:0{digits}d}.md" for n in range(1, len(r.rows) + 1)]


def write_round(inst: Instance, s: AssignmentSet, r: Round, seed: int) -> Path:
    """Write the texts and then the list of the round into the instance's assignments/. Returns the list. Raises
    ValueError, with nothing written, when one of the files is there already.

    The list says how each text was made, for a program that has its file name or its checksum: the set, and the block of
    each factor that was fixed. The checksum is that of the file. A run records its assignment's file name and the checksum of
    what the agent read, which is another one where the launcher rewords the text (agents/strength_texts.py)."""
    folder, files = inst.path / "assignments", files_of(s, r, seed)
    listed = folder / f"{s.name}_{seed}.csv"
    if there := [f for f in (*files, listed.name) if os.path.lexists(folder / f)]:
        raise ValueError(f"{folder / there[0]} is there already, and nothing is overwritten. Give another --seed, or none")
    folder.mkdir(exist_ok=True)
    lines = []
    for n, (file, blocks) in enumerate(zip(files, r.rows), 1):
        text = s.text(blocks)
        with open(folder / file, "x", encoding="utf-8") as f:
            f.write(text)
        lines.append([n, file, s.role, s.store, s.name, hashlib.sha256(text.encode()).hexdigest(), *(blocks.get(x, "") for x in s.factors)])
    with open(listed, "x", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([[*COLUMNS, *s.factors], *lines])
    return listed


def report(s: AssignmentSet, r: Round, seed: int) -> Iterator[str]:
    """The round for the owner: its list, how often each block comes up, and the pairs it leaves out."""
    n = len(r.rows)
    yield f"{n} session{'s' if n > 1 else ''} from {s.name} (role {s.role}, store {s.store}), seed {seed}, in the order to run:"
    yield ""
    table = [["file", *s.factors], *([file, *(blocks.get(x, "-") for x in s.factors)] for file, blocks in zip(files_of(s, r, seed), r.rows))]
    widths = [max(map(len, column)) for column in zip(*table)]
    for row in table:
        yield "  " + "  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip()
    yield ""
    for factor, blocks in s.factors.items():
        yield f"{factor}: fixed in {sum(factor in row for row in r.rows)}: " + ", ".join(
            f"{b} {sum(row.get(factor) == b for row in r.rows)}" for b in blocks)
    if r.never_met:
        enough = enough_sessions(s, r, seed)
        yield (f"{r.never_met} of {r.pairs} pairs of blocks are left out."
               + (f" {enough} sessions with this seed would leave none out." if enough else ""))
    elif r.pairs:
        yield f"All {r.pairs} pairs of blocks come up at least once."
