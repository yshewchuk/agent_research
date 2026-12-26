"""What agents asked for with `request_tool`, for the survey of sessions (session_survey.py): the
single wishes in each request, and wishes in nearly the same words together.

A request often holds two or three numbered wishes, so it is split first (`wishes_of`). What a wish is
about is told by its title and its first sentences. The rest, how the thing would work, reads much the
same in every request. `alike` then joins wishes under three rules:

- Words that many wishes use count for little, and masked names, ids and numbers for nothing.
- A wish joins a group when it is like the group as a whole, on average over all its members. That it is
  like one member is not enough, for so a chain of small steps would tie together what has nothing in common.
- When in doubt they stay apart: many small groups are easier to read than one mixed group.

It goes by wording only. The same wish in other words can stand in two groups, and a group can hold
two things that are told in the same words. So a large group that is not plainly about one thing is
shown with its most different titles (`most_different`).
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

from ..toolrequests import COMMON_WORDS

LIKE = 0.35                  # how alike two groups must be to be joined: 0 is no word in common, 1 the same words
LARGE, SURE = 5, 0.6         # a group of so many wishes counts as being about one thing if each two are at least so alike
TITLE = 3.0                  # a word of the title counts for so many of the text's
EVERYWHERE = 0.3             # what a word counts that every wish holds; one that few hold counts for up to 7
MAX_WISH = 300               # characters of the text that are compared: what is wanted stands first
SHORT_WORDS = frozenset("all and any are but can for get has how its let may new not now off one our out per see set the too two use via was way who why yes yet".split())
ENDING = re.compile(r"(?<=\w{3})(?:ations?|ings?|ies|ed|es|ly|al|s|e|y)$")
NUMBERED = re.compile(r"(?:(?<=\s)|^)(?:\((\d|[a-h])\)|(\d|[a-h])[.):](?=\s))\s*")
SPOKEN = re.compile(r"(?:(?<=[.!?;:,]\s)(?:and\s+)?|^)(first|second|third|fourth|fifth)(?:ly)?[,:]\s+", re.I)
BULLET = re.compile(r"^[ \t]*[-*\u2022][ \t]+", re.M)
PARTS_OF_ONE = re.compile(r"\b(?:return\w*|outputs?|inputs?|repl(?:y|ies)|come back|comes back|columns?|rows?|steps?|arguments?|parameters?|contain\w*|reports?)"
                          r"(?:\W+\w+){0,3}\W*$", re.I)         # before a list of what one thing takes or gives
HEAD = re.compile(r"([^.:;?!]{3,80}):\s+(?=\S)")
ORDER = {**{str(n): n for n in range(1, 9)}, **{c: n for n, c in enumerate("abcdefgh", 1)},
         **{w: n for n, w in enumerate(("first", "second", "third", "fourth", "fifth"), 1)}}


def _marks(text: str, pattern: re.Pattern) -> list[re.Match]:
    """The marks that count 1, 2, 3 and so on through the text: other figures in it are none."""
    found: list[re.Match] = []
    for m in pattern.finditer(text):
        if ORDER.get(next(g for g in m.groups() if g).lower()) == len(found) + 1:
            found.append(m)
    return found


def wishes_of(title: str, need: str) -> list[tuple[str, str]]:
    """The wishes in one request, each as (title, text). A request that numbers or lists several, each
    in two words at least, is cut there; each part goes by its own words, and what stands before the first
    is left out. A list of what one thing takes or returns is not cut."""
    for marks in (_marks(need, NUMBERED), _marks(need, SPOKEN), list(BULLET.finditer(need))):
        parts = [need[m.end():after].strip(" \n;,") for m, after in zip(marks, [*(m.start() for m in marks[1:]), None])]
        if len(parts) > 1 and all(len(words(p)) >= 2 for p in parts) and not PARTS_OF_ONE.search(need[:marks[0].start()]):
            heads = [HEAD.match(p) for p in parts]
            return [(h.group(1), p[h.end():]) if h else ("", p) for h, p in zip(heads, parts)]
    return [(title, need)]


def words(text: str) -> set[str]:
    """The words that say what a text is about, without their endings, so that two forms of one word
    count as the same. What was masked is no word."""
    out = set()
    for w in re.findall(r"[^\W\d_]{3,}", re.sub(r"\[[a-z ]+\]", " ", text.casefold())):
        if w not in COMMON_WORDS and w not in SHORT_WORDS:
            while (shorter := ENDING.sub("", w)) != w:
                w = shorter
            out.add(w[:6])
    return out


def likeness(wishes: list[dict]) -> np.ndarray:
    """How alike each two wishes are, from 0 to 1, by the words of `title` and the first of `need`. A
    word counts for the less, the more of the wishes hold it."""
    held = []
    for w in wishes:
        held.append({**dict.fromkeys(words(w["need"][:MAX_WISH]), 1.0), **dict.fromkeys(words(w["title"]), TITLE)})
    known = {x: i for i, x in enumerate(sorted({x for h in held for x in h}))}
    many = Counter(x for h in held for x in h)
    table = np.zeros((len(wishes), max(1, len(known))))
    for i, h in enumerate(held):
        for x, n in h.items():
            table[i, known[x]] = n * (EVERYWHERE + np.log((1 + len(wishes)) / (1 + many[x])))
    size = np.linalg.norm(table, axis=1, keepdims=True)
    table = np.divide(table, size, out=np.zeros_like(table), where=size > 0)
    return table @ table.T


def alike(like: np.ndarray) -> list[list[int]]:
    """Wishes in groups, by their place. The two groups most alike, on average over all pairs of their
    members, are joined first, and none that are less alike than LIKE."""
    near, groups = like.copy(), {i: [i] for i in range(len(like))}
    np.fill_diagonal(near, -1.0)
    while len(groups) > 1:
        a, b = sorted(divmod(int(near.argmax()), len(near)))
        if near[a, b] < LIKE:
            break
        na, nb = len(groups[a]), len(groups[b])
        near[a] = near[:, a] = (na * near[a] + nb * near[b]) / (na + nb)
        near[b] = near[:, b] = -1.0
        near[a, a] = near[a, b] = near[b, a] = -1.0
        groups[a] += groups.pop(b)
    return [sorted(g) for g in groups.values()]


def most_alike(like: np.ndarray, group: list[int]) -> int:
    """The wish that stands for its group: the one most like all of it."""
    return group[int(like[np.ix_(group, group)].sum(axis=1).argmax())]


def most_different(like: np.ndarray, group: list[int], titles: list[str]) -> list[str]:
    """The three titles of a large group that are least alike, if some two of its wishes are less alike than
    SURE: then nothing shows that it is about one thing. None for any other group."""
    each = list({titles[i]: i for i in group}.values())
    if len(group) < LARGE or len(each) < 2 or like[np.ix_(group, group)].min() >= SURE:
        return []
    here = like[np.ix_(each, each)]
    a, b = divmod(int(here.argmin()), len(each))
    third = int(np.maximum(here[a], here[b]).argmin())
    return [titles[each[i]] for i in dict.fromkeys((a, b, third))]
