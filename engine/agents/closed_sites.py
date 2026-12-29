"""Asked by Claude Code before every search and every page of a session with web access (web_access.py): may it go ahead?

A session gets its own copy of this file, which is given the closed sites on its command line and the call on standard
input. Nothing else permits the two web tools, so a call goes ahead only when this script says so: when it fails, or is
missing, the call is refused. A search is sent on with the closed sites named, and the provider then leaves them out
of the results. A page is refused when its address leads to a closed site or names one anywhere, as the address of an
archived copy does. Only the standard library is used.
"""
import json
import re
import sys
import unicodedata
from urllib.parse import unquote

# strict on purpose: what these patterns and the program that fetches or searches could read differently is refused. ASCII
# alone: a letter such as the long s passes for an s when case is ignored, and a browser reads it as one
LABEL = r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?"
SITE = rf"(?:{LABEL}\.)+(?:[a-z]{{2,}}|xn--[a-z0-9-]*[a-z0-9])"
ADDRESS = re.compile(rf"https?://({SITE})\.?(?::\d+)?(?:[/?#]\S*)?", re.IGNORECASE | re.ASCII)
ONLY = re.compile(rf"{SITE}(?:/\S*)?", re.IGNORECASE | re.ASCII)
PRIVATE = ("local", "localhost", "internal", "lan", "home", "arpa", "test")
CLOSED = "This site is closed to this session. Look for what you need on another one."
PLAIN = "Give a public address in full, such as https://www.example.org/page: a site's name, not a number, with no user name."
BARE = "Name each site to search as in example.org, with nothing before it."


def below(site: str, other: str) -> bool:
    return site == other or site.endswith("." + other)


def names_one(address: str, closed: list[str]) -> bool:
    """Whether a closed site is named anywhere in an address. It is decoded twice, for an address that stands inside
    another one, and signs that a browser takes for the usual letters and dots, or for nothing, are read as it does."""
    text = unicodedata.normalize("NFKC", unquote(unquote(address))).lower().replace("\u3002", ".")
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    return re.search(rf"(?<![a-z0-9-])({'|'.join(map(re.escape, closed)) or '(?!)'})(?![a-z0-9-])", text) is not None


def refused(address: str, closed: list[str]) -> str | None:
    """Why a page may not be opened, or None. The engine's own tools ask this too (tools/web.py)."""
    found = ADDRESS.fullmatch(address)
    if "\\" in address or not found or found[1].lower().rsplit(".", 1)[1] in PRIVATE:
        return PLAIN
    return CLOSED if names_one(address, closed) else None


def answer(call: dict, closed: list[str]) -> dict:
    """What Claude Code is told about one call."""
    asked = dict(call["tool_input"])
    if call["tool_name"] == "WebSearch":
        if only := [str(site) for site in asked.get("allowed_domains") or []]:
            # a search takes either the sites to stay on or the sites to leave out, never both
            if any(names_one(site, closed) or below(c, site.split("/")[0].lower()) for site in only for c in closed):
                return {"permissionDecision": "deny", "permissionDecisionReason": CLOSED}
            if not all(ONLY.fullmatch(site) for site in only):
                return {"permissionDecision": "deny", "permissionDecisionReason": BARE}
        elif closed:
            asked.pop("allowed_domains", None)
            asked["blocked_domains"] = sorted({*closed, *(asked.get("blocked_domains") or [])})
        return {"permissionDecision": "allow", "updatedInput": asked}
    if call["tool_name"] != "WebFetch":
        raise ValueError("not a web tool")
    why = refused(asked["url"], closed)
    return {"permissionDecision": "deny", "permissionDecisionReason": why} if why else {"permissionDecision": "allow"}


if __name__ == "__main__":
    try:
        said = json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", **answer(json.load(sys.stdin), [c for c in sys.argv[1].split(",") if c])}})
    except Exception:  # noqa: BLE001 - whatever it is, the call must not go ahead
        sys.exit(1)      # no answer: Claude Code falls back to its permission mode, which refuses
    print(said)
