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
from urllib.parse import unquote

# strict on purpose: what this pattern and the program that fetches the page could read differently is refused
ADDRESS = re.compile(r"https?://([a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:[a-z]{2,}|xn--[a-z0-9-]+))\.?(?::\d+)?(?:[/?#]\S*)?", re.IGNORECASE)
PRIVATE = ("local", "localhost", "internal", "lan", "home", "arpa", "test")
CLOSED = "This site is closed to this session. Look for what you need on another one."
PLAIN = "Give a public address in full, such as https://www.example.org/page: a site's name, not a number, with no user name."


def below(site: str, other: str) -> bool:
    return site == other or site.endswith("." + other)


def answer(call: dict, closed: list[str]) -> dict:
    """What Claude Code is told about one call."""
    asked = dict(call["tool_input"])
    if call["tool_name"] == "WebSearch":
        if only := [str(site).lower().strip(". ") for site in asked.get("allowed_domains") or []]:
            # a search takes either the sites to stay on or the sites to leave out, never both
            if any(below(site.split("/")[0], c) or below(c, site.split("/")[0]) for site in only for c in closed):
                return {"permissionDecision": "deny", "permissionDecisionReason": CLOSED}
        elif closed:
            asked.pop("allowed_domains", None)
            asked["blocked_domains"] = sorted({*closed, *(asked.get("blocked_domains") or [])})
        return {"permissionDecision": "allow", "updatedInput": asked}
    if call["tool_name"] != "WebFetch":
        raise ValueError("not a web tool")
    address = ADDRESS.fullmatch(asked["url"])
    if "\\" in asked["url"] or not address or address[1].lower().rsplit(".", 1)[1] in PRIVATE:
        return {"permissionDecision": "deny", "permissionDecisionReason": PLAIN}
    # decoded twice, for an address that stands inside another one
    if re.search(rf"(?<![a-z0-9-])({'|'.join(map(re.escape, closed)) or '(?!)'})(?![a-z0-9-])", unquote(unquote(asked["url"])).lower()):
        return {"permissionDecision": "deny", "permissionDecisionReason": CLOSED}
    return {"permissionDecision": "allow"}


if __name__ == "__main__":
    try:
        said = json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", **answer(json.load(sys.stdin), [c for c in sys.argv[1].split(",") if c])}})
    except Exception:  # noqa: BLE001 - whatever it is, the call must not go ahead
        sys.exit(1)      # no answer: Claude Code falls back to its permission mode, which refuses
    print(said)
