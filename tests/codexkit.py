"""Help for the tests of the Codex provider: a login that is nobody's, a stand-in for the model that
follows a script, and the real Codex CLI held to this machine."""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

from engine.agents.codex import StandIn, made_up_login

SECRET = "kept-to-the-login-file"           # in every part of the login that must never be seen anywhere else

# Runs the Codex on the PATH with no TCP connection allowed but to the stand-in that its settings name.
OFFLINE = '''#!{python}
import ctypes, os, re, struct, sys
from pathlib import Path
settings = Path(os.environ["CODEX_HOME"], "config.toml")
port = re.search(r'openai_base_url = "http://127.0.0.1:(\\d+)/', settings.read_text() if settings.exists() else "")
libc = ctypes.CDLL(None, use_errno=True)
rules = struct.pack("QQ", 0, 2)
fd = libc.syscall(444, rules, len(rules), 0)
assert fd >= 0, "no Landlock for connections on this machine"
if port:
    assert libc.syscall(445, fd, 2, struct.pack("QQ", 2, int(port[1])), 0) == 0
assert libc.prctl(38, 1, 0, 0, 0) == 0 and libc.syscall(446, fd, 0) == 0
os.execvp("codex", ["codex", *sys.argv[1:]])
'''


def offline_codex(folder: Path) -> Path | None:
    """The real Codex behind that wall, or None where it is not installed."""
    if shutil.which("codex") is None:
        return None
    folder.mkdir(parents=True, exist_ok=True)
    script = folder / "codex-offline"
    script.write_text(OFFLINE.replace("{python}", sys.executable))
    script.chmod(0o755)
    return script


def make_login(folder: Path) -> Path:
    folder.mkdir(mode=0o700, parents=True)
    login = folder / "auth.json"
    login.write_text(made_up_login().replace("made-up", SECRET))
    os.chmod(login, 0o600)
    return folder


def call(name: str, arguments: dict, space: str | None = "mcp__research") -> dict:
    return {"type": "function_call", "name": name, "arguments": json.dumps(arguments), **({"namespace": space} if space else {})}


class Script(StandIn):
    """Answers with the steps given, the last one again and again: a list of calls or texts for one
    reply, a status with a body (and headers), or a number of seconds to wait before "Done."."""

    def __init__(self, *steps):
        self.steps = steps

    def reply(self, number: int) -> tuple:
        step = self.steps[min(number, len(self.steps)) - 1]
        if isinstance(step, (int, float)):
            time.sleep(step)
            step = ["Done."]
        if isinstance(step, tuple):
            status, body, *headers = step
            return status, json.dumps(body).encode(), "application/json", *headers
        items = [dict(s, id=f"f{number}-{i}", call_id=f"c{number}-{i}") if isinstance(s, dict) else
                 {"type": "message", "id": f"m{number}-{i}", "role": "assistant", "content": [{"type": "output_text", "text": s}]}
                 for i, s in enumerate(step)]
        return self.said(items, {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 700}, "output_tokens": 50,
                                 "output_tokens_details": {"reasoning_tokens": 20}, "total_tokens": 1050})
