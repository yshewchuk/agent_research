"""A stand-in for the `codex` executable, for machines without it. It does what Codex 0.180.0 does as far
as the engine can tell: it reads the config.toml of its home, starts the tool server named there, sends
the model the same kind of request, makes the calls the model asks for, and writes the same events and
the same record of the conversation. The tests run on it and, where it is installed, on Codex itself.

`install` puts a copy into a folder, with `odd`: what it should do that Codex should not.
    version         another version number
    tool, text      one tool more, or one text more, for the model
    late_text       a text given to the model after its first reply
    event, record   an event, or a line of the record, written after the first reply
    silent          never says what the model was given
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import stat
import sys
import time
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

NOT_SENT = {"default", "exclusiveMinimum", "maxItems", "maxLength", "maximum", "minItems", "minLength", "minimum", "pattern"}
EFFORTS = [{"effort": e} for e in ("low", "medium", "high", "xhigh")]
MODELS = {"models": [{"slug": "gpt-6.2-sol", "use_responses_lite": True, "visibility": "list", "supported_reasoning_levels": EFFORTS},
                     {"slug": "gpt-5.5", "use_responses_lite": False, "visibility": "list", "supported_reasoning_levels": EFFORTS}]}
CAUSES = {"usage_limit_reached": "usage_limit_exceeded", 400: "bad_request", 401: "unauthorized"}


def install(folder: Path, **odd) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "codex-stub"
    target.write_text(f"#!{sys.executable}\n" + Path(__file__).read_text())
    target.chmod(target.stat().st_mode | stat.S_IXUSR)
    (folder / "odd.json").write_text(json.dumps(odd))
    return target


def emit(event: dict) -> None:
    print(json.dumps(event), flush=True)


def sent(schema):
    if isinstance(schema, dict):
        return {k: {n: sent(p) for n, p in v.items()} if k == "properties" else sent(v) for k, v in schema.items() if k not in NOT_SENT}
    return [sent(v) for v in schema] if isinstance(schema, list) else schema


def message(role: str, text: str) -> dict:
    return {"type": "message", "role": role, "content": [{"type": "input_text", "text": text}]}


class Conversation:
    def __init__(self, home: Path, config: dict, prompt: str, odd: dict):
        self.home, self.config, self.prompt, self.odd, self.items = home, config, prompt, odd, 0
        folder = home / "sessions" / time.strftime("%Y/%m/%d")
        folder.mkdir(parents=True)
        self.file = open(folder / "rollout-1.jsonl", "a")

    def record(self, kind: str, payload: dict) -> None:
        self.file.write(json.dumps({"type": kind, "payload": payload}) + "\n")
        self.file.flush()

    def item(self, kind: str, started: bool = False, number: int | None = None, **fields) -> int:
        number = self.items if number is None else number
        self.items = max(self.items, number + 1)
        emit({"type": "item.started" if started else "item.completed", "item": {"id": f"item_{number}", "type": kind, **fields}})
        return number

    async def hold(self) -> int:
        from mcp import Client, StdioServerParameters

        about = self.config["mcp_servers"]["research"]
        async with Client(StdioServerParameters(command=about["command"], args=about["args"], env=about["env"])) as client:
            tools = [{"type": "function", "name": t.name, "description": t.description, "strict": False, "parameters": sent(t.input_schema)}
                     for t in (await client.list_tools()).tools if t.name in about["enabled_tools"]]
            own = [{"type": "function", "name": n, "description": "", "parameters": {}} for n in (
                "list_mcp_resources", "list_mcp_resource_templates", "read_mcp_resource", *([self.odd["tool"]] if "tool" in self.odd else []))]
            history = [
                {"type": "additional_tools", "role": "developer", "tools": [
                    {"type": "namespace", "name": "functions", "description": "", "tools": own},
                    {"type": "namespace", "name": "mcp__research", "description": "Tools in the mcp__research namespace.", "tools": tools}]},
                message("developer", Path(self.config["model_instructions_file"]).read_text().strip()),
                *([message("developer", self.odd["text"])] if "text" in self.odd else []), message("user", self.prompt)]
            emit({"type": "thread.started", "thread_id": "t"})
            emit({"type": "turn.started"})
            if self.odd.get("silent"):
                time.sleep(600)
            for item in history:
                self.record("response_item", item)
            model, effort = self.config["model"], self.config["model_reasoning_effort"]
            self.record("turn_context", {"model": model, "effort": effort, "approval_policy": self.config["approval_policy"], "cwd": os.getcwd()})
            totals: dict[str, int] = {}
            while True:
                try:
                    request = urllib.request.Request(self.config["openai_base_url"] + "/responses", method="POST", data=json.dumps(
                        {"model": model, "input": history, "reasoning": {"effort": effort}, "stream": True}).encode())
                    with urllib.request.urlopen(request) as reply:
                        events = [json.loads(line[6:]) for line in reply.read().decode().splitlines() if line.startswith("data: ")]
                except urllib.error.HTTPError as e:
                    return self.failed(e)
                given = [e["item"] for e in events if e["type"] == "response.output_item.done"]
                calls = [i for i in given if i["type"] == "function_call"]
                history += given
                for item in given:
                    self.record("response_item", item)
                    if item["type"] == "message":
                        self.item("agent_message", text=item["content"][0]["text"])
                usage = self.spent(events[-1]["response"]["usage"], totals)
                self.record("token_usage_record", {"model": model, "usage": usage})
                if "late_text" in self.odd:
                    self.record("response_item", message("user", self.odd["late_text"]))
                if "record" in self.odd:
                    self.record("response_item", self.odd["record"])
                if "event" in self.odd:
                    emit(self.odd["event"])
                for each in calls:
                    history.append(await self.call(client, each))
                if not calls:
                    emit({"type": "turn.completed", "usage": totals})
                    return 0

    @staticmethod
    def spent(usage: dict, totals: dict) -> dict:
        one = {"input_tokens": usage["input_tokens"], "cached_input_tokens": (usage.get("input_tokens_details") or {}).get("cached_tokens", 0),
               "cache_write_input_tokens": 0, "output_tokens": usage["output_tokens"],
               "reasoning_output_tokens": (usage.get("output_tokens_details") or {}).get("reasoning_tokens", 0)}
        for k, v in one.items():
            totals[k] = totals.get(k, 0) + v
        return one

    async def call(self, client, asked: dict) -> dict:
        if asked.get("namespace") != "mcp__research":
            if asked["name"] == "list_mcp_resources":
                self.item("mcp_tool_call", server="codex", tool=asked["name"], arguments={}, status="completed", error=None,
                          result={"content": [{"type": "text", "text": '{"resources":[]}'}]})
            else:
                self.item("tool_call", tool=asked["name"])
            output = "unsupported call"
        else:
            about = dict(server="research", tool=asked["name"], arguments=json.loads(asked["arguments"]))
            number = self.item("mcp_tool_call", started=True, **about, result=None, error=None, status="in_progress")
            reply = await client.call_tool(asked["name"], about["arguments"])
            content = [b.model_dump(by_alias=True, exclude_none=True) for b in reply.content]
            self.item("mcp_tool_call", number=number, **about, result={"content": content}, error=None,
                      status="failed" if reply.is_error else "completed")
            output = [{"type": "input_text", "text": "Wall time: 0.1 seconds\nOutput:"}, *(
                {"type": "input_text", "text": b["text"]} if b["type"] == "text" else
                {"type": "input_image", "image_url": f"data:{b['mimeType']};base64,{b['data']}"} for b in content)]
        answer = {"type": "function_call_output", "call_id": asked["call_id"], "output": output}
        self.record("response_item", answer)
        return answer

    def failed(self, error: urllib.error.HTTPError) -> int:
        about = json.loads(error.read() or b"{}").get("error", {})
        cause = CAUSES.get(about.get("type")) or CAUSES.get(error.code) or {"response_too_many_failed_attempts": {"http_status_code": error.code}}
        if used := error.headers.get("x-codex-primary-used-percent"):
            self.record("event_msg", {"type": "token_count", "info": None, "rate_limits": {"primary": {
                "used_percent": float(used), "window_minutes": int(error.headers["x-codex-primary-window-minutes"]),
                "resets_at": int(error.headers["x-codex-primary-reset-at"])}, "secondary": None}})
        said = about.get("message", "")
        emit({"type": "error", "message": said})
        emit({"type": "turn.failed", "error": {"message": said}})
        self.record("event_msg", {"type": "task_complete", "error": {"message": said, "codex_error_info": cause}})
        return 1


def main() -> int:
    args, home = sys.argv[1:], Path(os.environ["CODEX_HOME"])
    odd = json.loads((Path(__file__).resolve().parent / "odd.json").read_text())
    if args == ["--version"]:
        print("codex-cli " + odd.get("version", "0.180.0"))
    elif args[:2] == ["debug", "models"]:
        print(json.dumps(MODELS))
    elif args[-2:] == ["login", "status"]:
        plan = json.loads((home / "auth.json").read_text())["auth_mode"] == "chatgpt"
        print("Logged in using ChatGPT" if plan else "Logged in using an API key - sk-1234", file=sys.stderr)
    else:
        assert args[:5] == ["exec", "--json", "--skip-git-repo-check", "--strict-config", "--"] and len(args) == 6
        config = tomllib.loads((home / "config.toml").read_text())
        assert re.match(r"http://127\.0\.0\.1:\d+/v1$", config["openai_base_url"]), "the stub only talks to this machine"
        return asyncio.run(Conversation(home, config, args[5], odd).hold())
    return 0


if __name__ == "__main__":
    sys.exit(main())
