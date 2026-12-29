"""A stand-in for the `claude` executable, for the launcher's tests. It never calls a model
or the network.

`install` copies this file into a folder as an executable script and writes the scenario it
should play beside it. Run as a script, it reads that scenario, records what it was started
with (arguments, environment, working directory) in `observed-<pid>.json` beside itself, and
writes stream-json events to standard output the way Claude Code does.

Scenario keys:
    mode         "tools": connect to the MCP server named in --mcp-config for real, list its
                 tools and make the calls in `calls`;
                 "fake": make up the init event from `tools` and never start the server
    tools        (fake) the tool names the init event lists
    extra_tools  names added to the tool list in either mode, e.g. ["Bash"]
    calls        (tools) [[tool, input], ...]; an input value "{last_trial_id}" is replaced by the
                 trial id of the latest reply that had one, so a script can register what it tested.
                 Use "$last_test" for the previous test_signal trial_id.
                 WebSearch and WebFetch are answered without the network: a third item gives the answer as
                 {"text", "links", "code"}. Like Claude Code, the stub asks the script named in
                 --settings first, and refuses the call unless that script allows it.
    calls_by_strategy  (tools) choose a list of calls by the strategy id in the assignment
    init         fields that replace parts of the init event (e.g. {"permissionMode": "default"})
    extra_events (fake) events, or raw lines, written after the init event
    no_init      true: say nothing at all
    then         "finish" (default), "hang" (sleep for a long time) or "exit" (stop without a result)
    result       fields that replace parts of the result event
"""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

SERVER = "research"


def install(folder: Path, scenario: dict, python: str = sys.executable) -> Path:
    """Put an executable copy of this stub, and its scenario, into `folder`. Returns the executable."""
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "claude-stub"
    target.write_text(f"#!{python}\n" + Path(__file__).read_text())
    target.chmod(target.stat().st_mode | stat.S_IXUSR)
    set_scenario(folder, scenario)
    return target


def set_scenario(folder: Path, scenario: dict) -> None:
    (folder / "scenario.json").write_text(json.dumps(scenario))


def observed(folder: Path) -> list[dict]:
    """What each started stub recorded, oldest first."""
    files = sorted(folder.glob("observed-*.json"), key=lambda f: f.stat().st_mtime)
    return [json.loads(f.read_text()) for f in files]


def emit(event: dict) -> None:
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()


def option(argv: list[str], name: str) -> str | None:
    return argv[argv.index(name) + 1] if name in argv else None


def init_event(argv: list[str], tools: list[str], scenario: dict) -> dict:
    event = {"type": "system", "subtype": "init", "cwd": os.getcwd(), "session_id": "stub-session", "tools": tools,
             "mcp_servers": [{"name": SERVER, "status": "connected"}], "model": option(argv, "--model"),
             "permissionMode": option(argv, "--permission-mode"), "slash_commands": [], "apiKeySource": "none",
             "claude_code_version": "stub", "agents": [], "skills": [], "plugins": []}
    event.update(scenario.get("init") or {})
    return event


def result_event(scenario: dict, turns: int, text: str) -> dict:
    event = {"type": "result", "subtype": "success", "is_error": False, "duration_ms": 1200, "num_turns": turns,
             "result": text, "total_cost_usd": 0.0123, "usage": {"input_tokens": 100, "output_tokens": 20},
             "permission_denials": [], "session_id": "stub-session"}
    event.update(scenario.get("result") or {})
    return event


def web_call(argv: list[str], tool: str, tool_input: dict, given: dict) -> dict:
    """The event that answers a web call, once the script named in --settings has allowed it."""
    hook, = json.loads(Path(option(argv, "--settings")).read_text())["hooks"]["PreToolUse"][0]["hooks"]
    asked = subprocess.run([hook["command"], *hook["args"]], input=json.dumps({"tool_name": tool, "tool_input": tool_input}),
                           capture_output=True, text=True)
    said = json.loads(asked.stdout)["hookSpecificOutput"] if asked.returncode == 0 else {}
    if said.get("permissionDecision") != "allow":
        return {"text": said.get("permissionDecisionReason", "denied"), "is_error": True}
    closed = said.get("updatedInput", {}).get("blocked_domains", [])
    links = [{"title": "t", "url": u} for u in given.get("links", []) if not any(c in u for c in closed)]
    result = {"results": [{"content": links}]} if tool == "WebSearch" else {"code": given.get("code", 200)}
    return {"text": given.get("text", ""), "is_error": False, "result": result}


async def play_with_server(argv: list[str], scenario: dict) -> None:
    from mcp import Client, StdioServerParameters

    config = json.loads(Path(option(argv, "--mcp-config")).read_text())["mcpServers"][SERVER]
    params = StdioServerParameters(command=config["command"], args=config["args"], env=config.get("env"))
    async with Client(params) as client:
        names = [f"mcp__{SERVER}__{t.name}" for t in (await client.list_tools()).tools]
        names += [name for name in (option(argv, "--tools") or "").split(",") if name]
        emit(init_event(argv, names + list(scenario.get("extra_tools") or []), scenario))
        turns = 0
        calls = scenario.get("calls") or []
        if "calls_by_strategy" in scenario:
            calls, = [steps for sid, steps in scenario["calls_by_strategy"].items() if sid in option(argv, "-p")]
        last_trial = last_test = None
        for number, (tool, tool_input, *given) in enumerate(calls, 1):
            if tool_input.get("trial_id") == "$last_test":
                tool_input = dict(tool_input, trial_id=last_test)
            turns += 1
            use_id = f"toolu_{number:02d}"
            if tool in ("WebSearch", "WebFetch"):
                emit({"type": "assistant", "message": {"role": "assistant", "content": [
                    {"type": "tool_use", "id": use_id, "name": tool, "input": tool_input}]}})
                answer = web_call(argv, tool, tool_input, *given or [{}])
                emit({"type": "user", "message": {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": use_id, "is_error": answer["is_error"], "content": answer["text"]}]},
                    "tool_use_result": answer.get("result") or "Error: " + answer["text"]})
                continue
            tool_input = {k: last_trial if v == "{last_trial_id}" else v for k, v in tool_input.items()}
            emit({"type": "assistant", "session_id": "stub-session", "message": {
                "role": "assistant", "content": [{"type": "text", "text": f"Calling {tool}."},
                                                 {"type": "tool_use", "id": use_id, "name": f"mcp__{SERVER}__{tool}",
                                                  "input": tool_input}]}})
            reply = await client.call_tool(tool, tool_input)
            if tool == "test_signal":
                last_test = json.loads(reply.content[0].text).get("trial_id")
            content = []
            for block in reply.content:
                if block.type == "text":
                    content.append({"type": "text", "text": block.text})
                    try:
                        last_trial = json.loads(block.text).get("trial_id") or last_trial
                    except (ValueError, AttributeError):
                        pass
                elif block.type == "image":
                    content.append({"type": "image", "source": {"type": "base64", "media_type": block.mime_type,
                                                                "data": block.data}})
            # as Claude Code does, the result is given twice: in the message and beside it
            emit({"type": "user", "session_id": "stub-session", "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": use_id, "is_error": bool(reply.is_error), "content": content}]},
                "tool_use_result": {"content": content}})
        finish(scenario, turns + 1)


def finish(scenario: dict, turns: int) -> None:
    then = scenario.get("then", "finish")
    if then == "hang":
        time.sleep(600)
    if then == "exit":
        sys.exit(3)
    text = scenario.get("final_text", "Final report: nothing held up.")
    emit({"type": "assistant", "session_id": "stub-session",
          "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}})
    emit(result_event(scenario, turns, text))


def main() -> int:
    here = Path(__file__).resolve().parent
    scenario = json.loads((here / "scenario.json").read_text())
    argv = sys.argv[1:]
    system_prompt = option(argv, "--system-prompt-file")
    mcp_config = option(argv, "--mcp-config")
    record = {
        "pid": os.getpid(), "argv": argv, "env": dict(os.environ), "cwd": os.getcwd(),
        "cwd_entries": sorted(os.listdir(".")), "stdin": sys.stdin.read(),
        "system_prompt": Path(system_prompt).read_text() if system_prompt else None,
        "mcp_config": json.loads(Path(mcp_config).read_text()) if mcp_config else None,
        "private_dir": str(Path(mcp_config).parent) if mcp_config else None,
    }
    (here / f"observed-{os.getpid()}.json").write_text(json.dumps(record))
    if scenario.get("no_init"):
        time.sleep(600)
        return 0
    if scenario.get("mode") == "tools":
        import anyio

        anyio.run(play_with_server, argv, scenario)
        return 0
    emit(init_event(argv, list(scenario.get("tools") or []) + list(scenario.get("extra_tools") or []), scenario))
    for extra in scenario.get("extra_events") or []:
        if isinstance(extra, str):
            sys.stdout.write(extra + "\n")
            sys.stdout.flush()
        else:
            emit(extra)
    finish(scenario, 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
