"""One benchmark session over Chat Completions. Only the launcher holds the key.
The API sees function definitions from a checked MCP connection and replies from that connection.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import re
import time
from collections import Counter
from datetime import date
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlsplit

import httpx2
from mcp import Client, StdioServerParameters

from . import SERVER_NAME
from .launcher import POLL_SECONDS, Session, without_pictures
from .settings import BenchAPI, Budget

PREFIX = f"mcp__{SERVER_NAME}__"
PAUSES = (1, 2, 4, 8, 16, 32, 60, 60)
# The longest wait a host may ask for. A limit per minute has passed by then. A host that asks for more is out for
# longer than a session should stand still, and another may answer sooner.
LONGEST_WAIT = 60
# Seconds without any answer after which a request counts as stalled. At its time limit a sound session is
# usually waiting for a reply too, so waiting alone says nothing about the provider.
STALLED = 300
# Sent with every OpenRouter request. No setting reaches these.
RULES = dict(data_collection="deny", zdr=True, require_parameters=True)
ABOUT_THE_REQUEST = (400, 413, 422)      # refusals of what was sent, such as a conversation longer than the model takes


class Failure(Exception):
    """A safe explanation. Never include headers, response bodies or exception text."""


class ProviderFailure(Failure):
    """The API gave no usable reply, whatever the agent did."""


class Waiting:
    """The request a session is waiting for: when it was first sent, and whether a try of it failed."""
    since: float | None = None
    failed = False

    def on_provider(self) -> bool:
        return self.since is not None and (self.failed or time.monotonic() - self.since >= STALLED)


def _request(api: BenchAPI, model: str, messages: list, tools: list) -> dict:
    # Keep the prefix stable across turns for providers with automatic prompt caching.
    body = dict(model=model, messages=messages, tools=tools, stream=False)
    if api.provider == "openrouter":
        body["plugins"] = [{"id": "web", "enabled": False}]
        body["provider"] = dict(RULES, allow_fallbacks=False)
        if api.hosts:
            # `only` is the wall: what falls back goes to another host of the list, in its order
            body["provider"].update(only=list(api.hosts), order=list(api.hosts), allow_fallbacks=True)
        if model.startswith("anthropic/"):
            body["cache_control"] = {"type": "ephemeral"}
        elif model.startswith(("qwen/", "deepseek/")):
            # A moving breakpoint on hosts that need an explicit one.
            last = messages[-1]
            if isinstance(last["content"], str):
                part = dict(type="text", text=last["content"], cache_control={"type": "ephemeral"})
                body["messages"] = [*messages[:-1], dict(last, content=[part])]
    return body


def _retry_delay(header: str, fallback: float) -> float:
    """Retry-After is a number of seconds or an HTTP date."""
    try:
        if header.isdecimal():
            return int(header)
        return max(0, parsedate_to_datetime(header).timestamp() - time.time())
    except (ValueError, OverflowError, OSError):
        return fallback


async def _reply(http, api: BenchAPI, body: dict, waiting: Waiting) -> dict:
    """`waiting` is kept up to date for a session that is stopped before the reply comes."""
    waiting.since, waiting.failed = time.monotonic(), False
    for pause in (*PAUSES, None):
        retry_after = ""
        try:
            response = await http.post(api.base_url + "/chat/completions", json=body,
                                       headers={"Authorization": "Bearer " + api.key})
            status = response.status_code
            if status == 200:
                doc = response.json()
                if not isinstance(doc, dict) or api.key in json.dumps(doc, ensure_ascii=False):
                    raise ProviderFailure("unsafe or invalid API reply")
                if doc.get("error") is None:
                    waiting.since = None
                    return doc
                status = doc["error"].get("code")
            if not isinstance(status, int) or not 100 <= status <= 599:
                raise ProviderFailure("invalid API response")
            problem = f"API error {status}"
            retry_after = response.headers.get("Retry-After", "").strip()
            if status not in (408, 429) and status < 500:
                raise (Failure if status in ABOUT_THE_REQUEST else ProviderFailure)(problem)
        except (httpx2.TransportError, ValueError):
            problem = "connection failed or incomplete API reply"
        waiting.failed = True
        if pause is None:
            raise ProviderFailure(problem + " after retries")
        # never less than the pause: a host that keeps answering "in a second" would use up every try at once
        await asyncio.sleep(min(max(_retry_delay(retry_after, pause), pause), LONGEST_WAIT) if retry_after else pause)


async def _same_model(http, api: BenchAPI, requested: str, returned: str) -> bool:
    if returned == requested:
        return True
    if api.provider == "openrouter":
        if requested.endswith(":free") and returned == requested.removesuffix(":free"):
            return True
        # Only consult the public catalog on a mismatch. It resolves aliases and variants.
        try:
            response = await http.get(f"{api.base_url}/model/{requested}", timeout=10)
            if response.status_code == 200:
                record = response.json()["data"]
                return returned in (record["id"], record.get("canonical_slug"))
        except (httpx2.HTTPError, ValueError, TypeError, KeyError):
            pass
        return False
    # Compatible APIs can expand a name like gpt-4.1 to a dated snapshot.
    stamp = r"-\d{4}-\d{2}-\d{2}"
    if not re.search(stamp + "$", requested) and re.fullmatch(re.escape(requested) + stamp, returned):
        try:
            date.fromisoformat(returned[-10:])
            return True
        except ValueError:
            pass
    return False


def _usage(doc: dict) -> tuple[dict, float | None]:
    u = doc["usage"]
    details = u.get("prompt_tokens_details") or {}
    read = details.get("cached_tokens") or 0
    written = details.get("cache_write_tokens") or 0
    counts = dict(input_tokens=u["prompt_tokens"] - read - written, cache_read_input_tokens=read,
                  cache_creation_input_tokens=written, output_tokens=u["completion_tokens"])
    if any(type(n) is not int or n < 0 for n in counts.values()):
        raise ProviderFailure("invalid token counts")
    cost = u.get("cost")
    if cost is not None and (type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0):
        raise ProviderFailure("invalid cost")
    return counts, cost


def _calls(calls: list, key: str) -> list[dict]:
    blocks, ids = [], set()
    for call in calls:
        fn, cid = call["function"], call["id"]
        if call["type"] != "function" or not isinstance(cid, str) or not cid or cid in ids:
            raise Failure("invalid tool call")
        ids.add(cid)
        try:
            args = json.loads(fn["arguments"])
        except (TypeError, ValueError):
            args = None
        if key in json.dumps(args, ensure_ascii=False):
            raise Failure("unsafe tool arguments")
        blocks.append(dict(type="tool_use", id=cid, name=PREFIX + fn["name"],
                           input=args if isinstance(args, dict) else None))
    return blocks


async def _call(client, block: dict, names: set, images: bool) -> tuple[dict, bool]:
    name, args = block["name"].removeprefix(PREFIX), block["input"]
    picture = None
    if name not in names or args is None:
        message = "unknown tool" if name not in names else "send arguments as a JSON object"
        doc = dict(status="rejected", rejection=dict(check="input", message=message))
        failed = True
    else:
        result = await client.call_tool(name, args)
        failed = result.is_error
        doc = json.loads(result.content[0].text)
        for item in result.content[1:]:
            if item.type == "image":
                if images:
                    picture = dict(type="image", source=dict(type="base64", media_type=item.mime_type, data=item.data))
                else:
                    doc["result"]["picture"] = "not attached because this model cannot take images"
    content = [dict(type="text", text=json.dumps(doc, ensure_ascii=False))]
    if picture:
        content.append(picture)
    # Bench evaluators have one submission. The other closing tools say so in their result.
    closing = name in ("report_nothing_found", "close_session", "decline", "nothing_to_evaluate")
    closed = doc.get("status") == "ok" and (
        name == "evaluate" or closing and doc["result"].get("assignment") == "closed")
    return dict(type="tool_result", tool_use_id=block["id"], content=content, is_error=failed), closed


def _return_tools(messages: list, results: list) -> None:
    # Tool messages take text. Send pictures in a user message after all matching replies.
    pictures = []
    for result in results:
        text, *images = result["content"]
        cid = result["tool_use_id"]
        messages.append(dict(role="tool", tool_call_id=cid, content=text["text"]))
        for image in images:
            source = image["source"]
            url = f"data:{source['media_type']};base64,{source['data']}"
            pictures.extend([dict(type="text", text=f"Chart from {cid}"), dict(type="image_url", image_url=dict(url=url))])
    if pictures:
        messages.append(dict(role="user", content=pictures))


def run_session(api: BenchAPI, model: str, role_text: str, prompt: str, server: dict, work: Path,
                expected: list[str], path: Path, session: Session, pictures: list, turns: int, budget: Budget,
                startup: float, clock: float, cancel) -> tuple[str, str]:
    messages = [dict(role="system", content=role_text), dict(role="user", content=prompt)]
    usage, hosts = Counter(), []
    spent, count = 0.0, 0
    response_model, waiting, lost = None, Waiting(), False

    def emit(event: dict) -> None:
        kept = without_pictures(event, pictures)
        transcript.write(json.dumps(kept, ensure_ascii=False) + "\n")
        transcript.flush()
        session.take(kept)

    async def chat(client, http, tools, names):
        nonlocal spent, count, response_model
        for count_turn in range(1, turns + 1):
            doc = await _reply(http, api, _request(api, model, messages, tools), waiting)
            count = count_turn
            tokens, cost = _usage(doc)
            usage.update(tokens)
            spent = None if cost is None or spent is None else spent + cost
            router = api.provider == "openrouter"
            host = doc.get("provider")
            if router and (not isinstance(host, str) or not host):
                raise ProviderFailure("OpenRouter did not identify the host")
            host = host if isinstance(host, str) else urlsplit(api.base_url).hostname
            hosts.append(host)
            returned = doc.get("model")
            if not isinstance(returned, str) or not re.fullmatch(r"[\w./:@+~-]{1,200}", returned):
                raise ProviderFailure("missing or invalid response model id")
            if response_model is None:
                if not await _same_model(http, api, model, returned):
                    raise ProviderFailure(f"requested model {model}, API returned {returned}")
                response_model = returned
            elif returned != response_model:
                raise ProviderFailure(f"requested model {model}, API switched from {response_model} to {returned}")
            if spent is None and (router or budget.max_usd is not None):
                raise ProviderFailure("the API did not report cost")
            choice = doc["choices"][0]
            reason, message = choice["finish_reason"], choice["message"]
            text = message.get("content")
            calls = message.get("tool_calls") or []
            blocks = [dict(type="text", text=text)] if isinstance(text, str) and text else []
            if reason == "length":
                emit(dict(type="assistant", message=dict(id=str(count), content=blocks, stop_reason="max_tokens")))
                raise Failure("API reply cut off at its token limit")
            if reason == "error":
                raise ProviderFailure("the host broke off its reply")
            if (reason != ("tool_calls" if calls else "stop") or message.get("role") != "assistant" or message.get("refusal")
                    or not (calls or blocks)):
                raise Failure("incomplete or refused API reply")
            uses = _calls(calls, api.key)
            emit(dict(type="assistant", host=host, cost_usd=cost, message=dict(
                id=str(count), model=response_model, content=blocks + uses, usage=tokens,
                stop_reason="tool_use" if calls else "end_turn")))
            if budget.max_usd is not None and spent >= budget.max_usd:
                return "budget", "the session reached its cost limit"
            if not calls:
                return "finished", ""
            # Return provider continuation fields only to the API. Keep them out of the transcript.
            fields = ("role", "content", "tool_calls", "reasoning_details", "reasoning_content")
            messages.append({k: message[k] for k in fields if k in message})
            results = []
            for use in uses:
                result, closed = await _call(client, use, names, api.images)
                emit(dict(type="user", message=dict(content=[result])))
                results.append(result)
                if closed:
                    break
            if closed:
                return "finished", "assignment closed"
            _return_tools(messages, results)
        return "turn_limit", "the session reached its limit of turns"

    async def run():
        nonlocal lost
        params = StdioServerParameters(command=server["command"], args=server["args"], env=server["env"], cwd=work)
        async with Client(params) as client:
            listing = await client.list_tools()
            names = [t.name for t in listing.tools]
            actual = [PREFIX + n for n in names]
            if client.server_info.name != SERVER_NAME or listing.next_cursor or sorted(actual) != sorted(expected):
                return "gate_failure", "unexpected MCP server or tools"
            tools = [dict(type="function", function=dict(name=t.name, description=t.description, parameters=t.input_schema))
                     for t in listing.tools]
            session.init = dict(type="system", subtype="init", model=model, provider=api.provider, tools=actual,
                                mcp_servers=[dict(name=SERVER_NAME, status="connected")], cwd=str(work))
            emit(session.init)
            # The session clock bounds reads, including a slow first token. A read timeout
            # would replay a request that may still be running and billable.
            timeout = httpx2.Timeout(None, connect=10)
            async with httpx2.AsyncClient(trust_env=False, follow_redirects=False, timeout=timeout) as http:
                try:
                    return await chat(client, http, tools, set(names))
                except Failure as e:
                    lost = isinstance(e, ProviderFailure)
                    return "error", str(e)

    async def watch():
        task = asyncio.create_task(run())
        while True:
            elapsed = time.monotonic() - clock
            limit = budget.max_minutes * 60
            if not session.init:
                limit = min(limit, startup)
            if cancel is not None and cancel.is_set():
                stop = "error", "the launcher was told to stop"
            elif elapsed >= limit:
                stop = ("time_limit", "the session exceeded its time limit") if session.init else (
                    "gate_failure", "the MCP server did not report its tools in time")
            else:
                done, _ = await asyncio.wait([task], timeout=min(POLL_SECONDS, limit - elapsed))
                if done:
                    return task.result()
                continue
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            return stop

    with open(os.open(path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600), "w", encoding="utf-8") as transcript:
        try:
            ended, detail = asyncio.run(watch())
            lost = lost or ended == "time_limit" and waiting.on_provider()
        except Exception:  # Never forward a transport exception, even to the log.
            ended, detail = ("error", "invalid API reply or MCP failure") if session.init else (
                "gate_failure", "could not verify MCP tools")
            lost = None                                       # which of the two it was is not known
        subtype = {"finished": "success", "turn_limit": "error_max_turns", "budget": "error_max_budget_usd"}
        emit(dict(type="result", subtype=subtype.get(ended, "error"), is_error=ended != "finished",
                  num_turns=count, total_cost_usd=spent, usage=dict(usage), hosts=hosts,
                  response_model=response_model, lost_to_provider=lost, result=session.final_text()))
    return ended, detail
