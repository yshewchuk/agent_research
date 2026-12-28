"""Benchmark providers. Only generated markets and a local HTTP server."""
import json
import threading
import time
from email.utils import formatdate
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from engine.agents import AgentError, STORES, api_session, bench
from engine.agents.bench_market import bench_market
from engine.agents.failed_calls import KEY as FAILED_CALLS
from engine.agents.launcher import Session, run_agent
from engine.agents.session_digest import read_transcript
from engine.agents.settings import BenchAPI, Budget
from engine.cli import main
from engine.config import ConfigError
from tests.agentkit import FINDER_TOOLS, make_instance
from tests.stores import set_config


@pytest.mark.parametrize("provider", ["openrouter", "openai-compatible", "codex"])
def test_other_providers_refused_before_run_or_trial(calibration_instance, provider, tmp_path, capsys):
    inst = calibration_instance
    set_config(inst, "agents", provider=provider)
    out = tmp_path / "trial"
    for store in STORES:
        for command, args in (("run", ["--assignment", "finder_open.md"]), ("trial", ["--out", str(out)])):
            assert main(["agent", command, "--instance", str(inst.path), "--role", "finder",
                         "--store", store, *args]) != 0
            assert "only allowed on markets made by agent bench" in capsys.readouterr().err
            assert not out.exists()


MODEL = "anthropic/test"
KEY = "only-for-the-local-fake"
SMALL = dict(bars=900, held_back=300, samples=100)


def reply(*calls, text=None, reason=None, host="one"):
    message = dict(role="assistant", content=text)
    if calls:
        message["tool_calls"] = [
            dict(id=f"c{i}", type="function", function=dict(name=name, arguments=args if isinstance(args, str)
                                                           else json.dumps(args)))
            for i, (name, args) in enumerate(calls)]
    return dict(model=MODEL, provider=host,
                choices=[dict(finish_reason=reason or ("tool_calls" if calls else "stop"), message=message)],
                usage=dict(prompt_tokens=100, completion_tokens=4, cost=0.01,
                           prompt_tokens_details=dict(cached_tokens=85, cache_write_tokens=5)))


@pytest.fixture
def api(monkeypatch):
    requests, replies = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            assert self.path == f"/v1/model/{MODEL}"
            assert "Authorization" not in self.headers
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(dict(data=dict(id=MODEL, canonical_slug=MODEL + "-20250101"))).encode())

        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            assert self.headers.get("Authorization") == "Bearer " + KEY
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            item = replies.pop(0) if replies else 400
            if item == "drop":
                return
            if item == "stall":
                time.sleep(1.5)            # longer than the session that waits for it
                return
            item, headers = item if isinstance(item, tuple) else (item, {})
            self.send_response(item if isinstance(item, int) else 200)
            for key, value in headers.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(item if isinstance(item, bytes) else json.dumps(item).encode())

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        worker.start()
        monkeypatch.setattr(api_session, "PAUSES", (0.001, 0.002, 0.004))
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", requests, replies
        finally:
            server.shutdown()
            worker.join()


def setup_api(tmp_path, monkeypatch, url):
    folder = tmp_path / "setup"
    (folder / "config").mkdir(parents=True)
    config = dict(work_dir=str(tmp_path / "work"), api=dict(base_url=url, images=True, key_env="TEST_KEY"))
    (folder / "config/agents.yaml").write_text(yaml.safe_dump(config))
    monkeypatch.setattr("engine.config.parse_env_file", lambda path: {"TEST_KEY": KEY} if path == folder / ".env" else {})
    return folder


def test_cli_session_through_stdio_mcp(tmp_path, api, monkeypatch, capsys):
    url, requests, replies = api
    folder = setup_api(tmp_path, monkeypatch, url)
    out = tmp_path / "out"
    symbol = bench_market(0, bars=100).names["broad"]
    replies.extend([429, "drop", b'{"choices":[', reply(
        ("list_universe", {}), ("chart", {"series": [{"symbol": symbol}]}),
        ("explore", "{oops"), ("shell", {}), text="Looking."),
        reply(("report_nothing_found", dict(summary="nothing held up", reasons="looked at a chart", tried="one")),
              ("list_universe", {}), host="two")])
    monkeypatch.setattr(bench, "run_bench", partial(bench.run_bench, **SMALL))
    result = main(["agent", "bench", "--out", str(out), "--setup", str(folder), "--model", MODEL,
                   "--provider", "openrouter", "--smoke", "--max-turns", "3", "--parallel", "1", "--no-keep"])
    card = json.loads((out / "scorecard.json").read_text())
    row, = card["cells"]["setup"]["planted"]["runs"]
    records = Path(row["records"])
    summary = json.loads((records / "agent_summary.json").read_text())
    assert result == 0, summary["detail"]
    assert summary["max_turns"] == 3 and not (out / "markets/none").exists()
    assert len(requests) == 5 and requests[:3] == [requests[3]] * 3
    first, second = requests[-2:]
    assert [m["role"] for m in first["messages"]] == ["system", "user"]
    assert first["provider"] == dict(data_collection="deny", zdr=True, allow_fallbacks=False, require_parameters=True)
    assert first["plugins"] == [dict(id="web", enabled=False)]
    assert first["cache_control"] == {"type": "ephemeral"}
    assert ["mcp__research__" + t["function"]["name"] for t in first["tools"]] == FINDER_TOOLS
    assert all(t["type"] == "function" for t in first["tools"])
    assert [m["tool_call_id"] for m in second["messages"] if m["role"] == "tool"] == ["c0", "c1", "c2", "c3"]
    assert second["messages"][-1]["content"][-1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert summary["response_model"] == MODEL
    assert summary["hosts"] == ["one", "two"] and summary["pictures_seen"] == 1 and summary["lost_to_provider"] is False
    assert summary["usage"] == dict(input_tokens=20, cache_read_input_tokens=170, cache_creation_input_tokens=10,
                                    output_tokens=8)
    assert summary["cost_usd"] == 0.02 and summary["turns"] == 2
    assert summary["run_ended"] and summary["work_dir_removed"] and summary["nothing_found_reported"]
    assert row["scored"] and row["nothing_found"] == 1
    assert card[FAILED_CALLS]["setups"]["setup"]["sessions"] == 1
    transcript = records / "transcript.jsonl"
    calls, _, cut = read_transcript(transcript)
    assert not cut and len(calls) == 6 and calls[2].failed and calls[3].failed and not calls[-1].answered
    assert "data_sha256" in transcript.read_text() and "iVBOR" not in transcript.read_text()
    stdout, stderr = capsys.readouterr()
    assert KEY not in stdout + stderr + json.dumps(requests)
    for path in out.rglob("*"):
        if path.suffix in (".json", ".jsonl", ".txt", ".yaml"):
            assert KEY not in path.read_text()


@pytest.fixture
def session(tmp_path, monkeypatch, api):
    """A tiny MCP peer for exercising the HTTP loop without starting a server for every fault."""
    url, requests, replies = api
    tools = ["chart"]

    class Peer:
        server_info = SimpleNamespace(name="research")

        def __init__(self, params):
            assert KEY not in repr(params)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        async def list_tools(self):
            return SimpleNamespace(next_cursor=None, tools=[
                SimpleNamespace(name=t, description="chart", input_schema={"type": "object"}) for t in tools])

        async def call_tool(self, name, args):
            assert name == "chart"
            if args.get("fail"):
                raise RuntimeError("tool server stopped")
            return SimpleNamespace(is_error=False, content=[
                SimpleNamespace(text=json.dumps(dict(status="ok", result=dict(picture="attached")))),
                SimpleNamespace(type="image", mime_type="image/png", data="not for text models")])

    monkeypatch.setattr(api_session, "Client", Peer)

    def run(*responses, provider="openrouter", model=MODEL, turns=3, cancel=None, **limits):
        replies.extend(responses)
        state = Session()
        settings = BenchAPI(provider, url, KEY)
        assert KEY not in repr(settings)
        transcript = tmp_path / "transcript.jsonl"
        ending, detail = api_session.run_session(
            settings, model, "role", "task", dict(command="local", args=[], env={}), tmp_path,
            ["mcp__research__chart"], transcript, state, [], turns, Budget(**limits), 5, time.monotonic(), cancel)
        run.detail = detail
        assert KEY not in transcript.read_text() + detail + repr(state.result)
        return ending, state.result, read_transcript(transcript)
    return run, requests, tools


def test_gate_before_http(session):
    run, requests, tools = session
    tools.append("shell")
    assert run()[0] == "gate_failure"
    assert not requests


def test_a_closing_tool_ends_the_session_when_it_closes_and_not_before(api, tmp_path):
    url, requests, replies = api
    inst = make_instance(tmp_path / "inst")
    set_config(inst, "agents", provider="openrouter", work_dir=str(tmp_path / "work"))
    set_config(inst, "research", closing_step=True)
    report = dict(summary="nothing held up", reasons="no look", tried="none")
    replies.extend([reply(("close_session", {})), reply(("report_nothing_found", report)), reply(text="one more turn")])
    summary = run_agent(inst, "finder", "disguised", "finder_open.md", model=MODEL, bench_api=BenchAPI("openrouter", url, KEY),
                        say=lambda text: None)
    assert summary["ended"] == "finished", summary["detail"]
    assert summary["nothing_found_reported"] and len(replies) == 1                # the first answer was an overview, the second closed


def test_text_only_compatible_model_and_normal_stop(session):
    run, requests, _ = session
    final = reply(text="Done.")
    del final["usage"]["cost"], final["provider"]
    ending, result, (calls, closing, _) = run(reply(("chart", {})), final, provider="openai-compatible")
    assert ending == "finished" and result["total_cost_usd"] is None
    assert len(calls) == 1 and closing == "Done."
    assert set(requests[0]) == {"model", "messages", "tools", "stream"}
    last = requests[1]["messages"][-1]
    assert last["role"] == "tool" and "cannot take images" in last["content"]
    assert "not for text models" not in json.dumps(requests)


def test_compatible_alias_accepts_only_a_dated_snapshot_and_pins_it(session):
    run, requests, _ = session
    alias, snapshot = "gpt-4.1", "gpt-4.1-2025-04-14"
    first = dict(reply(("chart", {})), model=snapshot)
    last = dict(reply(text="done"), model=snapshot)
    ending, result, _ = run(first, last, provider="openai-compatible", model=alias)
    assert ending == "finished" and result["response_model"] == snapshot
    assert [r["model"] for r in requests] == [alias, alias]
    other = dict(last, model="gpt-4.1-2026-02-01")
    assert run(first, other, provider="openai-compatible", model=alias)[0] == "error"
    assert snapshot in run.detail and other["model"] in run.detail
    for wrong in ("gpt-4.1-mini-2025-04-14", "gpt-4.1-2025-02-30", "gpt-4.1-2025-04-14-extra"):
        assert run(dict(last, model=wrong), provider="openai-compatible", model=alias)[0] == "error"
        assert alias in run.detail and wrong in run.detail


def test_router_accepts_only_verified_alias_and_free_base(session):
    run, _, _ = session
    final = reply(text="done")
    assert run(dict(final, model=MODEL + "-20250101"))[0] == "finished"
    assert run(final, model=MODEL + ":free")[0] == "finished"
    unrelated = MODEL + "-2025-04-14"
    assert run(dict(final, model=unrelated))[0] == "error"
    assert MODEL in run.detail and unrelated in run.detail


def test_continuation_fields_go_only_to_the_api(session, tmp_path):
    run, requests, _ = session
    first = reply(("chart", {}))
    continuation = dict(reasoning_content="private string", reasoning_details=[{"data": "opaque signature"}])
    first["choices"][0]["message"].update(continuation)
    assert run(first, reply(text="Done"), provider="openai-compatible")[0] == "finished"
    assistant = requests[1]["messages"][2]
    for key, value in continuation.items():
        assert assistant[key] == value
    transcript = (tmp_path / "transcript.jsonl").read_text()
    assert "private string" not in transcript and "opaque signature" not in transcript


def test_completed_tool_result_survives_a_later_failure(session):
    run, _, _ = session
    ending, _, (calls, _, _) = run(reply(("chart", {}), ("chart", {"fail": True})))
    assert ending == "error" and len(calls) == 2
    assert calls[0].answered and calls[0].reply["status"] == "ok"
    assert calls[1].answered is None


def test_only_connect_has_a_separate_timeout(session, monkeypatch):
    run, _, _ = session
    client, used = api_session.httpx2.AsyncClient, []

    def inspect(**kwargs):
        used.append(kwargs["timeout"])
        return client(**kwargs)

    monkeypatch.setattr(api_session.httpx2, "AsyncClient", inspect)
    assert run(reply(text="Done"))[0] == "finished"
    timeout, = used
    assert 0 < timeout.connect <= 15 and timeout.read is None


def test_retry_schedule_and_http_dates(monkeypatch):
    pauses = api_session.PAUSES
    assert sum(pauses) >= 180 and sorted(pauses) == list(pauses) and pauses[-1] == 60
    monkeypatch.setattr(time, "time", lambda: 100)
    assert api_session._retry_delay(formatdate(130, usegmt=True), 2) == 30
    assert api_session._retry_delay("malformed", 4) == 4


def test_retry_after_respects_session_deadline(session):
    run, requests, _ = session
    ending, result, _ = run((429, {"Retry-After": "75"}), reply(text="too early"), max_minutes=0.01)
    assert ending == "time_limit" and result["lost_to_provider"] is True       # it was waiting for the provider
    assert len(requests) == 1


def test_a_host_cannot_ask_for_a_wait_beyond_the_bound(session, monkeypatch):
    run, requests, _ = session
    waits, sleep = [], api_session.asyncio.sleep

    async def note(seconds):
        waits.append(seconds)
        await sleep(0)

    monkeypatch.setattr(api_session.asyncio, "sleep", note)
    far = formatdate(time.time() + 7200, usegmt=True)
    assert run((429, {"Retry-After": "86400"}), (503, {"Retry-After": far}), (429, {"Retry-After": "5"}), reply(text="done"))[0] == "finished"
    assert [w for w in waits if w >= 1] == [60, 60, 5]


def test_a_host_that_says_at_once_gets_the_usual_pauses(session, monkeypatch):
    run, requests, _ = session
    waits, sleep = [], api_session.asyncio.sleep

    async def note(seconds):
        waits.append(seconds)
        await sleep(0)

    monkeypatch.setattr(api_session, "PAUSES", (2, 4, 8))
    monkeypatch.setattr(api_session.asyncio, "sleep", note)
    assert run(*[(429, {"Retry-After": "1"})] * 3, reply(text="done"))[0] == "finished"
    assert [w for w in waits if w >= 1] == [2, 4, 8]


@pytest.mark.parametrize("before", [[], [reply(("chart", {}))]])
@pytest.mark.parametrize("stalled, lost", [(0.1, True), (300, False)])
def test_a_request_that_stalls_is_the_providers(session, monkeypatch, before, stalled, lost):
    """Waiting for a reply when the time is up is usual; only a long wait without any answer is a stall."""
    run, requests, _ = session
    monkeypatch.setattr(api_session, "STALLED", stalled)
    ending, result, _ = run(*before, "stall", max_minutes=0.02)
    assert ending == "time_limit" and result["lost_to_provider"] is lost
    assert len(requests) == len(before) + 1


def test_rate_limit_and_outages_exhaust_retries(session):
    run, requests, _ = session
    ending, result, _ = run(503, 429, 500, 502)
    assert ending == "error" and result["lost_to_provider"] is True and run.detail == "API error 502 after retries"
    assert len(requests) == 4 and requests[0] == requests[-1]


NO_RETENTION = dict(data_collection="deny", zdr=True, require_parameters=True)


def test_named_hosts_take_over_from_each_other_and_no_setting_loosens_the_rules(tmp_path, api, monkeypatch):
    url, _, _ = api
    folder = setup_api(tmp_path, monkeypatch, url)
    file = folder / "config/agents.yaml"
    config = yaml.safe_load(file.read_text())

    def sent(**given):
        file.write_text(yaml.safe_dump(dict(config, api=dict(config["api"], **given))))
        inst = SimpleNamespace(config_dir=folder / "config")
        return api_session._request(BenchAPI.load(inst, "openrouter", folder), MODEL, [dict(role="user", content="x")], [])["provider"]

    alone = dict(NO_RETENTION, allow_fallbacks=False)
    assert sent() == sent(hosts=None) == alone
    named = dict(NO_RETENTION, allow_fallbacks=True, only=["deepinfra", "novita/fp8"], order=["deepinfra", "novita/fp8"])
    assert sent(hosts=["deepinfra", "novita/fp8"]) == named
    loose = dict(zdr=False, data_collection="allow", require_parameters=False, allow_fallbacks=True, only=["other"], order=["other"],
                 ignore=["deepinfra"], sort="price", provider=dict(zdr=False, only=["other"]), extra_body=dict(provider={}))
    assert sent(**loose) == alone and sent(**loose, hosts=["deepinfra", "novita/fp8"]) == named
    for bad in ([], "deepinfra", ["DeepInfra"], ["*"], [""], [None], [{"zdr": False}], ["deepinfra", "deepinfra"], {"only": ["other"]}):
        with pytest.raises(ConfigError, match="api.hosts must be a list"):
            sent(hosts=bad)
    file.write_text(yaml.safe_dump(dict(config, api=dict(config["api"], hosts=["deepinfra"]))))
    with pytest.raises(ConfigError, match="goes with provider openrouter"):
        BenchAPI.load(SimpleNamespace(config_dir=folder / "config"), "openai-compatible", folder)


@pytest.mark.parametrize("response, lost", [
    (402, True), (404, True), ({"error": {"message": "x", "code": 401}}, True), (reply(text="x", reason="error"), True),
    (reply(text="done", host=None), True), (dict(reply(text="done"), model="different"), True),
    (400, False), (reply(text="partial", reason="length"), False), (reply(text="refused", reason="content_filter"), False),
    (reply(("chart", {}), ("chart", {"fail": True})), None), (reply(text="done"), False)])
def test_a_session_lost_to_the_provider_is_told_from_one_the_agent_ended_badly(session, response, lost):
    run, _, _ = session
    ending, result, _ = run(response)
    assert result["lost_to_provider"] is lost and (ending == "finished") == (run.detail == "")


@pytest.mark.parametrize("bad", [
    reply(text=KEY), 401, {"error": {"message": KEY, "code": 403}},
    dict(reply(text="done"), model="different"), reply(text="done", host=None),
    reply(text="partial", reason="length"), reply(text="refused", reason="content_filter"),
    dict(reply(text="done"), usage={"prompt_tokens": 4, "completion_tokens": 3}),
])
def test_unsafe_or_incomplete_replies_are_failures(session, bad):
    run, requests, _ = session
    ending, result, (_, _, cut) = run(bad)
    assert ending == "error" and len(requests) == 1
    if isinstance(bad, dict) and bad.get("choices", [{}])[0].get("finish_reason") == "length":
        assert cut == 1 and result["total_cost_usd"] == 0.01


def test_limits(session):
    run, requests, _ = session
    call = reply(("chart", {}))
    assert run(call, turns=1)[0] == "turn_limit"
    assert run(call, max_usd=0.01)[0] == "budget"
    no_cost = reply(text="done")
    del no_cost["usage"]["cost"]
    assert run(no_cost, provider="openai-compatible", max_usd=1)[0] == "error"
    assert len(requests) == 3
    cancel = threading.Event()
    cancel.set()
    assert run(cancel=cancel)[0] == "error"
    assert len(requests) == 3


def test_deadline_includes_retry_delay(session, monkeypatch):
    run, requests, _ = session
    monkeypatch.setattr(api_session, "PAUSES", (60,))
    assert run(503, max_minutes=0.01)[0] == "time_limit"
    assert len(requests) == 1


def test_failed_benchmark_is_unscored(tmp_path, api, monkeypatch):
    url, requests, replies = api
    folder = setup_api(tmp_path, monkeypatch, url)
    (folder / "bench.yaml").write_text("provider: openrouter\n")
    replies.extend([reply(text="cut off", reason="length")])
    card = bench.run_bench(tmp_path / "out", [bench.read_setup(str(folder))], provider="claude",
                           smoke=True, model=MODEL, **SMALL)
    assert len(requests) == 1 and card["bench"]["providers"] == {"setup": "openrouter"}
    cell = card["cells"]["setup"]["planted"]
    assert cell["started"] == 1 and cell["scored"] == 0 and cell["finished"] == 0
    row, = cell["runs"]
    assert row["ended"] == "error" and row["registered"] is None and row["cost_usd"] == 0.01


def test_openrouter_subdomains_require_router_controls(calibration_instance, monkeypatch):
    inst = calibration_instance
    monkeypatch.setattr("engine.config.parse_env_file", lambda path: {"OPENAI_API_KEY": KEY, "OPENROUTER_API_KEY": KEY})
    for host in ("openrouter.ai", "EU.OpenRouter.AI.", "us.openrouter.ai", "nested.eu.openrouter.ai"):
        set_config(inst, "agents", api={"base_url": f"https://{host}/api/v1"})
        with pytest.raises(ConfigError, match="use provider openrouter"):
            BenchAPI.load(inst, "openai-compatible", inst.path)
        assert BenchAPI.load(inst, "openrouter", inst.path).provider == "openrouter"
    for host in ("otheropenrouter.ai", "openrouter.ai.example.org"):
        set_config(inst, "agents", api={"base_url": f"https://{host}/v1"})
        assert BenchAPI.load(inst, "openai-compatible", inst.path).provider == "openai-compatible"


def test_key_must_come_from_setup_and_model_must_be_fixed(calibration_instance, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "ambient")
    monkeypatch.setattr("engine.config.parse_env_file", lambda path: {})
    with pytest.raises(AgentError, match="OPENROUTER_API_KEY"):
        BenchAPI.load(calibration_instance, "openrouter", calibration_instance.path)
    config = BenchAPI("openrouter", "https://openrouter.ai/api/v1", KEY)
    for model in ("openrouter/auto", "openrouter/free", "vendor/model:online", "@preset"):
        with pytest.raises(AgentError):
            config.check_model(model)
    config.check_model("openai/gpt-oss-120b:free")


def test_two_providers_in_one_comparison(tmp_path, monkeypatch, capsys):
    folder = setup_api(tmp_path, monkeypatch, "http://127.0.0.1:8000/v1")
    config = folder / "config/agents.yaml"
    config.write_text(config.read_text() + "provider: openai-compatible\n")
    out = tmp_path / "comparison"
    seen = []

    def trial(source, target, *args, bench_api, **kwargs):
        seen.append((target.parent.name, bench_api.provider if bench_api else "claude"))
        run = dict(label="01", run="example", ended="finished", instance="example", summary={"turns": 1})
        row = dict(label="01", signals=[], nothing_found_reported=True)
        return dict(runs=[run], scorecard=dict(runs=[row]))

    monkeypatch.setattr(bench, "run_trial", trial)
    assert main(["agent", "bench", "--suite", "graded", "--markets", "1", "--runs", "1", "--reserved",
                 "--out", str(out), "--setup", "first=templates", "--setup", f"second={folder}",
                 "--model", MODEL, "--parallel", "1"]) == 0
    assert sorted(seen) == [("first", "claude")] * 2 + [("second", "openai-compatible")] * 2
    capsys.readouterr()
    assert main(["agent", "compare", str(out), str(out), "--setup-a", "first", "--setup-b", "second"]) == 0
    text = capsys.readouterr().out
    assert "provider claude" in text and "provider openai-compatible" in text


def test_prebuilt_control_never_goes_to_an_api(calibration_instance, tmp_path, monkeypatch):
    from engine.agents.controls import ANSWERS

    folder = setup_api(tmp_path, monkeypatch, "http://127.0.0.1:8000/v1")
    calibration_instance.secrets_dir.mkdir(exist_ok=True)
    (calibration_instance.secrets_dir / ANSWERS).write_text("{}")
    monkeypatch.setattr(bench, "run_trial", lambda *a, **kw: pytest.fail("started a trial"))
    with pytest.raises(AgentError, match="--evaluator-control"):
        bench.run_bench(tmp_path / "out", [bench.read_setup(str(folder))], model=MODEL, provider="openrouter",
                        evaluator_control=calibration_instance.path, **SMALL)


def test_time_limit_still_scores_the_work(tmp_path, monkeypatch):
    folder = setup_api(tmp_path, monkeypatch, "http://127.0.0.1:8000/v1")
    monkeypatch.setattr(api_session, "run_session", lambda *args: ("time_limit", "time ran out"))
    card = bench.run_bench(tmp_path / "out", [bench.read_setup(str(folder))], provider="openrouter",
                           smoke=True, model=MODEL, **SMALL)
    cell = card["cells"]["setup"]["planted"]
    assert cell["scored"] == 1 and cell["finished"] == 0
    row, = cell["runs"]
    assert row["ended"] == "time_limit" and row["registered"] == 0 and "scoring_problem" not in row


def test_failed_evaluations_are_missing_without_grading_partial_reviews(calibration_instance, tmp_path, monkeypatch):
    from engine.agents import trial
    from engine.agents.review_scoring import combine_reviews, score_reviews

    inst = calibration_instance
    set_config(inst, "agents", provider="openrouter")
    ids = ["str-0001", "str-0002", "str-0003"]
    key = dict(kind="length_switch", finding="reject", verdict="rejected", failure_category="code_review",
               holdout_released=False, lines={})
    answers = dict.fromkeys(ids, key)
    path = tmp_path / "answers.json"
    path.write_text(json.dumps(dict(store="disguised", strategies=answers)))

    def fail(*args, strategy_id, **kwargs):
        if strategy_id == ids[0]:
            raise AgentError("never started")
        return dict(run="partial", ended="error" if strategy_id == ids[1] else "gate_failure")

    monkeypatch.setattr(trial, "review_queue", lambda *args: ids)
    monkeypatch.setattr(trial, "run_agent", fail)
    out = tmp_path / "trial"
    card = trial.run_trial(inst, out, "disguised", role="evaluator", model=MODEL, each_strategy=True,
                           answers_file=path, parallel=1, bench_api=BenchAPI("openrouter", "unused", KEY))["scorecard"]
    summary = card["summary"]
    assert summary["strategies"] == summary["missing_verdicts"] == len(ids)
    assert summary["tricks_missed"] == summary["tricks_caught"] == 0
    assert all(not row["scored"] and row["finding_correct"] is None for row in card["strategies"])
    assert (out / "report.txt").read_text().count("no verdict, unscored") == len(ids)

    # The same review counts if a session merely ran out of time.
    ledger = SimpleNamespace(read_run=lambda rid: {"reviews": {ids[0]: {"finding": "reject"}}}, evaluations=lambda: [])
    partial = [ids[0]]
    for failed in (True, False):
        rows = score_reviews(ledger, "run", partial, answers, False, failed=failed)
        assert combine_reviews(rows)["summary"]["tricks_caught"] == int(not failed)
