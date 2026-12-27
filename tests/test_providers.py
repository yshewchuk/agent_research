"""Benchmark providers. Only generated markets and a local HTTP server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import yaml

from engine.agents import api_session, bench
from engine.agents.bench_market import bench_market
from engine.agents.session_digest import read_transcript
from engine.agents.failed_calls import KEY as FAILED_CALLS
from tests.agentkit import FINDER_TOOLS

from engine.agents import STORES
from engine.cli import main
from tests.stores import set_config


@pytest.mark.parametrize("provider", ["openrouter", "openai-compatible"])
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
        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            assert self.headers.get("Authorization") == "Bearer " + KEY
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            item = replies.pop(0) if replies else 400
            if item == "drop":
                return
            self.send_response(item if isinstance(item, int) else 200)
            self.end_headers()
            self.wfile.write(item if isinstance(item, bytes) else json.dumps(item).encode())

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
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
    from functools import partial
    monkeypatch.setattr(bench, "run_bench", partial(bench.run_bench, **SMALL))
    result = main(["agent", "bench", "--out", str(out), "--setup", str(folder), "--model", MODEL,
                   "--provider", "openrouter", "--smoke", "--no-keep"])
    card = json.loads((out / "scorecard.json").read_text())
    row, = card["cells"]["setup"]["planted"]["runs"]
    records = Path(row["records"])
    summary = json.loads((records / "agent_summary.json").read_text())
    assert result == 0, summary["detail"]
    assert len(requests) == 5 and requests[:3] == [requests[3]] * 3
    first, second = requests[-2:]
    assert [m["role"] for m in first["messages"]] == ["system", "user"]
    assert first["provider"] == dict(data_collection="deny", zdr=True, allow_fallbacks=False, require_parameters=True)
    assert first["cache_control"] == {"type": "ephemeral"}
    assert ["mcp__research__" + t["function"]["name"] for t in first["tools"]] == FINDER_TOOLS
    assert all(t["type"] == "function" for t in first["tools"])
    assert [m["tool_call_id"] for m in second["messages"] if m["role"] == "tool"] == ["c0", "c1", "c2", "c3"]
    assert second["messages"][-1]["content"][-1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert summary["hosts"] == ["one", "two"] and summary["pictures_seen"] == 1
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
