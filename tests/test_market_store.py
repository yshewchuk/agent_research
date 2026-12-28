"""The store of built markets: what makes two markets the same, that a copy is the same as a fresh one, and that nothing
which goes wrong with the store reaches a benchmark."""
import json
import os
import shutil
import threading
from functools import partial
from pathlib import Path

import pytest

import engine.instance
from engine.agents import AgentError, bench, market_store
from engine.agents.bench import run_bench
from engine.agents.bench_market import bench_market
from engine.agents.market_store import ABOUT, MARKET, code_digest, held, key_of, make, open_store
from engine.cli import main
from engine.config import Instance
from engine.instance import REPO_ROOT, TEMPLATES, init_instance
from engine.storage import open_storage
from tests.agentkit import MODEL
from tests.test_bench import SMALL, needs_sandbox, scripted, setup_folder

ABOUT_ONE = {"suite": "basic", "seed": 3, "parts": ["instance", "private"]}
CODE = "the engine"


def contents(folder: Path) -> dict:
    return {str(p.relative_to(folder)): (p.lstat().st_mode, None if p.is_dir() else p.read_bytes()) for p in folder.rglob("*")}


class Builder:
    """Builds a small market and counts how often."""
    def __init__(self):
        self.built, self.going, self.go_on = [], threading.Event(), threading.Event()
        self.go_on.set()

    def __call__(self, about, to):
        self.going.set()
        assert self.go_on.wait(60)
        self.built.append(about["seed"])
        init_instance(to["instance"], "calibration")
        (to["instance"] / "lake").mkdir()
        (to["instance"] / "lake" / "bars").write_bytes(bytes(range(256)))
        if "private" in to:
            to["private"].mkdir(mode=0o700)
            (to["private"] / "answers.yaml").write_text(f"seed: {about['seed']}\n")
            os.chmod(to["private"] / "answers.yaml", 0o600)
        return {"planted": [("a", 0.1 + 0.2)], "holds": "a few bars"}


@pytest.fixture
def build(monkeypatch):
    monkeypatch.setattr(market_store, "code_digest", lambda: CODE)
    return Builder()


@pytest.fixture
def store(tmp_path):
    return open_store(tmp_path / "store", [])


def places(folder: Path) -> dict:
    return {"instance": folder / "m", "private": folder / "p"}


def entry(store: Path, about: dict = ABOUT_ONE) -> Path:
    return store / key_of(about, CODE)


# ---------- the key ----------

def test_all_that_decides_a_market_is_in_its_key(tmp_path, monkeypatch):
    """Every file of the engine, the settings and the pinned packages count. The agents' texts do not."""
    copy = tmp_path / "checkout"
    for folder in ("engine", "templates"):
        shutil.copytree(REPO_ROOT / folder, copy / folder, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(REPO_ROOT / "uv.lock", copy)
    monkeypatch.setattr(market_store, "__file__", str(copy / "engine" / "agents" / "market_store.py"))
    monkeypatch.setattr(engine.instance, "TEMPLATES", copy / "templates")
    monkeypatch.setattr(engine.instance, "REPO_ROOT", copy)
    seen = {code_digest()}
    for name in ("engine/agents/bench_market.py", "engine/sandbox/market.py", "engine/tools/universe.py", "templates/config/costs.yaml",
                 "templates/.env.example", "uv.lock"):
        with open(copy / name, "a") as fh:
            fh.write("\n# another\n")
        seen.add(code_digest())
    (copy / "engine" / "new.py").write_text("")
    seen.add(code_digest())
    assert len(seen) == 8
    for text in ("roles/finder.md", "assignments/finder_open.md"):
        (copy / "templates" / text).write_text("Another text.\n")
    assert code_digest() in seen and len(seen) == 8

    keys = {key_of(about, code) for code in ("one", "two") for about in (
        ABOUT_ONE, dict(ABOUT_ONE, seed=4), dict(ABOUT_ONE, suite="hard"), dict(ABOUT_ONE, held_back=750), dict(ABOUT_ONE, parts=["instance"]))}
    assert len(keys) == 10 and key_of(ABOUT_ONE, "one") in keys
    monkeypatch.setattr(market_store, "_machine", lambda: ["another processor"])
    assert key_of(ABOUT_ONE, "one") not in keys


def test_an_engine_that_changes_while_a_market_is_built_keeps_nothing(tmp_path, store, build, monkeypatch):
    monkeypatch.setattr(market_store, "code_digest", lambda: "changed meanwhile")
    with pytest.raises(AgentError, match="changed while a market was built"):
        make(store, ABOUT_ONE, CODE, places(tmp_path / "a"), build)
    assert sorted(p.name for p in store.iterdir()) == [ABOUT, "locks"]


# ---------- keeping and taking ----------

def test_a_market_is_built_once_and_each_copy_is_whole_and_its_own(tmp_path, store, build):
    assert held(store, ABOUT_ONE, CODE, places(tmp_path / "a")) == (None, "") and not (tmp_path / "a").exists()
    first, how = make(store, ABOUT_ONE, CODE, places(tmp_path / "a"), build)
    kept = contents(store)
    second, again = held(store, ABOUT_ONE, CODE, places(tmp_path / "b"))
    assert build.built == [3] and how.startswith("built in") and again == "taken from the store"
    assert first == second == {"planted": [["a", 0.30000000000000004]], "holds": "a few bars"}
    fresh, _ = make(None, ABOUT_ONE, CODE, places(tmp_path / "c"), build)          # without a store
    assert fresh == first and build.built == [3, 3]
    a, b, c = (contents(tmp_path / x) for x in "abc")
    assert a == b == c and "m/roles/finder.md" in a and "m/ledger/.git/HEAD" in a

    # what a benchmark does to its copy, the store does not see
    for p in [*(tmp_path / "a").rglob("*")]:
        if p.is_file():
            p.write_bytes(b"changed")
    shutil.rmtree(tmp_path / "b")
    assert contents(store) == kept
    assert held(store, ABOUT_ONE, CODE, {"instance": tmp_path / "d" / "m"})[0] == first and not (tmp_path / "d" / "p").exists()


def test_the_answers_are_as_closed_in_the_store_as_in_a_benchmark(tmp_path, store, build):
    make(store, ABOUT_ONE, CODE, places(tmp_path / "a"), build)
    for folder in (store, entry(store), entry(store) / "private", store / "locks"):
        assert folder.stat().st_mode & 0o777 == 0o700
    assert (entry(store) / "private" / "answers.yaml").stat().st_mode & 0o777 == 0o600
    assert "answers" in (store / ABOUT).read_text()


def test_the_texts_are_those_of_the_present_templates(tmp_path, store, build, monkeypatch):
    make(store, ABOUT_ONE, CODE, places(tmp_path / "a"), build)
    assert not list(store.rglob("finder.md"))
    templates = tmp_path / "templates"
    shutil.copytree(TEMPLATES, templates)
    (templates / "roles" / "finder.md").write_text("A new role.\n")
    monkeypatch.setattr(engine.instance, "TEMPLATES", templates)
    held(store, ABOUT_ONE, CODE, places(tmp_path / "b"))
    assert (tmp_path / "b" / "m" / "roles" / "finder.md").read_text() == "A new role.\n" and build.built == [3]


def damage(kind: str, at: Path) -> None:
    bars, about = at / "instance" / "lake" / "bars", at / MARKET
    if kind == "a changed byte":
        bars.write_bytes(bytes([1]) + bars.read_bytes()[1:])
    elif kind == "cut short":
        bars.write_bytes(bars.read_bytes()[:100])
    elif kind == "missing":
        (at / "private" / "answers.yaml").unlink()
    elif kind == "one too many":
        (at / "instance" / "lake" / "more").write_text("")
    elif kind == "no description":
        about.unlink()
    elif kind == "half a description":
        about.write_text(about.read_text()[:300])
    elif kind == "other facts":
        about.write_text(json.dumps({**json.loads(about.read_text()), "facts": {}}))


@pytest.mark.parametrize("kind", ["a changed byte", "cut short", "missing", "one too many", "no description", "half a description", "other facts"])
def test_a_damaged_market_is_never_used_and_is_built_again(tmp_path, store, build, kind):
    right, _ = make(store, ABOUT_ONE, CODE, places(tmp_path / "a"), build)
    damage(kind, entry(store))
    facts, why = held(store, ABOUT_ONE, CODE, places(tmp_path / "b"))
    assert facts is None and "was damaged" in why and not (tmp_path / "b" / "m").exists() and not entry(store).exists()
    facts, how = make(store, ABOUT_ONE, CODE, places(tmp_path / "b"), build, why)
    assert facts == right and how.startswith("the stored one was damaged") and build.built == [3, 3]
    assert contents(tmp_path / "b") == contents(tmp_path / "a")


def test_a_build_that_was_cut_off_is_never_taken_and_is_cleared_away(tmp_path, store, build):
    class Cut(Builder):
        def __call__(self, about, to):
            super().__call__(about, to)
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        make(store, ABOUT_ONE, CODE, places(tmp_path / "a"), Cut())
    assert sorted(p.name for p in store.iterdir()) == [ABOUT, "locks"]
    left = store / f"unfinished-{key_of(ABOUT_ONE, CODE)}-x"                            # as after a kill -9
    left.mkdir()
    assert held(store, ABOUT_ONE, CODE, places(tmp_path / "a")) == (None, "")
    open_store(store, [])
    assert not left.exists()


def test_two_benchmarks_that_want_one_market_build_it_once(tmp_path, store, build):
    build.go_on.clear()
    made = {}
    threads = [threading.Thread(target=lambda x=x: made.update({x: make(store, ABOUT_ONE, CODE, places(tmp_path / x), build)})) for x in "ab"]
    for t in threads:
        t.start()
    assert build.going.wait(30)
    at_once = [p for p in store.glob("unfinished-*")]
    open_store(store, [])                                         # a third one starts: what is being built stays
    assert len(at_once) == 1 and at_once[0].exists()
    build.go_on.set()
    for t in threads:
        t.join(60)
    assert build.built == [3] and made["a"][0] == made["b"][0] and contents(tmp_path / "a") == contents(tmp_path / "b")
    assert sorted(how.split(" ")[1] for _, how in made.values()) == ["in", "meanwhile"]


def test_a_folder_that_cannot_be_a_store_is_refused(tmp_path, build):
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine" / "notes.txt").write_text("mine\n")
    for folder, apart, message in ((tmp_path / "mine", [], "is not a market store"), (REPO_ROOT / "store", [], "outside the repository"),
                                   (tmp_path / "out" / "store", [tmp_path / "out"], "must lie apart"),
                                   (tmp_path, [tmp_path / "out"], "must lie apart")):
        with pytest.raises(AgentError, match=message):
            open_store(folder, apart)
    assert [p.name for p in tmp_path.iterdir()] == ["mine"]
    with pytest.raises(AgentError, match="must lie apart"):
        run_bench(tmp_path / "out", [], model=MODEL, market_store=tmp_path / "out", say=lambda text: None)
    assert not (tmp_path / "out").exists()


# ---------- a whole benchmark ----------

def data_of(inst: Instance) -> dict:
    storage = open_storage(inst)
    return {key: storage.get(key) for key in storage.list("")}


def plain(card: dict, out: Path) -> dict:
    """A scorecard without what differs between any two runs: times, folders and the names of runs."""
    text = json.dumps(card).replace(str(out), "OUT")
    card = json.loads(text)
    for key in ("started", "finished", "out"):
        card["bench"].pop(key)

    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items() if k not in ("run", "instance", "wall_seconds", "seconds", "registered_as", "signal")}
        return [clean(v) for v in x] if isinstance(x, list) else x
    return clean(card)


@pytest.mark.parametrize("suite, options", [("basic", {"bars": 900, "held_back": 300, "samples": 50}), ("graded", {"count": 1}),
                                            ("marketwide", {"count": 1, "series_choices": {"off": False, "some": ("events",)}})])
def test_a_stored_market_holds_what_a_fresh_one_does(tmp_path, suite, options):
    build, store = partial(bench.build_markets, seed=2, suite=suite, say=lambda text: None, **options), open_store(tmp_path / "store", [])
    fresh, made, taken = build(tmp_path / "fresh"), build(tmp_path / "made", store=store, workers=2), build(tmp_path / "taken", store=store)
    kept = contents(store)
    for name, market in fresh.items():
        for other, at in ((made[name], tmp_path / "made"), (taken[name], tmp_path / "taken")):
            assert {k: v for k, v in other.items() if k not in ("instance", "answers", "no-series")} == \
                   {k: v for k, v in market.items() if k not in ("instance", "answers", "no-series")}
            assert contents(at) == contents(tmp_path / "fresh")
            assert data_of(other["instance"]) == data_of(market["instance"])
    assert contents(store) == kept and str(tmp_path) not in "".join(
        p.read_text(errors="ignore") for p in store.rglob("*") if p.is_file())          # nothing tells where it was built


@needs_sandbox
def test_a_benchmark_on_stored_markets_gives_the_scorecard_of_one_on_fresh_ones_and_leaves_the_store_as_it_was(tmp_path):
    n = bench_market(0, bars=SMALL["bars"]).names
    calls = {"mode": "tools", "calls": [["list_universe", {}], *scripted("Leader", f"data.series('{n['gauge']}')", kind="return", symbol=n["small"],
                                                                         horizon=1)]}
    setup, store = setup_folder(tmp_path, "mine", calls, {}), tmp_path / "store"
    cards, said = {}, {}
    for name, where in (("fresh", None), ("built", store), ("taken", store)):
        said[name], out = [], tmp_path / name
        cards[name] = plain(run_bench(out, [bench.read_setup(str(setup))], runs=1, model=MODEL, market_store=where, say=said[name].append, **SMALL), out)
        if where is not None and name == "built":
            kept = contents(store)
    assert cards["fresh"] == cards["built"] == cards["taken"]
    assert contents(store) == kept
    assert sum("taken from the store" in line for line in said["taken"]) == 2 and not any("built in" in line for line in said["taken"])
    assert sum("built in" in line for line in said["built"]) == 2


def test_the_command_keeps_its_markets_beside_the_output_unless_told_otherwise(tmp_path, monkeypatch, capsys):
    asked = []

    def run(out, setups, **kwargs):
        asked.append((kwargs["market_store"], kwargs["build_parallel"]))
        raise AgentError("enough")
    monkeypatch.setattr(bench, "run_bench", run)
    command = ["agent", "bench", "--out", str(tmp_path / "bench" / "one")]
    for more in ([], ["--market-store", "none", "--score-parallel", "2"], ["--market-store", str(tmp_path / "s"), "--build-parallel", "5"], ["--smoke"]):
        assert main([*command, *more]) == 2
    from engine.agents.scoring_jobs import default_limit
    assert asked == [(tmp_path / "bench" / "market-store", default_limit()), (None, None), (str(tmp_path / "s"), 5), (None, default_limit())]
