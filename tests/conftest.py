import multiprocessing
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pytest
import yaml

import engine.instance
from engine.config import Instance
from engine.instance import init_instance


def pytest_collection_modifyitems(config, items):
    """Move the files marked `heavy` to the front, keeping every file's tests together and in order.
    A parallel run hands out whole files in collection order, so a slow file collected late would
    leave the run waiting on it alone at the end."""
    items.sort(key=lambda item: item.get_closest_marker("heavy") is None)


@pytest.fixture(scope="session", autouse=True)
def templates_without_a_runtime(tmp_path_factory):
    """New instances have the engine prepare a sandbox, as root and in a system folder. Tests change
    nothing on the machine, so the instances they make run submitted code without a runtime."""
    original, copy = engine.instance.TEMPLATES, tmp_path_factory.mktemp("templates") / "templates"
    shutil.copytree(original, copy)
    f = copy / "config" / "runner.yaml"
    f.write_text(yaml.safe_dump(dict(yaml.safe_load(f.read_text()), runtime_dir="", user="")))
    engine.instance.TEMPLATES = copy
    yield original
    engine.instance.TEMPLATES = original


@pytest.fixture(scope="session", autouse=True)
def markets_built_with_what_a_test_has_replaced(templates_without_a_runtime):
    """The processes that build the markets of a benchmark start anew and read the engine from its files. In the
    tests they are forks instead, so they have the templates above and whatever else is replaced."""
    from engine.agents import bench
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bench, "ProcessPoolExecutor", partial(ProcessPoolExecutor, mp_context=multiprocessing.get_context("fork")))
        yield


@pytest.fixture(autouse=True)
def _no_ambient_instance(monkeypatch):
    monkeypatch.delenv("RESEARCH_INSTANCE", raising=False)
    for v in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY"):
        monkeypatch.delenv(v, raising=False)
    # fake credentials so nothing can reach a real AWS account; moto intercepts all S3/STS calls
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing-not-real")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing-not-real")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", os.devnull)
    monkeypatch.setenv("AWS_CONFIG_FILE", os.devnull)


@pytest.fixture
def research_instance(tmp_path) -> Instance:
    path = init_instance(tmp_path / "inst", "research")
    (path / ".env").write_text("MASSIVE_API_KEY=" + "test-key-not-real\n")
    return Instance(path)


@pytest.fixture
def calibration_instance(tmp_path) -> Instance:
    path = init_instance(tmp_path / "cal", "calibration")
    return Instance(path)
