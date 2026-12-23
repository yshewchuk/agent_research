"""Tests for the CI test-file splitter."""
import json
from collections import Counter

import pytest

from tests import ci_split


def test_every_test_file_is_in_exactly_one_group():
    all_files = sorted(p.relative_to(ci_split.REPO_ROOT).as_posix()
                       for p in (ci_split.REPO_ROOT / "tests").glob("test_*.py"))
    assert all_files
    buckets = [ci_split.group_files(i, ci_split.DEFAULT_GROUPS) for i in range(1, ci_split.DEFAULT_GROUPS + 1)]
    assert all(buckets)
    flat = [path for bucket in buckets for path in bucket]
    counts = Counter(flat)
    duplicates = {path: n for path, n in counts.items() if n > 1}
    assert not duplicates, f"files assigned to more than one group: {duplicates}"
    assert sorted(flat) == all_files


def test_unrecorded_new_test_file_still_gets_a_group():
    files = ["tests/test_a.py", "tests/test_b.py", "tests/test_new_unweighted.py", "tests/test_other_new.py"]
    weights = {"tests/test_a.py": 100.0, "tests/test_b.py": 50.0}
    buckets = ci_split.assign_groups(files, weights, groups=4)
    flat = [path for bucket in buckets for path in bucket]
    assert sorted(flat) == sorted(files)
    assert len(flat) == len(files)
    assert all(len(bucket) == 1 for bucket in buckets)


def test_lpt_balancing_puts_heaviest_files_in_separate_groups():
    weights = {
        "tests/test_1.py": 100.0,
        "tests/test_2.py": 90.0,
        "tests/test_3.py": 80.0,
        "tests/test_4.py": 70.0,
        "tests/test_5.py": 30.0,
        "tests/test_6.py": 20.0,
        "tests/test_7.py": 10.0,
    }
    buckets = ci_split.assign_groups(list(weights), weights, groups=4)
    totals = [sum(weights[p] for p in bucket) for bucket in buckets]
    assert totals == [100.0, 100.0, 100.0, 100.0]
    assert [bucket[0] for bucket in buckets] == [
        "tests/test_1.py", "tests/test_2.py", "tests/test_3.py", "tests/test_4.py",
    ]


def test_cli_prints_one_group_and_summary(capsys):
    assert ci_split.main(["--group", "1", "--groups", "4"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == ci_split.group_files(1, 4)

    assert ci_split.main(["--summary", "--groups", "4"]) == 0
    summary = capsys.readouterr().out.splitlines()
    assert len(summary) == 4


def test_validation_rejects_bad_weights_and_group_indices(tmp_path):
    bad = tmp_path / "weights.json"
    bad.write_text(json.dumps({"tests/test_a.py": -1.0}))
    with pytest.raises(ValueError):
        ci_split.load_weights(bad)

    with pytest.raises(ValueError):
        ci_split.assign_groups(["tests/test_a.py"], {}, groups=0)
    with pytest.raises(ValueError):
        ci_split.group_files(5, 4)
    with pytest.raises(ValueError):
        ci_split.group_files(0, 4)
