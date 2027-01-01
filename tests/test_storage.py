import hashlib
import traceback

import boto3
import pytest
from botocore.exceptions import ClientError, EndpointConnectionError
from moto import mock_aws

from engine.storage import ChecksumMismatch, LocalStorage, OutsideLakeError, S3Storage, Unreachable, build_s3_client, s3
from tests.remote_lake import BUCKET, FOLDER, Remote

BAD_KEYS = ["../x", "a/../../x", "/etc/passwd", "a//b", "./a", "", "a\\b", "..", "a/./b"]


@pytest.fixture(params=["local", "s3"])
def store(request, tmp_path):
    if request.param == "local":
        outside = tmp_path / "outside.txt"
        outside.write_text("secret")
        yield LocalStorage(tmp_path / "lake")
    else:
        with mock_aws():
            client = boto3.client("s3", region_name="us-east-1")
            client.create_bucket(Bucket="test-bucket")
            client.put_object(Bucket="test-bucket", Key="other/secret.txt", Body=b"secret")
            client.put_object(Bucket="test-bucket", Key="lake2/neighbour.txt", Body=b"secret")
            yield S3Storage(client, "test-bucket", "lake")


def test_roundtrip_and_list(store):
    sha = store.put("raw/a.txt", b"hello")
    assert len(sha) == 64
    assert store.get("raw/a.txt") == b"hello"
    assert store.exists("raw/a.txt") and not store.exists("raw/b.txt")
    assert store.size("raw/a.txt") == 5
    store.put("curated/x.bin", b"1")
    assert store.list("raw") == ["raw/a.txt"]
    assert store.list() == ["curated/x.bin", "raw/a.txt"]
    store.delete("raw/a.txt")
    assert store.list() == ["curated/x.bin"]


@pytest.mark.parametrize("key", BAD_KEYS)
def test_guard_refuses_outside_keys(store, key):
    with pytest.raises(OutsideLakeError):
        store.put(key, b"x")
    with pytest.raises(OutsideLakeError):
        store.get(key)
    with pytest.raises(OutsideLakeError):
        store.delete(key)
    with pytest.raises(OutsideLakeError):
        store.exists(key)
    if key:
        with pytest.raises(OutsideLakeError):
            store.list(key)


def test_neighbour_folder_not_visible(store, tmp_path):
    store.put("a.txt", b"1")
    assert store.list() == ["a.txt"]
    store.delete_all()
    assert store.list() == []
    # data outside the lake folder survives a purge
    if isinstance(store, LocalStorage):
        assert (tmp_path / "outside.txt").read_text() == "secret"
    else:
        keys = [o["Key"] for o in store.client.list_objects_v2(Bucket="test-bucket")["Contents"]]
        assert sorted(keys) == ["lake2/neighbour.txt", "other/secret.txt"]


def test_local_symlink_escape_refused(tmp_path):
    s = LocalStorage(tmp_path / "lake")
    (tmp_path / "secret").mkdir()
    (tmp_path / "secret" / "f").write_text("x")
    (tmp_path / "lake" / "link").symlink_to(tmp_path / "secret")
    with pytest.raises(OutsideLakeError):
        s.get("link/f")
    with pytest.raises(OutsideLakeError):
        s.delete("link/f")
    assert (tmp_path / "secret" / "f").exists()


def test_s3_checksum_mismatch_detected():
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket="test-bucket")
        s = S3Storage(client, "test-bucket", "lake")
        # corrupt the object after put by overriding _put
        orig = s._put

        def corrupting(key, data, sha):
            client.put_object(Bucket="test-bucket", Key=s._full(key), Body=data + b"!")

        s._put = corrupting
        with pytest.raises(ChecksumMismatch):
            s.put("a", b"data")
        s._put = orig


def test_holds_compares_the_content(store):
    sha = store.put("a", b"data")
    assert store.holds("a", sha) and not store.holds("a", hashlib.sha256(b"other").hexdigest())
    store.put("a", b"later")                                 # written over
    assert not store.holds("a", sha)
    with pytest.raises(FileNotFoundError):
        store.holds("b", sha)
    with pytest.raises(OutsideLakeError):
        store.holds("../a", sha)


def test_s3_is_asked_for_its_checksum_and_the_content_read_only_without_one():
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket="test-bucket")
        s, read = S3Storage(client, "test-bucket", "lake"), []
        get = s._get
        s._get = lambda key: read.append(key) or get(key)
        sha = s.put("a", b"data")
        assert s.holds("a", sha) and not read
        client.put_object(Bucket="test-bucket", Key="lake/a", Body=b"data!", ChecksumAlgorithm="SHA256")   # not by this engine
        assert not s.holds("a", sha) and not read
        client.put_object(Bucket="test-bucket", Key="lake/a", Body=b"data", ChecksumAlgorithm="CRC32")
        assert s.holds("a", sha) and read == ["a"]
        # a checksum over the parts of an upload says nothing about the whole, in either way of marking it
        head = client.head_object
        for of_parts in ({"ChecksumSHA256": s._b64(sha) + "-2"}, {"ChecksumSHA256": s._b64("0" * 64), "ChecksumType": "COMPOSITE"}):
            client.head_object = lambda **k: {**head(**k), **of_parts}
            read.clear()
            assert s.holds("a", sha) and read == ["a"]
        client.head_object = head
        plain = S3Storage(client, "test-bucket", "lake", use_sha256_checksum=False)
        assert plain.holds("a", sha)


def test_s3_without_sha256_uses_etag():
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket="test-bucket")
        s = S3Storage(client, "test-bucket", "lake", use_sha256_checksum=False)
        s.put("a", b"data")
        assert s.get("a") == b"data"


def test_s3_role_assumption_builds_client():
    with mock_aws():
        c = build_s3_client(
            {"region": "us-east-1", "role_arn": "arn:aws:iam::" + "123456789012" + ":role/test-role"}, "k", "s"
        )
        c.create_bucket(Bucket="test-bucket")
        assert S3Storage(c, "test-bucket", "lake").put("x", b"1")


def test_s3_requires_lake_folder():
    with pytest.raises(Exception):
        S3Storage(object(), "b", "")


def test_local_failed_upload_leaves_no_temporary_file(tmp_path, monkeypatch):
    import os
    s = LocalStorage(tmp_path / "lake")

    def boom(*a, **k):
        raise OSError("disk")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        s.put("a/b.txt", b"x")
    monkeypatch.undo()
    assert [p for p in (tmp_path / "lake").rglob("*") if p.is_file()] == []


def test_part_marker_is_reserved_not_hidden(tmp_path):
    from engine.storage import StorageError
    s = LocalStorage(tmp_path / "lake")
    with pytest.raises(StorageError):
        s.put("raw/data.part-final", b"x")


def test_delete_all_unlinks_symlinks_without_following(tmp_path):
    s = LocalStorage(tmp_path / "lake")
    ext = tmp_path / "ext"
    ext.mkdir()
    (ext / "f").write_text("keep")
    s.put("a.txt", b"1")
    (tmp_path / "lake" / "linkdir").symlink_to(ext)
    (tmp_path / "lake" / "linkfile").symlink_to(ext / "f")
    s.delete_all()
    assert list((tmp_path / "lake").iterdir()) == []
    assert (ext / "f").read_text() == "keep"


def test_s3_without_sha256_detects_corruption_and_ignores_etag():
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket="test-bucket")
        s = S3Storage(client, "test-bucket", "lake", use_sha256_checksum=False)
        orig = client.head_object
        # an encrypted object's ETag is not the MD5: verification must not depend on it
        client.head_object = lambda **k: {**orig(**k), "ETag": '"not-an-md5"'}
        s.put("a", b"data")
        s._put = lambda key, data, sha: client.put_object(Bucket="test-bucket", Key=s._full(key), Body=b"dat!")  # same length
        with pytest.raises(ChecksumMismatch):
            s.put("b", b"data")


def test_sts_does_not_use_the_s3_endpoint(monkeypatch):
    import boto3 as b3
    seen = {}
    real = b3.client

    def spy(service, **kw):
        seen[service] = kw.get("endpoint_url")
        return real(service, **{k: v for k, v in kw.items() if k != "endpoint_url"})

    monkeypatch.setattr(b3, "client", spy)
    with mock_aws():
        build_s3_client({"region": "us-east-1", "role_arn": "arn:aws:iam::" + "123456789012" + ":role/r",
                         "endpoint_url": "https://s3.example.invalid"}, "k", "s")
    assert seen["sts"] is None


class Clock:
    """Time that passes only while somebody waits."""

    def __init__(self):
        self.now, self.waits = 0.0, []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.waits.append(seconds)
        self.now += seconds


@pytest.fixture
def far(tmp_path, monkeypatch):
    """(a remote storage, its client, the clock it waits by)"""
    clock, client = Clock(), Remote(tmp_path)
    monkeypatch.setattr(s3, "time", clock)
    storage = S3Storage(client, BUCKET, FOLDER)
    storage.put("a/b", b"data")
    return storage, client, clock


READS = {"get": lambda s, tmp: s.get("a/b"), "get_to_file": lambda s, tmp: s.get_to_file("a/b", tmp / "f"),
         "get_large": lambda s, tmp: s.get_large("a/b", tmp / "f")}
ASKS = {**READS, "exists": lambda s, tmp: s.exists("a/b"), "size": lambda s, tmp: s.size("a/b"), "list": lambda s, tmp: s.list("a"),
        "holds": lambda s, tmp: s.holds("a/b", hashlib.sha256(b"data").hexdigest())}


@pytest.mark.parametrize("read", READS)
def test_s3_what_breaks_off_is_read_again_from_the_start(far, tmp_path, read):
    storage, client, clock = far
    expected = READS[read](storage, tmp_path)
    client.breaks = 3
    assert READS[read](storage, tmp_path) == expected and clock.waits == [2, 4, 8]


@pytest.mark.parametrize("ask", ASKS)
def test_s3_every_reader_gives_up_after_two_minutes_and_names_no_address(far, tmp_path, ask):
    storage, client, clock = far
    client.down = True
    with pytest.raises(Unreachable) as e:
        ASKS[ask](storage, tmp_path)
    assert clock.waits == [2, 4, 8, 16, 32]
    assert str(e.value) == "the data storage could not be reached (EndpointConnectionError)"
    told = "".join(traceback.format_exception(e.value))
    assert not [name for name in (BUCKET, FOLDER, "https") if name in told]


@pytest.mark.parametrize("code,status,tries", [("AccessDenied", 403, 1), ("ExpiredToken", 400, 1), ("SlowDown", 503, 6), ("InternalError", 500, 6)])
def test_s3_a_refusal_is_not_asked_again_and_trouble_of_the_storage_is(far, monkeypatch, code, status, tries):
    storage, client, _ = far
    asked = []

    def refuse(**_):
        asked.append(1)
        raise ClientError({"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}, "GetObject")

    monkeypatch.setattr(client, "get_object", refuse)
    with pytest.raises(ClientError if tries == 1 else Unreachable):
        storage.get("a/b")
    assert len(asked) == tries
    monkeypatch.undo()
    with pytest.raises(FileNotFoundError):
        storage.get("no/such")
    assert not storage.exists("no/such")


def test_s3_a_role_is_assumed_at_the_first_request_so_no_line_is_needed_before():
    settings = {"region": "us-east-1", "role_arn": "arn:aws:iam::" + "123456789012" + ":role/r",
                "sts_endpoint_url": "http://127.0.0.1:9"}
    client = build_s3_client(settings, "k", "s")
    with pytest.raises(EndpointConnectionError):
        client.head_object(Bucket="test-bucket", Key="k")
