"""A stand-in for a remote storage: an instance's local lake behind the client that `open_storage` would make, with a
line that can be slow, break off or be down."""
import base64
import collections
import hashlib
import io
import threading
import time
from pathlib import Path

import pytest
from botocore.exceptions import ClientError, EndpointConnectionError, ReadTimeoutError

from engine import kept_files, storage
from engine.config import Instance
from tests.stores import set_config

BUCKET, FOLDER = "a-private-bucket", "a-private-folder"


@pytest.fixture(autouse=True)
def room_on_the_disk(monkeypatch):
    """What is kept does not depend on how full the disk of the tests is. For every test of a module that imports it."""
    usage = collections.namedtuple("usage", "total used free")(2 ** 41, 2 ** 40, 2 ** 40)
    monkeypatch.setattr(kept_files.shutil, "disk_usage", lambda _: usage)


class Remote:
    """The client. `got`: the key of every object that was fetched, in order. `asked`: that of every request. `left`: how many more requests are
    answered before the line goes down; None: all."""

    def __init__(self, lake: Path, rate: float | None = None):
        self.lake, self.rate = lake, rate                  # bytes a second
        self.got, self.asked, self.down, self.breaks, self.left, self.lock = [], [], False, 0, None, threading.Lock()

    def _reach(self, key: str) -> None:
        with self.lock:
            self.asked.append(key.removeprefix(f"{FOLDER}/"))
            if self.left is not None:
                self.down, self.left = self.left <= 0, max(0, self.left - 1)
            if self.down:
                raise EndpointConnectionError(endpoint_url=f"https://{BUCKET}.example.invalid/{key}")

    def _file(self, key: str, what: str) -> Path:
        self._reach(key)
        file = self.lake / key.removeprefix(f"{FOLDER}/")
        if not file.is_file():
            raise ClientError({"Error": {"Code": "NoSuchKey"}, "ResponseMetadata": {"HTTPStatusCode": 404}}, what)
        return file

    def get_object(self, Bucket, Key):
        raw = self._file(Key, "GetObject").read_bytes()
        with self.lock:
            self.got.append(Key.removeprefix(f"{FOLDER}/"))
            broken, self.breaks = self.breaks > 0, max(0, self.breaks - 1)
        return {"Body": _Broken(Key) if broken else _Slow(raw, self.rate) if self.rate else io.BytesIO(raw)}

    def head_object(self, Bucket, Key, **_):
        raw = self._file(Key, "HeadObject").read_bytes()
        return {"ContentLength": len(raw), "ChecksumSHA256": base64.b64encode(hashlib.sha256(raw).digest()).decode()}

    def put_object(self, Bucket, Key, Body, **_):
        file = self.lake / Key.removeprefix(f"{FOLDER}/")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(Body if isinstance(Body, bytes) else Body.read())

    def list_objects_v2(self, Bucket, Prefix, **_):
        self._reach(Prefix)
        keys = (f"{FOLDER}/{f.relative_to(self.lake).as_posix()}" for f in self.lake.rglob("*") if f.is_file())
        return {"Contents": [{"Key": k} for k in keys if k.startswith(Prefix)]}

    def delete_object(self, Bucket, Key):
        (self.lake / Key.removeprefix(f"{FOLDER}/")).unlink(missing_ok=True)

    def stocks(self) -> list[str]:
        """The files of the stock table that were fetched since this was last asked."""
        found, self.got = [k for k in self.got if "stocks_daily" in k], []
        return found


class Clock:
    """In the place of `time` in engine/storage/s3.py: time that passes only while somebody waits."""

    def __init__(self):
        self.now, self.waits = 0.0, []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.waits.append(seconds)
        self.now += seconds


class _Slow(io.BytesIO):
    def __init__(self, raw, rate):
        super().__init__(raw)
        self.rate = rate

    def read(self, size=-1):
        piece = super().read(size)
        time.sleep(len(piece) / self.rate)
        return piece


class _Broken(io.BytesIO):
    """A body that breaks off."""

    def __init__(self, key):
        super().__init__()
        self.key = key

    def read(self, size=-1):
        raise ReadTimeoutError(endpoint_url=f"https://{BUCKET}.example.invalid/{self.key}")


def remote(inst: Instance, monkeypatch, rate: float | None = None) -> Remote:
    """From now on this instance's lake is a remote one with the same content."""
    client = Remote(inst.path / "lake", rate)
    set_config(inst, "storage", backend="s3", s3={"bucket": BUCKET, "lake_folder": FOLDER, "region": "nowhere"})
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(name, "made up")
    monkeypatch.setattr(storage, "build_s3_client", lambda *_: client)
    return client
