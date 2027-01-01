"""S3-compatible backend (boto3), confined to one folder of one bucket."""
from __future__ import annotations

import base64
import hashlib
import time
from collections.abc import Callable
from typing import Any, BinaryIO

from botocore.exceptions import ClientError, ConnectionError, HTTPClientError, IncompleteReadError

from .base import ChecksumMismatch, Storage, StorageError, Unreachable, normalize_key

PATIENCE = 120          # seconds after the first failure in which a reader tries again
FIRST_WAIT = 2          # seconds before the second try; each later wait is twice as long


def _of_the_line(e: Exception) -> bool:
    """Whether the line or the storage's own trouble made it fail, and not a refusal: no such key, or no right to it."""
    if isinstance(e, ClientError):
        return e.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0) in (429, *range(500, 600))
    return isinstance(e, (ConnectionError, HTTPClientError, IncompleteReadError))


class _Counted:
    """The body of an answer. `count` is told how much of it came over the line, also when that broke off."""

    def __init__(self, body: BinaryIO, count: Callable[[str, int], None]):
        self._body, self._count, self._size = body, count, 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._count("fetched", self._size)
        self._body.close()

    def read(self, size: int) -> bytes:
        piece = self._body.read(size)
        self._size += len(piece)
        return piece


class S3Storage(Storage):
    def __init__(self, client: Any, bucket: str, lake_folder: str, use_sha256_checksum: bool = True,
                 count: Callable[[str, int], None] = lambda what, size: None):
        if not bucket:
            raise StorageError("bucket is not configured")
        folder = normalize_key(lake_folder or "")
        self.client = client
        self.bucket = bucket
        self.folder = folder
        self.use_sha256 = use_sha256_checksum
        self._count = count

    def _patiently(self, read: Callable[[], Any]) -> Any:
        wait, end = FIRST_WAIT, None
        while True:
            try:
                return read()
            except Exception as e:
                if not _of_the_line(e):
                    raise
                end = end or time.monotonic() + PATIENCE
                left = end - time.monotonic()
                if left <= 0:                                 # the error itself holds the address, so only its kind is told
                    raise Unreachable(f"the data storage could not be reached ({type(e).__name__})") from None
            time.sleep(min(wait, left))                       # the last try is at the end of the time
            wait *= 2

    def _full(self, key: str) -> str:
        return f"{self.folder}/{key}"

    @staticmethod
    def _b64(sha256_hex: str) -> str:
        return base64.b64encode(bytes.fromhex(sha256_hex)).decode()

    def _put(self, key, data, sha256):
        kwargs: dict[str, Any] = {"Bucket": self.bucket, "Key": self._full(key), "Body": data}
        if self.use_sha256:
            kwargs["ChecksumAlgorithm"] = "SHA256"
            kwargs["ChecksumSHA256"] = self._b64(sha256)
        self.client.put_object(**kwargs)

    def _verify(self, key, sha256, size):
        kwargs: dict[str, Any] = {"Bucket": self.bucket, "Key": self._full(key)}
        if self.use_sha256:
            kwargs["ChecksumMode"] = "ENABLED"
        head = self._patiently(lambda: self.client.head_object(**kwargs))
        if head.get("ContentLength") != size:
            raise ChecksumMismatch(f"size mismatch after upload of {key}")
        if self.use_sha256:
            if head.get("ChecksumSHA256") != self._b64(sha256):
                raise ChecksumMismatch(f"sha256 mismatch after upload of {key}")
        else:
            # ETags are not MD5 digests for encrypted objects, so compare a read-back instead
            body = self._get(key)
            if hashlib.sha256(body).hexdigest() != sha256:
                raise ChecksumMismatch(f"sha256 mismatch on read-back after upload of {key}")

    def _get(self, key):
        def read():
            with self._open(key) as body:
                return b"".join(iter(lambda: body.read(1 << 20), b""))

        return self._patiently(read)

    def _open(self, key):
        try:
            return _Counted(self.client.get_object(Bucket=self.bucket, Key=self._full(key))["Body"], self._count)
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") in ("NoSuchKey", "404"):
                raise FileNotFoundError(key) from e
            raise

    def _stored_sha256(self, key):
        # S3 works this out itself when an object is written, and refuses the object when it is not what was announced
        if not self.use_sha256:
            return None
        head = self._head(key, ChecksumMode="ENABLED") or {}
        stored = head.get("ChecksumSHA256")
        # an object uploaded in parts may have a checksum of the checksums of its parts, marked with their number
        if not stored or "-" in stored or head.get("ChecksumType", "FULL_OBJECT") != "FULL_OBJECT":
            return None
        return base64.b64decode(stored).hex()

    def _head(self, key, **asked):
        try:
            return self._patiently(lambda: self.client.head_object(Bucket=self.bucket, Key=self._full(key), **asked))
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                return None
            raise

    def _exists(self, key):
        return self._head(key) is not None

    def _size(self, key):
        h = self._head(key)
        if h is None:
            raise FileNotFoundError(key)
        return int(h["ContentLength"])

    def _list(self, prefix):
        base = self.folder + "/"
        full_prefix = base + (prefix + "/" if prefix else "")
        out: list[str] = []
        token = None
        while True:
            kwargs: dict[str, Any] = {"Bucket": self.bucket, "Prefix": full_prefix}
            if token:
                kwargs["ContinuationToken"] = token
            resp = self._patiently(lambda: self.client.list_objects_v2(**kwargs))
            for obj in resp.get("Contents", []):
                k = obj["Key"]
                if not k.startswith(base):
                    raise StorageError("listing returned a key outside the lake folder")
                out.append(k[len(base):])
            if resp.get("IsTruncated"):
                token = resp.get("NextContinuationToken")
            else:
                return out

    def _delete(self, key):
        self.client.delete_object(Bucket=self.bucket, Key=self._full(key))

