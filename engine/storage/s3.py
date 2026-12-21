"""S3-compatible backend (boto3), confined to one folder of one bucket."""
from __future__ import annotations

import base64
import hashlib
from typing import Any

from botocore.exceptions import ClientError

from .base import ChecksumMismatch, Storage, StorageError, normalize_key


class S3Storage(Storage):
    def __init__(self, client: Any, bucket: str, lake_folder: str, use_sha256_checksum: bool = True):
        if not bucket:
            raise StorageError("bucket is not configured")
        folder = normalize_key(lake_folder or "")
        self.client = client
        self.bucket = bucket
        self.folder = folder
        self.use_sha256 = use_sha256_checksum
        self._md5: dict[str, str] = {}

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
        else:
            self._md5[key] = hashlib.md5(data).hexdigest()  # noqa: S324 - integrity only
        self.client.put_object(**kwargs)

    def _verify(self, key, sha256, size):
        kwargs: dict[str, Any] = {"Bucket": self.bucket, "Key": self._full(key)}
        if self.use_sha256:
            kwargs["ChecksumMode"] = "ENABLED"
        head = self.client.head_object(**kwargs)
        if head.get("ContentLength") != size:
            raise ChecksumMismatch(f"size mismatch after upload of {key}")
        if self.use_sha256:
            if head.get("ChecksumSHA256") != self._b64(sha256):
                raise ChecksumMismatch(f"sha256 mismatch after upload of {key}")
        else:
            # ETag equals the MD5 for single-part uploads on S3-compatible stores
            etag = str(head.get("ETag", "")).strip('"')
            if etag != self._md5.pop(key, None):
                raise ChecksumMismatch(f"etag mismatch after upload of {key}")

    def _get(self, key):
        try:
            return self.client.get_object(Bucket=self.bucket, Key=self._full(key))["Body"].read()
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") in ("NoSuchKey", "404"):
                raise FileNotFoundError(key) from e
            raise

    def _head(self, key):
        try:
            return self.client.head_object(Bucket=self.bucket, Key=self._full(key))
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
            resp = self.client.list_objects_v2(**kwargs)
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

