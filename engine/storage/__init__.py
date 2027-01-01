"""Storage backends and the factory that builds one from an instance's configuration."""
from __future__ import annotations

from pathlib import Path

from ..config import ConfigError, Instance
from .base import BeingRebuilt, ChecksumMismatch, OutsideLakeError, Storage, StorageError, Unreachable, normalize_key
from .local import LocalStorage
from .s3 import S3Storage

__all__ = [
    "Storage", "StorageError", "OutsideLakeError", "ChecksumMismatch", "Unreachable", "BeingRebuilt", "LocalStorage", "S3Storage",
    "normalize_key", "open_storage", "build_s3_client",
]


def _placeholder(value: object) -> bool:
    return not value or str(value).startswith("REPLACE_WITH")


def build_s3_client(cfg: dict, access_key: str, secret_key: str):
    """boto3 S3 client from instance configuration; assumes a role if one is configured."""
    import boto3
    from botocore.config import Config

    line = Config(connect_timeout=10)        # where there is no line: the readers try again themselves (s3.py)
    region = cfg.get("region")
    endpoint = cfg.get("endpoint_url") or None
    role = cfg.get("role_arn") or None
    if not role:
        return boto3.client(
            "s3", aws_access_key_id=access_key, aws_secret_access_key=secret_key,
            region_name=region, endpoint_url=endpoint, config=line,
        )
    import botocore.session
    from botocore.credentials import DeferredRefreshableCredentials

    sts = boto3.client(
        "sts", aws_access_key_id=access_key, aws_secret_access_key=secret_key,
        region_name=region, endpoint_url=cfg.get("sts_endpoint_url") or None, config=line,
    )  # STS is not served by S3-compatible endpoints; only an explicit STS endpoint is used

    def refresh() -> dict:
        c = sts.assume_role(RoleArn=role, RoleSessionName="research-engine", DurationSeconds=3600)["Credentials"]
        return {
            "access_key": c["AccessKeyId"], "secret_key": c["SecretAccessKey"],
            "token": c["SessionToken"], "expiry_time": c["Expiration"].isoformat(),
        }

    # asked for at the first request, so that what is kept of the lake can be read without a line
    creds = DeferredRefreshableCredentials(refresh_using=refresh, method="sts-assume-role")
    bsession = botocore.session.get_session()
    bsession._credentials = creds  # documented pattern for auto-refreshing assumed-role credentials
    bsession.set_config_variable("region", region)
    return boto3.Session(botocore_session=bsession).client("s3", endpoint_url=endpoint, config=line)


def open_storage(inst: Instance) -> Storage:
    cfg = inst.load_config("storage")
    backend = cfg.get("backend")
    if backend == "local":
        raw = (cfg.get("local") or {}).get("lake_path")
        if _placeholder(raw):
            raise ConfigError("storage.local.lake_path is not set")
        root = Path(raw).expanduser()
        if not root.is_absolute():
            root = inst.path / root
        root = root.resolve()
        if root == inst.path or root in inst.path.parents:
            raise ConfigError("the lake folder must not be the instance directory or contain it")
        for reserved in (inst.config_dir, inst.cache_dir, inst.ledger_dir, inst.reports_dir, inst.secrets_dir):
            if root == reserved or reserved in root.parents or root in reserved.parents:
                raise ConfigError("the lake folder must not overlap config, cache, ledger, reports or secrets")
        return LocalStorage(root)
    if backend == "s3":
        s3 = cfg.get("s3") or {}
        for k in ("bucket", "lake_folder", "region"):
            if _placeholder(s3.get(k)):
                raise ConfigError(f"storage.s3.{k} is not set in {inst.config_dir / 'storage.yaml'}")
        client = build_s3_client(s3, inst.secret("AWS_ACCESS_KEY_ID"), inst.secret("AWS_SECRET_ACCESS_KEY"))
        from ..downloads import Downloads                 # here: the cache, which both use, reads the lake through this module
        from ..kept_files import KeptFiles

        owner = inst.load_config("instance").get("trial_copy_of")           # whose lake it is, where this is a throwaway copy
        count = Downloads(Path(owner or inst.path) / "reports").add
        storage = S3Storage(client, s3["bucket"], s3["lake_folder"], bool(s3.get("use_sha256_checksum", True)), count)
        if not owner:
            storage.kept = KeptFiles(inst.cache_dir, inst.ledger_dir, inst.kept_files_limit_bytes, count)
        return storage
    raise ConfigError("storage.backend must be 'local' or 's3'")
