"""S3-compatible storage for documents and metadata.

Supports Garage, MinIO, and any S3-compatible endpoint.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from rag_core.security import sanitize_s3_key, validate_path_under

logger = logging.getLogger(__name__)

# Security: maximum size (bytes) for text downloads to prevent memory exhaustion
_MAX_DOWNLOAD_BYTES = 512 * 1024 * 1024  # 512 MB


class S3Storage:
    """Manages files on an S3-compatible object store."""

    def __init__(
        self,
        endpoint_url: str,
        bucket: str,
        access_key: str,
        secret_key: str,
        region_name: str = "garage",
    ) -> None:
        self._bucket = bucket
        self._client = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            config=Config(signature_version="s3v4"),
            region_name=region_name,
        )
        logger.info("S3Storage initialised: endpoint=%s bucket=%s", endpoint_url, bucket)

    @property
    def bucket(self) -> str:
        return self._bucket

    def upload_text(
        self,
        key: str,
        content: str,
        content_type: str = "text/plain",
        max_bytes: int = _MAX_DOWNLOAD_BYTES,
    ) -> None:
        """Upload text content to an S3 key.

        Security: enforces a maximum upload size to prevent runaway writes
        (e.g. from accidentally exporting an unbounded dataset).
        """
        key = sanitize_s3_key(key)
        encoded = content.encode("utf-8")
        if len(encoded) > max_bytes:
            raise ValueError(
                f"Upload to s3://{self._bucket}/{key} rejected: content is "
                f"{len(encoded):,} bytes, exceeding the {max_bytes:,}-byte limit"
            )
        self._client.put_object(
            Bucket=self._bucket,
            Key=key,
            Body=encoded,
            ContentType=content_type,
        )
        logger.debug("Uploaded text → s3://%s/%s", self._bucket, key)

    def upload_json(self, key: str, data: dict | list) -> None:
        """Upload JSON data to an S3 key."""
        self.upload_text(key, json.dumps(data, ensure_ascii=False, indent=2), "application/json")

    def download_text(self, key: str, max_bytes: int = _MAX_DOWNLOAD_BYTES) -> str | None:
        """Download text content from an S3 key. Returns None if not found.

        Security: enforces a maximum download size to prevent memory exhaustion
        from unexpectedly large or maliciously crafted objects.
        """
        key = sanitize_s3_key(key)
        try:
            resp = self._client.get_object(Bucket=self._bucket, Key=key)
            content_length = resp.get("ContentLength", 0)
            if content_length and content_length > max_bytes:
                raise ValueError(
                    f"S3 object s3://{self._bucket}/{key} is {content_length:,} bytes, "
                    f"exceeding the {max_bytes:,}-byte limit"
                )
            data = resp["Body"].read(max_bytes + 1)
            if len(data) > max_bytes:
                raise ValueError(
                    f"S3 object s3://{self._bucket}/{key} exceeded "
                    f"the {max_bytes:,}-byte download limit"
                )
            return data.decode("utf-8")
        except ClientError as e:
            if e.response["Error"]["Code"] == "NoSuchKey":
                return None
            raise

    def download_json(self, key: str) -> dict | list | None:
        """Download and parse JSON from an S3 key."""
        text = self.download_text(key)
        if text is None:
            return None
        return json.loads(text)

    def upload_file(self, local_path: str, s3_key: str) -> None:
        """Upload a single local file to the bucket."""
        s3_key = sanitize_s3_key(s3_key)
        self._client.upload_file(local_path, self._bucket, s3_key)
        logger.debug("Uploaded %s → s3://%s/%s", local_path, self._bucket, s3_key)

    def download_file(self, s3_key: str, local_path: str) -> None:
        """Download a single file from the bucket."""
        s3_key = sanitize_s3_key(s3_key)
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        self._client.download_file(self._bucket, s3_key, local_path)

    def download_all(self, local_dir: str, prefix: str = "") -> int:
        """Download all objects (optionally with prefix) into local_dir."""
        local = Path(local_dir)
        local.mkdir(parents=True, exist_ok=True)
        keys = self.list_files(prefix=prefix)
        downloaded = 0
        for key in keys:
            safe_key = sanitize_s3_key(key)
            dest = local / safe_key
            if not validate_path_under(dest, local):
                logger.warning("Skipping unsafe S3 key: %s", key)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                self._client.download_file(self._bucket, key, str(dest))
                downloaded += 1
            except ClientError:
                logger.exception("Failed to download s3://%s/%s", self._bucket, key)
        return downloaded

    def upload_all(self, local_dir: str, prefix: str = "") -> int:
        """Upload every file under local_dir to the bucket."""
        local = Path(local_dir)
        if not local.exists():
            return 0
        uploaded = 0
        for fpath in sorted(local.rglob("*")):
            if fpath.is_dir():
                continue
            rel = str(fpath.relative_to(local))
            s3_key = f"{prefix}/{rel}" if prefix else rel
            try:
                self.upload_file(str(fpath), s3_key)
                uploaded += 1
            except ClientError:
                logger.exception("Failed to upload %s", fpath)
        return uploaded

    def delete_file(self, s3_key: str) -> None:
        """Delete a single object from the bucket."""
        s3_key = sanitize_s3_key(s3_key)
        self._client.delete_object(Bucket=self._bucket, Key=s3_key)
        logger.debug("Deleted s3://%s/%s", self._bucket, s3_key)

    def list_files(self, prefix: str = "") -> list[str]:
        """List all object keys in the bucket (optionally with prefix)."""
        keys: list[str] = []
        paginator = self._client.get_paginator("list_objects_v2")
        kwargs: dict = {"Bucket": self._bucket}
        if prefix:
            kwargs["Prefix"] = prefix
        for page in paginator.paginate(**kwargs):
            for obj in page.get("Contents", []):
                keys.append(obj["Key"])
        return keys

    def key_exists(self, key: str) -> bool:
        """Check if a key exists in the bucket."""
        key = sanitize_s3_key(key)
        try:
            self._client.head_object(Bucket=self._bucket, Key=key)
            return True
        except ClientError:
            return False
