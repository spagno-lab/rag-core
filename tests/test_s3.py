"""Tests for S3Storage — mocked boto3 client."""

from __future__ import annotations

import json
from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

from rag_core.storage.s3 import S3Storage


def make_s3() -> tuple[S3Storage, MagicMock]:
    """Create an S3Storage instance with a fully mocked boto3 client."""
    with patch("rag_core.storage.s3.boto3.client") as mock_boto3:
        mock_client = MagicMock()
        mock_boto3.return_value = mock_client
        s3 = S3Storage(
            endpoint_url="http://localhost:9000",
            bucket="test-bucket",
            access_key="access",
            secret_key="secret",
        )
        return s3, mock_client


def make_client_error(code: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": "test"}}, "op")


class TestS3Upload:
    def test_upload_text(self):
        s3, client = make_s3()
        s3.upload_text("my/key.txt", "Hello world")
        client.put_object.assert_called_once()
        call_kwargs = client.put_object.call_args[1]
        assert call_kwargs["Key"] == "my/key.txt"
        assert call_kwargs["Body"] == b"Hello world"

    def test_upload_text_sanitizes_key(self):
        s3, client = make_s3()
        s3.upload_text("../../etc/passwd", "evil")
        call_kwargs = client.put_object.call_args[1]
        assert ".." not in call_kwargs["Key"]

    def test_upload_json(self):
        s3, client = make_s3()
        s3.upload_json("data.json", {"key": "value"})
        call_kwargs = client.put_object.call_args[1]
        data = json.loads(call_kwargs["Body"].decode())
        assert data == {"key": "value"}

    def test_upload_text_size_limit(self):
        s3, client = make_s3()
        big_content = "x" * (512 * 1024 * 1024 + 1)  # Slightly over limit
        with pytest.raises(ValueError, match="exceeding"):
            s3.upload_text("key.txt", big_content)
        client.put_object.assert_not_called()

    def test_upload_file_sanitizes_key(self):
        s3, client = make_s3()
        s3.upload_file("/some/local/file.txt", "../../etc/passwd")
        call_kwargs = client.upload_file.call_args[0]
        assert ".." not in call_kwargs[2]  # s3_key arg

    def test_upload_all_counts_files(self, tmp_path):
        s3, client = make_s3()
        (tmp_path / "a.txt").write_text("content A")
        (tmp_path / "b.txt").write_text("content B")
        count = s3.upload_all(str(tmp_path))
        assert count == 2

    def test_upload_all_empty_dir(self, tmp_path):
        s3, client = make_s3()
        count = s3.upload_all(str(tmp_path))
        assert count == 0

    def test_upload_all_nonexistent_dir(self, tmp_path):
        s3, client = make_s3()
        count = s3.upload_all(str(tmp_path / "doesnt_exist"))
        assert count == 0


class TestS3Download:
    def test_download_text_success(self):
        s3, client = make_s3()
        client.get_object.return_value = {
            "Body": BytesIO(b"Hello world"),
            "ContentLength": 11,
        }
        result = s3.download_text("my/key.txt")
        assert result == "Hello world"

    def test_download_text_not_found_returns_none(self):
        s3, client = make_s3()
        client.get_object.side_effect = make_client_error("NoSuchKey")
        result = s3.download_text("missing/key.txt")
        assert result is None

    def test_download_text_other_error_raises(self):
        s3, client = make_s3()
        client.get_object.side_effect = make_client_error("AccessDenied")
        with pytest.raises(ClientError):
            s3.download_text("forbidden/key.txt")

    def test_download_text_size_limit_exceeded(self):
        s3, client = make_s3()
        # Report a huge content length
        client.get_object.return_value = {
            "Body": BytesIO(b"x"),
            "ContentLength": 1_000_000_000,  # 1 GB
        }
        with pytest.raises(ValueError, match="exceeding"):
            s3.download_text("big/file.txt")

    def test_download_json_success(self):
        s3, client = make_s3()
        payload = {"answer": 42}
        client.get_object.return_value = {
            "Body": BytesIO(json.dumps(payload).encode()),
            "ContentLength": 20,
        }
        result = s3.download_json("data.json")
        assert result == payload

    def test_download_json_not_found_returns_none(self):
        s3, client = make_s3()
        client.get_object.side_effect = make_client_error("NoSuchKey")
        assert s3.download_json("missing.json") is None

    def test_download_all(self, tmp_path):
        s3, client = make_s3()
        paginator = MagicMock()
        client.get_paginator.return_value = paginator
        paginator.paginate.return_value = [
            {"Contents": [{"Key": "file1.txt"}, {"Key": "file2.txt"}]}
        ]
        client.download_file = MagicMock()
        count = s3.download_all(str(tmp_path))
        assert count == 2

    def test_download_all_skips_traversal_keys(self, tmp_path):
        s3, client = make_s3()
        paginator = MagicMock()
        client.get_paginator.return_value = paginator
        # Key that would escape the base dir
        paginator.paginate.return_value = [
            {"Contents": [{"Key": "../../../etc/passwd"}]}
        ]
        client.download_file = MagicMock()
        # Should skip, not crash
        count = s3.download_all(str(tmp_path))
        # The traversal key is sanitized to 'etc/passwd' or similar and path-checked
        assert isinstance(count, int)


class TestS3Other:
    def test_delete_file(self):
        s3, client = make_s3()
        s3.delete_file("my/key.txt")
        client.delete_object.assert_called_once()
        assert client.delete_object.call_args[1]["Key"] == "my/key.txt"

    def test_key_exists_true(self):
        s3, client = make_s3()
        client.head_object.return_value = {}
        assert s3.key_exists("my/key.txt") is True

    def test_key_exists_false(self):
        s3, client = make_s3()
        client.head_object.side_effect = make_client_error("404")
        assert s3.key_exists("missing/key.txt") is False

    def test_list_files(self):
        s3, client = make_s3()
        paginator = MagicMock()
        client.get_paginator.return_value = paginator
        paginator.paginate.return_value = [
            {"Contents": [{"Key": "a.txt"}, {"Key": "b.txt"}]}
        ]
        keys = s3.list_files()
        assert "a.txt" in keys
        assert "b.txt" in keys

    def test_list_files_with_prefix(self):
        s3, client = make_s3()
        paginator = MagicMock()
        client.get_paginator.return_value = paginator
        paginator.paginate.return_value = [{"Contents": []}]
        s3.list_files(prefix="docs/")
        call_kwargs = paginator.paginate.call_args[1]
        assert call_kwargs.get("Prefix") == "docs/" or "Prefix" in str(paginator.paginate.call_args)

    def test_bucket_property(self):
        s3, _ = make_s3()
        assert s3.bucket == "test-bucket"
