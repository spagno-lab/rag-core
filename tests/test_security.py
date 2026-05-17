"""Tests for security utilities."""

from pathlib import Path

from rag_core.security import (
    RateLimiter,
    sanitize_filename,
    sanitize_s3_key,
    sign_callback,
    validate_path_under,
    make_signed_callback,
    verify_signed_callback,
)


class TestSanitizeFilename:
    def test_basic(self):
        assert sanitize_filename("Hello World") == "hello-world"

    def test_traversal(self):
        assert sanitize_filename("../../etc/passwd") == "passwd"

    def test_unicode(self):
        result = sanitize_filename("Ärger mit Ümlauten")
        assert "ärger" in result

    def test_empty(self):
        assert sanitize_filename("") == "untitled"

    def test_max_len(self):
        assert len(sanitize_filename("a" * 100, max_len=20)) == 20


class TestSanitizeS3Key:
    def test_basic(self):
        assert sanitize_s3_key("projects/cilium/raw/test.md") == "projects/cilium/raw/test.md"

    def test_traversal(self):
        result = sanitize_s3_key("../../etc/passwd")
        assert ".." not in result

    def test_double_slash(self):
        result = sanitize_s3_key("a//b///c")
        assert "//" not in result

    def test_backslash(self):
        result = sanitize_s3_key("a\\b\\c")
        assert "\\" not in result
        assert "a/b/c" == result

    def test_empty(self):
        assert sanitize_s3_key("") == "untitled"


class TestValidatePathUnder:
    def test_valid(self, tmp_path):
        child = tmp_path / "subdir" / "file.txt"
        assert validate_path_under(child, tmp_path) is True

    def test_invalid(self, tmp_path):
        outside = Path("/etc/passwd")
        assert validate_path_under(outside, tmp_path) is False


class TestHMAC:
    def test_sign_callback(self):
        sig = sign_callback("test-data", "secret123")
        assert len(sig) == 12

    def test_make_and_verify(self):
        cb = make_signed_callback("fb", "thumbsup", "secret123", user_id=42)
        valid, payload, uid = verify_signed_callback(cb, "fb", "secret123")
        assert valid is True
        assert payload == "thumbsup"
        assert uid == 42

    def test_wrong_secret(self):
        cb = make_signed_callback("fb", "thumbsup", "secret123", user_id=42)
        valid, _, _ = verify_signed_callback(cb, "fb", "wrong-secret")
        assert valid is False


class TestRateLimiter:
    def test_allows_within_limit(self):
        rl = RateLimiter(max_requests=3, window_seconds=60)
        assert rl.is_allowed("user1") is True
        assert rl.is_allowed("user1") is True
        assert rl.is_allowed("user1") is True
        assert rl.is_allowed("user1") is False

    def test_different_keys(self):
        rl = RateLimiter(max_requests=1, window_seconds=60)
        assert rl.is_allowed("user1") is True
        assert rl.is_allowed("user2") is True
        assert rl.is_allowed("user1") is False
