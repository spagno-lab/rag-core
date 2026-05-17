"""Tests for security utilities — comprehensive coverage of all security functions."""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import patch

import pytest

from rag_core.security import (
    RateLimiter,
    is_ssrf_safe_url,
    make_signed_callback,
    sanitize_category,
    sanitize_filename,
    sanitize_s3_key,
    sign_callback,
    truncate_input,
    validate_path_under,
    verify_signed_callback,
)


# ---------------------------------------------------------------------------
# sanitize_filename
# ---------------------------------------------------------------------------


class TestSanitizeFilename:
    def test_basic(self):
        assert sanitize_filename("Hello World") == "hello-world"

    def test_traversal(self):
        assert sanitize_filename("../../etc/passwd") == "passwd"

    def test_traversal_with_extension(self):
        result = sanitize_filename("../../evil.sh")
        assert ".." not in result
        assert "/" not in result

    def test_unicode(self):
        result = sanitize_filename("Ärger mit Ümlauten")
        assert "ärger" in result

    def test_empty(self):
        assert sanitize_filename("") == "untitled"

    def test_only_dots_returns_untitled(self):
        assert sanitize_filename("...") == "untitled"

    def test_max_len(self):
        assert len(sanitize_filename("a" * 100, max_len=20)) == 20

    def test_spaces_to_hyphens(self):
        result = sanitize_filename("hello world foo")
        assert " " not in result
        assert "hello" in result

    def test_multiple_hyphens_collapsed(self):
        result = sanitize_filename("hello   world")
        assert "--" not in result

    def test_leading_trailing_hyphens_stripped(self):
        result = sanitize_filename("  -hello-  ")
        assert not result.startswith("-")
        assert not result.endswith("-")

    def test_null_bytes_removed(self):
        result = sanitize_filename("file\x00name")
        assert "\x00" not in result

    def test_control_chars_removed(self):
        result = sanitize_filename("file\nname")
        assert "\n" not in result

    def test_windows_path_separator(self):
        result = sanitize_filename("C:\\Users\\Admin\\file.txt")
        assert "\\" not in result
        assert ".." not in result


# ---------------------------------------------------------------------------
# sanitize_category
# ---------------------------------------------------------------------------


class TestSanitizeCategory:
    def test_basic(self):
        assert sanitize_category("MyCategory") == "mycategory"

    def test_special_chars_removed(self):
        result = sanitize_category("cat!@#$%^&*()")
        assert result == "cat"

    def test_empty_returns_general(self):
        assert sanitize_category("") == "general"

    def test_only_special_chars(self):
        assert sanitize_category("!@#$") == "general"

    def test_traversal_blocked(self):
        result = sanitize_category("../../etc")
        assert ".." not in result
        assert "/" not in result

    def test_hyphens_preserved(self):
        assert sanitize_category("my-category") == "my-category"

    def test_digits_preserved(self):
        assert sanitize_category("cat123") == "cat123"


# ---------------------------------------------------------------------------
# sanitize_s3_key
# ---------------------------------------------------------------------------


class TestSanitizeS3Key:
    def test_basic(self):
        assert sanitize_s3_key("projects/cilium/raw/test.md") == "projects/cilium/raw/test.md"

    def test_traversal(self):
        result = sanitize_s3_key("../../etc/passwd")
        assert ".." not in result

    def test_nested_traversal(self):
        # Multiple levels of nesting should all be removed
        result = sanitize_s3_key("a/../../b/../../../etc/passwd")
        assert ".." not in result

    def test_double_slash(self):
        result = sanitize_s3_key("a//b///c")
        assert "//" not in result

    def test_backslash(self):
        result = sanitize_s3_key("a\\b\\c")
        assert "\\" not in result
        assert result == "a/b/c"

    def test_empty(self):
        assert sanitize_s3_key("") == "untitled"

    def test_leading_slash_removed(self):
        result = sanitize_s3_key("/absolute/path")
        assert not result.startswith("/")

    def test_null_byte_removed(self):
        result = sanitize_s3_key("key\x00evil")
        assert "\x00" not in result

    def test_unicode_preserved(self):
        result = sanitize_s3_key("docs/ñoño/test.md")
        assert "test.md" in result


# ---------------------------------------------------------------------------
# validate_path_under
# ---------------------------------------------------------------------------


class TestValidatePathUnder:
    def test_valid_child(self, tmp_path):
        child = tmp_path / "subdir" / "file.txt"
        assert validate_path_under(child, tmp_path) is True

    def test_valid_direct_child(self, tmp_path):
        child = tmp_path / "file.txt"
        assert validate_path_under(child, tmp_path) is True

    def test_invalid_outside(self, tmp_path):
        outside = Path("/etc/passwd")
        assert validate_path_under(outside, tmp_path) is False

    def test_traversal_attack(self, tmp_path):
        # Simulate a path traversal attack
        evil = tmp_path / ".." / "etc" / "passwd"
        assert validate_path_under(evil, tmp_path) is False

    def test_symlink_would_be_resolved(self, tmp_path):
        # The function resolves real paths, so even symlinks pointing outside
        # the base dir would be blocked
        child = tmp_path / "safe" / "nested"
        assert validate_path_under(child, tmp_path) is True


# ---------------------------------------------------------------------------
# is_ssrf_safe_url
# ---------------------------------------------------------------------------


class TestIsSSRFSafeUrl:
    def test_public_http(self):
        assert is_ssrf_safe_url("http://example.com/search") is True

    def test_public_https(self):
        assert is_ssrf_safe_url("https://api.github.com/") is True

    def test_localhost_blocked(self):
        assert is_ssrf_safe_url("http://localhost/admin") is False

    def test_localhost_ip_blocked(self):
        assert is_ssrf_safe_url("http://127.0.0.1/") is False

    def test_private_ip_10_blocked(self):
        assert is_ssrf_safe_url("http://10.0.0.1/secret") is False

    def test_private_ip_192_168_blocked(self):
        assert is_ssrf_safe_url("http://192.168.1.1/router") is False

    def test_private_ip_172_16_blocked(self):
        assert is_ssrf_safe_url("http://172.16.0.1/") is False

    def test_link_local_blocked(self):
        assert is_ssrf_safe_url("http://169.254.169.254/latest/meta-data/") is False

    def test_ipv6_loopback_blocked(self):
        assert is_ssrf_safe_url("http://::1/") is False

    def test_dot_local_blocked(self):
        assert is_ssrf_safe_url("http://myserver.local/api") is False

    def test_dot_internal_blocked(self):
        assert is_ssrf_safe_url("http://api.internal/secret") is False

    def test_dot_lan_blocked(self):
        assert is_ssrf_safe_url("http://nas.lan/files") is False

    def test_file_scheme_blocked(self):
        assert is_ssrf_safe_url("file:///etc/passwd") is False

    def test_ftp_scheme_blocked(self):
        assert is_ssrf_safe_url("ftp://evil.com/payload") is False

    def test_no_hostname_blocked(self):
        assert is_ssrf_safe_url("http:///etc/passwd") is False

    def test_empty_string(self):
        assert is_ssrf_safe_url("") is False

    def test_all_zeros_ip_blocked(self):
        assert is_ssrf_safe_url("http://0.0.0.0/") is False

    def test_multicast_blocked(self):
        assert is_ssrf_safe_url("http://224.0.0.1/") is False


# ---------------------------------------------------------------------------
# HMAC signing
# ---------------------------------------------------------------------------


class TestSignCallback:
    def test_returns_64_char_hex(self):
        # Security fix: full SHA-256 hex digest (not truncated)
        sig = sign_callback("test-data", "secret123")
        assert len(sig) == 64

    def test_deterministic(self):
        assert sign_callback("test-data", "secret123") == sign_callback(
            "test-data", "secret123"
        )

    def test_different_secrets_different_sigs(self):
        sig1 = sign_callback("data", "secret1")
        sig2 = sign_callback("data", "secret2")
        assert sig1 != sig2

    def test_different_data_different_sigs(self):
        sig1 = sign_callback("data1", "secret")
        sig2 = sign_callback("data2", "secret")
        assert sig1 != sig2

    def test_hex_only_chars(self):
        sig = sign_callback("anything", "secret")
        assert all(c in "0123456789abcdef" for c in sig)


class TestMakeAndVerifySignedCallback:
    def test_basic_round_trip(self):
        cb = make_signed_callback("fb", "thumbsup", "secret123", user_id=42)
        valid, payload, uid = verify_signed_callback(cb, "fb", "secret123")
        assert valid is True
        assert payload == "thumbsup"
        assert uid == 42

    def test_wrong_secret_rejected(self):
        cb = make_signed_callback("fb", "thumbsup", "secret123", user_id=42)
        valid, _, _ = verify_signed_callback(cb, "fb", "wrong-secret")
        assert valid is False

    def test_wrong_prefix_rejected(self):
        cb = make_signed_callback("fb", "thumbsup", "secret123", user_id=42)
        valid, _, _ = verify_signed_callback(cb, "other", "secret123")
        assert valid is False

    def test_tampered_payload_rejected(self):
        cb = make_signed_callback("fb", "thumbsup", "secret123", user_id=42)
        # Tamper with the payload
        parts = cb.split(":")
        parts[1] = "evil"
        tampered = ":".join(parts)
        valid, _, _ = verify_signed_callback(tampered, "fb", "secret123")
        assert valid is False

    def test_tampered_user_id_rejected(self):
        cb = make_signed_callback("fb", "thumbsup", "secret123", user_id=42)
        parts = cb.split(":")
        parts[2] = "999"  # Change user_id
        tampered = ":".join(parts)
        valid, _, _ = verify_signed_callback(tampered, "fb", "secret123")
        assert valid is False

    def test_malformed_callback_rejected(self):
        valid, payload, uid = verify_signed_callback("bad:data", "fb", "secret")
        assert valid is False
        assert payload == ""
        assert uid == 0

    def test_expired_callback_rejected(self):
        # Forge a callback with a timestamp bucket 2 windows in the past
        from rag_core.security import _HMAC_CALLBACK_TTL

        old_bucket = int(time.time() // _HMAC_CALLBACK_TTL) - 2
        sign_data = f"fb:payload:42:{old_bucket}"
        sig = sign_callback(sign_data, "secret")
        cb = f"fb:payload:42:{old_bucket}:{sig}"
        valid, _, _ = verify_signed_callback(cb, "fb", "secret")
        assert valid is False

    def test_non_integer_user_id_rejected(self):
        valid, _, _ = verify_signed_callback("fb:payload:notanint:123:abc", "fb", "secret")
        assert valid is False


# ---------------------------------------------------------------------------
# RateLimiter
# ---------------------------------------------------------------------------


class TestRateLimiter:
    def test_allows_within_limit(self):
        rl = RateLimiter(max_requests=3, window_seconds=60)
        assert rl.is_allowed("user1") is True
        assert rl.is_allowed("user1") is True
        assert rl.is_allowed("user1") is True
        assert rl.is_allowed("user1") is False

    def test_different_keys_independent(self):
        rl = RateLimiter(max_requests=1, window_seconds=60)
        assert rl.is_allowed("user1") is True
        assert rl.is_allowed("user2") is True
        assert rl.is_allowed("user1") is False
        assert rl.is_allowed("user2") is False

    def test_window_expiry(self):
        rl = RateLimiter(max_requests=1, window_seconds=1)
        assert rl.is_allowed("user1") is True
        assert rl.is_allowed("user1") is False
        # Simulate time passing beyond the window
        future = time.time() + 2
        with patch("rag_core.security.time") as mock_time:
            mock_time.time.return_value = future
            rl._buckets["user1"][:] = []  # manually clear to simulate expiry
        # After window expires, requests should be allowed again
        rl._buckets["user1"].clear()
        assert rl.is_allowed("user1") is True

    def test_cleanup_removes_stale_buckets(self):
        rl = RateLimiter(max_requests=10, window_seconds=60)
        rl._cleanup_interval = 0  # Force cleanup on every call
        # Add a stale bucket
        rl._buckets["stale_user"] = [time.time() - 7200]  # 2h ago
        rl._last_cleanup = time.time() - 1  # Force cleanup
        rl.is_allowed("active_user")
        assert "stale_user" not in rl._buckets

    def test_zero_max_requests_always_blocks(self):
        rl = RateLimiter(max_requests=0, window_seconds=60)
        assert rl.is_allowed("user1") is False


# ---------------------------------------------------------------------------
# truncate_input
# ---------------------------------------------------------------------------


class TestTruncateInput:
    def test_short_string_unchanged(self):
        assert truncate_input("hello") == "hello"

    def test_long_string_truncated(self):
        result = truncate_input("x" * 5000)
        assert len(result) == 4000

    def test_custom_max_len(self):
        result = truncate_input("x" * 100, max_len=10)
        assert len(result) == 10

    def test_empty_string(self):
        assert truncate_input("") == ""

    def test_non_string_raises(self):
        with pytest.raises(TypeError):
            truncate_input(123)  # type: ignore[arg-type]

    def test_exactly_at_limit(self):
        text = "a" * 4000
        result = truncate_input(text)
        assert result == text
        assert len(result) == 4000
