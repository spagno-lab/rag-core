"""Security utilities — path sanitization, HMAC callbacks, rate limiting."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import os
import re
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

# HMAC callback validity window (seconds)
_HMAC_CALLBACK_TTL = 300  # 5 minutes

# ---------------------------------------------------------------------------
# Path / filename sanitization
# ---------------------------------------------------------------------------

_SAFE_FILENAME_RE = re.compile(r"[^\w\s\-]", re.UNICODE)

# Maximum allowed length for free-text inputs fed to LLMs or stored
_MAX_QUERY_LEN = 4000
_MAX_DOCUMENT_LEN = 100_000  # 100 KB per document


def sanitize_filename(name: str, max_len: int = 50) -> str:
    """Sanitize a user-provided name for use as a filename.

    - Strips path separators and traversal sequences
    - Strips control characters (including newlines, null bytes)
    - Keeps Unicode letters, digits, hyphens, underscores
    - Converts spaces to hyphens
    - Lowercases and truncates
    """
    name = unicodedata.normalize("NFC", name)
    # Security: strip control characters before any other processing
    name = re.sub(r"[\x00-\x1f\x7f]", "", name)
    name = os.path.basename(name)
    name = name.replace("..", "").replace("/", "").replace("\\", "")
    name = name.lower().strip().replace(" ", "-")
    name = _SAFE_FILENAME_RE.sub("", name)
    name = re.sub(r"-{2,}", "-", name).strip("-")
    if not name:
        name = "untitled"
    return name[:max_len]


def sanitize_category(category: str) -> str:
    """Sanitize a category name (ASCII alphanumeric + hyphens only).

    Security: allows only [a-z0-9-] to prevent injection in paths/keys.
    """
    cat = category.lower().strip()
    cat = os.path.basename(cat)
    cat = cat.replace("..", "").replace("/", "").replace("\\", "")
    # Security: explicit allowlist — no backslash escape needed here
    cat = re.sub(r"[^a-z0-9-]", "", cat)
    if not cat:
        cat = "general"
    return cat


def validate_path_under(filepath: Path, base_dir: Path) -> bool:
    """Return True if *filepath* resolves to a location under *base_dir*."""
    try:
        filepath.resolve().relative_to(base_dir.resolve())
        return True
    except ValueError:
        return False


def is_ssrf_safe_url(url: str) -> bool:
    """Return True if *url* is safe to fetch (not an internal/private address).

    Blocks:
    - Non-HTTP(S) schemes (file://, ftp://, etc.)
    - Loopback, private, link-local, multicast, reserved IP ranges
    - Known internal hostnames and TLDs (.local, .internal, .lan, .localdomain)
    """
    try:
        parsed = urlparse(url)
    except Exception:
        return False

    if parsed.scheme not in ("http", "https"):
        return False

    hostname = parsed.hostname
    if not hostname:
        return False

    _BLOCKED_HOSTS = {"localhost", "::1", "0.0.0.0"}
    if hostname.lower() in _BLOCKED_HOSTS:
        return False

    _BLOCKED_SUFFIXES = (".local", ".internal", ".lan", ".localdomain")
    if any(hostname.lower().endswith(s) for s in _BLOCKED_SUFFIXES):
        return False

    try:
        addr = ipaddress.ip_address(hostname)
        if (
            addr.is_private
            or addr.is_loopback
            or addr.is_link_local
            or addr.is_multicast
            or addr.is_reserved
            or addr.is_unspecified
        ):
            return False
    except ValueError:
        pass  # Hostname, not a bare IP — allow (DNS resolution happens at fetch time)

    return True


def sanitize_s3_key(key: str) -> str:
    """Sanitize an S3 object key to prevent traversal/injection.

    Allows: letters (including accented), digits, hyphens, underscores,
    dots, and forward slashes. Removes '..' sequences (while loop).
    """
    while ".." in key:
        key = key.replace("..", "")
    key = key.replace("\\", "/")
    key = re.sub(r"[^\w\s\-./]", "", key, flags=re.UNICODE)
    while "//" in key:
        key = key.replace("//", "/")
    key = key.lstrip("/")
    if not key:
        key = "untitled"
    return key


# ---------------------------------------------------------------------------
# HMAC for callback data
# ---------------------------------------------------------------------------


def sign_callback(data: str, secret: str) -> str:
    """Create an HMAC-SHA256 signature for callback data.

    Security: returns the full 64-char hex digest (256 bits) — no truncation.
    Truncating reduces the brute-force search space and should be avoided.
    """
    return hmac.new(secret.encode(), data.encode(), hashlib.sha256).hexdigest()


def make_signed_callback(
    prefix: str, payload: str, secret: str, user_id: int = 0
) -> str:
    """Build a signed callback_data string with timestamp bucket."""
    ts_bucket = int(time.time() // _HMAC_CALLBACK_TTL)
    sign_data = f"{prefix}:{payload}:{user_id}:{ts_bucket}"
    sig = sign_callback(sign_data, secret)
    return f"{prefix}:{payload}:{user_id}:{ts_bucket}:{sig}"


def verify_signed_callback(
    callback_data: str, prefix: str, secret: str
) -> tuple[bool, str, int]:
    """Verify a signed callback_data.

    Returns (valid, payload, original_user_id).

    Security notes:
    - Uses ``hmac.compare_digest`` to avoid timing attacks.
    - Validates timestamp bucket to prevent replay attacks.
    - All comparisons are done in constant time regardless of match.
    """
    parts = callback_data.split(":")
    if len(parts) < 5 or parts[0] != prefix:
        return False, "", 0

    payload = parts[1]
    try:
        user_id = int(parts[2])
        ts_bucket = int(parts[3])
    except ValueError:
        return False, "", 0

    # The signature may contain colons (full hex digest doesn't, but be safe)
    sig = ":".join(parts[4:])
    sign_data = f"{prefix}:{payload}:{user_id}:{ts_bucket}"
    expected_sig = sign_callback(sign_data, secret)

    current_bucket = int(time.time() // _HMAC_CALLBACK_TTL)
    if abs(current_bucket - ts_bucket) > 1:
        # Reject replayed callbacks outside the validity window
        return False, "", 0

    # Security: constant-time comparison to prevent timing oracle attacks
    if hmac.compare_digest(sig, expected_sig):
        return True, payload, user_id
    return False, "", 0


# ---------------------------------------------------------------------------
# Per-user rate limiter
# ---------------------------------------------------------------------------


class RateLimiter:
    """Per-key rate limiter with periodic cleanup."""

    def __init__(
        self, max_requests: int = 20, window_seconds: int = 60
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, list[float]] = defaultdict(list)
        self._last_cleanup = time.time()
        self._cleanup_interval = 3600

    def is_allowed(self, key: str) -> bool:
        """Check whether *key* may perform another request."""
        self._maybe_cleanup()
        now = time.time()
        bucket = self._buckets[key]
        bucket[:] = [ts for ts in bucket if now - ts < self.window_seconds]
        if len(bucket) >= self.max_requests:
            return False
        bucket.append(now)
        return True

    def _maybe_cleanup(self) -> None:
        now = time.time()
        if now - self._last_cleanup < self._cleanup_interval:
            return
        self._last_cleanup = now
        # Security: bounded memory — evict buckets with no recent activity
        stale = [
            k for k, ts in self._buckets.items()
            if not ts or (now - max(ts)) > self._cleanup_interval
        ]
        for k in stale:
            del self._buckets[k]


def truncate_input(text: str, max_len: int = _MAX_QUERY_LEN) -> str:
    """Truncate free-text input to a safe maximum length.

    Security: prevents unbounded memory usage and excessively large LLM prompts
    that could be used for resource exhaustion or prompt injection via padding.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}")
    return text[:max_len]
