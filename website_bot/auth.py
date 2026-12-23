import hashlib
import hmac
import ipaddress
import secrets
import socket
import threading
import time
from collections import defaultdict, deque
from urllib.parse import urlparse

from website_bot.config import IP_HASH_SALT


def hash_secret(plaintext: str) -> str:
    return hashlib.sha256(plaintext.encode("utf-8")).hexdigest()


def hash_ip(ip: str | None) -> str:
    raw = (ip or "unknown").strip()
    return hmac.new(IP_HASH_SALT.encode("utf-8"), raw.encode("utf-8"), hashlib.sha256).hexdigest()[:24]


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    if not stored_hash or not stored_hash.startswith("scrypt$"):
        return False
    parts = stored_hash.split("$")
    if len(parts) != 3:
        return False
    try:
        salt = bytes.fromhex(parts[1])
        expected = bytes.fromhex(parts[2])
    except ValueError:
        return False
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
    return hmac.compare_digest(dk, expected)


def origin_allowed(origin: str | None, allowed_origins: list[str] | None, same_origin: str | None = None) -> bool:
    """
    Strictly fail-closed Origin check.
    - Empty allowlist rejects all cross-origin requests.
    - Same-origin hosted /chat/{slug} requests matching `same_origin` are permitted.
    - Bare domain entries like 'example.com' match 'https://example.com' and subdomains.
    - Explicit '*' opt-in allows any origin (not recommended in production).
    """
    norm = (origin or "").strip().rstrip("/").lower()
    if not norm:
        return False

    if same_origin and norm == same_origin.strip().rstrip("/").lower():
        return True

    if not allowed_origins:
        return False

    for raw_entry in allowed_origins:
        entry = (raw_entry or "").strip().rstrip("/").lower()
        if not entry:
            continue
        if entry == "*":
            return True
        if norm == entry:
            return True
        if "://" not in entry:
            parsed = urlparse(norm)
            host = (parsed.hostname or "").lower()
            if parsed.scheme in ("http", "https") and (host == entry or host.endswith(f".{entry}")):
                return True
    return False


def is_safe_public_url(url: str) -> bool:
    """SSRF guard: allow only http(s) URLs that resolve strictly to globally routable public IPs."""
    try:
        parsed = urlparse(url.strip())
    except Exception:
        return False
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    if host in ("localhost", "localhost.localdomain"):
        return False
    try:
        return ipaddress.ip_address(host).is_global
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(
            host,
            parsed.port or (443 if parsed.scheme == "https" else 80),
            type=socket.SOCK_STREAM,
        )
    except socket.gaierror:
        return False
    if not infos:
        return False
    for info in infos:
        try:
            if not ipaddress.ip_address(info[4][0]).is_global:
                return False
        except ValueError:
            return False
    return True


class SlidingRateLimiter:
    """Thread-safe sliding-window RPM limiter supporting IP + session + bot buckets."""

    def __init__(self):
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str, rpm: int) -> tuple[bool, int]:
        limit = max(1, int(rpm))
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            q = self._buckets[key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                retry_after = max(1, int(60.0 - (now - q[0])))
                return False, retry_after
            q.append(now)
            return True, 0

    def check_many(self, checks: list[tuple[str, int]]) -> tuple[bool, int]:
        """Atomically evaluate multiple (bucket_key, rpm) limits."""
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            for key, rpm in checks:
                limit = max(1, int(rpm))
                q = self._buckets[key]
                while q and q[0] <= cutoff:
                    q.popleft()
                if len(q) >= limit:
                    retry_after = max(1, int(60.0 - (now - q[0])))
                    return False, retry_after
            for key, _ in checks:
                self._buckets[key].append(now)
            return True, 0
