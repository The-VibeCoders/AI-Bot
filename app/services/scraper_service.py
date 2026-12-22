import ipaddress
import socket
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from app.core.logging_config import get_logger

logger = get_logger("scraper")

MAX_SCRAPE_BYTES = 512 * 1024  # 512 KB cap per page
MAX_PAGE_CHARS = 2000
MAX_REDIRECTS = 3
_BLOCKED_EXTENSIONS = (".pdf", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".zip", ".tar", ".gz", ".mp4", ".mp3")
_HEADERS = {"User-Agent": "Mozilla/5.0"}


def _is_safe_url(url: str) -> bool:
    """Allow only http(s) URLs that resolve strictly to public, globally routable IPs."""
    try:
        parsed = urlparse(url)
    except Exception:
        return False

    if parsed.scheme not in ("http", "https"):
        return False
    host = parsed.hostname
    if not host:
        return False
    if host.lower() in ("localhost", "localhost.localdomain"):
        return False

    # Fast check if hostname is a literal IP
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_global
    except ValueError:
        pass

    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except socket.gaierror:
        return False

    if not infos:
        return False

    for info in infos:
        raw_ip = info[4][0]
        try:
            ip = ipaddress.ip_address(raw_ip)
        except ValueError:
            return False
        if not ip.is_global:
            return False
    return True


def _fetch_html_safe(url: str, timeout: tuple = (5, 10)) -> str | None:
    """Fetch HTML with SSRF checks on every redirect hop and a strict byte limit."""
    current = url
    for _ in range(MAX_REDIRECTS + 1):
        if not _is_safe_url(current):
            return None
        resp = requests.get(
            current,
            headers=_HEADERS,
            timeout=timeout,
            stream=True,
            allow_redirects=False,
        )
        try:
            if resp.is_redirect or resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("Location")
                if not loc:
                    return None
                current = urljoin(current, loc)
                continue
            if resp.status_code != 200:
                return None
            ctype = resp.headers.get("Content-Type", "").lower()
            if "text/html" not in ctype and "text/plain" not in ctype:
                return None
            chunks = []
            total = 0
            for chunk in resp.iter_content(chunk_size=16384):
                if not chunk:
                    continue
                remaining = MAX_SCRAPE_BYTES - total
                if remaining <= 0:
                    break
                chunks.append(chunk[:remaining])
                total += min(len(chunk), remaining)
                if total >= MAX_SCRAPE_BYTES:
                    break
            encoding = resp.encoding or "utf-8"
            return b"".join(chunks).decode(encoding, errors="replace")
        finally:
            resp.close()
    return None


def _extract_text_from_html(html: str, max_chars: int = MAX_PAGE_CHARS) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "svg"]):
        tag.decompose()
    paragraphs = soup.find_all("p")
    if paragraphs:
        text = " ".join(p.get_text(" ", strip=True) for p in paragraphs if p.get_text(strip=True))
        if len(text) >= 50:
            return text[:max_chars]
    return soup.get_text(separator=" ", strip=True)[:max_chars]


def fetch_page_text(url: str, max_chars: int = MAX_PAGE_CHARS) -> str:
    """Public helper for fetching and summarizing a webpage safely (used by fetch_url tool)."""
    if not url:
        return "[ERROR] URL is required."
    if any(url.lower().split("?")[0].endswith(ext) for ext in _BLOCKED_EXTENSIONS):
        return "[ERROR] Binary/media URLs are not supported."
    if not _is_safe_url(url):
        return "[ERROR] URL blocked (only public http/https URLs are allowed)."
    try:
        html = _fetch_html_safe(url)
        if not html:
            return "[ERROR] Could not fetch webpage content."
        text = _extract_text_from_html(html, max_chars=max_chars)
        return text or "(empty page)"
    except Exception as e:
        return f"[ERROR] Failed to fetch URL: {e}"


def get_web_context(query: str, max_results: int = 3) -> str:
    logger.info("Searching live internet for: '%s'", query)
    if not query or len(query.strip()) < 2:
        return ""

    query = query.strip()
    results = None
    try:
        from ddgs import DDGS
        results = DDGS().text(query, max_results=max_results)
    except Exception:
        results = _duckduckgo_fallback(query, max_results)

    if not results:
        return ""
    scraped_text = []

    for res in results:
        url = res.get("href") or res.get("url", "")
        title = res.get("title", "No title")
        snippet = res.get("body", "") or res.get("snippet", "")
        if not url:
            continue

        try:
            page_content = _scrape_url(url)
            if page_content and len(page_content) > 50:
                scraped_text.append(f"Source: {title} ({url})\nSummary: {snippet}\nDetails: {page_content[:MAX_PAGE_CHARS]}")
            else:
                scraped_text.append(f"Source: {title} ({url})\nSummary: {snippet}")
        except Exception:
            scraped_text.append(f"Source: {title} ({url})\nSummary: {snippet}")

    return "\n\n".join(scraped_text) if scraped_text else ""


def _duckduckgo_fallback(query: str, max_results: int) -> list:
    try:
        resp = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query, "b": max_results},
            headers=_HEADERS,
            timeout=10,
        )
        if resp.status_code != 200:
            return []
        soup = BeautifulSoup(resp.text, "html.parser")
        return [
            {"href": r.get("href", ""), "title": r.get_text(), "body": ""}
            for r in soup.select(".result__a")[:max_results]
            if r.get("href")
        ]
    except Exception:
        return []


def _scrape_url(url: str, timeout: tuple = (5, 10)) -> str | None:
    try:
        if any(url.lower().split("?")[0].endswith(ext) for ext in _BLOCKED_EXTENSIONS):
            return None
        html = _fetch_html_safe(url, timeout=timeout)
        if not html:
            return None
        return _extract_text_from_html(html, max_chars=MAX_PAGE_CHARS)
    except Exception:
        return None
