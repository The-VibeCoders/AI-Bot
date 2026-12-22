import hashlib
import os
import re
import xml.etree.ElementTree as ET
from collections import deque
from urllib.parse import urldefrag, urljoin, urlparse
from urllib.robotparser import RobotFileParser

from bs4 import BeautifulSoup

from app.core.logging_config import get_logger
from app.core.security import resolve_within
from app.services.scraper_service import _fetch_html_safe, _is_safe_url

logger = get_logger("crawler")

MAX_CRAWL_PAGE_CHARS = 12000
MAX_CRAWL_LIMIT = 100
_SKIP_EXTS = (
    ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico",
    ".css", ".js", ".mjs", ".map", ".json", ".xml", ".zip", ".tar",
    ".gz", ".mp4", ".mp3", ".wav", ".woff", ".woff2", ".ttf", ".eot",
)


def normalize_crawl_url(url: str) -> str | None:
    """Normalize an http(s) URL (strip fragments, drop trailing slash except root)."""
    if not url:
        return None
    clean, _ = urldefrag(url.strip())
    parsed = urlparse(clean)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return None
    path = parsed.path or "/"
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    low_path = path.lower()
    if any(low_path.endswith(ext) for ext in _SKIP_EXTS):
        return None
    netloc = parsed.hostname.lower()
    if parsed.port and parsed.port not in (80, 443):
        netloc = f"{netloc}:{parsed.port}"
    return f"{parsed.scheme.lower()}://{netloc}{path}"


def is_same_domain(url: str, base_host: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    base = base_host.lower()
    if base.startswith("www."):
        base = base[4:]
    if host.startswith("www."):
        host = host[4:]
    return host == base


def path_allowed(url: str, include_paths: list[str] | None = None, exclude_paths: list[str] | None = None) -> bool:
    path = urlparse(url).path or "/"
    if include_paths:
        inc = [p.strip() for p in include_paths if p.strip()]
        if inc and not any(path.startswith(p if p.startswith("/") else f"/{p}") for p in inc):
            return False
    if exclude_paths:
        for p in exclude_paths:
            prefix = p.strip()
            if not prefix:
                continue
            if path.startswith(prefix if prefix.startswith("/") else f"/{prefix}"):
                return False
    return True


def extract_page_content(html: str, max_chars: int = MAX_CRAWL_PAGE_CHARS) -> tuple[str, str, list[str]]:
    """Return (title, cleaned_text, discovered_hrefs) from an HTML document."""
    soup = BeautifulSoup(html, "html.parser")
    title = ""
    if soup.title and soup.title.string:
        title = re.sub(r"\s+", " ", soup.title.string).strip()[:160]

    links: list[str] = []
    for a in soup.find_all("a", href=True):
        href = (a.get("href") or "").strip()
        if href and not href.startswith(("mailto:", "tel:", "javascript:", "#")):
            links.append(href)

    for tag in soup(["script", "style", "nav", "footer", "aside", "noscript", "svg"]):
        tag.decompose()

    main = soup.find("main") or soup.find("article") or soup.body or soup
    text = re.sub(r"\s+", " ", main.get_text(" ", strip=True)).strip()
    if len(text) > max_chars:
        text = text[:max_chars]
    return title, text, links


def _load_robots(start_url: str, fetch_fn) -> RobotFileParser | None:
    parsed = urlparse(start_url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    try:
        raw = fetch_fn(robots_url)
        if not raw:
            return None
        rp = RobotFileParser()
        rp.parse(raw.splitlines())
        return rp
    except Exception:
        return None


def _discover_sitemap_urls(start_url: str, base_host: str, fetch_fn, max_urls: int) -> list[str]:
    parsed = urlparse(start_url)
    sitemap_url = f"{parsed.scheme}://{parsed.netloc}/sitemap.xml"
    found: list[str] = []
    try:
        raw = fetch_fn(sitemap_url)
        if not raw or "<loc" not in raw.lower():
            return []
        root = ET.fromstring(raw)
        for el in root.iter():
            if el.tag.lower().endswith("loc") and el.text:
                norm = normalize_crawl_url(el.text)
                if norm and is_same_domain(norm, base_host):
                    found.append(norm)
                    if len(found) >= max_urls * 2:
                        break
    except Exception:
        return []
    return found


def crawl_website(
    start_url: str,
    pages_dir: str,
    max_pages: int = 25,
    include_paths: list[str] | None = None,
    exclude_paths: list[str] | None = None,
    existing_hashes: dict[str, str] | None = None,
    respect_robots: bool = True,
    fetch_fn=None,
    url_safe_fn=None,
    on_progress=None,
) -> dict:
    """Controlled same-domain BFS + sitemap crawler with SSRF checks and SHA-256 dedup."""
    safe_check = url_safe_fn or _is_safe_url
    fetcher = fetch_fn or _fetch_html_safe
    start_norm = normalize_crawl_url(start_url)
    if not start_norm:
        raise ValueError("Invalid start URL (must be http:// or https://)")
    if not safe_check(start_norm):
        raise ValueError("Start URL blocked by safety policy (only public http/https URLs allowed)")

    limit = max(1, min(int(max_pages or 25), MAX_CRAWL_LIMIT))
    base_host = urlparse(start_norm).hostname or ""
    os.makedirs(pages_dir, exist_ok=True)
    prev_hashes = existing_hashes or {}

    rp = _load_robots(start_norm, fetcher) if respect_robots else None

    queue: deque[str] = deque([start_norm])
    queued: set[str] = {start_norm}
    for sm_url in _discover_sitemap_urls(start_norm, base_host, fetcher, limit):
        if sm_url not in queued and path_allowed(sm_url, include_paths, exclude_paths):
            queued.add(sm_url)
            queue.append(sm_url)

    visited = 0
    indexed_pages: list[dict] = []
    skipped_unchanged = 0
    skipped_blocked = 0

    while queue and visited < limit:
        url = queue.popleft()
        if not is_same_domain(url, base_host):
            continue
        if not path_allowed(url, include_paths, exclude_paths):
            continue
        if rp and not rp.can_fetch("*", url):
            skipped_blocked += 1
            continue
        if not safe_check(url):
            skipped_blocked += 1
            continue

        visited += 1
        try:
            html = fetcher(url)
        except Exception as e:
            logger.warning("Crawl fetch failed for %s: %s", url, e)
            html = None
        if not html:
            continue

        title, text, links = extract_page_content(html)
        for href in links:
            abs_url = normalize_crawl_url(urljoin(url, href))
            if (
                abs_url
                and abs_url not in queued
                and is_same_domain(abs_url, base_host)
                and path_allowed(abs_url, include_paths, exclude_paths)
            ):
                queued.add(abs_url)
                queue.append(abs_url)

        if len(text) < 20:
            continue

        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if prev_hashes.get(url) == content_hash:
            skipped_unchanged += 1
            if on_progress:
                on_progress(visited, len(indexed_pages), skipped_unchanged)
            continue

        url_slug = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
        filename = f"page_{url_slug}.txt"
        dest = resolve_within(pages_dir, os.path.join(pages_dir, filename))
        with open(dest, "w", encoding="utf-8") as f:
            f.write(f"URL: {url}\nTITLE: {title or url}\n\n{text}")

        indexed_pages.append({
            "url": url,
            "title": title or url,
            "filename": filename,
            "content_hash": content_hash,
            "chars": len(text),
            "text": text,
        })
        if on_progress:
            on_progress(visited, len(indexed_pages), skipped_unchanged)

    return {
        "pages_found": visited,
        "pages_indexed": len(indexed_pages),
        "pages_skipped": skipped_unchanged,
        "pages_blocked": skipped_blocked,
        "pages": indexed_pages,
    }
