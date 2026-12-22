import html
import os
import re
from urllib.parse import urlparse

_CANDIDATE_FILES = (
    "index.html",
    os.path.join("public", "index.html"),
    os.path.join("src", "index.html"),
    os.path.join("app", "layout.tsx"),
    os.path.join("app", "layout.jsx"),
    os.path.join("src", "app", "layout.tsx"),
    os.path.join("src", "app", "layout.jsx"),
    os.path.join("pages", "_document.tsx"),
    os.path.join("pages", "_document.jsx"),
)

_KEY_RE = re.compile(r"^[a-zA-Z0-9_\-]{8,160}$")


def validate_widget_params(server_url: str, widget_key: str) -> tuple[str, str]:
    base = (server_url or "").strip().rstrip("/")
    parsed = urlparse(base)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("server_url must be a valid http:// or https:// URL")
    key = (widget_key or "").strip()
    if not _KEY_RE.match(key):
        raise ValueError("Invalid widget key format")
    return base, key


def build_snippet(server_url: str, widget_key: str, platform: str = "html") -> str:
    base, key = validate_widget_params(server_url, widget_key)
    src = f"{base}/static/widget.js"
    esc_src = html.escape(src, quote=True)
    esc_key = html.escape(key, quote=True)
    plat = (platform or "html").strip().lower()

    if plat == "nextjs":
        return (
            'import Script from "next/script";\n\n'
            f'<Script src="{esc_src}" data-key="{esc_key}" strategy="afterInteractive" />'
        )
    if plat == "gtm":
        return (
            "<script>\n"
            "  (function () {\n"
            '    var s = document.createElement("script");\n'
            f'    s.src = "{esc_src}";\n'
            f'    s.setAttribute("data-key", "{esc_key}");\n'
            "    s.async = true;\n"
            "    document.body.appendChild(s);\n"
            "  })();\n"
            "</script>"
        )
    return f'<script src="{esc_src}" data-key="{esc_key}" defer></script>'


def find_target_file(site_dir: str) -> str | None:
    if os.path.isfile(site_dir):
        return site_dir
    for rel in _CANDIDATE_FILES:
        cand = os.path.join(site_dir, rel)
        if os.path.isfile(cand):
            return cand
    return None


def inject_widget_into_site(
    site_dir: str,
    server_url: str,
    widget_key: str,
    dry_run: bool = False,
) -> dict:
    """Safely inject the Doremon widget script tag once into an HTML, Vite, or Next.js project."""
    base, key = validate_widget_params(server_url, widget_key)
    target = find_target_file(site_dir)
    if not target:
        raise FileNotFoundError(
            f"Could not find a supported entrypoint (index.html, app/layout.tsx, etc.) in {site_dir}"
        )

    with open(target, "r", encoding="utf-8") as f:
        content = f.read()

    if "/static/widget.js" in content and f'data-key="{key}"' in content:
        return {"file": target, "changed": False, "already_installed": True}

    is_jsx = target.endswith((".tsx", ".jsx"))
    snippet = (
        f'      <script src="{html.escape(base, quote=True)}/static/widget.js" data-key="{html.escape(key, quote=True)}" defer />'
        if is_jsx
        else f'  <script src="{html.escape(base, quote=True)}/static/widget.js" data-key="{html.escape(key, quote=True)}" defer></script>'
    )

    # Prefer inserting right before </body> (case-insensitive)
    m = re.search(r"</body>", content, re.IGNORECASE)
    if m:
        updated = content[: m.start()] + snippet + "\n" + content[m.start():]
    else:
        updated = content.rstrip() + "\n" + snippet + "\n"

    if not dry_run:
        with open(target, "w", encoding="utf-8") as f:
            f.write(updated)

    return {"file": target, "changed": True, "already_installed": False, "dry_run": dry_run}
