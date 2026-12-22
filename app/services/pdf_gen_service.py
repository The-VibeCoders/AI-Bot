import html
import os
import re
import time
import uuid

import pymupdf

from app.core.config import PDFS_DIR
from app.core.security import resolve_within, safe_filename

_DEFAULT_CSS = """
body {
  font-family: sans-serif;
  font-size: 10.5pt;
  line-height: 1.5;
  color: #1f2937;
}
h1 {
  font-size: 20pt;
  color: #111827;
  margin-top: 0;
  margin-bottom: 10pt;
  border-bottom: 1.5pt solid #4f46e5;
  padding-bottom: 6pt;
}
h2 {
  font-size: 14pt;
  color: #1e293b;
  margin-top: 16pt;
  margin-bottom: 6pt;
}
h3 {
  font-size: 11.5pt;
  color: #334155;
  margin-top: 12pt;
  margin-bottom: 4pt;
}
p {
  margin-top: 0;
  margin-bottom: 8pt;
}
ul, ol {
  margin-top: 2pt;
  margin-bottom: 8pt;
  padding-left: 18pt;
}
li {
  margin-bottom: 3pt;
}
blockquote {
  margin: 8pt 0;
  padding: 6pt 10pt;
  border-left: 3pt solid #6366f1;
  background-color: #f3f4f6;
  color: #374151;
}
pre {
  background-color: #f1f5f9;
  border: 0.75pt solid #cbd5e1;
  padding: 8pt;
  font-family: monospace;
  font-size: 8.5pt;
  line-height: 1.35;
  margin: 8pt 0;
  white-space: pre-wrap;
}
code {
  font-family: monospace;
  font-size: 9pt;
  background-color: #f1f5f9;
  padding: 1pt 3pt;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin: 8pt 0 10pt 0;
  font-size: 9.5pt;
}
th, td {
  border: 0.75pt solid #cbd5e1;
  padding: 5pt 7pt;
  text-align: left;
  vertical-align: top;
}
th {
  background-color: #eef2ff;
  color: #1e293b;
  font-weight: bold;
}
hr {
  border: none;
  border-top: 0.75pt solid #cbd5e1;
  margin: 12pt 0;
}
a {
  color: #4f46e5;
  text-decoration: none;
}
"""


def _format_inline(raw_text: str) -> str:
    """Escape text and apply safe inline Markdown (code, bold, italic, links)."""
    # Protect inline code spans before escaping/formatting
    code_spans: list[str] = []

    def _stash_code(m):
        code_spans.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00CODE{len(code_spans) - 1}\x00"

    text = re.sub(r"`([^`]+)`", _stash_code, raw_text)
    text = html.escape(text)

    # Links [label](https://...)
    def _link(m):
        label, url = m.group(1), m.group(2)
        if url.startswith(("http://", "https://", "mailto:")):
            return f'<a href="{url}">{label}</a>'
        return label

    text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", _link, text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"__(.+?)__", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"(?<!\w)_(?!\s)(.+?)(?<!\s)_(?!\w)", r"<i>\1</i>", text)

    for idx, span in enumerate(code_spans):
        text = text.replace(f"\x00CODE{idx}\x00", span)
    return text


def _is_table_separator(line: str) -> bool:
    stripped = line.strip().strip("|")
    if not stripped or "-" not in stripped:
        return False
    return all(re.match(r"^:?-{2,}:?$", cell.strip()) for cell in stripped.split("|"))


def _split_table_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def markdown_to_html(md_text: str, title: str | None = None) -> str:
    """Convert Markdown text into clean, escaped HTML suitable for pymupdf.Story."""
    lines = (md_text or "").replace("\r\n", "\n").split("\n")
    out: list[str] = []

    if title and title.strip():
        out.append(f"<h1>{html.escape(title.strip())}</h1>")

    i = 0
    n = len(lines)
    in_list: str | None = None

    def _close_list():
        nonlocal in_list
        if in_list:
            out.append(f"</{in_list}>")
            in_list = None

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Blank line
        if not stripped:
            _close_list()
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            _close_list()
            code_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(html.escape(lines[i]))
                i += 1
            i += 1  # skip closing fence
            out.append(f"<pre>{chr(10).join(code_lines)}</pre>")
            continue

        # Horizontal rule
        if re.match(r"^(?:-{3,}|\*{3,}|_{3,})$", stripped):
            _close_list()
            out.append("<hr/>")
            i += 1
            continue

        # Heading
        hm = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if hm:
            _close_list()
            level = len(hm.group(1))
            out.append(f"<h{level}>{_format_inline(hm.group(2).strip())}</h{level}>")
            i += 1
            continue

        # Table
        if "|" in stripped and i + 1 < n and _is_table_separator(lines[i + 1]):
            _close_list()
            headers = _split_table_row(stripped)
            i += 2
            rows = []
            while i < n and "|" in lines[i].strip() and lines[i].strip():
                rows.append(_split_table_row(lines[i]))
                i += 1
            tbl = ["<table><thead><tr>"]
            for h in headers:
                tbl.append(f"<th>{_format_inline(h)}</th>")
            tbl.append("</tr></thead><tbody>")
            for r in rows:
                tbl.append("<tr>")
                for col_idx in range(len(headers)):
                    val = r[col_idx] if col_idx < len(r) else ""
                    tbl.append(f"<td>{_format_inline(val)}</td>")
                tbl.append("</tr>")
            tbl.append("</tbody></table>")
            out.append("".join(tbl))
            continue

        # Blockquote
        if stripped.startswith(">"):
            _close_list()
            bq_lines = []
            while i < n and lines[i].strip().startswith(">"):
                bq_lines.append(lines[i].strip()[1:].strip())
                i += 1
            out.append(f"<blockquote>{_format_inline(' '.join(bq_lines))}</blockquote>")
            continue

        # Unordered list
        ul_m = re.match(r"^[-*+]\s+(.+)$", stripped)
        if ul_m:
            if in_list != "ul":
                _close_list()
                out.append("<ul>")
                in_list = "ul"
            out.append(f"<li>{_format_inline(ul_m.group(1))}</li>")
            i += 1
            continue

        # Ordered list
        ol_m = re.match(r"^\d+[.)]\s+(.+)$", stripped)
        if ol_m:
            if in_list != "ol":
                _close_list()
                out.append("<ol>")
                in_list = "ol"
            out.append(f"<li>{_format_inline(ol_m.group(1))}</li>")
            i += 1
            continue

        # Paragraph (group consecutive plain lines)
        _close_list()
        para = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith(("```", "#", ">"))
                or re.match(r"^[-*+]\s+", nxt)
                or re.match(r"^\d+[.)]\s+", nxt)
                or re.match(r"^(?:-{3,}|\*{3,}|_{3,})$", nxt)
            ):
                break
            para.append(nxt)
            i += 1
        out.append(f"<p>{_format_inline(' '.join(para))}</p>")

    _close_list()
    return "\n".join(out)


def _add_page_numbers(pdf_path: str):
    """Stamp subtle 'Page X of Y' footers onto every page."""
    tmp_path = f"{pdf_path}.num.tmp"
    doc = pymupdf.open(pdf_path)
    try:
        total = len(doc)
        for idx, page in enumerate(doc, start=1):
            rect = page.rect
            footer_rect = pymupdf.Rect(0, rect.height - 28, rect.width - 36, rect.height - 10)
            page.insert_textbox(
                footer_rect,
                f"Page {idx} of {total}",
                fontsize=8.5,
                color=(0.45, 0.49, 0.55),
                align=pymupdf.TEXT_ALIGN_RIGHT,
            )
        doc.save(tmp_path, deflate=True)
    finally:
        doc.close()
    os.replace(tmp_path, pdf_path)


def _sanitize_pdf_filename(filename: str | None) -> str:
    if filename:
        cleaned = safe_filename(filename)
        cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", cleaned).strip("._")
        if not cleaned:
            cleaned = f"doc_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        if not cleaned.lower().endswith(".pdf"):
            cleaned += ".pdf"
        return cleaned
    return f"doc_{int(time.time())}_{uuid.uuid4().hex[:6]}.pdf"


def generate_pdf(
    title: str,
    content: str,
    filename: str | None = None,
    output_dir: str | None = None,
) -> tuple[str, str | None]:
    """Generate a styled, paginated PDF from Markdown/text content and save it to PDFS_DIR."""
    title = (title or "").strip()
    content = (content or "").strip()
    if not content and not title:
        return "[ERROR] Please provide content (or a title) for the PDF.", None

    target_dir = output_dir or PDFS_DIR
    try:
        os.makedirs(target_dir, exist_ok=True)
        out_name = _sanitize_pdf_filename(filename)
        out_path = resolve_within(target_dir, os.path.join(target_dir, out_name))

        html_body = markdown_to_html(content, title=title or None)
        full_html = f"<html><body>{html_body}</body></html>"

        mediabox = pymupdf.paper_rect("a4")
        where = mediabox + (42, 42, -42, -46)

        writer = pymupdf.DocumentWriter(out_path)
        try:
            story = pymupdf.Story(html=full_html, user_css=_DEFAULT_CSS)
            more = 1
            pages = 0
            max_pages = 200
            while more and pages < max_pages:
                dev = writer.begin_page(mediabox)
                more, _ = story.place(where)
                story.draw(dev)
                writer.end_page()
                pages += 1
        finally:
            writer.close()

        _add_page_numbers(out_path)
        size_kb = os.path.getsize(out_path) / 1024
        return f"📄 Saved PDF '{out_name}' ({pages} page(s), {size_kb:.1f} KB)", out_name
    except Exception as e:
        return f"[ERROR] PDF Generation Error: {e}", None
