"""Turn a docs markdown page into heading-aware chunks.

Each chunk is one H2/H3 section of a page (long sections are split on
paragraph boundaries). The chunk keeps its heading path and a deep link
(`url#anchor`) so the answer can cite the exact section.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

import yaml

MAX_CHARS = 2000  # ~500 tokens
MIN_CHARS = 80  # sections shorter than this (after cleaning) are dropped

_FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_EXPLICIT_ANCHOR = re.compile(r"\s*\{:?\s*#([\w-]+)\s*\}\s*$")

# Site-generator noise that carries no meaning for a reader.
_NOISE_LINES = [
    re.compile(r"^\s*<\?code-excerpt.*\?>\s*$"),
    re.compile(r"^\s*\{%-?\s*.*?-?%\}\s*$"),  # liquid block tags on their own line
    re.compile(r"^\s*\[[^\]]+\]:\s*\S+.*$"),  # reference-style link definitions
    re.compile(r"^\s*</?(div|section|span|figure|figcaption|aside|nav)\b[^>]*>\s*$", re.I),
]
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_INLINE_LIQUID = re.compile(r"\{%-?.*?-?%\}|\{\{.*?\}\}")
_LINK_REF = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")  # [text][] or [text][ref]
_LINK_INLINE = re.compile(r"(?<!!)\[([^\]]+)\]\([^)]*\)")  # [text](url)
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_ATTR_LIST = re.compile(r"\{:\s*[^}]*\}")
_ADMONITION = re.compile(r"^\s*:::\s*([a-z-]*).*$")


@dataclass
class Chunk:
    chunk_id: str
    source: str
    url: str
    title: str
    heading_path: list[str]
    content: str
    metadata: dict = field(default_factory=dict)

    @property
    def embed_text(self) -> str:
        """Text used for embeddings and full-text search: headings give context."""
        return " > ".join(self.heading_path) + "\n\n" + self.content


def slugify(text: str) -> str:
    """Match the anchor ids the docs sites generate for headings."""
    m = _EXPLICIT_ANCHOR.search(text)
    if m:
        return m.group(1)
    text = clean_inline(text).lower()
    text = text.replace("`", "")
    text = re.sub(r"[^\w\s-]", "", text)
    return re.sub(r"\s+", "-", text.strip())


def clean_inline(text: str) -> str:
    text = _EXPLICIT_ANCHOR.sub("", text)
    text = _IMAGE.sub("", text)
    text = _LINK_REF.sub(r"\1", text)
    text = _LINK_INLINE.sub(r"\1", text)
    text = _INLINE_LIQUID.sub("", text)
    text = _ATTR_LIST.sub("", text)
    return text


def parse_frontmatter(raw: str) -> tuple[dict, str]:
    m = _FRONTMATTER.match(raw)
    if not m:
        return {}, raw
    try:
        meta = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError:
        meta = {}
    return (meta if isinstance(meta, dict) else {}), raw[m.end() :]


def clean_body(body: str) -> list[str]:
    """Drop generator noise. Code blocks are kept but not cleaned."""
    body = _HTML_COMMENT.sub("", body)
    out: list[str] = []
    in_code = False
    for line in body.splitlines():
        if _FENCE.match(line):
            in_code = not in_code
            out.append(line)
            continue
        if in_code:
            out.append(line)
            continue
        if any(p.match(line) for p in _NOISE_LINES):
            continue
        if _HEADING.match(line):  # keep raw: chunk_page needs any {:#anchor}
            out.append(line)
            continue
        # Admonitions: ":::note" -> "Note:", closing ":::" dropped.
        adm = _ADMONITION.match(line)
        if adm:
            if adm.group(1):
                out.append(adm.group(1).capitalize() + ":")
            continue
        out.append(clean_inline(line))
    return out


def _split_long(text: str, max_chars: int) -> list[str]:
    """Split on blank lines outside code fences, packing paragraphs up to max_chars."""
    if len(text) <= max_chars:
        return [text]
    paras: list[str] = []
    buf: list[str] = []
    in_code = False
    for line in text.splitlines():
        if _FENCE.match(line):
            in_code = not in_code
        if not line.strip() and not in_code:
            if buf:
                paras.append("\n".join(buf))
                buf = []
            continue
        buf.append(line)
    if buf:
        paras.append("\n".join(buf))

    return _pack(paras, max_chars, sep="\n\n")


def _pack(parts: list[str], max_chars: int, sep: str) -> list[str]:
    """Greedily join parts up to max_chars. A part that is itself too long
    (a huge list or code block) is split by lines, then hard-cut."""
    pieces: list[str] = []
    cur = ""
    for p in parts:
        if len(p) > max_chars:
            if cur:
                pieces.append(cur)
                cur = ""
            if sep == "\n\n":
                pieces.extend(_pack(p.splitlines(), max_chars, sep="\n"))
            else:
                pieces.extend(p[i : i + max_chars] for i in range(0, len(p), max_chars))
            continue
        if cur and len(cur) + len(p) + len(sep) > max_chars:
            pieces.append(cur)
            cur = p
        else:
            cur = f"{cur}{sep}{p}" if cur else p
    if cur:
        pieces.append(cur)
    return pieces


def chunk_page(raw: str, *, source: str, url: str, max_chars: int = MAX_CHARS) -> list[Chunk]:
    meta, body = parse_frontmatter(raw)
    title = clean_inline(str(meta.get("title") or meta.get("short-title") or url.rsplit("/", 1)[-1]))
    description = str(meta.get("description") or "").strip()

    # sections: (heading_path, anchor, lines)
    sections: list[tuple[list[str], str, list[str]]] = [([title], "", [])]
    if description:
        sections[0][2].append(description)
    h2: str | None = None
    in_code = False
    for line in clean_body(body):
        if _FENCE.match(line):
            in_code = not in_code
        m = None if in_code else _HEADING.match(line)
        if m and len(m.group(1)) in (2, 3):
            level, heading_raw = len(m.group(1)), m.group(2)
            heading = clean_inline(heading_raw).strip()
            if level == 2:
                h2 = heading
                path = [title, heading]
            else:
                path = [title, h2, heading] if h2 else [title, heading]
            sections.append((path, slugify(heading_raw), []))
            continue
        sections[-1][2].append(line)

    chunks: list[Chunk] = []
    for s_idx, (path, anchor, lines) in enumerate(sections):
        text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
        if len(text) < MIN_CHARS:
            continue
        link = f"{url}#{anchor}" if anchor else url
        for i, piece in enumerate(_split_long(text, max_chars)):
            # section index keeps ids unique when a page repeats a heading
            cid = hashlib.sha1(f"{url}|{s_idx}|{i}".encode()).hexdigest()[:16]
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    source=source,
                    url=link,
                    title=title,
                    heading_path=[p for p in path if p],
                    content=piece,
                    metadata={"part": i},
                )
            )
    return chunks
