"""Where the docs come from and how a file path maps to its public URL."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from flutter_docs_rag.config import settings


@dataclass(frozen=True)
class Source:
    name: str
    repo: str
    content_dir: str  # inside the repo
    base_url: str
    # Folders checked out with sparse checkout (relative to the repo root).
    sparse_paths: tuple[str, ...]
    # Path prefixes (relative to content_dir) that are not reference docs.
    exclude: tuple[str, ...] = ()

    def root(self, raw_dir: Path) -> Path:
        return raw_dir / self.name / self.content_dir


SOURCES = (
    Source(
        name="flutter-website",
        repo="https://github.com/flutter/website.git",
        content_dir="sites/docs/src/content",
        base_url="https://docs.flutter.dev",
        sparse_paths=("sites/docs/src/content",),
        # Raw PR changelogs: long lists of PR titles, noise for retrieval.
        exclude=("release/release-notes/", "tools/devtools/release-notes/", "contribute/"),
    ),
    Source(
        name="dart-site",
        repo="https://github.com/dart-lang/site-www.git",
        content_dir="src/content",
        base_url="https://dart.dev",
        sparse_paths=tuple(
            f"src/content/{d}"
            for d in (
                "language",
                "effective-dart",
                "libraries",
                "null-safety",
                "interop",
                "tools/pub",
                "get-dart",
                "web",
                "server",
            )
        ),
    ),
)


def url_for(path: Path, root: Path, base_url: str) -> str:
    rel = path.relative_to(root).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "index":
        parts = parts[:-1]
    return base_url.rstrip("/") + "/" + "/".join(parts) if parts else base_url


def iter_pages(raw_dir: Path | None = None) -> Iterator[tuple[Source, str, str]]:
    """Yield (source, url, raw markdown) for every public page we have locally."""
    raw_dir = raw_dir or settings.raw_dir
    for src in SOURCES:
        root = src.root(raw_dir)
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.md")):
            rel = path.relative_to(root).as_posix()
            # Files and folders starting with "_" are includes, not pages.
            if any(p.startswith("_") for p in path.relative_to(root).parts):
                continue
            if any(rel.startswith(prefix) for prefix in src.exclude):
                continue
            yield src, url_for(path, root, src.base_url), path.read_text(encoding="utf-8")
