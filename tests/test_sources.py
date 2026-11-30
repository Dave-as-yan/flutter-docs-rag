from pathlib import Path

from flutter_docs_rag.ingest.sources import SOURCES, iter_pages, url_for


def test_url_for_maps_index_and_pages():
    root = Path("/r")
    assert url_for(Path("/r/cookbook/index.md"), root, "https://docs.flutter.dev") == (
        "https://docs.flutter.dev/cookbook"
    )
    assert url_for(Path("/r/a/b.md"), root, "https://dart.dev/") == "https://dart.dev/a/b"
    assert url_for(Path("/r/index.md"), root, "https://dart.dev") == "https://dart.dev"


def test_iter_pages_skips_includes_and_excluded(tmp_path):
    flutter = SOURCES[0]
    root = flutter.root(tmp_path)
    (root / "ui").mkdir(parents=True)
    (root / "ui" / "page.md").write_text("# hi")
    (root / "_includes").mkdir()
    (root / "_includes" / "x.md").write_text("# include")
    (root / "release" / "release-notes").mkdir(parents=True)
    (root / "release" / "release-notes" / "3.0.md").write_text("# notes")
    urls = [u for _, u, _ in iter_pages(tmp_path)]
    assert urls == ["https://docs.flutter.dev/ui/page"]
