from flutter_docs_rag.ingest.chunk import MAX_CHARS, chunk_page, clean_inline, slugify

PAGE = """---
title: Send data to a new screen
description: How to pass data to a new route.
---

<?code-excerpt path-base="cookbook/navigation/passing_data"?>

Often, you not only want to navigate to a new screen,
but also pass data to the screen as well. See [the docs][] or [Navigator](https://api.flutter.dev).

[the docs]: https://docs.flutter.dev

## 1. Define a todo class

First, you need a simple way to represent todos.
For this example, create a class that contains two pieces of data.

```bash
# this is a shell comment, not a heading
flutter pub add provider
```

### Why a class? {:#custom-anchor}

Because a class groups the title and description together neatly in one object.

:::note
Notes are kept as plain text for the reader to see here.
:::

## Short

tiny
"""


def test_splits_on_h2_and_h3_with_heading_path():
    chunks = chunk_page(PAGE, source="flutter-website", url="https://docs.flutter.dev/x")
    paths = [c.heading_path for c in chunks]
    assert ["Send data to a new screen"] in paths
    assert ["Send data to a new screen", "1. Define a todo class"] in paths
    assert ["Send data to a new screen", "1. Define a todo class", "Why a class?"] in paths


def test_code_fence_comment_is_not_a_heading():
    chunks = chunk_page(PAGE, source="s", url="https://docs.flutter.dev/x")
    todo = next(c for c in chunks if c.heading_path[-1] == "1. Define a todo class")
    assert "# this is a shell comment" in todo.content


def test_anchors_and_explicit_anchor():
    chunks = chunk_page(PAGE, source="s", url="https://docs.flutter.dev/x")
    urls = {c.url for c in chunks}
    assert "https://docs.flutter.dev/x#1-define-a-todo-class" in urls
    assert "https://docs.flutter.dev/x#custom-anchor" in urls


def test_noise_removed_and_links_flattened():
    intro = chunk_page(PAGE, source="s", url="u")[0]
    assert "code-excerpt" not in intro.content
    assert "[the docs]: https" not in intro.content
    assert "See the docs or Navigator." in intro.content
    assert intro.content.startswith("How to pass data to a new route.")


def test_admonition_and_short_sections():
    chunks = chunk_page(PAGE, source="s", url="u")
    why = next(c for c in chunks if c.heading_path[-1] == "Why a class?")
    assert "Note:" in why.content and ":::" not in why.content
    assert all(c.heading_path[-1] != "Short" for c in chunks)  # below MIN_CHARS


def test_long_sections_are_split_under_max_and_ids_unique():
    body = "\n\n".join(f"Paragraph {i} " + "word " * 80 for i in range(40))
    huge_line = "x" * (MAX_CHARS * 3)
    page = f"---\ntitle: Long\n---\n\n## A\n\n{body}\n\n## A\n\n{huge_line}\n"
    chunks = chunk_page(page, source="s", url="u")
    assert len(chunks) > 5
    assert all(len(c.content) <= MAX_CHARS for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)  # repeated heading "A" still unique


def test_embed_text_includes_headings():
    c = chunk_page(PAGE, source="s", url="u")[1]
    assert c.embed_text.startswith("Send data to a new screen > 1. Define a todo class")


def test_slugify_and_clean_inline():
    assert slugify("Use `setState()` here!") == "use-setstate-here"
    assert slugify("Title {: #my-id}") == "my-id"
    assert clean_inline("[a][] and [b](http://x) ![img](i.png)") == "a and b "
