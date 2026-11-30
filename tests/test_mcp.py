import asyncio

from flutter_docs_rag import mcp_server
from flutter_docs_rag.db import Hit


def test_format_hits():
    hits = [Hit(chunk_id="1", url="https://dart.dev/language/records", title="Records",
                heading_path=["Records", "Syntax"], content="Records are anonymous...")]
    out = mcp_server.format_hits(hits)
    assert out.startswith("[1] Records > Syntax\nURL: https://dart.dev/language/records")
    assert mcp_server.format_hits([]) == "No matching documentation found."


def test_tool_is_registered_with_schema():
    tools = asyncio.run(mcp_server.server.list_tools())
    tool = next(t for t in tools if t.name == "search_flutter_docs")
    assert set(tool.input_schema["properties"]) == {"query", "k"}
    assert tool.input_schema["required"] == ["query"]
