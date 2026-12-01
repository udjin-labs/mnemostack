"""
MCP (Model Context Protocol) server for mnemostack.

Exposes memory stack tools to MCP-compatible clients (Claude Desktop,
ChatGPT, Cursor, etc.). Clients call tools via stdio JSON-RPC.

Requirements: install mnemostack with MCP extras
    pip install 'mnemostack[mcp]'

Usage:
    # Start server (stdio transport for desktop clients)
    python -m mnemostack.mcp.server

    # Or via CLI
    mnemostack mcp-serve

Tools exposed:
    - mnemostack_health — check all components
    - mnemostack_search — hybrid recall (BM25 + vector + RRF)
    - mnemostack_answer — inference answer with confidence
    - mnemostack_feedback — explicit feedback for stateful learning
    - mnemostack_resolve: verify a citation against its source
    - mnemostack_invalidate: retract stored memories
    - mnemostack_remember: store a memory
    - mnemostack_graph_query — query knowledge graph (optional, requires Memgraph)
    - mnemostack_graph_add_triple — add a fact to the graph
    - mnemostack_graph_invalidate closes matching open graph facts

Graph tools require a configured graph. Adding the same triple again without
valid_until makes it current again. In keep mode, also set restore=true.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .server import build_server as build_server

__all__ = ["build_server"]


def __getattr__(name: str):
    if name == "build_server":
        from .server import build_server

        return build_server
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
