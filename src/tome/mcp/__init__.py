"""Minimal stdlib-only MCP (Model Context Protocol) JSON-RPC 2.0 stdio server."""

from tome.mcp.server import PROTOCOL_VERSION, TomeMcpServer

__all__ = [
    "PROTOCOL_VERSION",
    "TomeMcpServer",
]
