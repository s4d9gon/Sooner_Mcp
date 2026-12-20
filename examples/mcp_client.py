#!/usr/bin/env python3
"""Minimal MCP client: watches a video through the Sooner server over stdio.

Usage:
    python examples/mcp_client.py "https://www.youtube.com/watch?v=…"

Requires: pip install mcp
"""

from __future__ import annotations

import asyncio
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main(url: str) -> None:
    params = StdioServerParameters(
        command="sooner",
        args=["serve"],
        env={**os.environ, "PYTHONPATH": os.path.join(os.path.dirname(__file__), "..", "src")},
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            print("tools:", [t.name for t in tools.tools])

            print("watching… (progress below)")
            result = await session.call_tool("watch", {"url": url})
            for block in result.content:
                print(getattr(block, "text", block))

            answer = await session.call_tool(
                "ask", {"url": url, "question": "what are the three most important moments?"}
            )
            print("\n=== ask() ===")
            for block in answer.content:
                print(getattr(block, "text", block))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    asyncio.run(main(sys.argv[1]))
