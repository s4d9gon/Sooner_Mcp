"""MCP server smoke tests — tools are registered and callable."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sooner import server


def test_tools_registered():
    result = server.mcp.list_tools()
    tools = asyncio.run(result) if asyncio.iscoroutine(result) else result  # mcp v2 is sync
    names = {t.name for t in tools}
    assert {"watch", "report", "create_skill", "setup", "ask", "watch_clip",
            "timeline", "forget", "sooner_status"} <= names
    # every tool must have a non-empty description so agents know what to do
    for t in tools:
        assert t.description and len(t.description) > 40, t.name


def test_status_tool_output():
    out = server.sooner_status()
    assert "Sooner v" in out
    assert "ffmpeg" in out and "whisper" in out


def test_retrieve_and_answer():
    tl = {
        "events": [
            {"t": 3.0, "type": "speech", "text": "the launch is scheduled for friday"},
            {"t": 9.0, "type": "sfx", "text": "explosion"},
            {"t": 14.0, "type": "action", "text": "car flips over"},
        ]
    }
    hits = server._retrieve("when is the launch", tl, limit=5)
    assert hits and hits[0]["type"] == "speech"
    ans = server._answer_extractive("when is the launch", hits)
    assert "friday" in ans.lower()


def test_forget_tool_is_safe():
    # `forget` on a random URL must not blow up
    out = asyncio.run(server.forget("https://example.com/definitely-not-cached-123"))
    assert "cleared" in out or "empty" in out


def test_watch_requires_valid_source():
    # invalid URL → ingest error (offline-safe: fails fast, no hang)
    from sooner.config import Options
    from sooner.ingest import IngestError
    from sooner.pipeline import run_watch

    with pytest.raises(IngestError):
        run_watch("https://this-domain-does-not-exist-xyz-123.invalid/video", Options(use_cache=False))
