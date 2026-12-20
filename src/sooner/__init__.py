"""Sooner — let agents *watch* videos instead of guessing at them.

Full-video audiovisual understanding for AI agents, delivered as an MCP server:

* vision lane  — scenes, optical-flow motion, action moments, keyframes
* audio lane   — timestamped dialogue (Whisper), sound effects, music, applause
* fusion       — one unified timeline + a human/agent-readable watch report
* optional LLM — semantic captions & named sound effects (Gemini / OpenAI / Anthropic)

Everything runs in parallel and caches by URL, so re-watching is instant.
"""

__version__ = "0.2.0"

from .pipeline import WatchResult, run_watch

__all__ = ["WatchResult", "__version__", "run_watch"]
