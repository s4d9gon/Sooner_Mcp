"""Sooner MCP server — the tools agents call to *watch* videos.

Run:
    sooner                 # stdio (for MCP clients: Claude Desktop, Cursor, …)
    sooner serve --http    # streamable-HTTP transport (self-hosted gateways)
"""

from __future__ import annotations

import argparse
import json
import re
import time

from . import __version__, config
from .config import Options
from .pipeline import run_clip, run_watch
from .store import Store, cache_overview

try:  # official MCP SDK — v2 (MCPServer) preferred, v1 (FastMCP) supported
    from mcp.server.mcpserver import Context, MCPServer
except ImportError:  # pragma: no cover — mcp 1.x
    try:
        from mcp.server.fastmcp import Context
        from mcp.server.fastmcp import FastMCP as MCPServer
    except ImportError as _e:
        raise SystemExit("The 'mcp' package is required: pip install mcp") from _e

mcp = MCPServer(
    "sooner",
    instructions=(
        "Sooner watches videos for you — the whole thing, with motion, actions, "
        "dialogue and sound effects — and returns a timestamped watch report. "
        "Call `watch` once per video URL (any platform), then use `ask` for questions. "
        "Results are cached: watching the same URL again is instant."
    ),
)


async def _report(ctx: Context | None, message: str) -> None:
    if ctx is None:
        return
    try:
        await ctx.report_progress(progress=0, total=100, message=message)
    except Exception:
        pass


async def _run_watch_tool(url: str, opts: Options, ctx: Context | None):
    """Run the watch pipeline in a worker thread, streaming progress to the MCP client."""
    import anyio

    def thread_main() -> None:
        def prog(msg: str) -> None:
            if ctx is None:
                return
            try:
                anyio.from_thread.run(_report, ctx, msg)
            except Exception:
                pass

        thread_main.result = run_watch(url, opts, prog)  # type: ignore[attr-defined]

    await anyio.to_thread.run_sync(thread_main)
    return thread_main.result  # type: ignore[attr-defined]


def _brief(report: str) -> str:
    """Keep header + nutshell + timeline sections only."""
    sections = re.split(r"(?m)^(?=## )", report)
    head = sections[0]
    keep = [s for s in sections[1:]
            if s.startswith("## In a nutshell") or s.startswith("## Timeline")]
    return head + "".join(keep)


# --------------------------------------------------------------------------- #
# tools
# --------------------------------------------------------------------------- #

@mcp.tool()
async def watch(url: str, detail: str = "full", use_cache: bool = True, ctx: Context = None) -> str:
    """Watch an entire video from any platform and return a full audiovisual report.

    Downloads the video (YouTube, X/Twitter, Vimeo, TikTok, Reddit, Twitch, direct
    links, local files — anything yt-dlp supports), then watches it end-to-end in
    parallel: scene cuts, optical-flow motion → action moments, timestamped
    dialogue (Whisper), and sound events (impacts, whooshes, applause, music).
    Returns a markdown report with a scene-by-scene breakdown, a second-by-second
    timeline, sound design notes and the full transcript.

    Use this ONCE per video. For follow-up questions use `ask`. Re-calling it on
    the same URL returns the cached report instantly.

    Args:
        url: Video URL (any platform) or a local file path.
        detail: "full" (default) for the complete report, "brief" for nutshell + timeline only.
        use_cache: set false to force a fresh watch.
    """
    opts = Options.from_detail(detail, use_cache=use_cache)
    result = await _run_watch_tool(url, opts, ctx)
    report = _brief(result.report) if opts.detail == "brief" else result.report
    footer = f"\n\n<sooner key=\"{result.key}\" cached={str(result.from_cache).lower()} timings={json.dumps(result.timings)}>"
    return report + footer


@mcp.tool()
async def ask(url: str, question: str, ctx: Context = None) -> str:
    """Answer a question about a video (watches it first if not yet cached).

    Retrieves the most relevant moments from Sooner's timeline — dialogue,
    actions, sound events — and, when an LLM key is configured, synthesises an
    answer with timestamps. Without a key it returns the best-matching passages.

    Args:
        url: The video URL (same one you passed to `watch`).
        question: Question about what happens / is said / is heard, e.g.
            "what does the presenter say about pricing?", "when does the fight start?",
            "is there an explosion and where?"
    """
    opts = Options()
    result = await _run_in_thread(run_watch, url, opts, None)
    passages = _retrieve(question, result.timeline, limit=12)
    answer = _answer_with_llm(question, passages, result) or _answer_extractive(question, passages)
    return answer


@mcp.tool()
async def watch_clip(url: str, start_seconds: float, end_seconds: float,
                     ctx: Context = None) -> str:
    """Watch only a time range of a video (fast path for long videos).

    Downloads once (cached), cuts [start_seconds, end_seconds] and runs the full
    audiovisual analysis on just that segment.

    Args:
        url: Video URL or local path.
        start_seconds: clip start.
        end_seconds: clip end.
    """
    if end_seconds <= start_seconds:
        return "error: end_seconds must be greater than start_seconds"
    result = await _run_in_thread(run_clip, url, float(start_seconds), float(end_seconds), Options(), None)
    return result.report


@mcp.tool()
async def timeline(url: str, ctx: Context = None) -> str:
    """Return the raw machine-readable timeline JSON for a video (watches first if needed).

    Event types: scene, action, speech, sfx, applause, music, ambience.
    Each event: {t, end?, type, text, intensity?, meta?}. Also includes scenes,
    motion curve, keyframe names and per-lane timings. Use this when you need
    precise timestamps instead of prose.
    """
    opts = Options()
    result = await _run_in_thread(run_watch, url, opts, None)
    return json.dumps(result.timeline, ensure_ascii=False, indent=1)


@mcp.tool()
async def forget(url: str, ctx: Context = None) -> str:
    """Delete Sooner's cached analysis (downloaded video, frames, report) for a URL.

    Args:
        url: The video URL to purge from cache.
    """
    store = Store(url)
    had = store.dir.exists()
    store.clear()
    return f"cache {'cleared' if had else 'was empty'} for {url}"


@mcp.tool()
def sooner_status() -> str:
    """Report Sooner's capabilities and cache state — call this to check what's
    available (ffmpeg, whisper, configured LLM keys) before a long watch."""
    from .config import ffmpeg_exe, llm_provider

    caps = []
    try:
        ffmpeg_exe()
        caps.append("ffmpeg: ok")
    except Exception as e:
        caps.append(f"ffmpeg: MISSING ({e})")
    try:
        import faster_whisper  # noqa: F401

        caps.append(f"whisper: available (model={Options().whisper_model})")
    except Exception:
        caps.append("whisper: unavailable")
    p = llm_provider()
    caps.append(f"semantic enrichment: {p or 'none — set GEMINI_API_KEY for named SFX & captions'}")
    cached = cache_overview()
    total_mb = sum(c["size_mb"] for c in cached)
    lines = [
        f"Sooner v{__version__}",
        *[f"- {c}" for c in caps],
        f"- cache: {len(cached)} video(s), {total_mb:.1f} MB at {config.cache_dir()}",
    ]
    for c in cached[-10:]:
        lines.append(f"  · {c['title']} ({c['duration_s']:.0f}s, {c['size_mb']} MB)")
    return "\n".join(lines)


@mcp.tool()
async def report(url: str, use_cache: bool = True, ctx: Context = None) -> str:
    """Full report of WHAT THE VIDEO IS ABOUT — its thesis, a topic breakdown by
    segment, timestamped key points, notable entities, takeaways and intended
    audience. Watches the video first if it isn't cached.

    Use this when the agent must *understand the content* (what the video is
    talking about / teaching / arguing), not just the audiovisual events.
    With GEMINI_API_KEY the report is written by an LLM over the full transcript;
    without a key it is built extractively from the watch (still structured and
    timestamped). Result is cached per URL.
    """
    opts = Options(use_cache=use_cache)
    result = await _run_watch_tool(url, opts, ctx)
    from .insight import understand

    _u, md = await _run_in_thread(understand, result.timeline, opts, None, use_cache)
    return md + f'\n<sooner key="{result.key}" product="report">'


@mcp.tool()
async def create_skill(url: str, focus: str = "", ctx: Context = None) -> str:
    """Distil the video into a reusable AGENT SKILL (a SKILL.md) the agent can
    adopt and start using — the ability to turn watched content into capability.

    The returned markdown follows the standard skill format (YAML frontmatter
    with name/description, then When-to-use, Method, Checklist, Pitfalls,
    timestamped Key moments) and ends with adoption instructions telling the
    agent exactly how to install and load it. Watches/caches the video first.

    Args:
        url: video URL (any platform).
        focus: optional — what to extract, e.g. "the debugging workflow",
            "the recipe", "their negotiation framework". Defaults to the video's
            core method/lessons.
    """
    opts = Options()
    result = await _run_watch_tool(url, opts, ctx)
    from .insight import make_skill, understand

    u, _md = await _run_in_thread(understand, result.timeline, opts, None, True)
    path, text = await _run_in_thread(make_skill, result.timeline, u, focus, None, True)
    return text + f'\n<sooner key="{result.key}" skill_path="{path}">'


@mcp.tool()
def setup(client: str = "", ctx: Context = None) -> str:
    """Drop Sooner into an MCP-compatible agent (Claude Desktop, Cursor,
    Windsurf, DeepSeek Harness, Hermes, …).

    With `client` set to one of: claude-desktop | cursor | windsurf | cline | roo
    — it MERGES {"sooner": …} into that client's config file (idempotent, backup
    kept) and reports the path. With no argument it returns the universal
    copy-paste snippet that works with any MCP client.
    """
    from .installer import install, snippet

    if client:
        rep = install(client)
        if rep.get("ok"):
            return (f"✅ {rep['message']}\n"
                    + (f"Backup: {rep['backup']}\n" if rep.get("backup") else "")
                    + "Config entry: " + json.dumps({"sooner": {"command": "sooner", "args": ["serve"]}}))
        return rep.get("message", "install failed") + "\n\n" + snippet(client)
    return snippet()


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

async def _run_in_thread(fn, *args):
    import asyncio

    return await asyncio.to_thread(fn, *args)


def _tokenise(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", s.lower()) if len(w) > 2}


def _retrieve(question: str, timeline: dict, limit: int = 12) -> list[dict]:
    """Cheap lexical retrieval over timeline events + transcript."""
    q = _tokenise(question)
    scored: list[tuple[float, dict]] = []
    for ev in timeline.get("events", []):
        toks = _tokenise(ev.get("text", ""))
        if not toks:
            continue
        overlap = len(q & toks)
        if overlap:
            score = overlap / (len(q) + 1) + (0.2 if ev.get("type") == "speech" else 0.0)
            # small bonus for exact question terms (not just stems)
            score += 0.1 * sum(1 for w in q if w in ev.get("text", "").lower())
            scored.append((score, ev))
    scored.sort(key=lambda x: -x[0])
    # keep chronological order among the top hits
    top = [ev for _, ev in scored[:limit]]
    top.sort(key=lambda e: e.get("t", 0))
    return top


def _answer_extractive(question: str, passages: list[dict]) -> str:
    if not passages:
        return ("Sooner found no matching moments in this video's timeline. "
                "Try rephrasing, or call `watch` and read the full report.")
    lines = ["Based on Sooner's watch of this video, the closest moments are:", ""]
    for p in passages:
        t = p.get("t", 0.0)
        m, s = divmod(int(t), 60)
        lines.append(f"- [{m:02d}:{s:02d}] ({p.get('type')}) {p.get('text')}")
    if any(p.get("type") == "speech" for p in passages):
        lines += ["", "(timestamps point into the transcript — see the `watch` report for full context)"]
    return "\n".join(lines)


def _answer_with_llm(question: str, passages: list[dict], result) -> str | None:
    provider = config.llm_provider()
    if not provider:
        return None
    ctx_lines = "\n".join(
        f"[{p.get('t', 0):.0f}s→{p.get('end', 0):.0f}s] {p.get('type')}: {p.get('text')}" for p in passages
    )
    prompt = (
        f"You are answering a question about a video the agent watched.\n"
        f"Video: {result.title}\n"
        f"Question: {question}\n\n"
        f"Relevant timeline moments:\n{ctx_lines or '(none)'}\n\n"
        f"Answer concisely. Cite timestamps as [m:ss]. If the moments don't contain the answer, say so."
    )
    try:
        if provider == "gemini":
            from google import genai

            client = genai.Client(api_key=config.gemini_key())
            r = client.models.generate_content(model=config.gemini_model(), contents=prompt)
            return (r.text or "").strip() or None
        if provider == "openai":
            from openai import OpenAI

            client = OpenAI(api_key=config.openai_key())
            r = client.chat.completions.create(
                model=config.openai_model(),
                messages=[{"role": "user", "content": prompt}], temperature=0.2,
            )
            return (r.choices[0].message.content or "").strip() or None
        if provider == "anthropic":
            import anthropic

            client = anthropic.Anthropic(api_key=config.anthropic_key())
            r = client.messages.create(
                model=config.anthropic_model(), max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
            )
            return "".join(b.text for b in r.content if getattr(b, "type", "") == "text").strip() or None
    except Exception as e:
        return f"(LLM answer failed: {e})\n\n" + _answer_extractive(question, passages)
    return None


# --------------------------------------------------------------------------- #
# entrypoints
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="sooner", description="Sooner — MCP server that watches videos")
    parser.add_argument("command", nargs="?", default="serve",
                        choices=["serve", "watch", "report", "skill", "ask", "status",
                                 "timeline", "forget", "install"],
                        help="serve = MCP server (default)")
    parser.add_argument("target", nargs="?", help="video URL (for watch/report/skill/ask/timeline/forget)")
    parser.add_argument("question", nargs="?", help="question (for ask)")
    parser.add_argument("--http", action="store_true", help="serve with streamable-HTTP transport")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--brief", action="store_true", help="brief report")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--focus", default="", help="skill focus (for sooner skill)")
    parser.add_argument("--client", default="", help="agent client (for sooner install)")
    parser.add_argument("--print", dest="print_only", action="store_true",
                        help="print config snippet instead of writing (for sooner install)")
    args = parser.parse_args(argv)

    if args.command == "serve":
        if args.http:
            try:
                mcp.run(transport="streamable-http", host=args.host, port=args.port)
                return
            except TypeError:  # mcp 1.x: configure via settings instead of kwargs
                try:
                    mcp.settings.host = args.host
                    mcp.settings.port = args.port
                    mcp.run(transport="streamable-http")
                    return
                except Exception as e:
                    raise SystemExit(f"HTTP transport failed ({e}); try plain `sooner serve`") from e
        mcp.run()
        return

    if args.command == "status":
        print(sooner_status())
        return

    if args.command == "install":
        from .installer import install, snippet
        from .installer import status as install_status

        if args.print_only or not args.client:
            print(snippet(args.client or None))
            if not args.client:
                print("\n" + install_status())
            return
        rep = install(args.client)
        if rep.get("ok"):
            print(f"✅ {rep['message']}")
            if rep.get("backup"):
                print(f"   backup: {rep['backup']}")
        else:
            print(f"⚠️  {rep.get('message')}")
            print(snippet(args.client))
            raise SystemExit(1)
        return

    if not args.target:
        raise SystemExit(f"sooner {args.command} requires a video URL")

    opts = Options.from_detail("brief" if args.brief else "full", use_cache=not args.no_cache)
    t0 = time.time()
    if args.command == "watch":
        r = run_watch(args.target, opts, progress=lambda m: print(f"  · {m}", flush=True))
        print(r.report)
        print(f"[sooner] {time.time() - t0:.1f}s total, key={r.key}")
    elif args.command == "report":
        from .insight import understand

        r = run_watch(args.target, opts, progress=lambda m: print(f"  · {m}", flush=True))
        _u, md = understand(r.timeline, opts, progress=lambda m: print(f"  · {m}", flush=True),
                            use_cache=not args.no_cache)
        print(md)
        print(f"[sooner] {time.time() - t0:.1f}s total")
    elif args.command == "skill":
        from .insight import make_skill, understand

        r = run_watch(args.target, opts, progress=lambda m: print(f"  · {m}", flush=True))
        u, _md = understand(r.timeline, opts, use_cache=not args.no_cache)
        path, text = make_skill(r.timeline, u, focus=args.focus,
                                progress=lambda m: print(f"  · {m}", flush=True),
                                use_cache=not args.no_cache)
        print(text)
        print(f"\n[sooner] skill written to {path}")
    elif args.command == "timeline":
        r = run_watch(args.target, opts)
        print(json.dumps(r.timeline, ensure_ascii=False, indent=1))
    elif args.command == "ask":
        if not args.question:
            raise SystemExit('sooner ask <url> "your question"')
        r = run_watch(args.target, opts)
        passages = _retrieve(args.question, r.timeline, limit=12)
        print(_answer_with_llm(args.question, passages, r) or _answer_extractive(args.question, passages))
    elif args.command == "forget":
        Store(args.target).clear()
        print("cleared")


if __name__ == "__main__":
    main()
