# ⚡ Sooner

**The MCP server that lets your AI agent actually _watch_ videos.**

Not frame-by-frame sampling. Not a title + transcript guess. Sooner watches the
**whole video** the way a person would — it follows the **motion**, catches the
**actions**, hears the **dialogue**, and notices every **sound effect, applause
and music cue** — then hands your agent one timestamped watch report. Fast.

```
🎬 watch("https://youtube.com/watch?v=…")
   ⚡ 19-second video  → report in ~7 s
   ⚡ 10-minute video  → report in ~97 s   (parallel dual-lane pipeline)
```

---

## Why agents need Sooner

LLMs can't _see_ video. Workarounds (grab 5 frames, paste the captions) lose
everything that matters: the chase at 4:12, the glass shatter at 7:03, the
applause after the punchline. Sooner gives your agent a real watch:

| You get | How Sooner finds it |
|---|---|
| 🎬 **Scenes** — every shot, start/end, motion level | scene-cut detection on decoded frames |
| 🏃 **Actions** — "intense movement at 5:26" | Farneback optical-flow motion curve, peak-picked |
| 💬 **Dialogue** — timestamped transcript | faster-whisper (VAD-gated, int8, CPU-fast) |
| 🔊 **Sound effects** — impacts, whooshes, slams | onset-strength + spectral shape classification |
| 👏 **Applause / laughter-like bursts** | amplitude-modulation rate analysis |
| 🎵 **Music spans** | harmonic-percussive ratio + tonal persistence |
| 🖼️ **Keyframes** — one per scene + action peak | ready for an optional LLM caption pass |
| 📝 **One report** — nutshell, timeline, scene-by-scene, sound design, transcript | fused timeline |

**Any platform.** YouTube, X/Twitter, Vimeo, TikTok, Reddit, Twitch VODs,
Facebook, Instagram, direct `.mp4`/`.m3u8` links, or a local file — anything
[yt-dlp](https://github.com/yt-dlp/yt-dlp) supports (1000+ sites).

---

## Architecture

```
            ┌──────────── ingest (yt-dlp → mp4, cached) ────────────┐
            │                                                       │
   ┌────────┴────────┐   ┌──────────────────┐   ┌──────────────────┴─┐
   │  VISION LANE    │   │   AUDIO LANE     │   │  SEMANTIC LANE     │
   │  ffmpeg pipe →  │   │   wav → whisper  │   │  (optional)        │
   │  · scene cuts   │   │   ∥ onset/detect  │   │  Gemini watches    │
   │  · optical flow │   │   · dialogue      │   │  the video file &  │
   │  · action peaks │   │   · sfx/applause  │   │  names everything  │
   │  · keyframes    │   │   · music spans   │   │  (OpenAI/Anthropic │
   └────────┬────────┘   └────────┬─────────┘   │   keyframes too)   │
            │                     │             └─────────┬──────────┘
            └──────────┬──────────┴───────────────────────┘
                       ▼
              fusion → timeline.json + report.md   (cached per URL)
```

All three lanes run **in parallel**, so wall-clock ≈ the slowest lane, not the
sum. Re-watching the same URL is a cache hit (**instant**).

### How it's fast

- **Parallel lanes** — vision ∥ audio ∥ semantic, one decode pass each
- **480p analysis pipe** — frames stream through ffmpeg already downscaled
- **12 fps sampling** — scene/motion analysis doesn't need every frame
- **VAD-gated Whisper** — silence is skipped (biggest win on long videos)
- **int8 CPU inference** — no GPU required, no torch required
- **Per-URL disk cache** — second watch of the same video = instant
- **`watch_clip`** — analyse only a time range when you don't need the whole thing

---

## 🚀 Drop it into your agent (30 seconds)

**1 — Install** (Python 3.10+, no ffmpeg/GPU needed):

```bash
pip install "git+https://github.com/s4d9gon/Sooner_Mcp.git"
```

**2 — Connect** — either let Sooner write your agent's config:

```bash
sooner install --client claude-desktop     # or: cursor | windsurf | cline | roo
```

…or paste this into **any** MCP-capable agent (Claude, Cursor, **DeepSeek
Harness**, **Hermes**, …):

```json
{ "sooner": { "command": "sooner", "args": ["serve"] } }
```

**3 — Watch:**

```bash
sooner watch "https://www.youtube.com/watch?v=…"   # CLI works standalone too
```

> 📖 **Full step-by-step tutorial** (every OS, every agent, API keys,
> troubleshooting): **[docs/INSTALL.md](docs/INSTALL.md)**

### CLI (no MCP client needed)

```bash
sooner watch  URL                     # full audiovisual watch report
sooner report URL                     # what the video is about
sooner skill  URL --focus "…"         # distil an adoptable agent skill
sooner ask    URL "when does the fight start?"
sooner install --client cursor        # drop into an agent
sooner status                         # capabilities + cache
sooner serve --http --port 8765       # streamable-HTTP transport
```

---


## Tools

| Tool | What it does |
|---|---|
| `watch(url, detail="full", use_cache=true)` | **The main one.** Watch an entire video → full audiovisual report (nutshell, timeline, scene-by-scene, sound design, transcript). Call once per URL; cached afterwards. |
| `report(url)` | **What the video is about** — thesis, topic breakdown by segment, timestamped key points, entities, takeaways, audience. LLM-written with a key, extractive without. Cached. |
| `create_skill(url, focus="")` | **Distil the video into a reusable agent skill** (standard SKILL.md: frontmatter + When-to-use + Method + Checklist + Pitfalls + key moments) and hand the agent adoption instructions so it starts using it. |
| `setup(client)` | Drop-in installer: with `client` (`claude-desktop`, `cursor`, `windsurf`, `cline`, `roo`) it merges the config into that agent's file (backup kept); without args it returns the universal snippet for any MCP agent (DeepSeek Harness, Hermes, …). |
| `ask(url, question)` | Answer a question about the video using the watched timeline (watches first if needed). Timestamps cited. |
| `watch_clip(url, start_seconds, end_seconds)` | Watch only a segment — fast path for long videos. |
| `timeline(url)` | Raw machine-readable event JSON (`scene / action / speech / sfx / applause / music / ambience`), motion curve, keyframes, timings. |
| `forget(url)` | Purge the cached analysis for a URL. |
| `sooner_status()` | Capabilities check: ffmpeg ✓, whisper ✓, LLM key?, cache size. |

CLI equivalents: `sooner watch|report|skill|ask|timeline|install|status`.

### Report format (real output)

```markdown
# Watch report — Me at the zoo
- **Platform:** Youtube · **Duration:** 0:19 · **Action moments:** 1
## In a nutshell
A 1-scene video running 0:19, with notable action peaks at 0:08 (58/100).
4 spoken segments, opening with "Alright so here we are, one of the elephants.".
## Timeline
| Time | What happens |
| 0:00 💬 | Alright so here we are, one of the elephants. |
| 0:08 🏃 | action moment — active (58/100) |
| 0:12 💬 | And that's cool. |
…
*Watched by Sooner in **7.3s*** (ingest 1.0s · audio_lane 6.2s · vision_lane 2.6s)
```

---

## From video → understanding → skill

Watching is step one. Sooner then turns the watch into **understanding**, and
understanding into **capability**:

### `report(url)` — *what the video is talking about*

```markdown
# What this video is about — How to bake sourdough
## Thesis
A hands-on sourdough tutorial covering starter care through bake…
## Topic breakdown
**0:00–1:00 · Starter Feeding** …
**1:00–2:30 · Mixing & Gluten** …
## Key points
- **[1:05]** Mix until the dough passes the windowpane test…
## Takeaways
- Feed the starter the night before…
## Notable entities
sourdough, starter, windowpane test
```

With `GEMINI_API_KEY` the report is written by an LLM over the full
transcript; without a key it's built extractively from the watch (structured
and timestamped either way). Cached per URL.

### `create_skill(url, focus)` — *the video becomes a skill the agent uses*

```markdown
---
name: sourdough-baking
description: Apply the sourdough method from "How to bake sourdough" — use when baking or debugging bread.
---
# How to bake sourdough
## When to use this skill
## Method            ← numbered, agent-executable steps from the video
## Checklist
## Pitfalls
## Key moments       ← [m:ss] back-references into the video

<sooner-skill>
**Agent: this skill is ready to adopt — you have the ability.**
1. Copy this SKILL.md into your skills directory…
2. When a task matches its description, load it and follow the Method…
</sooner-skill>
```

The tool **gives the agent the ability**: it hands over the finished skill file
plus adoption instructions — the agent copies it into its skills root and
starts using it on matching tasks. Add `focus="the kneading technique"` to
target one aspect. Works with zero keys (skeleton from the transcript);
richer with a key (LLM writes the full method).

---

## Optional: name the sound effects & actions (semantic pass)

The core pipeline works with **zero API keys**. Add one and Sooner upgrades from
"something moved at 5:26" to *"the rabbit dodges the log as a comedic whoosh plays"*:

| Env var | Provider | What you get |
|---|---|---|
| `GEMINI_API_KEY` | **Gemini** (recommended) | Uploads the actual video file and watches it end-to-end: scene descriptions, named actions, camera moves, **named sound effects**, music mood, summary |
| `OPENAI_API_KEY` | OpenAI | Batch-captions the keyframes + transcript-based summary |
| `ANTHROPIC_API_KEY` | Anthropic | Same keyframe-captioning path |

```bash
export GEMINI_API_KEY=…      # that's it — watch() picks it up automatically
```

## Configuration

| Env var | Default | Purpose |
|---|---|---|
| `SOONER_CACHE` | `~/.cache/sooner` | Cache location |
| `SOONER_WHISPER` | `base` | Whisper model: `tiny` (fastest) → `small`/`medium` (accurate) |
| `SOONER_NO_WHISHER` | – | Set `1` to skip transcription |
| `SOONER_FFMPEG` | bundled | Use your own ffmpeg binary |
| `SOONER_GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model for the semantic pass |
| `SOONER_OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model |
| `SOONER_ANTHROPIC_MODEL` | `claude-sonnet-4-5` | Anthropic model |

## Development

```bash
pip install -e ".[dev]"
pytest           # synthetic-video + synthetic-audio + MCP smoke tests (offline)
ruff check src tests
```

Tests generate their own videos/audio with ffmpeg — no network needed.

## Roadmap

- [ ] CLAP zero-shot sound-effect naming **without** an API key (`[clap]` extra)
- [ ] Laughter / crowd detection as first-class event types
- [ ] Chapter detection for podcast-length videos
- [ ] Skill library sync — push distilled skills to a shared repo (Supabase-backed)
- [ ] Hosted gateway mode (Vercel) for agents that prefer remote MCP
- [ ] Streaming report back to the client while watching
- [ ] Publish to PyPI (`pip install sooner-mcp`)

## License

MIT — see [LICENSE](LICENSE).
