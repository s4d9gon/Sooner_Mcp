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

## Install

```bash
pip install -e .            # from a clone
# or once published:
pip install sooner-mcp
```

ffmpeg is bundled (static binary via `imageio-ffmpeg`) — no system packages needed.

### Claude Desktop / Cursor / any MCP client

```json
{
  "mcpServers": {
    "sooner": {
      "command": "sooner",
      "args": ["serve"],
      "env": { "GEMINI_API_KEY": "" }
    }
  }
}
```

### CLI (no MCP client needed)

```bash
sooner watch "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
sooner watch "https://youtu.be/… " --brief
sooner ask   "https://youtu.be/…" "when does the fight start?"
sooner timeline "https://youtu.be/…"        # raw JSON events
sooner status                              # capabilities + cache
sooner serve --http --port 8765            # streamable-HTTP transport
```

---

## Tools

| Tool | What it does |
|---|---|
| `watch(url, detail="full", use_cache=true)` | **The main one.** Watch an entire video → full audiovisual report (nutshell, timeline, scene-by-scene, sound design, transcript). Call once per URL; cached afterwards. |
| `ask(url, question)` | Answer a question about the video using the watched timeline (watches first if needed). Timestamps cited. |
| `watch_clip(url, start_seconds, end_seconds)` | Watch only a segment — fast path for long videos. |
| `timeline(url)` | Raw machine-readable event JSON (`scene / action / speech / sfx / applause / music / ambience`), motion curve, keyframes, timings. |
| `forget(url)` | Purge the cached analysis for a URL. |
| `sooner_status()` | Capabilities check: ffmpeg ✓, whisper ✓, LLM key?, cache size. |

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
- [ ] Supabase-backed shared cache for multi-agent deployments
- [ ] Streaming report back to the client while watching

## License

MIT — see [LICENSE](LICENSE).
