# 📖 Sooner — Complete Installation Tutorial

Everything you need to go from zero to an agent that can **watch videos** —
motion, actions, dialogue, sound effects — plus report on *what they're about*
and turn them into reusable skills.

> **Time needed:** ~5 minutes (install) + ~1 minute (first video).
> **Skill level:** beginner-friendly, every command is copy-paste.

---

## Table of contents

1. [What you need beforehand](#1-what-you-need-beforehand)
2. [Install Sooner](#2-install-sooner)
3. [Verify the installation](#3-verify-the-installation)
4. [Drop it into your agent](#4-drop-it-into-your-agent)
5. [(Optional) Turn on the smart layer — API keys](#5-optional-turn-on-the-smart-layer--api-keys)
6. [First run — what to expect](#6-first-run--what-to-expect)
7. [Using the tools from your agent](#7-using-the-tools-from-your-agent)
8. [Troubleshooting](#8-troubleshooting)
9. [Updating & uninstalling](#9-updating--uninstalling)

---

## 1. What you need beforehand

| Requirement | Details |
|---|---|
| **Python 3.10+** | Check: `python3 --version`. [python.org/downloads](https://www.python.org/downloads/) if missing. macOS/Linux usually have it; Windows: check "Add Python to PATH" during install. |
| **pip** | Comes with Python. Check: `pip --version` |
| **Internet** | One-time dependency download (~300 MB: Whisper model + libraries). |
| **Disk space** | ~600 MB total (code + Whisper `base` model + video cache). |
| **A GPU?** | **Not needed.** Everything runs on CPU (int8 inference). |
| **ffmpeg?** | **Not needed.** A static ffmpeg binary is bundled automatically. |

> **No sudo / no root?** No problem — install into a user directory (option B or C
> below). Nothing touches system folders.

---

## 2. Install Sooner

Pick **one** of the three options.

### Option A — one-liner from GitHub (recommended)

```bash
pip install "git+https://github.com/s4d9gon/Sooner_Mcp.git"
```

This downloads the repo, installs it with all dependencies, and puts the
`sooner` command on your PATH. Done → jump to [§3](#3-verify-the-installation).

> **Windows (PowerShell):**
> ```powershell
> pip install "git+https://github.com/s4d9gon/Sooner_Mcp.git"
> ```
> If `sooner` isn't found afterwards, use `python -m sooner.cli` instead of
> `sooner` everywhere below (or close and reopen your terminal).

### Option B — pipx (isolated, keeps your global env clean)

```bash
pip install pipx                 # if you don't have it
pipx install "git+https://github.com/s4d9gon/Sooner_Mcp.git"
```

### Option C — clone (best if you want to read/modify the source)

```bash
git clone https://github.com/s4d9gon/Sooner_Mcp.git
cd Sooner_Mcp
pip install -e .                 # editable install: edits to src/ take effect live
```

> **Windows note:** if `git` isn't installed, download the ZIP from
> https://github.com/s4d9gon/Sooner_Mcp → unzip → `cd Sooner_Mcp` → `pip install -e .`

---

## 3. Verify the installation

```bash
sooner status
```

Expected output (approximately):

```
Sooner v0.2.0
- ffmpeg: ok
- whisper: available (model=base)
- semantic enrichment: none — set GEMINI_API_KEY for named SFX & captions
- cache: 0 video(s), 0.0 MB at /home/you/.cache/sooner
```

✅ `ffmpeg: ok` and `whisper: available` mean the core is ready.

Then smoke-test on any video URL (19-second YouTube clip):

```bash
sooner watch "https://www.youtube.com/watch?v=jNQXAC9IVRw"
```

You should see progress lines (`resolving video…`, `loading whisper 'base'`,
`fusing timeline…`) followed by a full markdown watch report and
`[sooner] 7.3s total`. **If that works, installation is complete** — skip to
[§4](#4-drop-it-into-your-agent).

---

## 4. Drop it into your agent

Sooner speaks **MCP** (Model Context Protocol) over stdio — the same protocol
Claude, Cursor, DeepSeek Harness, Hermes and 100+ agents speak. Pick your agent:

### 4.1 Automatic install (Claude Desktop / Cursor / Windsurf / Cline / Roo)

Sooner can write the config for you:

```bash
sooner install --client claude-desktop
sooner install --client cursor
sooner install --client windsurf
```

- ✅ Merges into the existing config — nothing else is touched
- 💾 Saves a timestamped backup next to the file first
- 🔁 Safe to run twice (idempotent)
- Shows you the exact file it edited; **restart the agent** afterwards.

Check what's detected on your machine:

```bash
sooner install --print        # shows the universal snippet + your client status
```

### 4.2 Manual install — copy-paste for any agent

Add this entry to your agent's MCP config:

```json
{
  "sooner": {
    "command": "sooner",
    "args": ["serve"]
  }
}
```

Then **restart the agent**. If your agent asks where its MCP config lives:

| Agent | Config file | Notes |
|---|---|---|
| **Claude Desktop** | macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`<br>Windows: `%APPDATA%\Claude\claude_desktop_config.json`<br>Linux: `~/.config/Claude/claude_desktop_config.json` | Put the entry inside `"mcpServers"` |
| **Claude Code** | — | Just run: `claude mcp add sooner -- sooner serve` |
| **Cursor** | `~/.cursor/mcp.json` | Entry inside `"mcpServers"` |
| **Windsurf** | `~/.codeium/windsurf/mcp_config.json` | Entry inside `"mcpServers"` |
| **Cline** | `~/.cline/mcp_config.json` (or VS Code settings → MCP) | Entry inside `"mcpServers"` |
| **Roo Code** | `~/.roo/mcp_config.json` | Entry inside `"mcpServers"` |
| **Zed** | `~/.config/zed/settings.json` | Zed uses `"context_servers"` — add `{"source": {"type": "command", "command": "sooner", "args": ["serve"]}, "name": "sooner"}` per Zed's schema |
| **Continue** | `~/.continue/config.yaml` | `mcpServers: - name: sooner, command: sooner, args: [serve]` (YAML) |
| **DeepSeek Harness** | your harness's MCP config | Paste the JSON entry above — the universal format |
| **Hermes** | your Hermes MCP config | Same universal entry |
| **Anything else** | wherever it reads MCP servers from | `command: sooner`, `args: ["serve"]` — that's the whole contract |

### 4.3 HTTP mode (agents that connect to a URL instead of a subprocess)

```bash
sooner serve --http --port 8765
```

Then point your agent's MCP server URL at:

```
http://localhost:8765/mcp
```

(Useful for remote hosts, containers, or agents that don't spawn local
processes. Keep the process running — e.g. under systemd/tmux.)

### 4.4 Verify inside your agent

Ask your agent:

> "List your MCP tools"

You should see **9 tools**: `watch`, `report`, `create_skill`, `ask`,
`watch_clip`, `timeline`, `forget`, `setup`, `sooner_status`. If your agent can
call `sooner_status` and gets capabilities back, you're connected. 🎉

---

## 5. (Optional) Turn on the smart layer — API keys

Sooner works with **zero keys** (heuristic + Whisper). Add *one* key to unlock
semantic understanding — named sound effects, scene captions, LLM-written
reports, richer skills:

```bash
# pick ONE — Gemini is recommended (it watches the actual video file):
export GEMINI_API_KEY="your-key"          # https://aistudio.google.com/apikey

export OPENAI_API_KEY="your-key"          # OpenAI alternative
export ANTHROPIC_API_KEY="your-key"       # Anthropic alternative
```

Make them permanent (pick your shell):

```bash
echo 'export GEMINI_API_KEY="your-key"' >> ~/.bashrc && source ~/.bashrc     # Linux
echo 'export GEMINI_API_KEY="your-key"' >> ~/.zshrc  && source ~/.zshrc      # macOS
```

**Windows (PowerShell, permanent):**
```powershell
setx GEMINI_API_KEY "your-key"    # then reopen the terminal
```

If your agent spawns `sooner` itself, put the key in the config instead:

```json
{ "sooner": { "command": "sooner", "args": ["serve"], "env": { "GEMINI_API_KEY": "your-key" } } }
```

What each key unlocks:

| Without a key | With `GEMINI_API_KEY` |
|---|---|
| "sound effect at 5:26" | "glass shatter at 5:26" |
| "action moment (82/100)" | "the cyclist jumps the barrier at 5:26" |
| Extractive topic report | LLM-written thesis + topics + takeaways |
| Skeleton skill from transcript | Full method/checklist skill written by the LLM |

### Optional tuning

```bash
export SOONER_WHISPER=small     # better transcripts (tiny < base < small < medium)
export SOONER_CACHE=/data/cache # move the video cache
export SOONER_NO_WHISHER=1      # skip transcription entirely (fastest)
```

---

## 6. First run — what to expect

```bash
sooner watch "https://www.youtube.com/watch?v=ANY_VIDEO_ID"
```

Typical progress:

```
  · resolving video…
  · “Some Title” · 482s · analyzing…
  · loading whisper 'base'
  · analysing frames 42%
  · 14 sound events
  · fusing timeline…
  · watched in 38.2s
```

Then the report:

```
# Watch report — Some Title
- **Platform:** Youtube · **Duration:** 8:02
- **Scenes:** 41 · **Action moments:** 17 · **Speech segments:** 96 · **Sound events:** 14
## In a nutshell
…
## Timeline            ← second-by-second: scenes 💬 speech 🏃 actions 🔊 sfx 🎵 music
## Scene by scene      ← per-shot description + quotes + actions
## Sound design        ← every effect with strength
## Dialogue            ← full timestamped transcript
```

**Speed expectations** (CPU, base Whisper):

| Video length | First watch | Re-watch (cached) |
|---|---|---|
| 30 s | ~5–8 s | instant |
| 10 min | ~1.5–2.5 min | instant |
| 1 h | ~8–15 min | instant |

Long video, only need a slice? `sooner watch_clip URL 600 660` (10-minute mark).

---

## 7. Using the tools from your agent

Once connected, just talk to your agent naturally:

| You say | Agent calls |
|---|---|
| *"Watch this video: https://…"* | `watch(url)` → full audiovisual report |
| *"What is this video actually about?"* | `report(url)` → thesis, topics, key points, takeaways |
| *"Turn this tutorial into a skill you can reuse"* | `create_skill(url, focus="…")` → SKILL.md + adoption steps |
| *"When does the fight start?"* | `ask(url, "when does the fight start?")` |
| *"Add Sooner to Cursor"* | `setup("cursor")` |
| *"Give me raw timestamps"* | `timeline(url)` → JSON events |

CLI versions of the same things:

```bash
sooner watch  URL                 # full watch report
sooner report URL                 # what the video is about
sooner skill  URL --focus "the kneading technique"   # distil a skill
sooner ask    URL "what's the pricing mentioned?"
sooner install --client cursor    # drop into an agent
```

---

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `sooner: command not found` | `pip install` may have put scripts elsewhere — try `python -m sooner.cli status`. Or reinstall with `pip install --user "git+https://github.com/s4d9gon/Sooner_Mcp.git"` and ensure `~/.local/bin` (Linux) / `~/Library/Python/3.x/bin` (macOS) is on PATH. |
| `The 'mcp' package is required` | `pip install mcp` |
| `ffmpeg: MISSING` in `sooner status` | `pip install --force-reinstall imageio-ffmpeg` |
| `HTTP Error 403` while downloading | The site is rate-limiting datacenter IPs. Try again later, another URL, or a local file: `sooner watch /path/to/video.mp4` |
| YouTube says "Sign in to confirm you're not a bot" | Update yt-dlp: `pip install -U yt-dlp`. If it persists, pass cookies: `SOONER_COOKIES=~/cookies.txt` (export it before running) or use another video. |
| Whisper download is slow/fails | It fetches from HuggingFace. Set a mirror: `HF_ENDPOINT=https://hf-mirror.com sooner watch URL`, or pre-download: `python -c "from faster_whisper import WhisperModel; WhisperModel('base', device='cpu', compute_type='int8')"`. |
| Transcription is garbage | Use a bigger model: `export SOONER_WHISPER=small` (or `medium`). |
| Out of memory on huge videos | `export SOONER_WHISHER=base` + `export SOONER_NO_WHISHER=1` (skip transcript), and use `watch_clip` ranges. |
| Agent doesn't show the tools | Restart the agent after editing config. Check JSON is valid (trailing commas break it). Run `sooner install --print` to compare your entry. |
| `setup("cursor")` says not found | The client isn't installed on this machine — use the manual snippet (§4.2). |
| Report/skill feels shallow | Add `GEMINI_API_KEY` (§5) — the semantic layer is what writes rich reports and skills. |
| Everything is slow | First watch always pays model-download + decode cost; re-watches are instant. Use `--brief`, `watch_clip`, or `SOONER_NO_WHISHER=1` while iterating. |

**Getting help:** open an issue at https://github.com/s4d9gon/Sooner_Mcp/issues
with the output of `sooner status` and the exact command you ran.

---

## 9. Updating & uninstalling

**Update** (Option A/B installs):
```bash
pip install --upgrade --force-reinstall "git+https://github.com/s4d9gon/Sooner_Mcp.git"
```
Option C: `cd Sooner_Mcp && git pull && pip install -e .`

**Uninstall:**
```bash
pip uninstall sooner-mcp
rm -rf ~/.cache/sooner          # optional: remove cached videos/models
```
Then remove the `sooner` entry from your agent's MCP config (or re-run
`sooner install --client X` before uninstalling if you want the backup file).

---

### You're done 🎉

Your agent can now **watch** (motion/actions/sounds), **understand**
(`report`), and **learn** (`create_skill`) from any video on any platform —
and it's all cached, so the second time is instant.
