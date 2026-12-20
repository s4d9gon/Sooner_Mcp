"""Drop-in setup: write Sooner's MCP config straight into your agent's config file.

Supported auto-install clients (JSON `mcpServers` merge — safe, idempotent,
backups kept):
    claude-desktop   Claude Desktop (macOS / Windows / Linux)
    cursor           Cursor            (~/.cursor/mcp.json)
    windsurf         Windsurf          (~/.codeium/windsurf/mcp_config.json)

Everything else (Claude Code, Cline, Zed, Continue, DeepSeek Harness, Hermes,
…) gets an exact copy-paste snippet — most of them speak the same MCP stdio
protocol: command `sooner`, args `["serve"]`.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import time
from pathlib import Path

ENTRY = {"command": "sooner", "args": ["serve"]}

# names → candidate config paths (first writable parent wins)
def _client_paths(client: str) -> list[Path]:
    home = Path.home()
    system = platform.system()
    if client == "claude-desktop":
        if system == "Darwin":
            return [home / "Library/Application Support/Claude/claude_desktop_config.json"]
        if system == "Windows":
            appdata = Path(os.environ.get("APPDATA", home / "AppData/Roaming"))
            return [appdata / "Claude/claude_desktop_config.json"]
        return [
            home / ".config/Claude/claude_desktop_config.json",
            home / ".claude/claude_desktop_config.json",
        ]
    if client == "cursor":
        return [home / ".cursor/mcp.json"]
    if client == "windsurf":
        return [home / ".codeium/windsurf/mcp_config.json"]
    if client == "cline":
        return [home / ".cline/mcp_config.json"]
    if client == "roo":
        return [home / ".roo/mcp_config.json"]
    return []


KNOWN_CLIENTS = ["claude-desktop", "cursor", "windsurf", "cline", "roo"]


def snippet(client: str | None = None) -> str:
    """Copy-paste MCP config for any client (works for DeepSeek Harness, Hermes, etc.)."""
    entry = json.dumps({"sooner": ENTRY}, indent=2)
    if client in (None, "", "json"):
        return (
            "Add this to your agent's MCP config file (any client that speaks MCP — "
            "DeepSeek Harness, Hermes, Claude, Cursor, …):\n\n"
            f"{entry}\n\n"
            "Then restart the agent. Verify with the `sooner_status` tool."
        )
    return (
        f"MCP config for {client}:\n\n{entry}\n\n"
        "If your client uses a different layout (e.g. Claude Code): run\n"
        "    claude mcp add sooner -- sooner serve\n"
        "or serve over HTTP and point the client at the URL:\n"
        "    sooner serve --http --port 8765\n"
        "    → http://localhost:8765/mcp"
    )


def install(client: str, path: Path | None = None) -> dict:
    """Merge {"sooner": …} into the client's mcpServers config. Returns a report dict.

    Idempotent: an existing `sooner` entry is refreshed, everything else preserved.
    A timestamped backup is written next to the config before modifying it.
    """
    paths = [path] if path else _client_paths(client)
    if not paths:
        return {"ok": False, "client": client,
                "message": f"no known config path for {client!r} — use `sooner install --print` for a snippet"}

    target = None
    for p in paths:
        if p.exists():
            target = p
            break
    if target is None:
        target = paths[0]
    target.parent.mkdir(parents=True, exist_ok=True)

    data: dict = {}
    if target.exists():
        try:
            data = json.loads(target.read_text(encoding="utf-8") or "{}")
            if not isinstance(data, dict):
                data = {}
        except (json.JSONDecodeError, OSError):
            # never clobber a broken config silently — back it up first
            bak = target.with_suffix(target.suffix + f".corrupt-{int(time.time())}")
            shutil.copy2(target, bak)
            data = {}
        bak = target.with_suffix(target.suffix + f".bak-{time.strftime('%Y%m%d-%H%M%S')}")
        try:
            shutil.copy2(target, bak)
        except OSError:
            bak = None
    else:
        bak = None

    servers = data.get("mcpServers")
    if not isinstance(servers, dict):
        servers = {}
        data["mcpServers"] = servers
    servers["sooner"] = dict(ENTRY)

    target.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "ok": True,
        "client": client,
        "path": str(target),
        "backup": str(bak) if bak else None,
        "created": not target.exists() or not servers.get("sooner"),
        "message": f"Sooner added to {target} — restart {client} to pick it up",
    }


def status() -> str:
    lines = ["Drop-in setup for your agent:", ""]
    for c in KNOWN_CLIENTS:
        paths = _client_paths(c)
        hit = next((p for p in paths if p.exists()), None)
        if hit:
            try:
                cfg = json.loads(hit.read_text(encoding="utf-8"))
                has = "sooner" in (cfg.get("mcpServers") or {})
            except Exception:
                has = False
            lines.append(f"  {'✓' if has else '·'} {c:14s} → {hit} {'(configured)' if has else '(found, not configured)'}")
        else:
            lines.append(f"  · {c:14s} → {paths[0] if paths else '—'} (not found)")
    lines += ["", "Other agents (DeepSeek Harness, Hermes, Claude Code, …):",
              "  sooner install --print        # universal snippet",
              "  sooner install --client X     # auto-write config where supported"]
    return "\n".join(lines)
