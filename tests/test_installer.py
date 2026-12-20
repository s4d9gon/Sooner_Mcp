"""Drop-in installer tests — config merge, idempotency, safety."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sooner.installer import ENTRY, install, snippet  # noqa: E402


def test_install_into_empty_config(tmp_path: Path):
    target = tmp_path / "mcp.json"
    rep = install("cursor", path=target)
    assert rep["ok"] and rep["path"] == str(target)
    data = json.loads(target.read_text())
    assert data["mcpServers"]["sooner"] == ENTRY


def test_install_merges_and_is_idempotent(tmp_path: Path):
    target = tmp_path / "mcp.json"
    target.write_text(json.dumps({
        "mcpServers": {
            "other": {"command": "other-server", "args": ["--x"]},
        },
        "theme": "dark",
    }))
    rep = install("claude-desktop", path=target)
    assert rep["ok"] and rep["backup"], "must back up before touching existing config"
    data = json.loads(target.read_text())
    # preserved
    assert data["mcpServers"]["other"]["command"] == "other-server"
    assert data["theme"] == "dark"
    # added
    assert data["mcpServers"]["sooner"]["args"] == ["serve"]
    # run again — still one sooner entry, still valid JSON
    install("claude-desktop", path=target)
    data = json.loads(target.read_text())
    assert list(k for k in data["mcpServers"] if k == "sooner") == ["sooner"]


def test_install_never_clobbers_corrupt_config(tmp_path: Path):
    target = tmp_path / "mcp.json"
    target.write_text("{ not valid json !!!")
    rep = install("windsurf", path=target)
    assert rep["ok"]
    # the broken original must still exist somewhere (backup)
    backups = list(tmp_path.glob("mcp.json.corrupt-*")) + list(tmp_path.glob("mcp.json.bak-*"))
    assert backups, "corrupt config must be preserved"
    # and the file is now valid with sooner present
    data = json.loads(target.read_text())
    assert "sooner" in data["mcpServers"]


def test_install_unknown_client_returns_snippet_guidance():
    rep = install("deepseek-harness")
    assert rep["ok"] is False
    assert "snippet" in rep["message"] or "no known config path" in rep["message"]


def test_snippet_is_universal():
    s = snippet()
    assert '"sooner"' in s and '"serve"' in s
    assert "DeepSeek" in s or "any client" in s
    s2 = snippet("hermes")
    assert '"command": "sooner"' in s2 or '"command":"sooner"' in s2.replace(" ", "")
