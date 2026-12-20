"""Understanding report + skill distillation tests (offline, no LLM keys)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sooner.insight import (  # noqa: E402
    Understanding,
    _extractive,
    make_skill,
    render_understanding,
    understand,
)


def _timeline() -> dict:
    return {
        "title": "How to bake sourdough",
        "url": "https://example.com/v/123",
        "platform": "YouTube",
        "duration_s": 300.0,
        "nutshell": "A 4-scene, 5:00 video with notable action peaks at 1:20 (80/100).",
        "scenes": [
            {"index": 0, "start": 0.0, "end": 60.0, "label": "gentle", "mean_motion": 20.0},
            {"index": 1, "start": 60.0, "end": 150.0, "label": "active", "mean_motion": 55.0},
            {"index": 2, "start": 150.0, "end": 240.0, "label": "still", "mean_motion": 8.0},
            {"index": 3, "start": 240.0, "end": 300.0, "label": "gentle", "mean_motion": 25.0},
        ],
        "actions": [{"t": 80.0, "intensity": 80.0, "duration": 4.0}],
        "speech": [
            {"start": 2.0, "end": 8.0, "text": "Today we bake sourdough. First, feed the starter the night before."},
            {"start": 65.0, "end": 72.0, "text": "Mix the dough until it passes the windowpane test. Make sure gluten develops."},
            {"start": 160.0, "end": 168.0, "text": "Shape the loaf gently. Remember to score the top before baking."},
            {"start": 250.0, "end": 258.0, "text": "Bake at 240 degrees for 20 minutes. The sourdough is ready when hollow."},
        ],
        "sound_events": [{"t": 80.5, "kind": "sfx", "label": "hit / impact", "strength": 70.0}],
        "music": [{"start": 0.0, "end": 30.0, "mood": ""}],
        "events": [],
        "keyframes": [],
        "motion_curve": [],
    }


def test_extractive_understanding():
    u = _extractive(_timeline())
    assert u.provider == "extractive"
    assert u.thesis and len(u.thesis) > 20
    assert u.segments, "expected topic segments"
    # segments should span the video and carry points
    assert u.segments[0].start == 0.0
    assert any(s.points for s in u.segments)
    # key points are timestamped and salient (the windowpane sentence should rank)
    assert u.key_points and all("t" in k and "text" in k for k in u.key_points)
    assert any("windowpane" in k["text"] for k in u.key_points), u.key_points
    # takeaways include instructional sentences
    assert any("make sure" in t.lower() or "remember" in t.lower() for t in u.takeaways), u.takeaways


def test_render_report_sections():
    tl = _timeline()
    u = _extractive(tl)
    md = render_understanding(u, tl)
    for section in ("# What this video is about", "## Thesis", "## Topic breakdown",
                    "## Key points", "## Takeaways"):
        assert section in md, section
    assert "How to bake sourdough" in md


def test_understand_caches(tmp_path: Path, monkeypatch):
    from sooner import config as cfg  # noqa: F401

    monkeypatch.setenv("SOONER_CACHE", str(tmp_path))
    tl = _timeline()
    u1, md1 = understand(tl, use_cache=True)
    # second call must be a cache hit (same object fields, file identical)
    u2, md2 = understand(tl, use_cache=True)
    assert u2.thesis == u1.thesis and md2 == md1


def test_skill_skeleton_and_adoption(tmp_path: Path, monkeypatch):
    from sooner import config as cfg  # noqa: F401

    monkeypatch.setenv("SOONER_CACHE", str(tmp_path))
    tl = _timeline()
    u = _extractive(tl)
    path, text = make_skill(tl, u, focus="sourdough baking")
    assert path.exists() and path.name == "SKILL.md"
    # valid skill frontmatter
    assert text.startswith("---")
    assert "name: sourdough-baking" in text.split("---")[1]
    assert "description:" in text.split("---")[1]
    # body sections an agent can execute
    assert "## When to use this skill" in text
    assert "## Source" in text and "https://example.com/v/123" in text
    # the adoption hint — the agent's ability
    assert "<sooner-skill" in text and "you have the ability" in text
    assert "skills directory" in text


def test_understanding_roundtrip():
    u = _extractive(_timeline())
    again = Understanding.from_dict(json.loads(json.dumps(u.to_dict())))
    assert again.thesis == u.thesis
    assert len(again.segments) == len(u.segments)
    assert again.takeaways == u.takeaways
