"""Fusion + store tests."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sooner.fusion import build_timeline, render_report, timeline_json
from sooner.ingest import MediaMeta
from sooner.motion import Action, Scene, VisionResult
from sooner.sound import AudioResult, SoundEvent, Speech
from sooner.store import Store, key_for


def _fixture():
    meta = MediaMeta(url="https://example.com/v", title="Demo reel", duration=30.0,
                     platform="TestTube", uploader="tester")
    vis = VisionResult(
        duration=30.0, fps=25.0, sampled_fps=12.0,
        scenes=[Scene(0, 0.0, 10.0, mean_motion=20.0, label="gentle"),
                Scene(1, 10.0, 30.0, mean_motion=65.0, label="active")],
        actions=[Action(t=12.0, intensity=82.0, duration=3.0)],
        motion_curve=[10.0] * 30,
        keyframes=["scene_001_t0010.00.jpg"],
    )
    aud = AudioResult(
        duration=30.0,
        speech=[Speech(1.0, 3.5, "welcome to the show"), Speech(11.0, 13.0, "watch this jump")],
        events=[SoundEvent(t=12.5, dur=0.6, kind="sfx", shape="impact", strength=90.0, label="hit / impact"),
                SoundEvent(t=20.0, dur=0.6, kind="applause", shape="texture", strength=55.0, label="applause")],
        has_audio=True,
    )
    return meta, vis, aud


def test_timeline_sorted_and_typed():
    meta, vis, aud = _fixture()
    events = build_timeline(vis, aud, None)
    ts = [e.t for e in events]
    assert ts == sorted(ts), "timeline must be chronological"
    types = {e.type for e in events}
    assert {"scene", "action", "speech", "sfx", "applause"} <= types


def test_report_contains_sections():
    meta, vis, aud = _fixture()
    events = build_timeline(vis, aud, None)
    report = render_report(meta, vis, aud, None, events, {"total": 1.23})
    for section in ("# Watch report", "In a nutshell", "Timeline", "Scene by scene",
                    "Sound design", "Dialogue", "Sooner in **1.2s**"):
        assert section in report, f"missing {section!r}"
    assert "Demo reel" in report and "welcome to the show" in report


def test_timeline_json_roundtrip():
    meta, vis, aud = _fixture()
    events = build_timeline(vis, aud, None)
    tl = timeline_json(meta, vis, aud, None, events, {"total": 1.0})
    assert tl["title"] == "Demo reel"
    assert len(tl["events"]) == len(events)
    assert tl["speech"][0]["text"] == "welcome to the show"


def test_store_roundtrip(tmp_path: Path):
    url = "https://example.com/watch?v=abc123"
    s = Store(url, root=tmp_path)
    assert s.key == key_for(url)
    s.save_meta({"title": "x", "duration": 5.0})
    s.write_json(s.timeline_path, {"events": []})
    s.report_path.write_text("# report", encoding="utf-8")
    assert s.is_complete()
    assert Store(url, root=tmp_path).load_meta()["title"] == "x"
    # different URL → different dir
    assert Store(url + "2", root=tmp_path).dir != s.dir
    s.clear()
    assert not s.dir.exists()
