"""Synthetic-video tests for the vision lane — no network needed."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sooner.config import Options, ffmpeg_exe
from sooner.ingest import MediaMeta, probe
from sooner.motion import analyze_video


@pytest.fixture(scope="module")
def synthetic_video(tmp_path_factory) -> Path:
    """12 s video: three visually distinct scenes with motion (colour + moving box)."""
    d = tmp_path_factory.mktemp("vid")
    out = d / "synth.mp4"
    # four colour scenes hard-cut together + a moving white box in the last four seconds
    cmd = [
        ffmpeg_exe(), "-y", "-v", "error",
        "-f", "lavfi", "-i", "color=c=red:s=320x180:r=25:d=4",
        "-f", "lavfi", "-i", "color=c=green:s=320x180:r=25:d=4",
        "-f", "lavfi", "-i", "color=c=blue:s=320x180:r=25:d=4",
        "-f", "lavfi", "-i", "color=c=black:s=320x180:r=25:d=4",
        "-filter_complex",
        "[0:v][1:v][2:v][3:v]concat=n=4:v=1:a=0,"
        + "drawbox=x='if(lt(t\\,8)\\,0\\,mod((t-8)*150\\,240))':y=60:w=60:h=60:color=white:t=fill[v]",
        "-map", "[v]", "-t", "12",
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=120)
    assert out.exists()
    return out


def test_probe(synthetic_video: Path):
    info = probe(synthetic_video)
    assert info["width"] == 320 and info["height"] == 180
    assert 24 <= info["fps"] <= 26


def test_analyze_finds_scenes_and_motion(synthetic_video: Path, tmp_path: Path):
    meta = MediaMeta(url=str(synthetic_video), title="synth", duration=12.0, source="local")
    opts = Options()
    res = analyze_video(synthetic_video, tmp_path / "frames", meta, opts)

    assert res.duration >= 11.0
    # three hard cuts → at least 3 scene boundaries (4 scenes)
    assert len(res.scenes) >= 3, f"scenes: {res.scenes}"
    # cuts should land near 4 s, 8 s (and the 12 s end)
    starts = [s.start for s in res.scenes[1:]]
    assert any(abs(t - 4.0) < 1.0 for t in starts), starts
    assert any(abs(t - 8.0) < 1.0 for t in starts), starts

    # motion curve has energy in the last 4 s (moving box) and keyframes were written
    assert len(res.motion_curve) >= 11
    assert res.keyframes, "expected keyframes"
    frames = list((tmp_path / "frames").glob("*.jpg"))
    assert len(frames) >= 3


def test_motion_labeling(synthetic_video: Path, tmp_path: Path):
    meta = MediaMeta(url=str(synthetic_video), title="synth", duration=12.0, source="local")
    res = analyze_video(synthetic_video, tmp_path / "f2", meta, Options())
    labels = {s.label for s in res.scenes}
    assert labels <= {"still", "gentle", "active", "intense"}
    assert any(s.label != "still" for s in res.scenes), "static scenes should be still, moving ones not"
