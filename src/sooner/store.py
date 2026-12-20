"""Disk cache: one directory per video URL. Re-watching is instant."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

from .config import cache_dir


def key_for(url: str) -> str:
    return hashlib.sha256(url.strip().encode("utf-8")).hexdigest()[:20]


class Store:
    """Artifacts for a single video: video file, audio, frames, timeline, report."""

    def __init__(self, url: str, root: Path | None = None):
        self.url = url
        self.key = key_for(url)
        self.dir = (root or cache_dir()) / self.key
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "frames").mkdir(exist_ok=True)

    # -- paths ------------------------------------------------------------
    @property
    def video(self) -> Path:
        for pat in ("video.mp4", "video.mkv", "video.webm", "video.m4v"):
            p = self.dir / pat
            if p.exists():
                return p
        return self.dir / "video.mp4"

    @property
    def audio_wav(self) -> Path:
        return self.dir / "audio_16k.wav"

    @property
    def meta_path(self) -> Path:
        return self.dir / "meta.json"

    @property
    def timeline_path(self) -> Path:
        return self.dir / "timeline.json"

    @property
    def report_path(self) -> Path:
        return self.dir / "report.md"

    @property
    def frames_dir(self) -> Path:
        return self.dir / "frames"

    # -- io ---------------------------------------------------------------
    def write_json(self, path: Path, data: Any) -> None:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    def read_json(self, path: Path, default: Any = None) -> Any:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return default

    def save_meta(self, meta: dict) -> None:
        meta = dict(meta)
        meta["cached_at"] = int(time.time())
        meta["url"] = self.url
        self.write_json(self.meta_path, meta)

    def load_meta(self) -> dict | None:
        return self.read_json(self.meta_path)

    def is_complete(self) -> bool:
        return self.meta_path.exists() and self.timeline_path.exists() and self.report_path.exists()

    def clear(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)


def cache_overview() -> list[dict]:
    """List cached watches (for the `sooner_status` tool)."""
    root = cache_dir()
    out = []
    for d in sorted(root.iterdir()) if root.exists() else []:
        meta_p = d / "meta.json"
        if not meta_p.exists():
            continue
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        out.append(
            {
                "key": d.name,
                "url": meta.get("url"),
                "title": meta.get("title"),
                "duration_s": meta.get("duration"),
                "cached_at": meta.get("cached_at"),
                "size_mb": round(size / 1e6, 1),
            }
        )
    return out
