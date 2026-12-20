"""Ingest: turn *any* video URL (or a local file) into a local mp4 + metadata.

yt-dlp covers 1000+ sites (YouTube, X/Twitter, Vimeo, TikTok, Reddit, Twitch VODs,
Facebook, Instagram, direct .mp4/.m3u8 links, ...). A bundled static ffmpeg keeps
this dependency-free for agents running in bare containers.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import Options, ffmpeg_exe


@dataclass
class MediaMeta:
    url: str
    title: str = "Untitled video"
    duration: float = 0.0
    uploader: str = ""
    platform: str = ""
    webpage_url: str = ""
    thumbnail: str = ""
    width: int = 0
    height: int = 0
    fps: float = 0.0
    frames: int = 0
    source: str = "url"  # "url" | "local"
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class IngestError(RuntimeError):
    pass


def probe(path: Path) -> dict:
    """Cheap stream probe via OpenCV (no ffprobe needed)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()
    if fps <= 0:
        fps = 25.0
    return {"width": w, "height": h, "fps": fps, "frames": max(n, 0)}


def _probe_duration_ffmpeg(path: Path) -> float:
    """Fallback duration probe by parsing `ffmpeg -i` stderr."""
    try:
        r = subprocess.run(
            [ffmpeg_exe(), "-hide_banner", "-i", str(path)],
            capture_output=True, text=True, timeout=30,
        )
        import re

        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", r.stderr or "")
        if m:
            h, mi, s = m.groups()
            return int(h) * 3600 + int(mi) * 60 + float(s)
    except Exception:
        pass
    return 0.0


def resolve_url(url: str, dest_dir: Path, opts: Options, progress=None) -> tuple[Path, MediaMeta]:
    """Download/resolve `url` into `dest_dir/video.mp4` using yt-dlp."""
    import yt_dlp

    dest_dir.mkdir(parents=True, exist_ok=True)
    outtmpl = str(dest_dir / "video.%(ext)s")

    def hook(d):
        if progress is None:
            return
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            done = d.get("downloaded_bytes") or 0
            if total:
                progress(f"downloading {done * 100 // total}%")
        elif d.get("status") == "finished":
            progress("download finished, merging…")

    ydl_opts = {
        "format": (
            f"bv*[height<={opts.quality}]+ba/b[height<={opts.quality}]/b"
        ),
        "outtmpl": outtmpl,
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "progress_hooks": [hook],
        "retries": 3,

        # export SOONER_COOKIES=~/cookies.txt when a site demands login
        **({"cookiefile": os.path.expanduser(os.environ["SOONER_COOKIES"])}
           if os.environ.get("SOONER_COOKIES") else {}),
        # yt-dlp accepts a full binary path OR a directory containing `ffmpeg`.
        # Our bundled static binary isn't named plain `ffmpeg`, so pass the file.
        "ffmpeg_location": str(ffmpeg_exe()),
        "socket_timeout": 30,
        # embed metadata so downstream tools keep the title
        "writethumbnail": False,
        "postprocessors": [{"key": "FFmpegVideoRemuxer", "preferedformat": "mp4"}],
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
    except Exception as e:  # yt-dlp raises many subclasses — normalise
        raise IngestError(f"Could not resolve video from {url!r}: {e}") from e

    if info.get("_type") == "playlist" and info.get("entries"):
        info = info["entries"][0]

    # find what actually landed on disk
    video = dest_dir / "video.mp4"
    if not video.exists():
        candidates = sorted(dest_dir.glob("video.*"))
        if not candidates:
            raise IngestError(f"yt-dlp reported success but no file exists in {dest_dir}")
        video = candidates[0]

    meta = MediaMeta(
        url=url,
        title=info.get("title") or "Untitled video",
        duration=float(info.get("duration") or 0.0),
        uploader=info.get("uploader") or info.get("channel") or "",
        platform=info.get("extractor_key") or info.get("extractor") or "",
        webpage_url=info.get("webpage_url") or url,
        thumbnail=info.get("thumbnail") or "",
        source="url",
        extra={
            "view_count": info.get("view_count"),
            "like_count": info.get("like_count"),
            "upload_date": info.get("upload_date"),
            "age_limit": info.get("age_limit"),
        },
    )
    return video, meta


def use_local(path: Path, url: str, meta: MediaMeta | None = None) -> tuple[Path, MediaMeta]:
    if not path.exists():
        raise IngestError(f"Local file not found: {path}")
    m = meta or MediaMeta(url=url, title=path.name, source="local")
    return path, m


def extract_audio(video: Path, wav: Path, progress=None) -> Path:
    """Decode the audio track to 16 kHz mono WAV — the input every audio tool wants."""
    if wav.exists() and wav.stat().st_size > 0:
        return wav
    if progress:
        progress("extracting audio")
    cmd = [
        ffmpeg_exe(), "-y", "-v", "error",
        "-i", str(video),
        "-vn", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(wav),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0 or not wav.exists():
        # some videos have no audio track at all — that's valid, just empty
        if "Stream #0:1" in (r.stderr or "") or "does not contain any stream" in (r.stderr or ""):
            wav.write_bytes(b"")
            return wav
        raise IngestError(f"audio extraction failed: {(r.stderr or '')[-400:]}")
    return wav


def cut_segment(video: Path, start_s: float, end_s: float, out: Path) -> Path:
    """Cut [start_s, end_s] out of the video (re-encode for frame accuracy)."""
    cmd = [
        ffmpeg_exe(), "-y", "-v", "error",
        "-ss", f"{max(start_s, 0):.3f}",
        "-i", str(video),
        "-t", f"{max(end_s - start_s, 0.1):.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-c:a", "aac",
        str(out),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0 or not out.exists():
        raise IngestError(f"segment cut failed: {(r.stderr or '')[-400:]}")
    return out


def download_subtitle_or_notes(url: str) -> str:
    """Best-effort transcript fetch (YouTube auto-captions) — used as a whisper fallback."""
    try:
        import yt_dlp

        opts = {"quiet": True, "no_warnings": True, "skip_download": True, "noplaylist": True}
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
        subs = info.get("subtitles") or info.get("automatic_captions") or {}
        for lang in ("en", "en-US", "ar", "fr", "es"):
            if lang in subs:
                for f in subs[lang]:
                    if f.get("ext") in ("vtt", "json3", "srv3"):
                        import urllib.request

                        data = urllib.request.urlopen(f["url"], timeout=20).read().decode("utf-8", "ignore")
                        return _parse_vtt(data) if f["ext"] == "vtt" else data
    except Exception:
        pass
    return ""


def _parse_vtt(vtt: str) -> str:
    lines = []
    for ln in vtt.splitlines():
        ln = ln.strip()
        if not ln or ln == "WEBVTT" or "-->" in ln or ln.isdigit():
            continue
        if ln.startswith(("Kind:", "Language:", "NOTE")):
            continue
        lines.append(ln)
    # crude de-dupe of rolling caption lines
    out, prev = [], None
    for ln in lines:
        if ln != prev:
            out.append(ln)
        prev = ln
    return " ".join(out)


def fetch_with_timeout(fn, timeout: float, label: str):
    """Run fn in a worker thread with a hard timeout (protects the agent from hangs)."""
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(fn)
        try:
            return fut.result(timeout=timeout)
        except concurrent.futures.TimeoutError as e:
            raise IngestError(f"{label} timed out after {timeout:.0f}s") from e


def now() -> float:
    return time.time()


def json_dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1)
