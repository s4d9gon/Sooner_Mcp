"""The watch pipeline — everything in parallel, then fused.

    ┌──────────── download / resolve (yt-dlp) ────────────┐
    │                                                     │
    ├──── vision lane: ffmpeg pipe → scenes + flow ───────┤   wall time ≈
    ├──── audio lane: wav → whisper ∥ onset detection ────┤   max(lanes)
    ├──── semantic lane (optional): Gemini / keyframes ───┤
    └────────────────────── fusion ───────────────────────┘
                    report.md + timeline.json

Re-watching the same URL is a cache hit (instant).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from . import caption as caption_mod
from . import ingest, motion, sound
from .config import Options
from .fusion import build_timeline, render_report, timeline_json
from .motion import VisionResult
from .sound import AudioResult
from .store import Store

Progress = Callable[[str], None]


@dataclass
class WatchResult:
    url: str
    title: str
    duration: float
    report: str
    timeline: dict
    store_dir: Path
    meta: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    from_cache: bool = False

    @property
    def key(self) -> str:
        return self.store_dir.name


def _noop(_: str) -> None:
    pass


def run_watch(url: str, opts: Options | None = None, progress: Progress | None = None) -> WatchResult:
    """Watch a video end-to-end. Thread-safe; blocks until the report is ready."""
    opts = opts or Options()
    progress = progress or _noop
    t_all = time.time()
    store = Store(url)

    # ---- cache hit? ---------------------------------------------------
    if opts.use_cache and store.is_complete():
        meta = store.load_meta() or {}
        report = store.report_path.read_text(encoding="utf-8")
        timeline = store.read_json(store.timeline_path, default={}) or {}
        progress("cache hit — already watched")
        return WatchResult(
            url=url, title=meta.get("title", ""), duration=meta.get("duration", 0.0),
            report=report, timeline=timeline, store_dir=store.dir, meta=meta,
            timings={"total": 0.01}, from_cache=True,
        )

    timings: dict[str, float] = {}

    # ---- 1. ingest ----------------------------------------------------
    progress("resolving video…")
    t0 = time.time()
    is_local = _looks_local(url)
    if is_local:
        video, meta = ingest.use_local(Path(url), url)
    else:
        video, meta = ingest.resolve_url(url, store.dir, opts, progress=progress)
    # fill probe info
    info = ingest.probe(video)
    meta.width, meta.height, meta.fps, meta.frames = info["width"], info["height"], info["fps"], info["frames"]
    if not meta.duration:
        meta.duration = info["frames"] / info["fps"] if info["fps"] and info["frames"] else 0.0
    if not meta.duration:
        meta.duration = ingest._probe_duration_ffmpeg(video)
    timings["ingest"] = round(time.time() - t0, 2)
    progress(f"“{meta.title}” · {meta.duration:.0f}s · analyzing…")

    # ---- 2. parallel lanes --------------------------------------------
    results: dict[str, object] = {}
    errors: list[str] = []
    import threading

    vision_done = threading.Event()

    def lane_vision():
        try:
            results["vision"] = motion.analyze_video(video, store.frames_dir, meta, opts, progress=progress)
        except Exception as e:
            errors.append(f"vision lane failed: {e}")
        finally:
            vision_done.set()

    def lane_audio():
        try:
            t = time.time()
            wav = ingest.extract_audio(video, store.audio_wav, progress=progress)
            results["audio"] = sound.analyze_audio(wav, opts, duration=meta.duration, progress=progress)
            timings["audio_lane"] = round(time.time() - t, 2)
        except Exception as e:
            errors.append(f"audio lane failed: {e}")

    def lane_semantic():
        # needs vision keyframes (or a definite vision failure) before starting
        vision_done.wait(timeout=1800)
        vis = results.get("vision")
        if vis is None:
            return
        try:
            enr = caption_mod.enrich(video, vis, results.get("audio") or AudioResult(duration=meta.duration),
                                     store.frames_dir, opts, progress=progress)
            if enr is not None:
                results["enrich"] = enr
                if enr.error:
                    errors.append(enr.error)
        except Exception as e:
            errors.append(f"semantic lane failed: {e}")

    with ThreadPoolExecutor(max_workers=3) as pool:
        fv = pool.submit(lane_vision)
        fa = pool.submit(lane_audio)
        fs = pool.submit(lane_semantic)
        fv.result()
        fa.result()
        fs.result()

    vis: VisionResult = results.get("vision") or motion.VisionResult(  # type: ignore[assignment]
        duration=meta.duration, fps=meta.fps, sampled_fps=meta.fps,
        notes=["vision lane unavailable — " + "; ".join(errors) or "unknown error"],
    )
    aud: AudioResult = results.get("audio") or AudioResult(duration=meta.duration, notes=errors)  # type: ignore[assignment]
    enr = results.get("enrich")  # may be None

    timings["vision_lane"] = vis.elapsed_s
    timings.setdefault("audio_lane", aud.elapsed_s)

    # ---- 3. fuse -------------------------------------------------------
    progress("fusing timeline…")
    t0 = time.time()
    events = build_timeline(vis, aud, enr)  # type: ignore[arg-type]
    timings["total"] = round(time.time() - t_all, 1)
    report = render_report(meta, vis, aud, enr, events, timings)  # type: ignore[arg-type]
    tl = timeline_json(meta, vis, aud, enr, events, timings)  # type: ignore[arg-type]
    tl["errors"] = errors
    timings["fusion"] = round(time.time() - t0, 2)
    timings["total"] = round(time.time() - t_all, 2)

    # ---- 4. persist ----------------------------------------------------
    store.save_meta({**meta.to_dict(), "timings": timings, "errors": errors})
    store.write_json(store.timeline_path, tl)
    store.report_path.write_text(report, encoding="utf-8")
    if not opts.keep_video and not is_local:
        try:
            video.unlink(missing_ok=True)
        except OSError:
            pass

    progress(f"watched in {timings['total']}s")
    return WatchResult(
        url=url, title=meta.title, duration=vis.duration or meta.duration,
        report=report, timeline=tl, store_dir=store.dir,
        meta=meta.to_dict(), timings=timings,
    )


def run_clip(url: str, start_s: float, end_s: float, opts: Options | None = None,
             progress: Progress | None = None) -> WatchResult:
    """Watch just [start_s, end_s] — download once, cut, watch the cut."""
    opts = opts or Options()
    progress = progress or _noop
    t_all = time.time()
    store = Store(url)

    # each clip gets its own store subdir
    clip_store = Store(url + f"#t={start_s}-{end_s}")
    if opts.use_cache and clip_store.is_complete():
        meta = clip_store.load_meta() or {}
        return WatchResult(
            url=url, title=meta.get("title", ""), duration=end_s - start_s,
            report=clip_store.report_path.read_text(encoding="utf-8"),
            timeline=clip_store.read_json(clip_store.timeline_path, default={}) or {},
            store_dir=clip_store.dir, meta=meta, timings={"total": 0.01}, from_cache=True,
        )

    t0 = time.time()
    if _looks_local(url):
        video, meta = ingest.use_local(Path(url), url)
    else:
        video, meta = ingest.resolve_url(url, store.dir, opts, progress=progress)
    ingest_t = time.time() - t0

    t0 = time.time()
    seg = ingest.cut_segment(video, start_s, end_s, clip_store.dir / "video.mp4")
    meta.duration = end_s - start_s
    meta.title = f"{meta.title} [{start_s:.0f}s–{end_s:.0f}s]"
    cut_t = time.time() - t0

    info = ingest.probe(seg)
    meta.width, meta.height, meta.fps, meta.frames = info["width"], info["height"], info["fps"], info["frames"]

    results: dict[str, object] = {}

    def lv():
        try:
            results["vision"] = motion.analyze_video(seg, clip_store.frames_dir, meta, opts, progress=progress)
        except Exception as e:
            results["vision_err"] = str(e)

    def la():
        try:
            wav = ingest.extract_audio(seg, clip_store.audio_wav, progress=progress)
            results["audio"] = sound.analyze_audio(wav, opts, duration=meta.duration, progress=progress)
        except Exception as e:
            results["audio_err"] = str(e)

    with ThreadPoolExecutor(max_workers=2) as pool:
        pool.submit(lv).result()
        pool.submit(la).result()

    vis = results.get("vision") or motion.VisionResult(duration=meta.duration, fps=meta.fps,
                                                        sampled_fps=meta.fps,
                                                        notes=[results.get("vision_err", "")])  # type: ignore[arg-type]
    aud = results.get("audio") or AudioResult(duration=meta.duration,
                                              notes=[results.get("audio_err", "")])  # type: ignore[arg-type]

    # shift nothing: the clip is already time-local
    events = build_timeline(vis, aud, None)
    timings = {"ingest": round(ingest_t, 2), "cut": round(cut_t, 2),
               "total": round(time.time() - t_all, 2)}
    report = render_report(meta, vis, aud, None, events, timings)
    tl = timeline_json(meta, vis, aud, None, events, timings)

    clip_store.save_meta({**meta.to_dict(), "timings": timings, "clip": [start_s, end_s]})
    clip_store.write_json(clip_store.timeline_path, tl)
    clip_store.report_path.write_text(report, encoding="utf-8")

    return WatchResult(url=url, title=meta.title, duration=meta.duration,
                       report=report, timeline=tl, store_dir=clip_store.dir,
                       meta=meta.to_dict(), timings=timings)


def _looks_local(url: str) -> bool:
    if url.startswith(("http://", "https://", "ytdl://", "yt:")):
        return False
    p = Path(url)
    return p.exists() or p.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".ogg", ".wav"}
