"""Vision lane — the eye.

Instead of dumb frame-by-frame sampling, Sooner does one fast decode pass and
extracts *structure*:

* scene segmentation   — histogram + pixel deltas on 64x36 signatures → hard cuts
* motion field         — Farneback optical flow between sampled frames → a
                         per-second motion curve (how much is *moving*)
* action moments       — peaks in the motion curve = things happening (jumps,
                         fights, pans, gestures, chases…)
* keyframes            — one per scene cut + one per action peak + coverage frames,
                         ready for an optional LLM to caption semantically

Frames stream through an ffmpeg pipe already downscaled to `analyze_width`, so
even long 1080p/4K videos decode quickly.
"""

from __future__ import annotations

import subprocess
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .config import Options, ffmpeg_exe
from .ingest import MediaMeta, probe


@dataclass
class Scene:
    index: int
    start: float
    end: float
    keyframe: str = ""          # filename inside frames dir
    mean_motion: float = 0.0    # normalized 0-100
    label: str = ""             # still / gentle / active / intense

    def to_dict(self):
        return asdict(self)


@dataclass
class Action:
    t: float
    intensity: float            # 0-100
    duration: float             # seconds the motion burst lasts
    description: str = ""       # filled by the optional LLM pass

    def to_dict(self):
        return asdict(self)


@dataclass
class VisionResult:
    duration: float
    fps: float
    sampled_fps: float
    scenes: list[Scene] = field(default_factory=list)
    actions: list[Action] = field(default_factory=list)
    motion_curve: list[float] = field(default_factory=list)   # per second, 0-100
    keyframes: list[str] = field(default_factory=list)        # filenames, ascending by time
    notes: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0

    def to_dict(self):
        return {
            "duration": self.duration,
            "fps": self.fps,
            "sampled_fps": self.sampled_fps,
            "scenes": [s.to_dict() for s in self.scenes],
            "actions": [a.to_dict() for a in self.actions],
            "motion_curve": self.motion_curve,
            "keyframes": self.keyframes,
            "notes": self.notes,
            "elapsed_s": self.elapsed_s,
        }

    @staticmethod
    def from_dict(d: dict) -> VisionResult:
        return VisionResult(
            duration=d.get("duration", 0.0),
            fps=d.get("fps", 0.0),
            sampled_fps=d.get("sampled_fps", 0.0),
            scenes=[Scene(**s) for s in d.get("scenes", [])],
            actions=[Action(**a) for a in d.get("actions", [])],
            motion_curve=d.get("motion_curve", []),
            keyframes=d.get("keyframes", []),
            notes=d.get("notes", []),
            elapsed_s=d.get("elapsed_s", 0.0),
        )


def _motion_label(v: float) -> str:
    if v < 15:
        return "still"
    if v < 40:
        return "gentle"
    if v < 70:
        return "active"
    return "intense"


def _sig(frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cheap scene signature: 16-bin grey histogram + 64x36 grey thumbnail."""
    small = frame_bgr[::2, ::2]
    grey = (small[:, :, 0].astype(np.float32) + small[:, :, 1] + small[:, :, 2]) / 3.0
    hist = np.histogram(grey, bins=16, range=(0, 256))[0].astype(np.float32)
    hist /= max(hist.sum(), 1.0)
    return hist, grey


def _scene_diff(prev: tuple, cur: tuple) -> float:
    ph, pg = prev
    ch, cg = cur
    hist_d = float(np.abs(ph - ch).sum()) * 0.5          # 0..1
    h, w = pg.shape
    # compare on a fixed grid so resolution changes never happen mid-run
    step_y, step_x = max(1, h // 36), max(1, w // 64)
    pa = pg[::step_y, ::step_x]
    ca = cg[::step_y, ::step_x]
    n = min(pa.shape[0] * pa.shape[1], ca.shape[0] * ca.shape[1])
    pix_d = float(np.abs(pa.reshape(-1)[:n] - ca.reshape(-1)[:n]).mean()) / 255.0
    return 0.55 * hist_d + 0.45 * pix_d


def _flow_magnitude(prev_grey: np.ndarray, cur_grey: np.ndarray) -> float:
    """Mean optical-flow magnitude, normalised by frame width (scale-invariant-ish)."""
    import cv2

    if prev_grey.shape != cur_grey.shape:
        cur_grey = cv2.resize(cur_grey, (prev_grey.shape[1], prev_grey.shape[0]))
    flow = cv2.calcOpticalFlowFarneback(
        prev_grey, cur_grey, None,
        pyr_scale=0.5, levels=2, winsize=15,
        iterations=2, poly_n=5, poly_sigma=1.1, flags=0,
    )
    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    # ignore the top/bottom 10% (letterbox bars / static overlays)
    h = mag.shape[0]
    core = mag[int(h * 0.1): int(h * 0.9)]
    return float(core.mean()) / max(cur_grey.shape[1], 1) * 100.0  # % of width per frame


def _find_peaks(curve: np.ndarray, min_gap_s: float, floor_ratio: float = 1.6) -> list[int]:
    """Local maxima of a 0-100 curve with a minimum separation, above an adaptive floor."""
    if len(curve) == 0:
        return []
    floor = min(max(float(np.percentile(curve, 75)) * floor_ratio, 35.0), 70.0)
    order = np.argsort(curve)[::-1]
    chosen: list[int] = []
    for i in order:
        if curve[i] < floor:
            break
        if all(abs(int(i) - j) >= min_gap_s for j in chosen):
            chosen.append(int(i))
    return sorted(chosen)


def _normalise(raw: np.ndarray) -> tuple[np.ndarray, float]:
    """Scale a raw motion curve to 0-100 using a robust reference (p75×3)."""
    ref = float(np.percentile(raw, 75)) * 3.0
    if ref <= 1e-9:
        ref = float(np.percentile(raw, 90)) * 1.5
    if ref <= 1e-9:
        ref = float(raw.max() or 0.0)
    if ref <= 1e-9:
        ref = 1.0
    return np.clip(raw / ref * 100.0, 0.0, 100.0), ref


def analyze_video(video: Path, frames_dir: Path, meta: MediaMeta, opts: Options, progress=None) -> VisionResult:
    import time as _time

    import cv2

    t0 = _time.time()
    frames_dir.mkdir(parents=True, exist_ok=True)
    info = probe(video)
    fps = info["fps"] or 25.0
    w, h = info["width"], info["height"]
    if w <= 0 or h <= 0:
        raise RuntimeError(f"cannot probe video: {video}")

    out_w = opts.analyze_width
    out_h = max(2, round(h * out_w / w / 2) * 2)  # even height for yuv420
    step = max(1, round(fps / opts.sample_fps))    # analyse every `step`-th frame
    eff_fps = fps / step

    duration = meta.duration or (info["frames"] / fps if info["frames"] else 0.0)

    cmd = [
        ffmpeg_exe(), "-v", "error",
        "-i", str(video),
        "-vf", f"scale={out_w}:{out_h}",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-an",
        "pipe:1",
    ]
    frame_bytes = out_w * out_h * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=frame_bytes * 4)

    sig_prev: tuple | None = None
    grey_prev: np.ndarray | None = None
    recent_diffs: deque[float] = deque(maxlen=30)
    cut_indices: list[int] = []       # sampled-frame indices (for debouncing)
    cut_globals: list[int] = []       # global frame indices (for timestamps)
    motion_samples: list[tuple[float, float]] = []   # (time, magnitude %/frame)
    keyframe_frames: dict[int, str] = {}             # frame index -> filename
    sampled_idx = 0
    global_idx = 0
    total_frames = info["frames"]

    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if buf is None or len(buf) < frame_bytes:
                break
            if global_idx % step != 0:
                global_idx += 1
                continue
            frame = np.frombuffer(buf, dtype=np.uint8).reshape((out_h, out_w, 3))
            t = global_idx / fps
            sampled_idx += 1

            # ---- scene signature + cut detection ----
            sig = _sig(frame)
            is_cut_now = False
            if sig_prev is not None:
                d = _scene_diff(sig_prev, sig)
                median = float(np.median(recent_diffs)) if recent_diffs else 0.0
                is_cut = d > 0.5 or (d > 0.28 and d > max(0.06, 6.0 * median))
                # debounce ~0.8 s so a dissolve registers as ONE cut, not a burst
                if is_cut and (not cut_indices or sampled_idx - cut_indices[-1] > 10):
                    cut_indices.append(sampled_idx)
                    cut_globals.append(global_idx)
                    is_cut_now = True
                    # keyframe = first frame of the new scene
                    fn = f"scene_{len(cut_indices):03d}_t{t:07.2f}.jpg"
                    cv2.imwrite(str(frames_dir / fn), frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
                    keyframe_frames[global_idx] = fn
                recent_diffs.append(d)
            sig_prev = sig

            # ---- optical flow motion (skipped across cuts — frames aren't adjacent) ----
            grey = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90))
            if grey_prev is not None and not is_cut_now:
                m = _flow_magnitude(grey_prev, grey)
                motion_samples.append((t, m))
            grey_prev = grey

            global_idx += 1
            if progress and sampled_idx % 240 == 0:
                pct = int(global_idx * 100 / total_frames) if total_frames else 0
                progress(f"analysing frames {pct}%")

        proc.stdout.close()
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()

    if not motion_samples:
        raise RuntimeError("no frames decoded — unsupported or corrupt video")

    # ---- per-second motion curve (0-100) ----
    span = max(motion_samples[-1][0], duration, 1.0)
    n_sec = max(int(np.ceil(span)), 1)
    buckets: list[list[float]] = [[] for _ in range(n_sec)]
    for t, m in motion_samples:
        buckets[min(int(t), n_sec - 1)].append(m)
    raw = np.array([max(b) if b else 0.0 for b in buckets], dtype=np.float64)
    norm, ref = _normalise(raw)
    curve = [round(float(v), 1) for v in norm]

    # ---- action moments: peaks of the normalised motion curve ----
    peak_idx = _find_peaks(norm, min_gap_s=3)
    actions: list[Action] = []
    for i in peak_idx:
        # measure burst duration around the peak (above 40% of its height)
        height = norm[i] * 0.4
        a, b = i, i
        while a > 0 and norm[a - 1] >= height:
            a -= 1
        while b < len(norm) - 1 and norm[b + 1] >= height:
            b += 1
        actions.append(
            Action(
                t=float(i),
                intensity=round(float(norm[i]), 1),
                duration=round(float(max(b - a, 1)), 1),
            )
        )
        fn = f"action_t{float(i):07.2f}.jpg"
        # grab the frame at that second from the file by seeking (cheap, keyframe-based)
        _save_frame_at(video, float(i), frames_dir / fn, out_w)
        keyframe_frames.setdefault(int(round(i * fps)), fn)

    # ---- scenes: cut points → [start, end) ranges ----
    cut_times = [g / fps for g in cut_globals]
    bounds = [0.0] + cut_times + [max(duration, span)]
    scenes: list[Scene] = []
    for idx in range(len(bounds) - 1):
        s, e = bounds[idx], bounds[idx + 1]
        if e - s < 0.15 and idx > 0:
            continue
        # mean motion inside the scene
        seg = [m for (t, m) in motion_samples if s <= t < e]
        mean_m = float(np.mean(seg)) if seg else 0.0
        norm = round(float(min(mean_m / ref * 100.0, 100.0)), 1)
        scenes.append(
            Scene(
                index=len(scenes),
                start=round(s, 2),
                end=round(e, 2),
                mean_motion=norm,
                label=_motion_label(norm),
            )
        )

    # merge slivers (<0.8 s) into the previous scene — flash frames aren't scenes
    merged: list[Scene] = []
    for sc in scenes:
        if merged and (sc.end - sc.start) < 0.8:
            merged[-1].end = sc.end
            if sc.mean_motion > merged[-1].mean_motion:
                merged[-1].mean_motion, merged[-1].label = sc.mean_motion, sc.label
            if sc.keyframe and not merged[-1].keyframe:
                merged[-1].keyframe = sc.keyframe
        else:
            merged.append(sc)
    for i, sc in enumerate(merged):
        sc.index = i
    scenes = merged

    # ---- ensure decent keyframe coverage (for optional LLM captioning) ----
    scene_kf = {fn for fn in keyframe_frames.values()}
    coverage_target = max(4, min(opts.max_keyframes, max(len(scenes), 6)))
    existing_times = sorted(float(fn.split("t")[-1].replace(".jpg", ""))
                            for fn in scene_kf if fn.startswith("scene_"))
    if len(existing_times) < coverage_target:
        for frac in np.linspace(0.05, 0.95, coverage_target - len(existing_times)):
            t = float(span * frac)
            if any(abs(t - et) < 2.0 for et in existing_times):
                continue
            fn = f"cover_t{t:07.2f}.jpg"
            _save_frame_at(video, t, frames_dir / fn, out_w)
            keyframe_frames[int(t * fps)] = fn
            existing_times.append(t)

    # attach scene keyframes + labels
    kf_sorted = sorted(keyframe_frames.items())
    key_names = [fn for _, fn in kf_sorted]
    for sc in scenes:
        for fi, fn in kf_sorted:
            if abs(fi / fps - sc.start) < 0.6:
                sc.keyframe = fn
                break
    # motion labels for scenes already set above

    result = VisionResult(
        duration=round(max(duration, span), 2),
        fps=round(fps, 3),
        sampled_fps=round(eff_fps, 2),
        scenes=scenes,
        actions=actions,
        motion_curve=curve,
        keyframes=key_names,
        elapsed_s=round(_time.time() - t0, 2),
    )
    if not scenes:
        result.notes.append("no scene cuts detected (continuous shot or static video)")
    return result


def _save_frame_at(video: Path, t: float, out: Path, width: int) -> None:
    """Seek to `t` seconds and write one JPEG keyframe."""
    import cv2

    try:
        cap = cv2.VideoCapture(str(video))
        cap.set(cv2.CAP_PROP_POS_MSEC, max(t, 0.0) * 1000.0)
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None:
            h, w = frame.shape[:2]
            if w != width:
                frame = cv2.resize(frame, (width, max(2, round(h * width / w / 2) * 2)))
            cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    except Exception:
        pass
