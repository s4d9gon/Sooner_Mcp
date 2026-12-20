"""Audio lane — the ear.

Two parallel concerns, both timestamped:

1. **Dialogue** — faster-whisper (CTranslate2, int8, VAD-gated) → word-timed
   transcript. VAD filtering skips silence so long videos transcribe fast and
   Whisper doesn't hallucinate on quiet parts.

2. **Sound events** — librosa onset-strength peak picking finds every *burst*
   (whoosh, hit, door slam, glass, laugh, applause, gunshot…). For each event we
   compute spectral shape and classify:
        speech-overlap → part of dialogue (reported once, not twice)
        harmonic + steady → music
        broadband AM 3-10 Hz → applause
        fast decay + high flatness → impact / hit
        sustained noise, rising centroid → whoosh / sweep
        everything else → sfx / ambience
   With an LLM key present, `caption.py` renames these into real semantic labels.
"""

from __future__ import annotations

import time as _time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .config import Options


@dataclass
class Speech:
    start: float
    end: float
    text: str

    def to_dict(self):
        return asdict(self)


@dataclass
class SoundEvent:
    t: float
    dur: float
    kind: str          # "sfx" | "music" | "applause" | "ambience"
    shape: str         # "impact" | "sweep" | "texture" | "tonal" | ""
    strength: float    # 0-100 relative loudness of the onset
    label: str = ""    # optional semantic name (LLM / heuristics)
    description: str = ""

    def to_dict(self):
        return asdict(self)


@dataclass
class MusicSpan:
    start: float
    end: float
    mood: str = ""

    def to_dict(self):
        return asdict(self)


@dataclass
class AudioResult:
    duration: float
    speech: list[Speech] = field(default_factory=list)
    events: list[SoundEvent] = field(default_factory=list)
    music: list[MusicSpan] = field(default_factory=list)
    transcript: str = ""
    whisper_model: str = ""
    has_audio: bool = False
    notes: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0

    def to_dict(self):
        return {
            "duration": self.duration,
            "speech": [s.to_dict() for s in self.speech],
            "events": [e.to_dict() for e in self.events],
            "music": [m.to_dict() for m in self.music],
            "transcript": self.transcript,
            "whisper_model": self.whisper_model,
            "has_audio": self.has_audio,
            "notes": self.notes,
            "elapsed_s": self.elapsed_s,
        }

    @staticmethod
    def from_dict(d: dict) -> AudioResult:
        return AudioResult(
            duration=d.get("duration", 0.0),
            speech=[Speech(**s) for s in d.get("speech", [])],
            events=[SoundEvent(**e) for e in d.get("events", [])],
            music=[MusicSpan(**m) for m in d.get("music", [])],
            transcript=d.get("transcript", ""),
            whisper_model=d.get("whisper_model", ""),
            has_audio=d.get("has_audio", False),
            notes=d.get("notes", []),
            elapsed_s=d.get("elapsed_s", 0.0),
        )


def _transcribe(wav: Path, opts: Options, progress=None) -> tuple[list[Speech], str, str, list[str]]:
    if not opts.whisper_enabled:
        return [], "", "", ["whisper disabled via SOONER_NO_WHISHER"]
    try:
        from faster_whisper import WhisperModel
    except Exception as e:
        return [], "", "", [f"faster-whisper unavailable ({e}) — dialogue skipped"]

    try:
        if progress:
            progress(f"loading whisper '{opts.whisper_model}'")
        model = WhisperModel(
            opts.whisper_model, device="cpu", compute_type="int8",
            download_root=str(_models_dir()),
        )
        segments, info = model.transcribe(
            str(wav),
            vad_filter=opts.vad_filter,
            vad_parameters={"min_silence_duration_ms": 400},
            beam_size=1 if opts.whisper_model in ("tiny", "base") else 2,
            condition_on_previous_text=False,
            word_timestamps=False,
            no_speech_threshold=0.6,   # don't caption music/silence as speech
        )
        speech: list[Speech] = []
        for s in segments:
            txt = (s.text or "").strip()
            if not txt:
                continue
            # drop obvious hallucinations on silence
            if txt.lower().strip(" .") in ("you", "mhm", "uh-huh", "thanks for watching"):
                if len(txt) < 12:
                    continue
            speech.append(Speech(start=round(float(s.start), 2), end=round(float(s.end), 2), text=txt))
            if progress and len(speech) % 40 == 0:
                progress(f"transcribing… {int(s.end)}s")
        notes: list[str] = []
        if getattr(info, "language", None):
            notes.append(f"spoken language: {info.language} (p={info.language_probability:.0%})")
        transcript = " ".join(s.text for s in speech)
        return speech, transcript, opts.whisper_model, notes
    except Exception as e:
        return [], "", "", [f"transcription failed: {e}"]


def _models_dir():
    from .config import models_dir

    return models_dir()


def _detect_events(wav: Path, speech: list[Speech], duration: float, progress=None) -> tuple[list[SoundEvent], list[MusicSpan], list[str]]:
    import librosa
    from scipy.signal import find_peaks

    notes: list[str] = []
    try:
        y, sr = librosa.load(str(wav), sr=16000, mono=True)
    except Exception as e:
        return [], [], [f"audio load failed: {e}"]

    if y.size < 16000:  # < 1 s
        return [], [], ["audio track too short"]

    hop = 512
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    if onset_env.size == 0:
        return [], [], []

    # adaptive peak picking: strong onsets, ≥0.3 s apart, clearly above the floor
    height = max(float(onset_env.mean() * 2.8), float(np.percentile(onset_env, 92)))
    peaks, props = find_peaks(onset_env, height=height, prominence=height * 0.35,
                              distance=int(0.3 * sr / hop))
    if peaks.size == 0:
        # fall back to global energy bursts so we never miss loud events
        peaks, props = find_peaks(onset_env, height=float(np.percentile(onset_env, 97)),
                                 distance=int(0.35 * sr / hop))
    if peaks.size == 0:
        return [], [], ["no distinct sound onsets detected"]

    events: list[SoundEvent] = []
    music_hits: list[tuple[float, float, float]] = []   # (t, strength, harmonicity)
    for pk in peaks[:400]:
        t = float(pk * hop / sr)
        if duration and t > duration:
            continue
        seg = y[pk * hop: pk * hop + int(0.6 * sr)]
        if seg.size < 1024:
            continue

        # --- skip events that are just people talking ---
        if any(s.start - 0.25 <= t <= s.end + 0.25 for s in speech):
            continue

        # --- features ---
        rms_i = float(np.sqrt(np.mean(seg ** 2)))
        flatness = float(np.mean(librosa.feature.spectral_flatness(y=seg)))
        centroid = float(np.mean(librosa.feature.spectral_centroid(y=seg, sr=sr)))
        # harmonic vs percussive energy of the burst
        try:
            H, P = librosa.effects.harmonic(seg), librosa.effects.percussive(seg)
            harm_ratio = float(np.sqrt(np.mean(H ** 2))) / max(float(np.sqrt(np.mean(P ** 2))), 1e-6)
        except Exception:
            harm_ratio = 0.0
        # amplitude modulation rate (claps / laughter / rhythmic hits)
        env = np.abs(seg)
        env = env[: len(env) // 2 * 2].reshape(-1, 2).mean(axis=1) if len(env) >= 2 else env
        am_rate = 0.0
        if len(env) > 16:
            spec = np.abs(np.fft.rfft(env - env.mean()))
            freqs = np.fft.rfftfreq(len(env), 1.0 / (sr / 2))
            band = (freqs > 2.5) & (freqs < 12)
            if spec[band].sum() > 0 and spec.sum() > 0:
                am_rate = float(freqs[band][np.argmax(spec[band])])

        # onset-sharpness is the right strength metric for impulsive sounds:
        # a window-averaged RMS would bury a 100 ms bang under its own tail
        strength = float(min(onset_env[pk] / max(float(onset_env.max()), 1e-6) * 100.0, 100.0))

        # --- classify ---
        kind, shape = "sfx", ""
        if harm_ratio > 2.2 and flatness < 0.25:
            kind, shape = "music", "tonal"
        elif am_rate >= 3.0 and flatness > 0.2 and rms_i > 0.02 and centroid > 2500:
            kind, shape = "applause", "texture"
        elif flatness > 0.30 and harm_ratio < 1.2:
            # broadband noise burst: short span above 40% → impact; long → whoosh/sweep
            absseg = np.abs(seg)
            above = np.where(absseg > 0.4 * absseg.max())[0] if absseg.max() > 0 else np.array([0])
            decay = int(above[-1] - above[0]) if len(above) else len(seg)
            shape = "impact" if decay < len(seg) * 0.35 else "sweep"
            kind = "sfx"
        elif harm_ratio > 1.2:
            kind, shape = "ambience", "tonal"
        else:
            kind, shape = "sfx", "texture"

        if kind == "music":
            music_hits.append((t, strength, harm_ratio))
            continue

        # per-kind strength floors: ambient texture needs to be *distinct*
        # to earn a timeline entry, real effects lower the bar
        floor = 35.0 if kind == "ambience" else (30.0 if kind == "applause" else 25.0)
        if strength < floor:
            continue

        events.append(
            SoundEvent(
                t=round(t, 2),
                dur=0.6,
                kind=kind,
                shape=shape,
                strength=round(strength, 1),
            )
        )

    # keep the report readable: strongest events win if we're over budget
    if len(events) > 60:
        top = sorted(events, key=lambda e: -e.strength)[:60]
        events = sorted(top, key=lambda e: e.t)

    # --- merge music-ish hits into spans (single blips are usually tonal noise) ---
    spans: list[MusicSpan] = []
    span_counts: list[int] = []
    span_peak: list[float] = []
    for t, strength, _h in sorted(music_hits):
        if spans and t - spans[-1].end <= 3.0:
            spans[-1].end = round(t + 0.6, 2)
            span_counts[-1] += 1
            span_peak[-1] = max(span_peak[-1], strength)
        else:
            spans.append(MusicSpan(start=round(t, 2), end=round(t + 0.6, 2)))
            span_counts.append(1)
            span_peak.append(strength)
    keep = [i for i in range(len(spans)) if span_counts[i] >= 2 or span_peak[i] >= 60]
    spans = [spans[i] for i in keep]

    if progress:
        progress(f"{len(events)} sound events")
    return events, spans, notes


def _heuristic_shapes(events: list[SoundEvent]) -> None:
    """Give events a human-ish working name until an LLM can name them properly."""
    for e in events:
        if e.label:
            continue
        if e.kind == "applause":
            e.label = "applause"
        elif e.shape == "impact":
            e.label = "hit / impact"
        elif e.shape == "sweep":
            e.label = "whoosh / sweep"
        elif e.kind == "ambience":
            e.label = "ambience"
        else:
            e.label = "sound effect"


def analyze_audio(wav: Path, opts: Options, duration: float = 0.0, progress=None) -> AudioResult:
    t0 = _time.time()
    result = AudioResult(duration=duration)

    if not wav.exists() or wav.stat().st_size == 0:
        result.notes.append("no audio track in this video")
        result.elapsed_s = round(_time.time() - t0, 2)
        return result
    result.has_audio = True

    # dialogue lane
    speech, transcript, model_name, speech_notes = _transcribe(wav, opts, progress)
    result.speech = speech
    result.transcript = transcript
    result.whisper_model = model_name
    result.notes.extend(speech_notes)

    # sound lane
    events, spans, event_notes = _detect_events(wav, speech, duration, progress)
    result.events = events
    result.music = spans
    result.notes.extend(event_notes)
    _heuristic_shapes(result.events)

    result.elapsed_s = round(_time.time() - t0, 2)
    return result
