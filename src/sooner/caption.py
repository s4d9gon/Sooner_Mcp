"""Optional semantic enrichment — the tongue.

Heuristics tell you *that* something moved and *that* a bang happened. With an
API key, Sooner actually names them:

* **Gemini** (preferred) — uploads the real video file and watches it end-to-end,
  returning structured JSON: scene descriptions, named actions, camera moves,
  sound-effect labels ("glass shatter", "record scratch"), music mood, summary.
* **OpenAI / Anthropic** — captions the vision lane's keyframes in batches and
  stitches them into scene descriptions + a summary (audio semantics come from
  the transcript + event shapes).

No key? Everything still works — this layer is purely additive and any failure
degrades gracefully to the heuristic report.
"""

from __future__ import annotations

import json
import re
import time as _time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import config
from .motion import VisionResult
from .sound import AudioResult


@dataclass
class SceneCaption:
    start: float
    end: float
    description: str = ""
    actions: list[str] = field(default_factory=list)
    camera: str = ""

    def to_dict(self):
        return asdict(self)


@dataclass
class Enrichment:
    provider: str = ""
    summary: str = ""
    vibe: str = ""
    scene_captions: list[SceneCaption] = field(default_factory=list)
    sfx_labels: list[dict] = field(default_factory=list)    # {t, label, description}
    music_notes: list[dict] = field(default_factory=list)   # {start, end, mood}
    action_notes: list[dict] = field(default_factory=list)  # {t, description}
    elapsed_s: float = 0.0
    error: str = ""

    def to_dict(self):
        d = asdict(self)
        d["scene_captions"] = [s.to_dict() if hasattr(s, "to_dict") else s for s in self.scene_captions]
        return d

    @staticmethod
    def from_dict(d: dict) -> Enrichment:
        return Enrichment(
            provider=d.get("provider", ""),
            summary=d.get("summary", ""),
            vibe=d.get("vibe", ""),
            scene_captions=[SceneCaption(**s) for s in d.get("scene_captions", [])],
            sfx_labels=d.get("sfx_labels", []),
            music_notes=d.get("music_notes", []),
            action_notes=d.get("action_notes", []),
            elapsed_s=d.get("elapsed_s", 0.0),
            error=d.get("error", ""),
        )


# --------------------------------------------------------------------------- #
# prompts
# --------------------------------------------------------------------------- #

_WATCH_JSON_PROMPT = """\
You are watching a video carefully — audio and video together. Return ONLY valid JSON, no markdown fences, matching exactly this schema:
{
 "summary": "2-3 sentences describing what happens in this video, including notable actions AND sounds",
 "vibe": "one short phrase for the overall mood/style",
 "scenes": [
   {"start": 0.0, "end": 5.0, "description": "what visually happens", "actions": ["specific actions"], "camera": "static|pan|zoom|handheld|cut"}
 ],
 "sound_effects": [{"t": 12.3, "label": "short name like 'glass shatter'", "description": "one line"}],
 "music": [{"start": 0.0, "end": 30.0, "mood": "tense/upbeat/…", "description": "one line"}],
 "notable_actions": [{"t": 4.2, "description": "e.g. 'the cyclist jumps over the barrier'"}]
}
Timestamps are in seconds from the start. Include every distinct scene and every sound effect you can hear (whooshes, hits, laughs, applause, impacts, ambience shifts). Be precise and concrete — no filler."""

_KEYFRAME_PROMPT = """\
These are keyframes sampled from a video at the listed timestamps (seconds).
For EACH keyframe output one JSON object: {"t": <timestamp>, "description": "one concrete sentence of what is happening", "actions": ["list of visible actions"], "camera": "static|pan|zoom|handheld"}.
Return ONLY a JSON array, no markdown fences."""


def _strip_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _parse_json(text: str):
    text = _strip_fences(text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # grab the outermost {...} or [...]
        m = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
        if m:
            return json.loads(m.group(1))
        raise


# --------------------------------------------------------------------------- #
# providers
# --------------------------------------------------------------------------- #

def _gemini_watch(video: Path, opts, progress=None) -> dict:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=config.gemini_key())
    if progress:
        progress("uploading video for Gemini watch-pass…")
    uploaded = client.files.upload(file=str(video))
    # wait until the file is ACTIVE (processing)
    for _ in range(120):
        f = client.files.get(name=uploaded.name)
        state = getattr(getattr(f, "state", None), "name", None) or str(getattr(f, "state", ""))
        if state.upper() == "ACTIVE":
            break
        if state.upper() == "FAILED":
            raise RuntimeError("Gemini file processing failed")
        _time.sleep(1.0)
    if progress:
        progress("Gemini is watching the video…")
    resp = client.models.generate_content(
        model=config.gemini_model(),
        contents=[types.Part.from_uri(file_uri=uploaded.uri, mime_type="video/mp4"), _WATCH_JSON_PROMPT],
        config=types.GenerateContentConfig(temperature=0.2, max_output_tokens=8192),
    )
    data = _parse_json(resp.text or "{}")
    try:
        client.files.delete(name=uploaded.name)
    except Exception:
        pass
    return data


def _openai_keyframes(frames: list[tuple[float, Path]], progress=None) -> list[dict]:
    import base64 as b64

    from openai import OpenAI

    client = OpenAI(api_key=config.openai_key())
    out: list[dict] = []
    # batches of 8 images keep requests fast and cheap
    for i in range(0, len(frames), 8):
        batch = frames[i:i + 8]
        parts = [{"type": "text", "text": _KEYFRAME_PROMPT + "\nTimestamps: " +
                  ", ".join(str(int(t)) for t, _ in batch)}]
        for _, p in batch:
            b = b64.b64encode(p.read_bytes()).decode()
            parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}})
        r = client.chat.completions.create(
            model=config.openai_model(), messages=[{"role": "user", "content": parts}], temperature=0.2,
        )
        try:
            out.extend(_parse_json(r.choices[0].message.content or "[]"))
        except Exception:
            pass
    return out


def _anthropic_keyframes(frames: list[tuple[float, Path]], progress=None) -> list[dict]:
    import base64 as b64

    import anthropic

    client = anthropic.Anthropic(api_key=config.anthropic_key())
    out: list[dict] = []
    for i in range(0, len(frames), 6):
        batch = frames[i:i + 6]
        blocks = [{"type": "text", "text": _KEYFRAME_PROMPT +
                   "\nTimestamps: " + ", ".join(str(int(t)) for t, _ in batch)}]
        for _, p in batch:
            blocks.append({
                "type": "image", "source": {
                    "type": "base64", "media_type": "image/jpeg",
                    "data": b64.b64encode(p.read_bytes()).decode(),
                }
            })
        r = client.messages.create(
            model=config.anthropic_model(), max_tokens=3000,
            messages=[{"role": "user", "content": blocks}],
        )
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        try:
            out.extend(_parse_json(text))
        except Exception:
            pass
    return out


def _openai_summary(transcript: str, audio: AudioResult, vision: VisionResult, progress=None) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=config.openai_key())
    facts = (
        f"Video facts: {len(vision.scenes)} scenes, {len(vision.actions)} action moments, "
        f"{len(audio.events)} sound effects, music {'yes' if audio.music else 'no'}. "
        f"Transcript (timestamped): "
        + "; ".join(f"[{s.start:.0f}s] {s.text}" for s in audio.speech[:120])[:6000]
    )
    r = client.chat.completions.create(
        model=config.openai_model(), temperature=0.3,
        messages=[
            {"role": "system", "content": "You summarize videos for an AI agent that must answer questions later. Be concrete about actions and sounds."},
            {"role": "user", "content": facts},
        ],
    )
    return (r.choices[0].message.content or "").strip()


def enrich(video: Path, vision: VisionResult, audio: AudioResult, frames_dir: Path,
           opts, progress=None) -> Enrichment | None:
    """Run the semantic pass if a provider key is configured. Never raises."""
    provider = config.llm_provider()
    if provider is None:
        return None
    t0 = _time.time()
    out = Enrichment(provider=provider)
    try:
        if provider == "gemini":
            data = _gemini_watch(video, opts, progress)
            out.summary = data.get("summary", "") or ""
            out.vibe = data.get("vibe", "") or ""
            for s in data.get("scenes", []) or []:
                try:
                    out.scene_captions.append(SceneCaption(**{
                        k: s[k] for k in ("start", "end", "description", "actions", "camera") if k in s
                    }))
                except Exception:
                    continue
            out.sfx_labels = data.get("sound_effects", []) or []
            out.music_notes = data.get("music", []) or []
            out.action_notes = data.get("notable_actions", []) or []
        else:
            # keyframe captioning path (OpenAI / Anthropic)
            frames: list[tuple[float, Path]] = []
            for name in vision.keyframes:
                try:
                    t = float(re.search(r"t(\d+\.\d+)\.jpg", name).group(1))
                except Exception:
                    continue
                p = frames_dir / name
                if p.exists():
                    frames.append((t, p))
            caps = _openai_keyframes(frames, progress) if provider == "openai" else _anthropic_keyframes(frames, progress)
            for c in caps:
                try:
                    out.scene_captions.append(SceneCaption(
                        start=float(c.get("t", 0)), end=float(c.get("t", 0)) + 6.0,
                        description=c.get("description", ""),
                        actions=list(c.get("actions", [])),
                        camera=c.get("camera", ""),
                    ))
                except Exception:
                    continue
            if provider == "openai":
                out.summary = _openai_summary(audio.transcript, audio, vision, progress)
    except Exception as e:
        out.error = f"{provider} enrichment failed: {e}"
    out.elapsed_s = round(_time.time() - t0, 2)
    return out
