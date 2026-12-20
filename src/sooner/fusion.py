"""Fusion — one timeline, two audiences.

Merges vision events (scenes/actions) + audio events (speech/sfx/music) +
optional LLM captions into:

* `timeline.json` — machine-readable, for agents doing retrieval/QA
* `report.md`     — a watch report a human (or an agent) can read straight through
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .caption import Enrichment
from .ingest import MediaMeta
from .motion import VisionResult
from .sound import AudioResult


@dataclass
class TimelineEvent:
    t: float
    type: str          # scene | action | speech | sfx | music | applause | note
    text: str
    intensity: float = 0.0
    end: float = 0.0
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {"t": self.t, "type": self.type, "text": self.text}
        if self.end:
            d["end"] = self.end
        if self.intensity:
            d["intensity"] = round(self.intensity, 1)
        if self.meta:
            d["meta"] = self.meta
        return d


def _fmt_t(seconds: float) -> str:
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def build_timeline(vis: VisionResult, aud: AudioResult, enr: Enrichment | None) -> list[TimelineEvent]:
    events: list[TimelineEvent] = []

    # scenes (skip the synthetic 0.0 boundary marker; report ranges instead)
    for sc in vis.scenes[1:] if len(vis.scenes) > 1 else []:
        events.append(TimelineEvent(
            t=sc.start, type="scene",
            text=f"scene cut → {sc.label} motion ({sc.mean_motion:.0f}/100)",
            end=sc.end,
        ))
    if vis.scenes:
        events.append(TimelineEvent(
            t=vis.scenes[0].start, type="scene",
            text=f"opening shot — {vis.scenes[0].label} motion",
            end=vis.scenes[0].end,
        ))

    # actions, with LLM descriptions if available
    desc_by_t = {}
    for a in (enr.action_notes if enr else []) or []:
        try:
            desc_by_t[round(float(a.get("t", -1)))] = a.get("description", "")
        except Exception:
            pass
    for act in vis.actions:
        nearest = None
        if desc_by_t:
            keys = sorted(desc_by_t)
            nearest = min(keys, key=lambda k: abs(k - act.t))
            if abs(nearest - act.t) > 4:
                nearest = None
        text = desc_by_t.get(nearest, "") if nearest is not None else ""
        if not text:
            text = f"action moment — {'intense' if act.intensity >= 70 else 'active' if act.intensity >= 40 else 'movement'} ({act.intensity:.0f}/100)"
        events.append(TimelineEvent(t=act.t, type="action", text=text, intensity=act.intensity,
                                    end=act.t + act.duration))

    # speech
    for sp in aud.speech:
        events.append(TimelineEvent(t=sp.start, type="speech", text=sp.text, end=sp.end))

    # sound effects / applause / ambience
    sfx_labels = {round(float(x.get("t", -1))): x for x in (enr.sfx_labels if enr else []) or []}
    for ev in aud.events:
        label = ev.label or ev.kind
        desc = ""
        nearest = min(sfx_labels, key=lambda k: abs(k - ev.t)) if sfx_labels else None
        if nearest is not None and abs(nearest - ev.t) <= 2.5:
            entry = sfx_labels[nearest]
            label = entry.get("label") or label
            desc = entry.get("description", "")
        text = f"{label}" + (f" — {desc}" if desc else "")
        events.append(TimelineEvent(t=ev.t, type="sfx" if ev.kind == "sfx" else ev.kind,
                                    text=text, intensity=ev.strength, end=ev.t + ev.dur))

    # music spans
    music_notes = (enr.music_notes if enr else []) or []
    for m in aud.music:
        mood = ""
        for mn in music_notes:
            try:
                if abs(float(mn.get("start", -99)) - m.start) <= 4.0:
                    mood = (mn.get("mood") or "") + (" — " + mn.get("description", "") if mn.get("description") else "")
                    break
            except Exception:
                pass
        events.append(TimelineEvent(t=m.start, type="music",
                                    text=(f"music: {mood}" if mood else "music"),
                                    end=m.end))

    events.sort(key=lambda e: (e.t, {"scene": 0, "music": 1, "action": 2, "sfx": 3,
                                     "applause": 3, "ambience": 3, "speech": 4}.get(e.type, 5)))
    return events


def render_report(meta: MediaMeta, vis: VisionResult, aud: AudioResult,
                  enr: Enrichment | None, events: list[TimelineEvent],
                  timings: dict) -> str:
    dur = vis.duration or aud.duration or 0.0
    L: list[str] = []
    L.append(f"# Watch report — {meta.title}")
    L.append("")
    src = meta.webpage_url or meta.url
    L.append(f"- **Source:** {src}")
    if meta.platform:
        L.append(f"- **Platform:** {meta.platform}")
    if meta.uploader:
        L.append(f"- **Channel / uploader:** {meta.uploader}")
    L.append(f"- **Duration:** {_fmt_t(dur)} ({dur:.1f}s)")
    L.append(f"- **Scenes:** {len(vis.scenes)} · **Action moments:** {len(vis.actions)} · "
             f"**Speech segments:** {len(aud.speech)} · **Sound events:** {len(aud.events)}"
             + (f" · **Music:** {len(aud.music)} span(s)" if aud.music else ""))
    if enr and enr.provider:
        L.append(f"- **Semantic pass:** {enr.provider}" + (" (failed)" if enr.error else ""))
    elif not enr:
        L.append("- **Semantic pass:** none (set GEMINI_API_KEY to name actions & sound effects)")
    L.append("")

    # ---- nutshell -------------------------------------------------------
    L.append("## In a nutshell")
    L.append("")
    L.append(_nutshell(meta, vis, aud, enr))
    L.append("")

    # ---- timeline -------------------------------------------------------
    if events:
        L.append("## Timeline")
        L.append("")
        L.append("| Time | What happens |")
        L.append("|------|--------------|")
        shown = events if len(events) <= 200 else _prune(events, 200)
        for e in shown:
            txt = e.text.replace("|", "\\|").replace("\n", " ")
            mark = {"action": "🏃", "speech": "💬", "sfx": "🔊", "applause": "👏",
                    "music": "🎵", "scene": "🎬", "ambience": "🌫️"}.get(e.type, "•")
            L.append(f"| {_fmt_t(e.t)} {mark} | {txt} |")
        if len(events) > len(shown):
            L.append(f"| … | *({len(events) - len(shown)} more events — see timeline.json)* |")
        L.append("")

    # ---- scene by scene -------------------------------------------------
    if vis.scenes:
        L.append("## Scene by scene")
        L.append("")
        cap_by_scene = (enr.scene_captions if enr else []) or []
        for sc in vis.scenes:
            header = f"**Scene {sc.index + 1} · {_fmt_t(sc.start)}–{_fmt_t(sc.end)}** — {sc.label} motion"
            L.append(header)
            # semantic caption if available
            cap = None
            for c in cap_by_scene:
                if abs(c.start - sc.start) <= 6.0:
                    cap = c
                    break
            if cap and cap.description:
                acts = f" *Actions: {'; '.join(cap.actions)}.*" if cap.actions else ""
                cam = f" _Camera: {cap.camera}._" if cap.camera else ""
                L.append(f"- {cap.description}{acts}{cam}")
            # things inside this scene
            inside = [e for e in events if sc.start <= e.t < sc.end and e.type in ("action", "sfx", "applause", "music")]
            for e in inside[:8]:
                L.append(f"- [{_fmt_t(e.t)}] {e.text}")
            speech_inside = [e for e in events if sc.start <= e.t < sc.end and e.type == "speech"]
            if speech_inside:
                quote = " ".join(e.text for e in speech_inside)
                L.append(f"- 💬 \"{_clip(quote, 220)}\"")
            L.append("")

    # ---- sound design ---------------------------------------------------
    sfx = [e for e in events if e.type in ("sfx", "applause", "ambience")]
    if sfx or aud.music:
        L.append("## Sound design")
        L.append("")
        shown_sfx = sorted(sfx, key=lambda e: -(e.intensity or 0))[:40]
        shown_sfx.sort(key=lambda e: e.t)
        for e in shown_sfx:
            L.append(f"- **{_fmt_t(e.t)}** — {e.text} (strength {e.intensity:.0f}/100)" if e.intensity
                     else f"- **{_fmt_t(e.t)}** — {e.text}")
        if len(sfx) > len(shown_sfx):
            L.append(f"- *…{len(sfx) - len(shown_sfx)} quieter events in timeline.json*")
        for m in aud.music:
            L.append(f"- **{_fmt_t(m.start)}–{_fmt_t(m.end)}** — music" + (f" ({m.mood})" if m.mood else ""))
        L.append("")

    # ---- transcript -----------------------------------------------------
    if aud.speech:
        L.append("## Dialogue (transcript)")
        L.append("")
        for sp in aud.speech[:400]:
            L.append(f"- **{_fmt_t(sp.start)}** {sp.text}")
        if len(aud.speech) > 400:
            L.append(f"- *…{len(aud.speech) - 400} more segments in timeline.json*")
        L.append("")

    # ---- footer ---------------------------------------------------------
    L.append("---")
    tline = " · ".join(f"{k} {v:.1f}s" for k, v in timings.items() if v)
    L.append(f"*Watched by Sooner in **{timings.get('total', 0):.1f}s***" + (f" ({tline})" if tline else ""))
    if vis.notes or aud.notes:
        L.append("")
        for n in vis.notes + aud.notes:
            L.append(f"> note: {n}")
    L.append("")
    return "\n".join(L)


def _clip(s: str, n: int) -> str:
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def _prune(events: list[TimelineEvent], n: int) -> list[TimelineEvent]:
    """Stratified sampling so every part of the video survives when the timeline is huge."""
    def even(items: list[TimelineEvent], cap: int) -> list[TimelineEvent]:
        if len(items) <= cap:
            return items
        step = len(items) / cap
        return [items[int(i * step)] for i in range(cap)]

    scenes = even([e for e in events if e.type == "scene"], 30)
    actions = [e for e in events if e.type == "action"]
    music = [e for e in events if e.type == "music"]
    speech = even([e for e in events if e.type == "speech"], 40)
    sfx_all = [e for e in events if e.type in ("sfx", "applause", "ambience")]
    sfx_strong = [e for e in sfx_all if (e.intensity or 0) >= 30]
    budget = max(n - len(scenes) - len(actions) - len(music) - len(speech) - len(sfx_strong), 0)
    sfx = sfx_strong + even([e for e in sfx_all if (e.intensity or 0) < 30], budget)
    merged = sorted(scenes + actions + music + speech + sfx, key=lambda e: e.t)
    return merged[:n]


def _nutshell(meta: MediaMeta, vis: VisionResult, aud: AudioResult, enr: Enrichment | None) -> str:
    if enr and enr.summary:
        return enr.summary
    if vis.scenes:
        head = f"A {len(vis.scenes)}-scene, {_fmt_t(vis.duration)} video"
    else:
        head = f"A continuous {_fmt_t(vis.duration)} shot"
    if vis.actions:
        top = sorted(vis.actions, key=lambda a: a.intensity, reverse=True)[:3]
        head += ", with notable action peaks at " + ", ".join(
            f"{_fmt_t(a.t)} ({a.intensity:.0f}/100)" for a in top)
    bits: list[str] = []
    if aud.speech:
        bits.append(f"{len(aud.speech)} spoken segments"
                    + (f', opening with "{_clip(aud.speech[0].text, 90)}"' if aud.speech else ""))
    if aud.events:
        kinds: dict[str, int] = {}
        for e in aud.events:
            kinds[e.kind] = kinds.get(e.kind, 0) + 1
        bits.append(", ".join(f"{v} {k}" for k, v in sorted(kinds.items(), key=lambda kv: -kv[1])) + " sound events")
    if aud.music:
        bits.append(f"music across {len(aud.music)} span(s)")
    text = head + (". " + "; ".join(bits) if bits else "") + "."
    if enr and enr.vibe:
        text += f" Vibe: {enr.vibe}."
    return text


def timeline_json(meta: MediaMeta, vis: VisionResult, aud: AudioResult,
                  enr: Enrichment | None, events: list[TimelineEvent], timings: dict) -> dict:
    return {
        "title": meta.title,
        "url": meta.webpage_url or meta.url,
        "platform": meta.platform,
        "duration_s": vis.duration or aud.duration,
        "timings": timings,
        "nutshell": _nutshell(meta, vis, aud, enr),
        "scenes": [s.to_dict() for s in vis.scenes],
        "actions": [a.to_dict() for a in vis.actions],
        "speech": [s.to_dict() for s in aud.speech],
        "sound_events": [e.to_dict() for e in aud.events],
        "music": [m.to_dict() for m in aud.music],
        "enrichment": enr.to_dict() if enr else None,
        "events": [e.to_dict() for e in events],
        "keyframes": vis.keyframes,
        "motion_curve": vis.motion_curve,
    }
