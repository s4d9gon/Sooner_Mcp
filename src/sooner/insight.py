"""Understanding layer — *what the video is about*, and skills distilled from it.

Two products on top of the watch:

1. **Understanding report** (`report` tool) — thesis, segment-by-segment topics,
   timestamped key points, entities, takeaways, intended audience.
   With an LLM key it's synthesised properly; without one it's built extractively
   from the transcript + timeline (still structured, still timestamped).

2. **Agent skill** (`create_skill` tool) — a SKILL.md inspired by the video: the
   method/workflow/lessons turned into a reusable skill package the *agent* can
   adopt. The tool hands the agent the file + adoption instructions — the agent
   decides to load it and start using it.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import config
from .store import Store

# --------------------------------------------------------------------------- #
# data model
# --------------------------------------------------------------------------- #


@dataclass
class Segment:
    start: float
    end: float
    title: str
    points: list[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


@dataclass
class Understanding:
    provider: str = "extractive"      # "extractive" | "gemini" | "openai" | "anthropic"
    thesis: str = ""
    segments: list[Segment] = field(default_factory=list)
    key_points: list[dict] = field(default_factory=list)   # {t, text}
    entities: list[str] = field(default_factory=list)
    takeaways: list[str] = field(default_factory=list)
    audience: str = ""
    notes: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0

    def to_dict(self):
        d = asdict(self)
        d["segments"] = [s if isinstance(s, dict) else s.to_dict() for s in self.segments]
        return d

    @staticmethod
    def from_dict(d: dict) -> Understanding:
        return Understanding(
            provider=d.get("provider", "extractive"),
            thesis=d.get("thesis", ""),
            segments=[Segment(**s) for s in d.get("segments", [])],
            key_points=d.get("key_points", []),
            entities=d.get("entities", []),
            takeaways=d.get("takeaways", []),
            audience=d.get("audience", ""),
            notes=d.get("notes", []),
            elapsed_s=d.get("elapsed_s", 0.0),
        )


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

_STOP = set(
    """a an the and or but if then than that this these those of to in on at by for
    with from as is are was were be been being it its his her their our your my me
    we you he she they i not no so do does did done have has had will would can
    could should may might just very really about into over under out up down also
    when where what which who whom how why all any each other some such only same
    now here there them us what s t re ve ll m d""".split()
)


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?…])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p and len(p.strip()) > 2]


def _tokens(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9']+", s.lower()) if len(w) > 2 and w not in _STOP]


def _fmt_t(seconds: float) -> str:
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def _digest(tl: dict, max_speech: int = 400, max_chars: int = 14000) -> str:
    """Compact, timestamped digest of the watch for LLM prompts."""
    L = [f"TITLE: {tl.get('title')}  ({tl.get('duration_s', 0):.0f}s, platform={tl.get('platform')})",
         f"NUTSHELL: {tl.get('nutshell', '')}"]
    scenes = tl.get("scenes", [])
    if scenes:
        L.append("SCENES: " + "; ".join(
            f"[{_fmt_t(s['start'])}-{_fmt_t(s['end'])}] {s.get('label', '')}" for s in scenes[:40]))
    acts = tl.get("actions", [])[:40]
    if acts:
        L.append("ACTIONS: " + "; ".join(
            f"{_fmt_t(a['t'])} ({a.get('intensity', 0):.0f})" for a in acts))
    sfx = tl.get("sound_events", [])[:40]
    if sfx:
        L.append("SOUND: " + "; ".join(
            f"{_fmt_t(e['t'])} {e.get('label') or e.get('kind')}" for e in sfx))
    if tl.get("music"):
        L.append("MUSIC: " + "; ".join(
            f"{_fmt_t(m['start'])}-{_fmt_t(m['end'])}" for m in tl["music"]))
    speech = tl.get("speech", [])[:max_speech]
    if speech:
        L.append("TRANSCRIPT:")
        for s in speech:
            L.append(f"  [{_fmt_t(s.get('start', s.get('t', 0)))}] {s['text']}")
    else:
        L.append("TRANSCRIPT: (none — silent/visual video)")
    out = "\n".join(L)
    return out[:max_chars]


# --------------------------------------------------------------------------- #
# extractive fallback (works with zero API keys)
# --------------------------------------------------------------------------- #

def _extractive(tl: dict) -> Understanding:
    u = Understanding(provider="extractive")
    speech: list[dict] = tl.get("speech", [])
    scenes: list[dict] = tl.get("scenes", [])
    full_text = " ".join(s["text"] for s in speech)
    sentences = [(float(s.get("start", s.get("t", 0))), sent)
                 for s in speech for sent in _sentences(s["text"])]

    # ---- thesis -------------------------------------------------------
    nutshell = tl.get("nutshell", "")
    if speech and len(sentences) >= 2:
        opener = " ".join(x[1] for x in sentences[:2])
        u.thesis = (nutshell + " " if nutshell else "") + f"Opens with: “{_clip(opener, 260)}”"
    else:
        u.thesis = nutshell or "No dialogue — understanding derived from visual structure and sound."
    u.thesis = u.thesis.strip()

    # ---- word salience ------------------------------------------------
    df: dict[str, int] = {}
    for _, sent in sentences:
        for w in set(_tokens(sent)):
            df[w] = df.get(w, 0) + 1
    n_docs = max(len(sentences), 1)

    def score(sent: str) -> float:
        toks = _tokens(sent)
        if not toks:
            return 0.0
        return sum(df.get(w, 0) / n_docs for w in toks) / (len(toks) ** 0.5)

    # ---- segments (topic per scene) ------------------------------------
    cap = scenes[:14] or [{"start": 0.0, "end": float(tl.get("duration_s") or 0)}]
    for sc in cap:
        inside = [(t, s) for t, s in sentences if sc["start"] <= t < sc["end"]]
        if not inside and not scenes:
            continue
        ranked = sorted(inside, key=lambda x: -score(x[1]))[:3]
        words: dict[str, float] = {}
        for _, s in inside:
            for w in _tokens(s):
                words[w] = words.get(w, 0) + score(s)
        top_words = [w for w, _ in sorted(words.items(), key=lambda kv: -kv[1])[:3]]
        title = " ".join(w.capitalize() for w in top_words) if top_words else (
            "Opening" if sc.get("index", 0) == 0 else f"Scene {sc.get('index', 0) + 1}")
        u.segments.append(Segment(
            start=sc["start"], end=sc["end"], title=title,
            points=[_clip(s, 200) for _, s in ranked],
        ))

    # ---- key points (salient sentences, spread over time) ---------------
    ranked_all = sorted(sentences, key=lambda x: -score(x[1]))
    chosen: list[tuple[float, str]] = []
    for t, s in ranked_all:
        if len(chosen) >= 8:
            break
        if score(s) <= 0 and len(chosen) >= 3:
            break
        if any(abs(t - ct) < 5 for ct, _ in chosen):
            continue
        chosen.append((t, s))
    u.key_points = [{"t": round(t, 1), "text": _clip(s, 240)} for t, s in
                    sorted(chosen, key=lambda x: x[0])]

    # ---- entities (naive proper-noun runs, repeated) --------------------
    ent_count: dict[str, int] = {}
    for m in re.finditer(r"\b([A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*)\b", full_text):
        name = m.group(1)
        if name.split()[0].lower() in _STOP or len(name) < 3:
            continue
        ent_count[name] = ent_count.get(name, 0) + 1
    u.entities = [e for e, c in sorted(ent_count.items(), key=lambda kv: -kv[1])
                  if c >= 2][:12]

    # ---- takeaways (instructional / action sentences) --------------------
    markers = ("make sure", "remember", "you need", "don't", "do not", "always",
               "never", "first,", "then,", "finally", "tip:", "note that",
               "how to", "step ", "the key", "important", "need to", "have to")
    tips = [(t, s) for t, s in sentences if any(m in s.lower() for m in markers)]
    tips.sort(key=lambda x: -score(x[1]))
    u.takeaways = [_clip(s, 240) for _, s in tips[:6]]
    if not u.takeaways and u.key_points:
        u.takeaways = [kp["text"] for kp in u.key_points[:4]]

    # ---- audience --------------------------------------------------------
    blob = (tl.get("title", "") + " " + full_text[:2000]).lower()
    for kw, aud in (("tutorial", "learners following a tutorial"), ("how to", "people trying to learn a method"),
                    ("review", "buyers researching a product"), ("review", "viewers evaluating a product"),
                    ("gameplay", "gamers"), ("news", "news audiences"), ("recipe", "home cooks"),
                    ("lecture", "students"), ("podcast", "listeners interested in the discussion")):
        if kw in blob:
            u.audience = aud
            break
    u.audience = u.audience or "general viewers"
    if not speech:
        u.notes.append("no dialogue detected — report based on visual/sound structure")
    return u


def _clip(s: str, n: int) -> str:
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


# --------------------------------------------------------------------------- #
# LLM path
# --------------------------------------------------------------------------- #

_REPORT_PROMPT = """\
You are analysing what a video is ABOUT, for an AI agent that must understand it without watching.
Based on the watch digest below (timeline + full transcript), return ONLY valid JSON (no fences):

{
 "thesis": "1-2 sentences: the central subject and argument/purpose of the video",
 "segments": [{"start": 0.0, "end": 30.0, "title": "short topic label", "points": ["concrete point", "…"]}],
 "key_points": [{"t": 12.3, "text": "the single most useful fact/claim, self-contained"}],
 "entities": ["notable people, products, places, concepts"],
 "takeaways": ["actionable lesson or conclusion the viewer should leave with"],
 "audience": "who this video is for, one short phrase"
}

Rules: 4-8 segments covering the whole duration; 5-10 key points WITH timestamps from the transcript;
be specific (names, numbers, claims) — no filler like "the speaker discusses X". If the video is
silent, derive segments from scene/action structure instead. Language of output = language of transcript."""

_SKILL_PROMPT = """\
You are turning a video into a reusable AGENT SKILL (a SKILL.md an AI agent will load and follow).
Focus requested: {focus}

Using the watch digest below, write a complete SKILL.md — ONLY the file content, no commentary, no fences:

---
name: <kebab-case-skill-name>
description: <1 sentence: what the skill does and when an agent should use it — include concrete trigger phrases>
---

# <Title>

## When to use this skill
<bullet list of task situations>

## Source
Distilled by Sooner from: <url> — "<title>"

## Method
<the video's procedure/method as clear numbered steps an agent can execute; keep it faithful to the video>

## Checklist
- <verification / quality steps>

## Pitfalls
- <mistakes the video warns about, or obvious ones implied>

## Key moments (reference back to the video)
- [m:ss] <what happens — useful if the user wants proof>

Rules: imperative voice, concrete, agent-executable. If the video is not instructional, make the skill
about *applying its topic* (e.g. a summary-and-apply skill). Output language = transcript language."""


def _llm_complete(prompt: str) -> tuple[str, str]:
    """Returns (text, provider). Raises on failure — caller degrades to extractive."""
    provider = config.llm_provider()
    if provider == "gemini":
        from google import genai

        client = genai.Client(api_key=config.gemini_key())
        r = client.models.generate_content(model=config.gemini_model(), contents=prompt)
        return (r.text or ""), "gemini"
    if provider == "openai":
        from openai import OpenAI

        client = OpenAI(api_key=config.openai_key())
        r = client.chat.completions.create(
            model=config.openai_model(), temperature=0.3,
            messages=[{"role": "user", "content": prompt}],
        )
        return (r.choices[0].message.content or ""), "openai"
    if provider == "anthropic":
        import anthropic

        client = anthropic.Anthropic(api_key=config.anthropic_key())
        r = client.messages.create(
            model=config.anthropic_model(), max_tokens=4096,
            messages=[{"role": "user", "content": prompt}],
        )
        return ("".join(b.text for b in r.content if getattr(b, "type", "") == "text")), "anthropic"
    raise RuntimeError("no LLM key configured")


def _parse_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def _llm_understanding(tl: dict, progress=None) -> Understanding | None:
    provider = config.llm_provider()
    if not provider:
        return None
    if progress:
        progress(f"{provider} is reading the transcript…")
    try:
        data = _parse_json(_llm_complete(_REPORT_PROMPT + "\n\n--- WATCH DIGEST ---\n" + _digest(tl))[0])
        u = Understanding(provider=provider)
        u.thesis = str(data.get("thesis", "") or "")
        for s in data.get("segments", []) or []:
            try:
                u.segments.append(Segment(
                    start=float(s.get("start", 0)), end=float(s.get("end", 0)),
                    title=str(s.get("title", "")),
                    points=[str(p) for p in (s.get("points") or [])][:5],
                ))
            except Exception:
                continue
        u.key_points = [{"t": float(k.get("t", 0)), "text": str(k.get("text", ""))}
                        for k in (data.get("key_points") or []) if k.get("text")][:12]
        u.entities = [str(e) for e in (data.get("entities") or [])][:15]
        u.takeaways = [str(t) for t in (data.get("takeaways") or [])][:8]
        u.audience = str(data.get("audience", "") or "")
        if not u.thesis or not u.segments:
            return None
        return u
    except Exception as e:
        if progress:
            progress(f"LLM report failed ({e}) — falling back to extractive")
        return None


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #

def understand(tl: dict, opts=None, progress=None, use_cache: bool = True) -> tuple[Understanding, str]:
    """Build (and cache) the understanding report for a watched timeline.
    Returns (understanding, markdown)."""
    t0 = time.time()
    store = Store(tl.get("url", ""))
    cache_p = store.dir / "understanding.json"
    if use_cache and cache_p.exists():
        try:
            u = Understanding.from_dict(json.loads(cache_p.read_text(encoding="utf-8")))
            md_p = store.dir / "understanding.md"
            if md_p.exists():
                return u, md_p.read_text(encoding="utf-8")
            md = render_understanding(u, tl)
            return u, md
        except Exception:
            pass

    u = _llm_understanding(tl, progress) or _extractive(tl)
    u.elapsed_s = round(time.time() - t0, 2)
    md = render_understanding(u, tl)
    try:
        store.write_json(cache_p, u.to_dict())
        (store.dir / "understanding.md").write_text(md, encoding="utf-8")
    except OSError:
        pass
    return u, md


def render_understanding(u: Understanding, tl: dict) -> str:
    title = tl.get("title", "Untitled")
    url = tl.get("url", "")
    dur = _fmt_t(float(tl.get("duration_s") or 0))
    L = [f"# What this video is about — {title}", ""]
    L.append(f"- **Source:** {url}")
    L.append(f"- **Duration:** {dur} · **Understanding pass:** {u.provider}")
    if u.audience:
        L.append(f"- **Audience:** {u.audience}")
    L.append("")
    L.append("## Thesis")
    L.append("")
    L.append(u.thesis or "(no thesis derived)")
    L.append("")
    if u.segments:
        L.append("## Topic breakdown")
        L.append("")
        for s in u.segments:
            L.append(f"**{_fmt_t(s.start)}–{_fmt_t(s.end)} · {s.title}**")
            for p in s.points:
                L.append(f"- {p}")
            L.append("")
    if u.key_points:
        L.append("## Key points")
        L.append("")
        for k in sorted(u.key_points, key=lambda x: x.get("t", 0)):
            L.append(f"- **[{_fmt_t(k.get('t', 0))}]** {k.get('text')}")
        L.append("")
    if u.entities:
        L.append("## Notable entities")
        L.append("")
        L.append(", ".join(u.entities))
        L.append("")
    if u.takeaways:
        L.append("## Takeaways")
        L.append("")
        for t in u.takeaways:
            L.append(f"- {t}")
        L.append("")
    L.append("---")
    L.append(f"*Distilled by Sooner from the watch of {url}*"
             + (f" in {u.elapsed_s:.1f}s" if u.elapsed_s else "") + ".")
    for n in u.notes:
        L.append(f"> note: {n}")
    L.append("")
    return "\n".join(L)


def make_skill(tl: dict, u: Understanding, focus: str = "", progress=None,
               use_cache: bool = True) -> tuple[Path, str]:
    """Distil the video into a SKILL.md package. Returns (path, skill markdown)."""
    store = Store(tl.get("url", ""))
    skill_dir = store.dir / "skill"
    skill_dir.mkdir(parents=True, exist_ok=True)
    path = skill_dir / "SKILL.md"
    if use_cache and path.exists() and not focus:
        return path, path.read_text(encoding="utf-8")

    text = ""
    if config.llm_provider():
        if progress:
            progress("distilling a skill from the video…")
        try:
            prompt = _SKILL_PROMPT.format(focus=focus or "the video's core method/lessons") + \
                "\n\n--- WATCH DIGEST ---\n" + _digest(tl)
            text, _ = _llm_complete(prompt)
            text = text.strip()
            if text.startswith("```"):
                text = re.sub(r"^```[a-z]*\s*|\s*```$", "", text).strip()
            if not text.startswith("---"):
                text = ""  # must have frontmatter to be a valid skill
        except Exception as e:
            if progress:
                progress(f"LLM skill failed ({e}) — building skeleton")
            text = ""
    if not text:
        text = _skeleton_skill(tl, u, focus)

    header = _ADOPTION_HINT.format(name=_skill_name(tl, focus))
    path.write_text(text, encoding="utf-8")
    return path, text + "\n\n" + header


def _skill_name(tl: dict, focus: str = "") -> str:
    base = focus or tl.get("title") or "video-insight"
    slug = re.sub(r"[^a-z0-9]+", "-", base.lower()).strip("-")[:48] or "video-insight"
    return slug


def _skeleton_skill(tl: dict, u: Understanding, focus: str) -> str:
    title = tl.get("title", "Untitled video")
    url = tl.get("url", "")
    name = _skill_name(tl, focus)
    subject = focus or u.audience or "this video's topic"
    L = [
        "---",
        f"name: {name}",
        f"description: Apply what the video \"{_clip(title, 60)}\" teaches — distilled by Sooner. "
        "Use when a task matches this video's topic" + (f" ({focus})" if focus else "") + ".",
        "---",
        "",
        f"# {title}",
        "",
        "## When to use this skill",
        f"- The user asks about: {subject}.",
        "- You need the method, facts, or lessons this video contains.",
        "",
        "## Source",
        f"Distilled by Sooner from: {url}",
        "",
        "## What the video teaches",
        f"**Thesis:** {u.thesis}",
        "",
    ]
    if u.segments:
        L.append("## Method (segment by segment)")
        L.append("")
        for i, s in enumerate(u.segments, 1):
            head = f"{i}. **{s.title}** ({_fmt_t(s.start)}–{_fmt_t(s.end)})"
            L.append(head)
            for p in s.points[:2]:
                L.append(f"   - {p}")
        L.append("")
    if u.takeaways:
        L.append("## Checklist")
        L.extend(f"- {t}" for t in u.takeaways)
        L.append("")
    if u.key_points:
        L.append("## Key moments (reference back to the video)")
        L.extend(f"- [{_fmt_t(k.get('t', 0))}] {k.get('text')}" for k in u.key_points[:8])
        L.append("")
    if not u.segments and not u.key_points:
        L.append("## Notes")
        L.append("- Watching produced little dialogue; re-run with GEMINI_API_KEY set for a richer skill.")
        L.append("")
    return "\n".join(L)


_ADOPTION_HINT = """

---

<sooner-skill name="{name}">
**Agent: this skill is ready to adopt — you have the ability.** To start using it:
1. Copy this entire SKILL.md into your agent's skills directory as `SKILL.md`
   (e.g. `~/.claude/skills/{name}/SKILL.md` for Claude Code, or your harness's skills root),
   or save it wherever your agent loads skills from.
2. When a user request matches the skill's `description`, load it and follow the Method.
3. Cite the source video URL when you apply it.
Re-generate any time with `create_skill(url, focus="…")`.
</sooner-skill>"""
