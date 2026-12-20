"""Runtime configuration for Sooner — everything is env-driven, no config files needed."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@lru_cache(maxsize=1)
def ffmpeg_exe() -> str:
    """Path to a working ffmpeg binary.

    Priority: $SOONER_FFMPEG > ffmpeg on PATH > the static binary bundled with imageio-ffmpeg.
    """
    custom = _env("SOONER_FFMPEG")
    if custom:
        return custom
    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path
    import imageio_ffmpeg  # bundled static build — no system install required

    return imageio_ffmpeg.get_ffmpeg_exe()


def cache_dir() -> Path:
    root = Path(_env("SOONER_CACHE") or (Path.home() / ".cache" / "sooner"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def models_dir() -> Path:
    d = cache_dir() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass
class Options:
    """Knobs for one watch run."""

    # --- ingest ---
    quality: int = 720                 # max height of the downloaded stream
    use_cache: bool = True
    keep_video: bool = True            # keep the downloaded file for re-watches

    # --- vision lane ---
    analyze_width: int = 480           # frames are downscaled to this width for analysis
    sample_fps: float = 12.0           # analysis sampling rate (scene + motion)
    max_keyframes: int = 24

    # --- audio lane ---
    whisper_model: str = field(default_factory=lambda: _env("SOONER_WHISPER", "base"))
    whisper_enabled: bool = _env("SOONER_NO_WHISPER", "").lower() not in ("1", "true", "yes")
    vad_filter: bool = True            # skip silence -> much faster + fewer hallucinations

    # --- semantic enrichment (optional; requires an API key) ---
    detail: str = "full"               # "full" | "brief"

    @classmethod
    def from_detail(cls, detail: str = "full", **kw) -> Options:
        kw.setdefault("detail", detail if detail in ("full", "brief") else "full")
        return cls(**kw)


def gemini_key() -> str:
    return _env("GEMINI_API_KEY") or _env("GOOGLE_API_KEY")


def openai_key() -> str:
    return _env("OPENAI_API_KEY")


def anthropic_key() -> str:
    return _env("ANTHROPIC_API_KEY")


def llm_provider() -> str | None:
    """Which semantic enrichment provider is configured, if any."""
    if gemini_key():
        return "gemini"
    if openai_key():
        return "openai"
    if anthropic_key():
        return "anthropic"
    return None


def gemini_model() -> str:
    return _env("SOONER_GEMINI_MODEL", "gemini-2.5-flash")


def openai_model() -> str:
    return _env("SOONER_OPENAI_MODEL", "gpt-4o-mini")


def anthropic_model() -> str:
    return _env("SOONER_ANTHROPIC_MODEL", "claude-sonnet-4-5")
