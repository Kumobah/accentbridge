"""Model locations and downloads for the built-in 'cascade' engine."""
from __future__ import annotations

import urllib.request
from pathlib import Path

from .config import home_dir

# Piper voices (id -> path inside the rhasspy/piper-voices repository, without extension).
VOICES = {
    "us-neutral": "en/en_US/lessac/medium/en_US-lessac-medium",
    "us-female": "en/en_US/amy/medium/en_US-amy-medium",
    "us-male": "en/en_US/ryan/medium/en_US-ryan-medium",
    "uk-male": "en/en_GB/alan/medium/en_GB-alan-medium",
    "uk-female": "en/en_GB/alba/medium/en_GB-alba-medium",
}
PIPER_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
ASR_MODELS = ("tiny.en", "base.en", "small.en")


def models_dir() -> Path:
    return home_dir() / "models"


def voice_file(voice: str) -> Path:
    if voice not in VOICES:
        raise ValueError(f"unknown voice {voice!r}; choose one of {', '.join(VOICES)}")
    return models_dir() / "voices" / (VOICES[voice].rsplit("/", 1)[1] + ".onnx")


def _fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {dest.name}: {done * 100 // total}%", end="", flush=True)
    tmp.replace(dest)
    print()


def download_voice(voice: str) -> Path:
    target = voice_file(voice)
    rel = VOICES[voice]
    if not target.exists():
        _fetch(PIPER_BASE + rel + ".onnx", target)
    cfg = target.with_name(target.name + ".json")
    if not cfg.exists():
        _fetch(PIPER_BASE + rel + ".onnx.json", cfg)
    return target


def download_asr(model: str) -> str:
    from faster_whisper.utils import download_model

    return download_model(model)
