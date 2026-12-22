"""Model backends used by the cascade engine (imported lazily; heavy dependencies)."""
from __future__ import annotations

import numpy as np

from .base import EMPTY


class FasterWhisperASR:
    """Speech -> text. Whisper is trained on many accents, so it is a robust first stage."""

    def __init__(self, model: str = "base.en", device: str = "auto",
                 compute_type: str = "int8", language: str = "en"):
        from faster_whisper import WhisperModel

        self.language = language
        self._model = WhisperModel(model, device=device, compute_type=compute_type)

    def transcribe(self, audio16k: np.ndarray) -> str:
        segments, _ = self._model.transcribe(
            np.asarray(audio16k, dtype=np.float32),
            language=self.language,
            beam_size=1,
            temperature=0.0,
            condition_on_previous_text=False,
            without_timestamps=True,
            vad_filter=False,
        )
        parts = []
        for s in segments:
            # Whisper hallucinates short phrases on noise; drop segments it itself doubts.
            if s.no_speech_prob > 0.6 and s.avg_logprob < -0.8:
                continue
            text = s.text.strip()
            if text:
                parts.append(text)
        return " ".join(parts)


class PiperTTS:
    """Text -> speech in the target accent (a fixed neutral voice)."""

    def __init__(self, model_path):
        try:
            from piper_tts import PiperVoice
        except ImportError:  # older piper-tts releases
            from piper import PiperVoice

        self._voice = PiperVoice.load(str(model_path))
        self.sample_rate = int(self._voice.config.sample_rate)

    def synthesize(self, text: str) -> np.ndarray:
        parts = [np.asarray(c.audio_int16_array).reshape(-1) for c in self._voice.synthesize(text)]
        if not parts:
            return EMPTY
        return np.concatenate(parts).astype(np.float32) / 32768.0
