"""Cascade engine: speech -> text -> speech in a target accent.

Honest trade-offs: accent-robust (it works from the words, not the sounds), but the output
is a synthetic voice rather than yours, and each phrase is spoken after you finish it, so
expect roughly 1-2 seconds of delay on a laptop CPU. A direct streaming model (see
onnx_stream.py) is the route to voice-preserving, low-latency conversion.
"""
from __future__ import annotations

import queue
import threading
import time
from collections import deque

import numpy as np

from ..vad import UtteranceSegmenter
from .base import EMPTY, AccentEngine


class CascadeEngine(AccentEngine):
    name = "cascade"
    in_rate = 16000

    def __init__(self, asr, tts, segmenter: UtteranceSegmenter | None = None, pause_ms: int = 350):
        self.asr = asr
        self.tts = tts
        self.out_rate = int(tts.sample_rate)
        self.pause_ms = pause_ms
        self._seg = segmenter or UtteranceSegmenter(sample_rate=self.in_rate, pause_ms=pause_ms)
        self._jobs: queue.Queue = queue.Queue()
        self._results: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._gen = 0
        self._infer_ms: deque = deque(maxlen=8)
        self._last: dict = {}
        self._thread = threading.Thread(target=self._work, name="cascade-infer", daemon=True)
        self._thread.start()

    # -- streaming API -------------------------------------------------------------
    def push(self, samples):
        for utt in self._seg.push(samples):
            self._jobs.put((self._gen, time.monotonic(), utt))
        return self._drain()

    def flush(self):
        for utt in self._seg.flush():
            self._jobs.put((self._gen, time.monotonic(), utt))
        self._jobs.join()
        return self._drain()

    def reset(self):
        self._gen += 1
        self._seg.reset()
        self._drain()

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2)

    @property
    def latency_ms(self):
        """Delay between you finishing a phrase and the converted phrase starting."""
        avg = sum(self._infer_ms) / len(self._infer_ms) if self._infer_ms else 0.0
        return self.pause_ms + avg

    def info(self):
        return dict(self._last)

    # -- internals -----------------------------------------------------------------
    def _drain(self):
        out = []
        while True:
            try:
                gen, audio = self._results.get_nowait()
            except queue.Empty:
                break
            if gen == self._gen:
                out.append(audio)
        return np.concatenate(out) if out else EMPTY

    def _work(self):
        while not self._stop.is_set():
            try:
                gen, t0, utt = self._jobs.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                if gen != self._gen:
                    continue
                text = self.asr.transcribe(utt)
                t1 = time.monotonic()
                if not text.strip():
                    continue
                audio = np.asarray(self.tts.synthesize(text), dtype=np.float32).reshape(-1)
                t2 = time.monotonic()
                self._infer_ms.append((t2 - t0) * 1000.0)
                self._last = {"text": text, "asr_ms": round((t1 - t0) * 1000), "tts_ms": round((t2 - t1) * 1000)}
                self._results.put((gen, audio))
            except Exception as exc:  # keep the stream alive; surface the error in info()
                self._last = {"error": repr(exc)}
            finally:
                self._jobs.task_done()


def build_default_cascade(asr_model: str = "base.en", voice: str = "us-neutral",
                          voice_path: str | None = None, pause_ms: int = 350,
                          device: str = "auto", compute_type: str = "int8") -> CascadeEngine:
    from ..models import voice_file
    from .backends import FasterWhisperASR, PiperTTS

    path = voice_path or str(voice_file(voice))
    try:
        open(path, "rb").close()
    except OSError:
        raise FileNotFoundError(
            f"Voice model not found at {path}. Run:  accentbridge download-models --voice {voice}"
        ) from None
    asr = FasterWhisperASR(asr_model, device=device, compute_type=compute_type)
    tts = PiperTTS(path)
    return CascadeEngine(asr, tts, pause_ms=pause_ms)
