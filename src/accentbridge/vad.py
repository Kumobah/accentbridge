"""Voice-activity detection and utterance segmentation (no ML dependencies)."""
from __future__ import annotations

from collections import deque
from typing import List

import numpy as np


class EnergyVAD:
    """Frame energy VAD with an adaptive noise floor (10th percentile of the last ~3 s)."""

    def __init__(self, min_db: float = -48.0, margin_db: float = 10.0, window_frames: int = 150):
        self.min_db = min_db
        self.margin_db = margin_db
        self._hist: deque = deque(maxlen=window_frames)

    def reset(self) -> None:
        self._hist.clear()

    def is_speech(self, frame: np.ndarray) -> bool:
        rms = float(np.sqrt(np.mean(np.square(frame), dtype=np.float64)))
        db = 20.0 * float(np.log10(rms + 1e-10))
        self._hist.append(db)
        floor = float(np.percentile(self._hist, 10)) if len(self._hist) >= 10 else -70.0
        return db > max(self.min_db, floor + self.margin_db)


class UtteranceSegmenter:
    """Cuts a continuous stream into utterances: speech plus a short pre-roll.

    An utterance ends after `pause_ms` of silence, or when it reaches `max_utt_s`.
    Bursts shorter than `min_speech_ms` (clicks, keyboard) are discarded.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_ms: int = 20,
        pause_ms: int = 350,
        preroll_ms: int = 200,
        min_speech_ms: int = 160,
        max_utt_s: float = 8.0,
        vad: EnergyVAD | None = None,
    ):
        self.sr = int(sample_rate)
        self.frame = int(self.sr * frame_ms / 1000)
        self.pause_frames = max(1, pause_ms // frame_ms)
        self.preroll_frames = max(0, preroll_ms // frame_ms)
        self.min_speech_frames = max(1, min_speech_ms // frame_ms)
        self.max_frames = int(max_utt_s * 1000 // frame_ms)
        self.vad = vad or EnergyVAD()
        self.reset()

    def reset(self) -> None:
        self.vad.reset()
        self._carry = np.zeros(0, dtype=np.float32)
        self._preroll: deque = deque(maxlen=self.preroll_frames or 1)
        self._buf: List[np.ndarray] = []
        self._in_utt = False
        self._silence = 0
        self._speech = 0

    def _finish(self, out: List[np.ndarray]) -> None:
        if self._speech >= self.min_speech_frames and self._buf:
            out.append(np.concatenate(self._buf))
        self._buf = []
        self._in_utt = False
        self._silence = 0
        self._speech = 0
        self._preroll.clear()

    def push(self, samples) -> List[np.ndarray]:
        x = np.concatenate([self._carry, np.asarray(samples, dtype=np.float32).reshape(-1)])
        out: List[np.ndarray] = []
        n = len(x) // self.frame
        for i in range(n):
            f = x[i * self.frame:(i + 1) * self.frame]
            speech = self.vad.is_speech(f)
            if not self._in_utt:
                if self.preroll_frames:
                    self._preroll.append(f)
                if speech:
                    self._in_utt = True
                    self._buf = list(self._preroll) if self.preroll_frames else [f]
                    self._preroll.clear()
                    self._silence = 0
                    self._speech = 1
            else:
                self._buf.append(f)
                if speech:
                    self._silence = 0
                    self._speech += 1
                else:
                    self._silence += 1
                if self._silence >= self.pause_frames or len(self._buf) >= self.max_frames:
                    self._finish(out)
        self._carry = x[n * self.frame:]
        return out

    def flush(self) -> List[np.ndarray]:
        out: List[np.ndarray] = []
        if self._in_utt:
            self._finish(out)
        self._carry = np.zeros(0, dtype=np.float32)
        return out
