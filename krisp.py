"""Engine backed by Krisp's Accent Conversion SDK (licensed; you must obtain it from Krisp).

What you need from Krisp (https://krisp.ai/developers/, "Get access"):
  * the Python SDK (provides the `krisp_audio` module), installed into this environment
  * an accent-conversion model file (`.kef`)
  * whatever licence terms Krisp gives you; none of this ships with AccentBridge

This adapter follows the Python example Krisp published in its accent-conversion SDK post
(globalInit -> ModelInfo -> ArSessionConfig -> ArFloat.create -> process(frame)). That
example leaves some values unspecified, so the details below are INFERRED and have only been
tested against a stand-in module, never the real SDK:
  * rate/duration settings are looked up by number among the SDK's enum members
    (e.g. a member whose name contains 16000), and the error lists what exists if none match
  * `process(frame)` is assumed to take a float32 numpy frame and return the converted frame
If the real SDK differs, the only places to change are `_make_session` and `_process_frame`.
"""
from __future__ import annotations

import os
import re
import threading

import numpy as np

from .base import EMPTY, AccentEngine

_MISSING = (
    "The Krisp SDK ('krisp_audio' module) is not installed. Krisp provides it after you request "
    "access at https://krisp.ai/developers/ - install the Python package they give you into this "
    "environment, then try again."
)

_LOCK = threading.Lock()
_REFS = 0  # globalInit/globalDestroy are process-wide, so count engines using the SDK


def _load():
    try:
        import krisp_audio
    except ImportError:
        raise RuntimeError(_MISSING) from None
    return krisp_audio


def _member(enum_cls, number: int):
    """Find the enum member whose name carries `number` (Sr16000 -> 16000, Fd20ms -> 20)."""
    members = getattr(enum_cls, "__members__", None)
    if members is None:
        members = {n: getattr(enum_cls, n) for n in dir(enum_cls) if not n.startswith("_")}
    for name, value in members.items():
        digits = re.findall(r"\d+", name)
        if digits and int(digits[0]) == number:
            return value
    raise ValueError(f"{getattr(enum_cls, '__name__', enum_cls)} has no member for {number}; "
                     f"available: {', '.join(members)}")


class KrispAccentEngine(AccentEngine):
    name = "krisp"
    in_rate = 16000  # Krisp states the model runs internally at 16 kHz
    ALGORITHMIC_MS = 220  # latency Krisp publishes for its accent-conversion model

    def __init__(self, model_path, frame_ms: int = 20, output_rate: int = 16000):
        global _REFS
        if not os.path.isfile(str(model_path)):
            raise FileNotFoundError(f"Krisp model file not found: {model_path}")
        self._ka = _load()
        self.model_path = str(model_path)
        self.frame_ms = int(frame_ms)
        self.frame = self.in_rate * self.frame_ms // 1000
        self.out_rate = int(output_rate)
        self._session = None
        with _LOCK:
            if _REFS == 0:
                self._ka.globalInit("", lambda *args: None, self._ka.LogLevel.Off)
            _REFS += 1
        try:
            self._make_session()
        except Exception:
            self._release()
            raise
        self._buf = EMPTY

    def _make_session(self):
        ka = self._ka
        info = ka.ModelInfo()
        info.path = self.model_path
        cfg = ka.ArSessionConfig()
        cfg.inputSampleRate = _member(ka.SamplingRate, self.in_rate)
        cfg.inputFrameDuration = _member(ka.FrameDuration, self.frame_ms)
        cfg.outputSampleRate = _member(ka.SamplingRate, self.out_rate)
        cfg.modelInfo = info
        self._session = ka.ArFloat.create(cfg)

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        return np.asarray(self._session.process(frame), dtype=np.float32).reshape(-1)

    def push(self, samples):
        x = np.concatenate([self._buf, np.asarray(samples, dtype=np.float32).reshape(-1)])
        n = len(x) // self.frame
        out = [self._process_frame(x[i * self.frame:(i + 1) * self.frame]) for i in range(n)]
        self._buf = x[n * self.frame:]
        return np.concatenate(out) if out else EMPTY

    def reset(self):
        self._buf = EMPTY
        if self._session is not None:  # a fresh session clears the model's internal state
            self._session = None
            self._make_session()

    def close(self):
        self._release()

    def _release(self):
        global _REFS
        self._session = None
        with _LOCK:
            if getattr(self, "_ka", None) is not None and _REFS > 0:
                _REFS -= 1
                if _REFS == 0:
                    self._ka.globalDestroy()
            self._ka = None

    @property
    def latency_ms(self):
        return self.ALGORITHMIC_MS + self.frame_ms

    def info(self):
        return {"model": os.path.basename(self.model_path)}
