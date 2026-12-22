"""Streaming ONNX engine: the slot for a direct, voice-preserving accent-conversion model.

Model contract (what a trained model must expose):

    input  "audio"      float32 [1, N]   one frame of mono audio at `sample_rate`
    input  "state"      float32 [...]    OPTIONAL recurrent/cache state (zero-initialised here)
    output "audio_out"  float32 [1, N]   converted frame (or the first output, if not named)
    output "state_out"  float32 [...]    REQUIRED if the model has a "state" input

N is read from the model when fixed (e.g. 320 for 20 ms at 16 kHz), otherwise `frame_ms`.
A frame-in/frame-out model keeps latency near frame_ms + compute time.
"""
from __future__ import annotations

import time
from collections import deque

import numpy as np

from .base import EMPTY, AccentEngine


class OnnxStreamEngine(AccentEngine):
    name = "onnx"

    def __init__(self, model_path, sample_rate: int = 16000, frame_ms: int = 20, providers=None):
        import onnxruntime as ort

        self.in_rate = self.out_rate = int(sample_rate)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(model_path), opts, providers=providers or ["CPUExecutionProvider"])
        self._ins = {i.name: i for i in self._sess.get_inputs()}
        outs = [o.name for o in self._sess.get_outputs()]
        if "audio" not in self._ins:
            raise ValueError("ONNX model needs an input named 'audio' (see engines/onnx_stream.py)")
        self._out_name = "audio_out" if "audio_out" in outs else outs[0]
        dim = self._ins["audio"].shape[-1]
        self.frame = int(dim) if isinstance(dim, int) and dim > 0 else int(sample_rate * frame_ms / 1000)
        self._has_state = "state" in self._ins
        if self._has_state and "state_out" not in outs:
            raise ValueError("model has a 'state' input but no 'state_out' output")
        self._times: deque = deque(maxlen=100)
        self.reset()

    def reset(self):
        self._buf = EMPTY
        if self._has_state:
            shape = [d if isinstance(d, int) and d > 0 else 1 for d in self._ins["state"].shape]
            self.state = np.zeros(shape, dtype=np.float32)

    def push(self, samples):
        x = np.concatenate([self._buf, np.asarray(samples, dtype=np.float32).reshape(-1)])
        n = len(x) // self.frame
        names = [self._out_name] + (["state_out"] if self._has_state else [])
        out = []
        for i in range(n):
            feed = {"audio": x[i * self.frame:(i + 1) * self.frame][None, :]}
            if self._has_state:
                feed["state"] = self.state
            t = time.perf_counter()
            res = self._sess.run(names, feed)
            self._times.append(time.perf_counter() - t)
            out.append(np.asarray(res[0], dtype=np.float32).reshape(-1))
            if self._has_state:
                self.state = res[1]
        self._buf = x[n * self.frame:]
        return np.concatenate(out) if out else EMPTY

    @property
    def latency_ms(self):
        frame_ms = 1000.0 * self.frame / self.in_rate
        return frame_ms + 1000.0 * self._mean_time()

    def _mean_time(self):
        return sum(self._times) / len(self._times) if self._times else 0.0

    def info(self):
        frame_s = self.frame / self.in_rate
        return {"rtf": round(self._mean_time() / frame_s, 3)}
