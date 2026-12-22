from __future__ import annotations

import numpy as np

from .base import AccentEngine


class PassthroughEngine(AccentEngine):
    """Returns the audio unchanged. Useful for checking device routing."""

    name = "passthrough"

    def __init__(self, sample_rate: int = 48000):
        self.in_rate = self.out_rate = int(sample_rate)

    def push(self, samples):
        return np.asarray(samples, dtype=np.float32).reshape(-1)
