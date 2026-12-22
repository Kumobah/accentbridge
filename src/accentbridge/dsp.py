"""Small buffering / resampling helpers shared by the pipeline and engines."""
from __future__ import annotations

import threading

import numpy as np


class RingBuffer:
    """Thread-safe float32 mono FIFO. On overflow the oldest samples are dropped."""

    def __init__(self, capacity: int):
        self._cap = int(capacity)
        self._buf = np.zeros(self._cap, dtype=np.float32)
        self._r = 0
        self._n = 0
        self._lock = threading.Lock()
        self.dropped = 0  # samples discarded because the buffer was full

    def __len__(self) -> int:
        return self._n

    def clear(self) -> None:
        with self._lock:
            self._r = 0
            self._n = 0

    def write(self, x) -> None:
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return
        with self._lock:
            if x.size >= self._cap:
                self.dropped += self._n + x.size - self._cap
                x = x[-self._cap:]
                self._r = 0
                self._n = 0
            overflow = self._n + x.size - self._cap
            if overflow > 0:
                self._r = (self._r + overflow) % self._cap
                self._n -= overflow
                self.dropped += overflow
            w = (self._r + self._n) % self._cap
            first = min(x.size, self._cap - w)
            self._buf[w:w + first] = x[:first]
            if first < x.size:
                self._buf[: x.size - first] = x[first:]
            self._n += x.size

    def read(self, n: int) -> np.ndarray:
        """Return exactly n samples, zero-padded if fewer are available."""
        out = np.zeros(n, dtype=np.float32)
        with self._lock:
            k = min(n, self._n)
            if k:
                first = min(k, self._cap - self._r)
                out[:first] = self._buf[self._r:self._r + first]
                if first < k:
                    out[first:k] = self._buf[: k - first]
                self._r = (self._r + k) % self._cap
                self._n -= k
        return out


class StreamResampler:
    """Stateful mono resampler (libsoxr). A no-op when the rates match."""

    def __init__(self, in_rate: int, out_rate: int, quality: str = "HQ"):
        self.in_rate = int(in_rate)
        self.out_rate = int(out_rate)
        self.quality = quality
        self._noop = self.in_rate == self.out_rate
        self._rs = None
        self.reset()

    @property
    def delay_ms(self) -> float:
        """Approximate algorithmic delay (soxr HQ holds back about 20 ms; none when no-op)."""
        return 0.0 if self._noop else 20.0

    def reset(self) -> None:
        if not self._noop:
            import soxr

            self._rs = soxr.ResampleStream(
                self.in_rate, self.out_rate, 1, dtype="float32", quality=self.quality
            )

    def process(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if self._noop or x.size == 0:
            return x
        return np.asarray(self._rs.resample_chunk(x), dtype=np.float32).reshape(-1)


def peak_db(x) -> float:
    """Peak level of a block in dBFS (floor -90)."""
    if len(x) == 0:
        return -90.0
    p = float(np.max(np.abs(x)))
    return max(-90.0, 20.0 * float(np.log10(p + 1e-9)))
