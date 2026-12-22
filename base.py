from __future__ import annotations

import abc

import numpy as np

EMPTY = np.zeros(0, dtype=np.float32)


class AccentEngine(abc.ABC):
    """A streaming mono audio transformer.

    The pipeline feeds `push()` with float32 samples at `in_rate` (any chunk size) and
    expects float32 samples at `out_rate` back. An engine may return nothing for a while
    (e.g. while it waits for the end of a phrase); output simply appears later.
    """

    name = "engine"
    in_rate = 16000
    out_rate = 16000

    @abc.abstractmethod
    def push(self, samples: np.ndarray) -> np.ndarray:
        ...

    def flush(self) -> np.ndarray:
        """Finish any pending work (blocking) and return the remaining audio."""
        return EMPTY

    def reset(self) -> None:
        """Drop buffered audio / recurrent state."""

    def close(self) -> None:
        """Release threads and models."""

    @property
    def latency_ms(self) -> float:
        """Typical added delay in milliseconds."""
        return 0.0

    def info(self) -> dict:
        return {}
