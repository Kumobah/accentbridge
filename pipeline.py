"""Real-time pipeline: device input -> resample -> engine -> resample -> device output.

The audio callbacks only move blocks in and out of queues; all heavy work happens on one
worker thread so a slow model can never glitch the audio driver.
"""
from __future__ import annotations

import queue
import threading

from .dsp import RingBuffer, StreamResampler, peak_db


class Pipeline:
    def __init__(self, engine, backend, bypass: bool = False, max_backlog_s: float = 8.0):
        self.engine = engine
        self.backend = backend
        self._bypass = bool(bypass)
        self._inq: queue.Queue = queue.Queue(maxsize=256)
        self._out = RingBuffer(int(backend.out_rate * max_backlog_s))
        self._rs_in = StreamResampler(backend.in_rate, engine.in_rate)
        self._rs_out = StreamResampler(engine.out_rate, backend.out_rate)
        self._rs_bypass = StreamResampler(backend.in_rate, backend.out_rate)
        self._stop = threading.Event()
        self._thread = None
        self._running = False
        self._in_db = -90.0
        self._out_db = -90.0
        self.dropped_in = 0
        self.last_error = None

    # -- audio-thread callbacks (must be fast, never block) ------------------------
    def _on_input(self, block) -> None:
        try:
            self._inq.put_nowait(block)
        except queue.Full:
            self.dropped_in += 1

    def _get_output(self, n: int):
        y = self._out.read(n)
        self._out_db = max(peak_db(y), self._out_db - 1.5)
        return y

    # -- worker --------------------------------------------------------------------
    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                block = self._inq.get(timeout=0.05)
            except queue.Empty:
                continue
            self._in_db = max(peak_db(block), self._in_db - 1.5)
            try:
                if self._bypass:
                    y = self._rs_bypass.process(block)
                else:
                    y = self.engine.push(self._rs_in.process(block))
                    if y.size:
                        y = self._rs_out.process(y)
                if y.size:
                    self._out.write(y)
            except Exception as exc:  # keep running; report in stats()
                self.last_error = repr(exc)

    # -- control -------------------------------------------------------------------
    @property
    def bypass(self) -> bool:
        return self._bypass

    @bypass.setter
    def bypass(self, on: bool) -> None:
        on = bool(on)
        if on != self._bypass:
            self._bypass = on
            self.engine.reset()
            self._out.clear()

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="accentbridge-worker", daemon=True)
        self._thread.start()
        try:
            self.backend.start(self._on_input, self._get_output)
        except Exception:
            self._stop.set()
            raise
        self._running = True

    def stop(self) -> None:
        self._running = False
        try:
            self.backend.stop()
        finally:
            self._stop.set()
            if self._thread:
                self._thread.join(timeout=2)

    def stats(self) -> dict:
        buffered_ms = 1000.0 * len(self._out) / self.backend.out_rate
        block_ms = getattr(self.backend, "block_ms", 20)
        if self._bypass:
            engine_ms = self._rs_bypass.delay_ms
        else:
            engine_ms = self.engine.latency_ms + self._rs_in.delay_ms + self._rs_out.delay_ms
        return {
            "running": self._running,
            "bypass": self._bypass,
            "engine": self.engine.name,
            "in_db": round(self._in_db, 1),
            "out_db": round(self._out_db, 1),
            "latency_ms": round(engine_ms + buffered_ms + 2 * block_ms),
            "dropped_in_blocks": self.dropped_in,
            "dropped_out_ms": round(1000.0 * self._out.dropped / self.backend.out_rate),
            "engine_info": self.engine.info(),
            "error": self.last_error,
        }
