"""Audio devices: listing, selection, and the sounddevice / fake backends."""
from __future__ import annotations

import threading
import time

import numpy as np

HOSTAPI_PREF = ["Windows WASAPI", "Core Audio", "ALSA", "JACK Audio Connection Kit",
                "PulseAudio", "MME", "Windows DirectSound", "Windows WDM-KS"]
VIRTUAL_HINTS = ("cable input", "blackhole", "vb-audio", "voicemeeter", "accentbridge",
                 "virtual", "loopback")


class AudioUnavailable(RuntimeError):
    pass


def _sd():
    try:
        import sounddevice as sd
    except OSError as exc:  # PortAudio shared library missing
        raise AudioUnavailable(
            "PortAudio was not found. On Debian/Ubuntu run: sudo apt install libportaudio2"
        ) from exc
    return sd


def list_devices() -> list:
    sd = _sd()
    apis = sd.query_hostapis()
    default_in, default_out = sd.default.device[0], sd.default.device[1]
    out = []
    for i, d in enumerate(sd.query_devices()):
        out.append({
            "index": i,
            "name": d["name"],
            "hostapi": apis[d["hostapi"]]["name"],
            "max_in": int(d["max_input_channels"]),
            "max_out": int(d["max_output_channels"]),
            "rate": int(d["default_samplerate"]),
            "default_in": i == default_in,
            "default_out": i == default_out,
        })
    return out


def _rank(d: dict) -> int:
    return HOSTAPI_PREF.index(d["hostapi"]) if d["hostapi"] in HOSTAPI_PREF else 99


def resolve_device(spec, kind: str, devices=None):
    """None/'default' -> system default; digits -> index; otherwise name substring."""
    if spec in (None, "", "default"):
        return None
    if isinstance(spec, int) or str(spec).strip().lstrip("-").isdigit():
        return int(spec)
    devices = devices if devices is not None else list_devices()
    key = "max_in" if kind == "input" else "max_out"
    needle = str(spec).lower()
    matches = [d for d in devices if d[key] > 0 and needle in d["name"].lower()]
    if not matches:
        raise ValueError(f"no {kind} device matching {spec!r}; run `accentbridge devices`")
    return sorted(matches, key=_rank)[0]["index"]


def find_virtual_output(devices):
    """Index of the most likely virtual-cable output device, or None."""
    cands = [d for d in devices if d["max_out"] > 0 and any(h in d["name"].lower() for h in VIRTUAL_HINTS)]
    return sorted(cands, key=_rank)[0]["index"] if cands else None


class SoundDeviceBackend:
    """Mic in, (virtual) mic out, via PortAudio. Two streams: devices have separate clocks."""

    def __init__(self, input_device=None, output_device=None, block_ms: int = 20):
        sd = _sd()
        self._sd = sd
        self.block_ms = block_ms
        self.input_device = input_device
        self.output_device = output_device
        in_info = sd.query_devices(input_device, "input")
        out_info = sd.query_devices(output_device, "output")
        self.in_rate = int(in_info["default_samplerate"])
        self.out_rate = int(out_info["default_samplerate"])
        self.out_channels = max(1, min(2, int(out_info["max_output_channels"])))
        self.in_name, self.out_name = in_info["name"], out_info["name"]
        self._in = self._out = None

    def start(self, on_input, get_output) -> None:
        sd = self._sd

        def in_cb(indata, frames, time_info, status):
            on_input(indata[:, 0].copy())

        def out_cb(outdata, frames, time_info, status):
            outdata[:] = get_output(frames)[:, None]

        self._out = sd.OutputStream(
            device=self.output_device, channels=self.out_channels, samplerate=self.out_rate,
            blocksize=int(self.out_rate * self.block_ms / 1000), dtype="float32",
            latency="low", callback=out_cb)
        self._in = sd.InputStream(
            device=self.input_device, channels=1, samplerate=self.in_rate,
            blocksize=int(self.in_rate * self.block_ms / 1000), dtype="float32",
            latency="low", callback=in_cb)
        self._out.start()
        self._in.start()

    def stop(self) -> None:
        for s in (self._in, self._out):
            if s is not None:
                try:
                    s.stop()
                    s.close()
                except Exception:
                    pass
        self._in = self._out = None


class FakeBackend:
    """In-memory audio device for tests and demos (no hardware needed).

    Tests drive it manually with feed()/pull(). With autorun=True a thread emulates a
    microphone (a 220 Hz tone burst for 1 s every 3 s) and consumes the output.
    """

    def __init__(self, in_rate: int = 48000, out_rate: int = 48000, block_ms: int = 20, autorun: bool = False):
        self.in_rate, self.out_rate, self.block_ms = in_rate, out_rate, block_ms
        self.in_name = self.out_name = "fake"
        self._autorun = autorun
        self._on_input = self._get_output = None
        self._stop = threading.Event()
        self._thread = None

    def start(self, on_input, get_output) -> None:
        self._on_input, self._get_output = on_input, get_output
        if self._autorun:
            self._thread = threading.Thread(target=self._clock, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)

    def feed(self, samples) -> None:
        n = int(self.in_rate * self.block_ms / 1000)
        samples = np.asarray(samples, dtype=np.float32)
        for i in range(0, len(samples) - n + 1, n):
            self._on_input(samples[i:i + n].copy())

    def pull(self, seconds: float) -> np.ndarray:
        n = int(self.out_rate * self.block_ms / 1000)
        blocks = [self._get_output(n) for _ in range(int(seconds * 1000 / self.block_ms))]
        return np.concatenate(blocks) if blocks else np.zeros(0, np.float32)

    def _clock(self) -> None:
        t, n = 0, int(self.in_rate * self.block_ms / 1000)
        while not self._stop.is_set():
            ph = (t + np.arange(n)) / self.in_rate
            on = (t / self.in_rate) % 3.0 < 1.0
            self._on_input((0.3 * np.sin(2 * np.pi * 220 * ph) * on).astype(np.float32))
            self._get_output(int(self.out_rate * self.block_ms / 1000))
            t += n
            time.sleep(self.block_ms / 1000)
