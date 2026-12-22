"""Synthetic audio for tests (no speech models or hardware needed)."""
import numpy as np


def speechlike(seconds, sr=16000, f0=140.0, amp=0.3):
    """Harmonic signal with syllable-rate amplitude modulation; loud enough to trip the VAD."""
    t = np.arange(int(seconds * sr)) / sr
    sig = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 8))
    env = 0.7 + 0.3 * np.sin(2 * np.pi * 4 * t)
    y = sig * env
    return (amp * y / np.max(np.abs(y))).astype(np.float32)


def silence(seconds, sr=16000, noise_db=-65.0, seed=1):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(int(seconds * sr)) * 10 ** (noise_db / 20)).astype(np.float32)


def tone(freq, seconds, sr, amp=0.5):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def dominant_freq(x, sr):
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return float(np.argmax(spec) * sr / len(x))


class MockASR:
    """Returns canned text; can be gated to simulate slow inference."""

    def __init__(self, texts=None, gate=None):
        self.calls = []
        self.texts = texts
        self.gate = gate

    def transcribe(self, audio):
        if self.gate is not None:
            self.gate.wait(5)
        self.calls.append(len(audio))
        if self.texts is None:
            return "hello"
        return self.texts[(len(self.calls) - 1) % len(self.texts)]


class MockTTS:
    sample_rate = 22050

    def __init__(self, seconds=0.3):
        self.seconds = seconds
        self.said = []

    def synthesize(self, text):
        self.said.append(text)
        return tone(330, self.seconds, self.sample_rate, amp=0.4)
