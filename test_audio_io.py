"""SoundDeviceBackend against a fake `sounddevice` (no PortAudio or hardware needed)."""
import numpy as np

from accentbridge import audio_io

DEVICES = [
    {"name": "USB Mic", "hostapi": 0, "max_input_channels": 1, "max_output_channels": 0, "default_samplerate": 44100.0},
    {"name": "CABLE Input (VB-Audio Virtual Cable)", "hostapi": 0, "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 48000.0},
]


class FakeStream:
    instances = []

    def __init__(self, **kw):
        self.kw = kw
        self.started = self.closed = False
        FakeStream.instances.append(self)

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def close(self):
        self.closed = True


class FakeSD:
    class default:
        device = (0, 1)

    InputStream = OutputStream = FakeStream

    @staticmethod
    def query_hostapis():
        return [{"name": "Windows WASAPI"}]

    @staticmethod
    def query_devices(device=None, kind=None):
        if device is None:
            device = 0 if kind == "input" else 1
        return DEVICES if (device is None and kind is None) else (DEVICES[device] if kind else DEVICES)


def test_list_and_virtual_detection(monkeypatch):
    monkeypatch.setattr(audio_io, "_sd", lambda: FakeSD)
    devs = audio_io.list_devices()
    assert devs[0]["default_in"] and devs[1]["default_out"]
    assert audio_io.find_virtual_output(devs) == 1
    assert audio_io.resolve_device("cable input", "output", devs) == 1


def test_backend_stream_setup_and_callbacks(monkeypatch):
    FakeStream.instances.clear()
    monkeypatch.setattr(audio_io, "_sd", lambda: FakeSD)
    be = audio_io.SoundDeviceBackend(0, 1)
    assert (be.in_rate, be.out_rate, be.out_channels) == (44100, 48000, 2)

    got, fed = [], np.linspace(0, 1, 100).astype(np.float32)
    be.start(on_input=got.append, get_output=lambda n: fed[:n])
    out_s = next(s for s in FakeStream.instances if "channels" in s.kw and s.kw["channels"] == 2)
    in_s = next(s for s in FakeStream.instances if s.kw["channels"] == 1)
    assert in_s.started and out_s.started
    assert in_s.kw["blocksize"] == 882 and out_s.kw["blocksize"] == 960

    # input callback: takes channel 0 and copies it (PortAudio reuses its buffer)
    buf = np.ones((882, 1), dtype=np.float32)
    in_s.kw["callback"](buf, 882, None, None)
    buf[:] = 0
    assert got[0].shape == (882,) and got[0][0] == 1.0

    # output callback: mono is broadcast to both channels
    outdata = np.zeros((100, 2), dtype=np.float32)
    out_s.kw["callback"](outdata, 100, None, None)
    assert np.array_equal(outdata[:, 0], fed) and np.array_equal(outdata[:, 1], fed)

    be.stop()
    assert in_s.closed and out_s.closed
