"""Krisp adapter tests against a STAND-IN krisp_audio module.

The stand-in mirrors the calls in Krisp's public Python example. These tests prove the
adapter's own logic (enum lookup, framing, reset, init/destroy bookkeeping, error messages);
they cannot prove compatibility with the real, licensed SDK.
"""
import enum
import sys
import types

import numpy as np
import pytest
from helpers import tone

from accentbridge.engines import create_engine
from accentbridge.engines import krisp as krisp_mod


def make_fake_sdk():
    m = types.ModuleType("krisp_audio")
    m.calls = []

    class SamplingRate(enum.Enum):
        Sr8000 = 8000
        Sr16000 = 16000
        Sr48000 = 48000

    class FrameDuration(enum.Enum):
        Fd10ms = 10
        Fd20ms = 20

    class LogLevel(enum.Enum):
        Off = 0

    class ModelInfo:
        path = ""

    class ArSessionConfig:
        pass

    class Session:
        def __init__(self, cfg):
            self.cfg = cfg
            self.frames = 0

        def process(self, frame):
            assert frame.dtype == np.float32 and frame.shape == (self.cfg.inputFrameDuration.value * 16,)
            self.frames += 1
            return frame * 0.5

    class ArFloat:
        @staticmethod
        def create(cfg):
            m.calls.append("create")
            return Session(cfg)

    m.SamplingRate, m.FrameDuration, m.LogLevel = SamplingRate, FrameDuration, LogLevel
    m.ModelInfo, m.ArSessionConfig, m.ArFloat = ModelInfo, ArSessionConfig, ArFloat
    m.globalInit = lambda wd, cb, lvl: m.calls.append("init")
    m.globalDestroy = lambda: m.calls.append("destroy")
    return m


@pytest.fixture
def sdk(monkeypatch, tmp_path):
    fake = make_fake_sdk()
    monkeypatch.setitem(sys.modules, "krisp_audio", fake)
    monkeypatch.setattr(krisp_mod, "_REFS", 0)
    model = tmp_path / "accent.kef"
    model.write_bytes(b"x")
    return fake, str(model)


def test_processes_whole_frames_and_buffers_remainder(sdk):
    fake, model = sdk
    eng = create_engine("krisp", model_path=model)
    x = tone(300, 0.5, 16000)
    y = eng.push(x[:700])                    # 700 = 2 frames of 320 + 60 left over
    assert len(y) == 640 and np.allclose(y, x[:640] * 0.5)
    y2 = eng.push(x[700:1000])               # 60 + 300 = 360 -> one more frame
    assert len(y2) == 320
    assert eng.in_rate == eng.out_rate == 16000
    assert eng.latency_ms == 240 and eng.info() == {"model": "accent.kef"}
    eng.close()


def test_session_config_uses_matching_enum_members(sdk):
    fake, model = sdk
    eng = create_engine("krisp", model_path=model, frame_ms=10, output_rate=48000)
    cfg = eng._session.cfg
    assert cfg.inputSampleRate.value == 16000 and cfg.outputSampleRate.value == 48000
    assert cfg.inputFrameDuration.value == 10 and cfg.modelInfo.path == model
    assert eng.out_rate == 48000 and eng.frame == 160
    eng.close()


def test_unsupported_setting_lists_available_members(sdk):
    _, model = sdk
    with pytest.raises(ValueError, match="Sr8000.*Sr16000.*Sr48000"):
        create_engine("krisp", model_path=model, output_rate=22050)


def test_reset_makes_fresh_session_and_drops_buffer(sdk):
    fake, model = sdk
    eng = create_engine("krisp", model_path=model)
    eng.push(tone(300, 0.1, 16000)[:500])
    first = eng._session
    eng.reset()
    assert eng._session is not first and len(eng._buf) == 0
    eng.close()


def test_global_init_and_destroy_are_reference_counted(sdk):
    fake, model = sdk
    a = create_engine("krisp", model_path=model)
    b = create_engine("krisp", model_path=model)
    assert fake.calls.count("init") == 1
    a.close()
    assert "destroy" not in fake.calls
    b.close()
    assert fake.calls.count("destroy") == 1
    b.close()                                   # closing twice must not double-destroy
    assert fake.calls.count("destroy") == 1


def test_failed_session_creation_releases_sdk(sdk):
    fake, model = sdk
    with pytest.raises(ValueError):
        create_engine("krisp", model_path=model, frame_ms=25)   # no 25 ms member
    assert fake.calls.count("init") == 1 and fake.calls.count("destroy") == 1


def test_missing_sdk_and_model_give_clear_errors(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "krisp_audio", None)       # import raises ImportError
    model = tmp_path / "m.kef"
    model.write_bytes(b"x")
    with pytest.raises(RuntimeError, match="krisp.ai/developers"):
        create_engine("krisp", model_path=str(model))
    with pytest.raises(FileNotFoundError):
        create_engine("krisp", model_path=str(tmp_path / "nope.kef"))
    with pytest.raises(ValueError, match="model_path"):
        create_engine("krisp")
