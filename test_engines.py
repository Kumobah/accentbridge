import threading

import numpy as np
import pytest
from helpers import MockASR, MockTTS, silence, speechlike

from accentbridge.engines import create_engine
from accentbridge.engines.cascade import CascadeEngine

SR = 16000


def two_phrases():
    return np.concatenate([silence(0.5), speechlike(1.0), silence(0.8, seed=2),
                           speechlike(0.7), silence(0.8, seed=3)])


def test_cascade_speaks_each_phrase():
    asr, tts = MockASR(["first phrase", "second phrase"]), MockTTS(0.3)
    eng = CascadeEngine(asr, tts)
    try:
        x = two_phrases()
        parts = [eng.push(x[i:i + 320]) for i in range(0, len(x), 320)] + [eng.flush()]
        out = np.concatenate([p for p in parts if len(p)])
        assert tts.said == ["first phrase", "second phrase"]
        assert len(out) == 2 * int(0.3 * 22050)
        assert eng.out_rate == 22050
        assert eng.latency_ms >= 350
        assert eng.info()["text"] == "second phrase"
    finally:
        eng.close()


def test_cascade_skips_empty_transcripts():
    eng = CascadeEngine(MockASR(["", "kept"]), MockTTS(0.2))
    try:
        eng.push(two_phrases())
        out = eng.flush()
        assert len(out) == int(0.2 * 22050)
    finally:
        eng.close()


def test_cascade_reset_discards_in_flight_work():
    gate = threading.Event()
    asr, tts = MockASR(gate=gate), MockTTS()
    eng = CascadeEngine(asr, tts)
    try:
        eng.push(np.concatenate([silence(0.5), speechlike(1.0), silence(0.8, seed=2)]))
        eng.reset()          # user flipped conversion off while a phrase was being processed
        gate.set()
        assert len(eng.flush()) == 0
        assert tts.said == []
    finally:
        eng.close()


def test_cascade_survives_backend_errors():
    class Boom:
        def transcribe(self, a):
            raise RuntimeError("model exploded")

    eng = CascadeEngine(Boom(), MockTTS())
    try:
        eng.push(two_phrases())
        assert len(eng.flush()) == 0
        assert "model exploded" in eng.info()["error"]
    finally:
        eng.close()


def _make_model(path, frame=320):
    import onnx
    from onnx import TensorProto, helper

    vi = helper.make_tensor_value_info
    graph = helper.make_graph(
        [helper.make_node("Mul", ["audio", "half"], ["audio_out"]),
         helper.make_node("Add", ["state", "one"], ["state_out"])],
        "g",
        [vi("audio", TensorProto.FLOAT, [1, frame]), vi("state", TensorProto.FLOAT, [1, 1])],
        [vi("audio_out", TensorProto.FLOAT, [1, frame]), vi("state_out", TensorProto.FLOAT, [1, 1])],
        initializer=[helper.make_tensor("half", TensorProto.FLOAT, [1], [0.5]),
                     helper.make_tensor("one", TensorProto.FLOAT, [1, 1], [1.0])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))


def test_onnx_engine_frames_and_state(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    p = tmp_path / "m.onnx"
    _make_model(p)
    eng = create_engine("onnx", model_path=str(p))
    x = np.linspace(-1, 1, 1000).astype(np.float32)
    y = eng.push(x)
    assert len(y) == 960 and float(eng.state[0, 0]) == 3
    assert np.allclose(y, x[:960] * 0.5, atol=1e-6)
    y2 = eng.push(x[:280])           # 40 buffered + 280 = one more frame
    assert len(y2) == 320 and float(eng.state[0, 0]) == 4
    eng.reset()
    assert float(eng.state[0, 0]) == 0
    assert eng.latency_ms >= 20
    assert "rtf" in eng.info()


def test_onnx_engine_rejects_wrong_contract(tmp_path):
    pytest.importorskip("onnxruntime")
    import onnx
    from onnx import TensorProto, helper

    vi = helper.make_tensor_value_info
    g = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "g",
                          [vi("x", TensorProto.FLOAT, [1, 320])], [vi("y", TensorProto.FLOAT, [1, 320])])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    p = tmp_path / "bad.onnx"
    onnx.save(m, str(p))
    with pytest.raises(ValueError, match="audio"):
        create_engine("onnx", model_path=str(p))


def test_create_engine_validates():
    with pytest.raises(ValueError):
        create_engine("nope")
    with pytest.raises(ValueError, match="unsupported"):
        create_engine("passthrough", evil=1)
    with pytest.raises(ValueError, match="model_path"):
        create_engine("onnx")
    assert create_engine("passthrough", sample_rate=44100).in_rate == 44100
