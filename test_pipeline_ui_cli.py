import http.client
import json
import threading
import time

import numpy as np
import soundfile as sf
from helpers import MockASR, MockTTS, dominant_freq, silence, speechlike, tone

from accentbridge import cli
from accentbridge.audio_io import FakeBackend, find_virtual_output, resolve_device
from accentbridge.control import Controller, make_server
from accentbridge.engines.cascade import CascadeEngine
from accentbridge.engines.passthrough import PassthroughEngine
from accentbridge.pipeline import Pipeline


def wait_idle(pipe, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end and not pipe._inq.empty():
        time.sleep(0.01)
    time.sleep(0.15)


def test_pipeline_passthrough_is_bit_exact():
    be = FakeBackend(48000, 48000)
    pipe = Pipeline(PassthroughEngine(48000), be)
    pipe.start()
    try:
        x = tone(440, 1.0, 48000)
        be.feed(x)
        wait_idle(pipe)
        y = be.pull(1.0)
        assert np.allclose(y, x[: len(y)], atol=1e-7)
        s = pipe.stats()
        assert s["running"] and s["in_db"] > -12 and s["engine"] == "passthrough"
    finally:
        pipe.stop()


def test_pipeline_bypass_resamples_between_devices():
    be = FakeBackend(44100, 48000)
    pipe = Pipeline(PassthroughEngine(44100), be, bypass=True)
    pipe.start()
    try:
        be.feed(tone(440, 1.0, 44100))
        wait_idle(pipe)
        y = be.pull(0.9)
        assert abs(dominant_freq(y[4000:40000], 48000) - 440) < 10
    finally:
        pipe.stop()


def test_pipeline_cascade_end_to_end_with_rate_conversion():
    be = FakeBackend(48000, 44100)
    eng = CascadeEngine(MockASR(), MockTTS(0.3))
    pipe = Pipeline(eng, be)
    pipe.start()
    try:
        x = np.concatenate([silence(0.5, 48000), speechlike(1.0, 48000), silence(1.0, 48000, seed=2)])
        be.feed(x)
        got, deadline = [], time.time() + 5
        while time.time() < deadline:
            got.append(be.pull(0.1))
            if np.max(np.abs(np.concatenate(got))) > 0.05 and eng._jobs.unfinished_tasks == 0:
                break
            time.sleep(0.05)
        out = np.concatenate(got + [be.pull(0.2)])
        active = np.count_nonzero(np.abs(out) > 0.02) / 44100
        assert 0.25 < active < 0.35          # ~0.3 s of converted speech, resampled to 44.1 kHz
        assert abs(dominant_freq(out[np.abs(out) > 0.02][2000:10000], 44100) - 330) < 15
        assert pipe.stats()["engine_info"]["text"] == "hello"
    finally:
        pipe.stop()
        eng.close()


def test_pipeline_toggle_bypass_clears_pending_audio():
    be = FakeBackend(48000, 48000)
    eng = CascadeEngine(MockASR(), MockTTS(0.3))
    pipe = Pipeline(eng, be)
    pipe.start()
    try:
        pipe.bypass = True
        assert pipe.stats()["bypass"] is True
        be.feed(tone(300, 0.5, 48000))
        wait_idle(pipe)
        assert np.max(np.abs(be.pull(0.5))) > 0.3  # raw voice passes straight through
    finally:
        pipe.stop()
        eng.close()


# ---- control panel -------------------------------------------------------------
FAKE_DEVICES = [
    {"index": 0, "name": "Built-in Mic", "hostapi": "Core Audio", "max_in": 1, "max_out": 0, "rate": 48000, "default_in": True, "default_out": False},
    {"index": 1, "name": "Speakers", "hostapi": "Core Audio", "max_in": 0, "max_out": 2, "rate": 48000, "default_in": False, "default_out": True},
    {"index": 2, "name": "BlackHole 2ch", "hostapi": "Core Audio", "max_in": 2, "max_out": 2, "rate": 48000, "default_in": False, "default_out": False},
]


def _server():
    ctl = Controller(backend_factory=lambda i, o: FakeBackend(48000, 48000), devices_fn=lambda: FAKE_DEVICES)
    srv = make_server(ctl, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1], ctl


def _req(port, method, path, body=None, token=None, host=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-AB-Token"] = token
    if host:
        headers["Host"] = host
    c.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def test_control_panel_security_and_flow():
    srv, port, ctl = _server()
    try:
        status, page = _req(port, "GET", "/")
        assert status == 200 and srv.token.encode() in page
        assert _req(port, "GET", "/", host="evil.example")[0] == 403           # DNS rebinding
        assert _req(port, "GET", "/api/state")[0] == 403                        # no token
        assert _req(port, "POST", "/api/start", {}, token="wrong")[0] == 403
        tok = srv.token

        status, data = _req(port, "GET", "/api/devices", token=tok)
        devs = json.loads(data)
        assert status == 200 and devs["suggested_output"] == 2
        assert [d["name"] for d in devs["inputs"]] == ["Built-in Mic", "BlackHole 2ch"]

        status, data = _req(port, "POST", "/api/start", {"engine": "passthrough", "options": {"evil": 1}}, token=tok)
        assert status == 200 and json.loads(data)["running"] is True
        status, data = _req(port, "POST", "/api/bypass", {"on": True}, token=tok)
        assert json.loads(data)["bypass"] is True
        status, data = _req(port, "POST", "/api/stop", {}, token=tok)
        assert json.loads(data)["running"] is False

        status, data = _req(port, "POST", "/api/start", {"engine": "bogus"}, token=tok)
        assert status == 400 and "unknown engine" in json.loads(data)["error"]
        assert _req(port, "POST", "/api/bypass", {"on": True}, token=tok)[0] == 400  # not running
    finally:
        ctl.stop()
        srv.shutdown()
        srv.server_close()


# ---- misc ----------------------------------------------------------------------
def test_device_helpers():
    assert find_virtual_output(FAKE_DEVICES) == 2
    assert resolve_device("blackhole", "output", FAKE_DEVICES) == 2
    assert resolve_device("3", "input", FAKE_DEVICES) == 3
    assert resolve_device(None, "input", FAKE_DEVICES) is None
    try:
        resolve_device("nothing", "input", FAKE_DEVICES)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_cli_file_roundtrip_and_text_commands(tmp_path, capsys):
    src, dst = tmp_path / "in.wav", tmp_path / "out.wav"
    x = tone(440, 1.0, 22050)
    sf.write(src, x, 22050)
    assert cli.main(["file", str(src), str(dst), "--engine", "passthrough"]) == 0
    y, sr = sf.read(dst, dtype="float32")
    assert sr == 22050 and len(y) == len(x) and np.allclose(y, x, atol=1e-4)
    assert cli.main(["setup"]) == 0
    assert cli.main(["doctor"]) == 0
    assert cli.main(["file", str(src), str(dst), "--engine", "onnx"]) != 0   # --model missing -> error exit


def test_download_endpoint_runs_in_background_and_reports_status():
    seen = []

    def fake_downloader(voice, asr, set_status):
        seen.append((voice, asr))
        set_status("Downloading voice…")
        if asr == "small.en":
            raise OSError("no network")

    ctl = Controller(backend_factory=lambda i, o: FakeBackend(), devices_fn=lambda: FAKE_DEVICES,
                     downloader=fake_downloader)
    srv = make_server(ctl, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port, tok = srv.server_address[1], srv.token
    try:
        assert _req(port, "POST", "/api/download", {"voice": "../../etc", "asr": "base.en"}, token=tok)[0] == 400
        assert _req(port, "POST", "/api/download", {"voice": "us-male", "asr": "tiny.en"}, token=tok)[0] == 200
        ctl._dl_thread.join(2)
        assert json.loads(_req(port, "GET", "/api/state", token=tok)[1])["download"] == "Models ready."
        assert seen == [("us-male", "tiny.en")]
        _req(port, "POST", "/api/download", {"voice": "us-male", "asr": "small.en"}, token=tok)
        ctl._dl_thread.join(2)
        assert "no network" in json.loads(_req(port, "GET", "/api/state", token=tok)[1])["download"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_launcher_defaults_to_ui(monkeypatch):
    from accentbridge import launcher

    calls = []
    monkeypatch.setattr("accentbridge.cli.main", lambda argv: calls.append(argv) or 0)
    assert launcher.main([]) == 0 and calls == [["ui"]]
    assert launcher.main(["doctor"]) == 0 and calls[-1] == ["doctor"]


def test_cascade_start_downloads_missing_models_once(monkeypatch, tmp_path):
    from accentbridge import control, models

    monkeypatch.setenv("ACCENTBRIDGE_HOME", str(tmp_path))
    calls = []

    def fake_downloader(voice, asr, set_status):
        calls.append((voice, asr))
        set_status("Downloading voice…")
        f = models.voice_file(voice)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x")

    monkeypatch.setattr(control, "create_engine", lambda name, **o: PassthroughEngine(48000))
    ctl = Controller(backend_factory=lambda i, o: FakeBackend(), devices_fn=lambda: FAKE_DEVICES,
                     downloader=fake_downloader)
    try:
        ctl.start({"engine": "cascade", "options": {"voice": "us-female", "asr_model": "tiny.en"}})
        assert calls == [("us-female", "tiny.en")] and ctl.state()["download"] == "Models ready."
        ctl.start({"engine": "cascade", "options": {"voice": "us-female", "asr_model": "tiny.en"}})
        assert len(calls) == 1                      # already on disk: no second download
        try:
            ctl.start({"engine": "cascade", "options": {"voice": "nope"}})
            raise AssertionError("expected ValueError")
        except ValueError:
            pass
    finally:
        ctl.stop()
