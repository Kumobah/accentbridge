"""Local control panel: a tiny HTTP server bound to 127.0.0.1.

It can start your microphone, so it is locked down:
  * Host header must be 127.0.0.1:<port> or localhost:<port> (blocks DNS rebinding)
  * every /api call needs a per-run secret token that only the served page contains
    (blocks other websites from driving it; no CORS headers are ever sent)
"""
from __future__ import annotations

import hmac
import json
import os
import secrets
import threading
from importlib import resources
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import audio_io
from .config import load_config, save_config
from .engines import ALLOWED_OPTIONS, ENGINE_NAMES, create_engine
from .models import ASR_MODELS, VOICES
from .pipeline import Pipeline


def default_backend_factory(input_spec, output_spec):
    if os.environ.get("ACCENTBRIDGE_FAKE_AUDIO"):
        return audio_io.FakeBackend(autorun=True)
    devices = audio_io.list_devices()
    i = audio_io.resolve_device(input_spec, "input", devices)
    if output_spec in (None, "", "default"):
        o = audio_io.find_virtual_output(devices)
        if o is None:
            raise ValueError("No virtual microphone found. Install one (run `accentbridge setup`) "
                             "or choose an output device.")
    else:
        o = audio_io.resolve_device(output_spec, "output", devices)
    return audio_io.SoundDeviceBackend(i, o)


def _default_downloader(voice: str, asr: str, set_status) -> None:
    from . import models

    set_status("Downloading voice…")
    models.download_voice(voice)
    set_status("Downloading recognition model…")
    models.download_asr(asr)


class Controller:
    def __init__(self, backend_factory=None, devices_fn=None, downloader=None):
        self._backend_factory = backend_factory or default_backend_factory
        self._devices_fn = devices_fn or audio_io.list_devices
        self._downloader = downloader or _default_downloader
        self._dl_thread = None
        self.download_status = ""
        self.pipeline = None
        self.engine = None
        self.error = None
        self.config = load_config()

    def download(self, voice: str, asr: str) -> None:
        """Fetch the cascade engine's models in the background; progress is in state()."""
        if voice not in VOICES or asr not in ASR_MODELS:
            raise ValueError("unknown voice or recognition model")
        if self._dl_thread and self._dl_thread.is_alive():
            raise ValueError("a download is already running")

        def work():
            try:
                self._downloader(voice, asr, lambda s: setattr(self, "download_status", s))
                self.download_status = "Models ready."
            except Exception as exc:
                self.download_status = f"Download failed: {exc}"

        self.download_status = "Starting download…"
        self._dl_thread = threading.Thread(target=work, name="model-download", daemon=True)
        self._dl_thread.start()

    def devices(self) -> dict:
        devs = self._devices_fn()
        return {
            "inputs": [d for d in devs if d["max_in"] > 0],
            "outputs": [d for d in devs if d["max_out"] > 0],
            "suggested_output": audio_io.find_virtual_output(devs),
        }

    def options(self) -> dict:
        return {"engines": list(ENGINE_NAMES), "voices": list(VOICES),
                "asr_models": list(ASR_MODELS), "last": self.config}

    def start(self, params: dict) -> None:
        self.stop()
        self.error = None
        name = params.get("engine", "cascade")
        opts = dict(params.get("options") or {})
        backend = self._backend_factory(params.get("input"), params.get("output"))
        if name == "cascade":
            self._ensure_cascade_models(opts)
        if name == "passthrough":
            opts = {"sample_rate": backend.in_rate}
        engine = create_engine(name, **{k: v for k, v in opts.items() if k in ALLOWED_OPTIONS.get(name, ())})
        pipe = Pipeline(engine, backend, bypass=bool(params.get("bypass", False)))
        try:
            pipe.start()
        except Exception:
            engine.close()
            raise
        self.engine, self.pipeline = engine, pipe
        self.config = {k: params.get(k) for k in ("input", "output", "engine", "options")}
        save_config(self.config)

    def _ensure_cascade_models(self, opts: dict) -> None:
        """First start: fetch the voice (and recognition model) so Start is one click."""
        from . import models

        if opts.get("voice_path"):
            return
        voice, asr = opts.get("voice", "us-neutral"), opts.get("asr_model", "base.en")
        if voice not in VOICES or asr not in ASR_MODELS:
            raise ValueError("unknown voice or recognition model")
        if models.voice_file(voice).exists():
            return
        self._downloader(voice, asr, lambda s: setattr(self, "download_status", s))
        self.download_status = "Models ready."

    def stop(self) -> None:
        pipe, eng = self.pipeline, self.engine
        self.pipeline = self.engine = None
        if pipe:
            pipe.stop()
        if eng:
            eng.close()

    def set_bypass(self, on: bool) -> None:
        if not self.pipeline:
            raise ValueError("not running")
        self.pipeline.bypass = on

    def state(self) -> dict:
        if self.pipeline:
            return {**self.pipeline.stats(), "download": self.download_status}
        return {"running": False, "error": self.error, "download": self.download_status}


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    token = ""


def make_server(controller: Controller, host: str = "127.0.0.1", port: int = 8765) -> _Server:
    page = resources.files("accentbridge").joinpath("ui.html").read_text("utf-8")

    class Handler(BaseHTTPRequestHandler):
        server_version = "AccentBridge"

        def log_message(self, *args):
            pass

        def _send(self, code, body: bytes, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; connect-src 'self'; style-src 'unsafe-inline'; "
                "script-src 'unsafe-inline'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _allowed(self) -> bool:
            p = self.server.server_address[1]
            return (self.headers.get("Host") or "").lower() in (f"127.0.0.1:{p}", f"localhost:{p}")

        def _authed(self) -> bool:
            return hmac.compare_digest(self.headers.get("X-AB-Token") or "", self.server.token)

        def do_GET(self):
            if not self._allowed():
                return self._json(403, {"error": "bad host"})
            if self.path == "/":
                return self._send(200, page.replace("__TOKEN__", self.server.token).encode(),
                                  "text/html; charset=utf-8")
            if not self._authed():
                return self._json(403, {"error": "bad token"})
            try:
                if self.path == "/api/state":
                    return self._json(200, controller.state())
                if self.path == "/api/devices":
                    return self._json(200, controller.devices())
                if self.path == "/api/options":
                    return self._json(200, controller.options())
            except Exception as exc:
                return self._json(400, {"error": str(exc)})
            self._json(404, {"error": "not found"})

        def do_POST(self):
            if not self._allowed():
                return self._json(403, {"error": "bad host"})
            if not self._authed():
                return self._json(403, {"error": "bad token"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length > 65536:
                    return self._json(413, {"error": "body too large"})
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("JSON object expected")
                if self.path == "/api/start":
                    controller.start(body)
                elif self.path == "/api/stop":
                    controller.stop()
                elif self.path == "/api/bypass":
                    controller.set_bypass(bool(body.get("on")))
                elif self.path == "/api/download":
                    controller.download(str(body.get("voice", "us-neutral")), str(body.get("asr", "base.en")))
                else:
                    return self._json(404, {"error": "not found"})
                return self._json(200, controller.state())
            except ImportError as exc:
                controller.error = f"Missing dependency ({exc.name}). Install with: pip install 'accentbridge[cascade]'"
                return self._json(400, {"error": controller.error})
            except Exception as exc:
                controller.error = str(exc)
                return self._json(400, {"error": str(exc)})

    server = _Server((host, port), Handler)
    server.token = secrets.token_urlsafe(24)
    return server
