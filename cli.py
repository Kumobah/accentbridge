"""Command line interface."""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from . import __version__

SETUP_TEXT = {
    "win32": """\
Windows
  1. Install VB-CABLE (free): https://vb-audio.com/Cable/  (then restart)
  2. Run:    accentbridge run --output "CABLE Input"
  3. In Zoom / Meet / Teams choose the microphone "CABLE Output".
  4. Keep the original mic muted/unused in the call app, or you will send both voices.""",
    "darwin": """\
macOS
  1. Install BlackHole (free):  brew install blackhole-2ch
  2. Run:    accentbridge run --output "BlackHole 2ch"
  3. In Zoom / Meet / Teams choose the microphone "BlackHole 2ch".
  4. Allow microphone access for your terminal when macOS asks.""",
    "linux": """\
Linux (PulseAudio / PipeWire)
  1. Create a virtual device (once per login):
       pactl load-module module-null-sink sink_name=accentbridge sink_properties=device.description=AccentBridge
       pactl load-module module-remap-source master=accentbridge.monitor source_name=accentbridge_mic source_properties=device.description=AccentBridgeMic
  2. Run:    accentbridge run --output AccentBridge
  3. In your call app choose the microphone "AccentBridgeMic".""",
}


def _engine_options(a) -> tuple[str, dict]:
    if a.engine == "cascade":
        return "cascade", {"asr_model": a.asr, "voice": a.voice, "pause_ms": a.pause_ms}
    if a.engine in ("onnx", "krisp"):
        if not a.model:
            raise ValueError(f"--model is required for the {a.engine} engine")
        return a.engine, {"model_path": a.model}
    return "passthrough", {}


def _add_engine_args(p) -> None:
    p.add_argument("--engine", choices=["cascade", "krisp", "onnx", "passthrough"], default="cascade")
    p.add_argument("--voice", default="us-neutral", help="cascade: target voice/accent")
    p.add_argument("--asr", default="base.en", help="cascade: recognition model (tiny.en/base.en/small.en)")
    p.add_argument("--pause-ms", type=int, default=350, help="cascade: silence that ends a phrase")
    p.add_argument("--model", help="onnx: streaming .onnx model; krisp: Krisp accent model (.kef)")


def cmd_devices(a) -> int:
    from . import audio_io

    devs = audio_io.list_devices()
    virt = audio_io.find_virtual_output(devs)
    print(f"{'idx':>3}  {'in':>2} {'out':>3}  {'rate':>6}  name  [host api]")
    for d in devs:
        tag = "  <- virtual mic candidate" if d["index"] == virt else ""
        print(f"{d['index']:>3}  {d['max_in']:>2} {d['max_out']:>3}  {d['rate']:>6}  {d['name']}  [{d['hostapi']}]{tag}")
    return 0


def cmd_setup(a) -> int:
    key = "win32" if sys.platform.startswith("win") else "darwin" if sys.platform == "darwin" else "linux"
    print(SETUP_TEXT[key])
    return 0


def cmd_doctor(a) -> int:
    from .dsp import StreamResampler  # noqa: F401  (import check)

    def check(label, fn):
        try:
            print(f"  ok       {label}{(' ' + str(fn())) if fn else ''}")
        except Exception as exc:
            print(f"  MISSING  {label}: {exc}")

    print(f"AccentBridge {__version__}  (python {sys.version.split()[0]})")
    check("numpy", lambda: __import__("numpy").__version__)
    check("soxr (resampling)", lambda: __import__("soxr").__version__)
    check("soundfile", lambda: __import__("soundfile").__version__)

    def audio():
        from . import audio_io
        devs = audio_io.list_devices()
        v = audio_io.find_virtual_output(devs)
        return f"{len(devs)} devices; virtual mic: " + (next(d['name'] for d in devs if d['index'] == v) if v is not None else "NOT FOUND (run `accentbridge setup`)")

    check("audio devices (PortAudio)", audio)
    check("onnxruntime (onnx engine)", lambda: __import__("onnxruntime").__version__)
    check("faster-whisper (cascade engine)", lambda: __import__("faster_whisper").__version__)
    check("krisp_audio (Krisp SDK, optional; needs access from Krisp)", lambda: __import__("krisp_audio") and "")

    def tts():
        try:
            import piper_tts  # noqa: F401
        except ImportError:
            import piper  # noqa: F401
        return ""

    check("piper-tts (cascade engine)", tts)
    from .models import VOICES, voice_file
    have = [v for v in VOICES if voice_file(v).exists()]
    print(f"  voices downloaded: {', '.join(have) if have else 'none (run `accentbridge download-models`)'}")
    return 0


def cmd_run(a) -> int:
    from . import audio_io
    from .engines import create_engine
    from .pipeline import Pipeline

    devs = audio_io.list_devices()
    inp = audio_io.resolve_device(a.input, "input", devs)
    if a.output:
        out = audio_io.resolve_device(a.output, "output", devs)
    else:
        out = audio_io.find_virtual_output(devs)
        if out is None:
            print("No virtual microphone found. Run `accentbridge setup` for install steps,\n"
                  "or pass --output <device> explicitly.", file=sys.stderr)
            return 2
    backend = audio_io.SoundDeviceBackend(inp, out)
    name, opts = _engine_options(a)
    if name == "passthrough":
        opts = {"sample_rate": backend.in_rate}
    print(f"Loading engine '{name}'…")
    engine = create_engine(name, **opts)
    pipe = Pipeline(engine, backend, bypass=a.bypass)
    pipe.start()
    print(f"Mic: {backend.in_name}\nOut: {backend.out_name}\nRunning — Ctrl-C to stop.")
    try:
        while True:
            time.sleep(1)
            s = pipe.stats()
            heard = (s["engine_info"] or {}).get("text", "")
            print(f"\rin {s['in_db']:6.1f} dB  out {s['out_db']:6.1f} dB  delay ~{s['latency_ms']:>5} ms  {heard[:40]:<40}", end="", flush=True)
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        pipe.stop()
        engine.close()
    return 0


def convert_file(engine, in_path, out_path, chunk_ms: int = 20) -> float:
    """Run a wav/flac/ogg file through an engine as if it were a live stream."""
    import soundfile as sf
    import soxr

    data, sr = sf.read(in_path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    x = soxr.resample(mono, sr, engine.in_rate) if sr != engine.in_rate else mono
    step = int(engine.in_rate * chunk_ms / 1000)
    t0 = time.perf_counter()
    parts = [engine.push(x[i:i + step]) for i in range(0, len(x), step)]
    parts.append(engine.flush())
    y = np.concatenate([p for p in parts if len(p)]) if any(len(p) for p in parts) else np.zeros(0, np.float32)
    sf.write(out_path, y, engine.out_rate)
    return (time.perf_counter() - t0) / max(1e-9, len(mono) / sr)  # real-time factor


def cmd_file(a) -> int:
    from .engines import create_engine

    name, opts = _engine_options(a)
    if name == "passthrough":
        import soundfile as sf
        opts = {"sample_rate": sf.info(a.input).samplerate}
    engine = create_engine(name, **opts)
    try:
        rtf = convert_file(engine, a.input, a.output)
    finally:
        engine.close()
    print(f"Wrote {a.output}  (processing took {rtf:.2f}x the audio length)")
    return 0


def cmd_download(a) -> int:
    from . import models

    print(f"Downloading voice '{a.voice}'…")
    print("  ->", models.download_voice(a.voice))
    print(f"Downloading recognition model '{a.asr}'…")
    print("  ->", models.download_asr(a.asr))
    print("Done.")
    return 0


def cmd_ui(a) -> int:
    import webbrowser

    from .control import Controller, make_server

    server = make_server(Controller(), port=a.port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"AccentBridge control panel: {url}   (Ctrl-C to quit)")
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="accentbridge", description="Real-time accent conversion to a virtual microphone.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("devices", help="list audio devices").set_defaults(fn=cmd_devices)
    sub.add_parser("setup", help="how to install a virtual microphone").set_defaults(fn=cmd_setup)
    sub.add_parser("doctor", help="check dependencies and devices").set_defaults(fn=cmd_doctor)

    r = sub.add_parser("run", help="convert live: mic -> virtual mic")
    r.add_argument("--input", help="mic index or name substring (default: system default)")
    r.add_argument("--output", help="virtual mic index or name substring (default: auto-detect)")
    r.add_argument("--bypass", action="store_true", help="start with conversion off (pass-through)")
    _add_engine_args(r)
    r.set_defaults(fn=cmd_run)

    f = sub.add_parser("file", help="convert an audio file offline")
    f.add_argument("input")
    f.add_argument("output")
    _add_engine_args(f)
    f.set_defaults(fn=cmd_file)

    d = sub.add_parser("download-models", help="download the cascade engine's models")
    d.add_argument("--voice", default="us-neutral")
    d.add_argument("--asr", default="base.en")
    d.set_defaults(fn=cmd_download)

    u = sub.add_parser("ui", help="open the local control panel")
    u.add_argument("--port", type=int, default=8765)
    u.add_argument("--no-browser", action="store_true")
    u.set_defaults(fn=cmd_ui)

    args = p.parse_args(argv)
    try:
        return args.fn(args)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
