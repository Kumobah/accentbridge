# AccentBridge

A Krisp-style desktop tool for accent conversion. It takes your microphone, converts your
speech, and plays the result into a **virtual microphone** that you select in Zoom, Meet,
Teams, Discord and so on. Everything runs on your machine.

```
 your mic ──► resample ──► engine ──► resample ──► virtual mic ──► Zoom / Meet / Teams
              (16 kHz)   (convert)               (VB-Cable / BlackHole / Pulse)
```

## Status: read this first

The **app is complete and tested**: audio capture and output, resampling, phrase detection,
the engine plug-in system, a live bypass switch, a local control panel, and a CLI.

The **accent conversion quality depends on the engine**. I could not download speech models
in the environment where this was built, so no real model has been run end to end:

| Engine | What it does | Your voice kept? | Delay | Status |
|---|---|---|---|---|
| `cascade` | Whisper recognises your words, Piper says them in a US or UK voice | No (synthetic voice) | about 1 to 2 s after each phrase | Code written against the real libraries and tested with stand-in models. **Untested with the real models.** |
| `krisp` | Runs Krisp's licensed Accent Conversion SDK (see below) | Yes | about 240 ms (Krisp's published figure) | Adapter written from Krisp's public Python example; tested only against a stand-in module. **Needs SDK access from Krisp; the real SDK has never been run here.** |
| `onnx` | Runs a streaming model you supply, frame in and frame out (this is how Krisp works) | Yes, if the model does | 20 ms plus compute | Plumbing tested with a generated model. **No trained model is included.** |
| `passthrough` | Unchanged audio | Yes | about 0 | Tested. Use it to check your routing. |

Training a direct, voice-preserving converter needs large amounts of accented speech and
GPU time. That is what Krisp built, and it is the part that cannot be written in an afternoon.
The `onnx` engine is the slot for it (contract below).

## Quick start

Python 3.10 or newer.

```bash
pip install -e ".[cascade]"        # or just  pip install -e .  for passthrough/onnx
accentbridge doctor                 # shows what is installed / missing
accentbridge setup                  # steps for installing a virtual microphone
accentbridge download-models        # cascade engine: Whisper + a Piper voice (needs internet)
accentbridge ui                     # opens the control panel in your browser
```

Or without the panel: `accentbridge run --output "CABLE Input"` (Windows),
`--output "BlackHole 2ch"` (macOS), `--output AccentBridge` (Linux).

**Virtual microphone**

- Windows: install [VB-CABLE](https://vb-audio.com/Cable/). Send AccentBridge to
  `CABLE Input`, and pick `CABLE Output` as the microphone in your call app.
- macOS: `brew install blackhole-2ch`. Send to and pick `BlackHole 2ch`.
- Linux: `accentbridge setup` prints the two `pactl` commands.

Then, in the call app, select the virtual mic as your microphone. Use headphones so the
converted voice does not leak back into your real mic.

**Try it without a call:** `accentbridge file in.wav out.wav --engine cascade` converts a
recording offline, so you can hear the result before using it live.

## Using Krisp's SDK (`krisp` engine)

Krisp sells accent conversion as an SDK, and it is not self-serve: you request access at
<https://krisp.ai/developers/>, and Krisp supplies the Python package (`krisp_audio`), a model
file (`.kef`) and the licence terms. Nothing from Krisp is included here. Once you have them:

```bash
pip install <the krisp wheel they send you>
accentbridge run --engine krisp --model C:\path\to\accent_model.kef
```

In the control panel pick **Krisp Accent Conversion SDK** and enter the `.kef` path. To bundle
the SDK in the `.exe`, install it before running `build_exe.bat`.

The adapter follows the example in Krisp's own SDK post. That example leaves some values
unspecified, so rate and frame settings are matched by number among the SDK's enum members, and
`process(frame)` is assumed to take and return a float32 frame. If the real SDK differs, only
`_make_session` and `_process_frame` in `engines/krisp.py` need changing, and a mismatch shows up
as a clear error rather than bad audio.

## Free ONNX models

No ready-made, free, real-time accent-conversion ONNX model that fits the contract above is
available to download. What exists is research, mostly without downloadable weights: a 2025
streaming accent-conversion model from KIT and CMU (about 0.8 s latency), the PHONOS system
(under 241 ms, on a GPU), and a 2024 non-autoregressive model exported to ONNX at 52 ms. Treat
those as starting points for training your own, not files you can drop in. Do not substitute a
generic voice-changer (RVC-style) model: it swaps your voice for someone else's instead of
changing your accent. For something free that works now, use the `cascade` engine.

## Windows .exe

A PyInstaller build turns the app into a folder you can double-click:
`AccentBridge\AccentBridge.exe` opens a console window plus the control panel in your
browser (closing the console quits the app). Python is not needed on the target PC.

PyInstaller builds for the OS it runs on, so the `.exe` must be built on Windows. Two ways:

1. **On your PC:** install Python 3.11 from python.org (tick "Add python.exe to PATH"),
   then double-click `packaging\build_exe.bat`. Takes about 5 to 10 minutes.
2. **Free, no Python needed:** put this project in a GitHub repository, open the
   **Actions** tab, choose **Build Windows app**, and click **Run workflow**. Download
   `AccentBridge-windows.zip` from the finished run. (Pushing a tag like `v0.1.0` also
   attaches the zip to a release.)

Things to know:

- **Size:** about 600 MB unpacked, because the Whisper and ONNX runtimes are inside.
- **Models are not bundled.** On first run choose the *cascade* engine and click
  **Start**; it downloads them automatically (needs internet; about 200 MB, first start only).
- **The virtual microphone is separate.** Install VB-CABLE once; its licence does not allow
  bundling it.
- **Windows SmartScreen** will warn about an unsigned app ("Windows protected your PC").
  Click *More info*, then *Run anyway*. Removing the warning needs a paid code-signing certificate.
- I verified the same build as a Linux binary: it starts, serves the panel, and runs the
  ONNX engine and file conversion from inside the bundle. The Windows build itself is
  **untested** (I can't run Windows here), so check the first CI run for errors.

## The control panel

`accentbridge ui` serves a page on `127.0.0.1` only. Choose mic, virtual mic and engine, then
Start. The **Accent conversion** switch flips between converted and plain voice instantly
(handy when you want to talk normally). It shows live input and output levels and the delay.

It can start your microphone, so it rejects other hosts (DNS rebinding) and requires a
per-run secret token that only the served page has.

## Plugging in a real model (`onnx` engine)

```
input  "audio"      float32 [1, N]   one frame of mono audio at 16 kHz (N fixed in the model, e.g. 320 = 20 ms)
input  "state"      float32 [...]    optional recurrent / cache state, zero-initialised by AccentBridge
output "audio_out"  float32 [1, N]   converted frame (or the first output)
output "state_out"  float32 [...]    required if the model has a "state" input
```

```bash
accentbridge run --engine onnx --model my_accent_model.onnx
```

Any streaming, frame-by-frame model that follows this contract will work, whatever its
architecture. Keep compute per frame under the frame length (`rtf` in the panel should be
well below 1.0).

## Tests

```bash
pip install -e ".[dev]" && pytest
```

36 tests cover the ring buffer, resampler, phrase segmentation, both engines (with stand-in
speech models and a generated ONNX model), the full pipeline with rate conversion between
devices, the control panel's security checks, the sound-card layer (against a fake
`sounddevice`), and the CLI. Measured on a 2-core sandbox: the pipeline overhead is under 1%
of one core.

**Not tested here:** real microphones and virtual cables, the Whisper and Piper downloads
and their output quality, and latency on real speech. Expect to tune `--pause-ms`
(lower is snappier but may split sentences) and the Whisper model size (`tiny.en`,
`base.en`, `small.en`).

## Troubleshooting

- **Nobody hears me:** the call app is still on your real mic. Select the virtual mic.
- **Echo or double voice:** the call app is hearing both mics, or speakers are feeding the mic. Use headphones.
- **`PortAudio was not found` (Linux):** `sudo apt install libportaudio2`.
- **Windows device appears many times:** the same device is listed once per audio API. Names are matched with WASAPI preferred. Use the index from `accentbridge devices` to be exact.
- **A download URL fails:** voices come from the public `rhasspy/piper-voices` repository. If a path changed, download the `.onnx` and `.onnx.json` yourself into `~/.accentbridge/models/voices/` or pass `voice_path`.

## Responsible use

This is for making your own speech easier to understand. The cascade engine uses a generic
voice and the onnx engine is meant to keep your own voice. It has no voice cloning, so don't
add it to pose as someone else. Tell people if a call is being processed when that matters
(some jurisdictions require disclosure).

## Layout

```
src/accentbridge/
  pipeline.py      real-time worker: callbacks stay tiny, all heavy work on one thread
  audio_io.py      device listing, sounddevice backend, fake backend for tests
  dsp.py           ring buffer, streaming resampler
  vad.py           energy VAD + phrase segmenter
  engines/         passthrough, cascade (Whisper -> Piper), onnx (streaming model slot)
  control.py       local web control panel server   ui.html  the page
  cli.py           devices, setup, doctor, run, file, download-models, ui
  launcher.py      double-click entry point (no arguments = open the panel)
packaging/         PyInstaller spec, build_exe.bat, entry script
.github/workflows/ build-windows.yml  (builds the .exe on GitHub's Windows runners)
tests/             36 tests, no hardware or models required
```
