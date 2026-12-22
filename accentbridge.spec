# -*- mode: python ; coding: utf-8 -*-
# Build:  pyinstaller --noconfirm packaging/accentbridge.spec      (run from the project root)
# Output: dist/AccentBridge/AccentBridge(.exe) plus its support files (keep the folder together).
import os

from PyInstaller.utils.hooks import collect_all

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))

datas = [(os.path.join(ROOT, "src", "accentbridge", "ui.html"), "accentbridge")]
binaries = []
hiddenimports = [
    "accentbridge.engines.cascade",
    "accentbridge.engines.backends",
    "accentbridge.engines.onnx_stream",
    "accentbridge.engines.passthrough",
]

# Packages with native libraries or data files PyInstaller can't discover on its own
# (Whisper runtime, ONNX runtime, Piper's espeak-ng data, PortAudio, libsndfile, ...).
for pkg in ("faster_whisper", "ctranslate2", "onnxruntime", "piper_tts", "soxr",
            "soundfile", "sounddevice", "tokenizers", "av", "huggingface_hub",
            "_soundfile_data", "_sounddevice_data",
            "krisp_audio"):  # only bundled if you installed Krisp's SDK before building
    try:
        d, b, h = collect_all(pkg)
    except Exception:
        continue  # optional package not installed in this build environment
    datas += d
    binaries += b
    hiddenimports += h

a = Analysis(
    [os.path.join(ROOT, "packaging", "entry.py")],
    pathex=[os.path.join(ROOT, "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "matplotlib", "IPython", "pytest"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AccentBridge",
    console=True,  # keep a console window: it shows status/errors, and closing it quits the app
)
coll = COLLECT(exe, a.binaries, a.datas, name="AccentBridge")
