from __future__ import annotations

from .base import AccentEngine

ENGINE_NAMES = ("cascade", "krisp", "onnx", "passthrough")

# Options a caller may set per engine (the UI passes user-supplied JSON through this).
ALLOWED_OPTIONS = {
    "passthrough": {"sample_rate"},
    "cascade": {"asr_model", "voice", "voice_path", "pause_ms"},
    "onnx": {"model_path", "sample_rate", "frame_ms"},
    "krisp": {"model_path", "frame_ms", "output_rate"},
}


def create_engine(name: str, **opts) -> AccentEngine:
    if name not in ALLOWED_OPTIONS:
        raise ValueError(f"unknown engine {name!r}; choose one of {', '.join(ENGINE_NAMES)}")
    bad = set(opts) - ALLOWED_OPTIONS[name]
    if bad:
        raise ValueError(f"unsupported option(s) for {name}: {', '.join(sorted(bad))}")
    if name == "passthrough":
        from .passthrough import PassthroughEngine

        return PassthroughEngine(**opts)
    if name == "cascade":
        from .cascade import build_default_cascade

        return build_default_cascade(**opts)
    if "model_path" not in opts:
        raise ValueError(f"the {name} engine needs model_path")
    if name == "krisp":
        from .krisp import KrispAccentEngine

        return KrispAccentEngine(**opts)
    from .onnx_stream import OnnxStreamEngine

    return OnnxStreamEngine(**opts)
