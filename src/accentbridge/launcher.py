"""Entry point for the packaged app: double-click opens the control panel."""
from __future__ import annotations

import sys


def main(argv=None) -> int:
    import multiprocessing

    multiprocessing.freeze_support()  # needed by PyInstaller on Windows
    from .cli import main as cli_main

    args = list(sys.argv[1:] if argv is None else argv)
    double_clicked = not args
    code = cli_main(args or ["ui"])
    if code and double_clicked and getattr(sys, "frozen", False):
        input("\nAccentBridge stopped because of an error (see above). Press Enter to close…")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
