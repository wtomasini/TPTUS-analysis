"""Entry point: launch the spline fit GUI."""

import sys
from pathlib import Path

from .spline_gui import SplineApp


def find_outputs_root() -> Path:
    """Locate the outputs/ directory.

    Tries ../TPT-US-ScopeAuto/outputs first, then ./outputs, both relative
    to the project root (the parent of this package). Exits with an error
    message if neither exists.
    """
    project_root = Path(__file__).resolve().parent.parent
    primary = (project_root / ".." / "TPT-US-ScopeAuto" / "outputs").resolve()
    fallback = (project_root / "outputs").resolve()

    if primary.is_dir():
        print(f"[paths] using outputs from {primary}")
        return primary
    if fallback.is_dir():
        print(f"[paths] using outputs from {fallback}")
        return fallback

    print(
        f"[paths] ERROR: outputs/ directory not found.\n"
        f"        tried: {primary}\n"
        f"        tried: {fallback}",
        file=sys.stderr,
    )
    raise SystemExit(1)


def main():
    SplineApp(find_outputs_root())


if __name__ == "__main__":
    main()