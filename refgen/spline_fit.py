"""Entry point: launch the spline fit GUI."""

from pathlib import Path

from .spline_gui import SplineApp


# outputs/ lives at the project root, not inside the package
OUTPUTS_ROOT = Path(__file__).resolve().parent.parent / "outputs"


def main():
    SplineApp(OUTPUTS_ROOT)


if __name__ == "__main__":
    main()