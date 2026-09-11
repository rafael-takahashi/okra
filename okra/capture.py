"""Region selection and capture on wlroots-based Wayland compositors via slurp + grim."""

import io
import subprocess

from PIL import Image


class Cancelled(Exception):
    pass


def select_region() -> str:
    """Let the user drag a rectangle; returns a grim geometry string."""
    completed = subprocess.run(
        ["slurp", "-d", "-b", "#00000055", "-c", "#e0af68ff", "-w", "2"],
        capture_output=True, text=True,
    )
    if completed.returncode != 0 or not completed.stdout.strip():
        raise Cancelled()
    return completed.stdout.strip()


def grab(geometry: str) -> Image.Image:
    # -s 1 would lose detail on HiDPI; capture at native buffer scale instead.
    png = subprocess.run(["grim", "-g", geometry, "-t", "png", "-l", "0", "-"],
                         capture_output=True, check=True).stdout
    return Image.open(io.BytesIO(png)).convert("RGB")
