"""Getting recognized text in front of the user: clipboard, notification, popup."""

import shutil
import subprocess


def copy(text: str) -> None:
    subprocess.run(["wl-copy"], input=text.encode(), check=False)


def notify(title: str, body: str = "", timeout_ms: int = 4000) -> None:
    if shutil.which("notify-send"):
        subprocess.Popen(["notify-send", "-a", "okra", "-t", str(timeout_ms), title, body])


def popup(text: str) -> str | None:
    """Editable text window; returns the (possibly corrected) text, None if dismissed."""
    if not shutil.which("zenity"):
        return None
    completed = subprocess.run(
        ["zenity", "--text-info", "--editable", "--title=okra",
         "--width=520", "--height=180", "--ok-label=Copy", "--cancel-label=Close"],
        input=text.encode(), capture_output=True,
    )
    return completed.stdout.decode().strip() if completed.returncode == 0 else None
