"""Warm OCR daemon: loading manga-ocr takes seconds, recognizing takes well under one.

Protocol: one JSON object per line over a Unix socket.
  -> {"image": "/path.png", "debug_dir": "/dir" | null}
  <- Result.to_dict() | {"error": "..."}
"""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

STOP_COMMAND = "stop"
LISTEN_BACKLOG = 4


def socket_path() -> Path:
    base = os.environ.get("XDG_RUNTIME_DIR") or f"/tmp/okra-{os.getuid()}"
    Path(base).mkdir(parents=True, exist_ok=True)
    return Path(base) / "okra.sock"


def open_listener(path: Path) -> socket.socket:
    path.unlink(missing_ok=True)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(path))
    # the socket runs OCR on any path a caller names, so keep it to this user
    os.chmod(path, 0o600)
    listener.listen(LISTEN_BACKLOG)
    return listener


def load_recognizer():
    from .ocr import Recognizer  # importing torch costs seconds; only the daemon pays it

    recognizer = Recognizer()
    print(f"okra: model loaded in {recognizer.engine.load_seconds:.1f}s",
          file=sys.stderr, flush=True)
    return recognizer


def build_reply(request: dict, recognizer) -> dict:
    from PIL import Image  # kept out of module scope so the CLI's import stays cheap

    if request.get("cmd") == STOP_COMMAND:
        return {"ok": True}
    image = Image.open(request["image"]).convert("RGB")
    return recognizer.run(image, request.get("debug_dir")).to_dict()


def serve_connection(conn: socket.socket, recognizer) -> bool:
    """Answer one client. Returns False when the client asked the daemon to stop."""
    with conn, conn.makefile("rw", encoding="utf-8") as stream:
        line = stream.readline()
        if not line.strip():
            return True  # liveness probe from is_running()
        stop = False
        try:
            request = json.loads(line)
            stop = request.get("cmd") == STOP_COMMAND
            reply = build_reply(request, recognizer)
        except Exception as error:  # a bad request must not take the daemon down
            reply = {"error": repr(error)}
        stream.write(json.dumps(reply, ensure_ascii=False) + "\n")
        return not stop


def accept_one(listener: socket.socket, recognizer) -> bool:
    conn, _ = listener.accept()
    try:
        return serve_connection(conn, recognizer)
    except OSError as error:  # client went away mid-reply
        print(f"okra: connection error: {error!r}", file=sys.stderr, flush=True)
        return True


def serve() -> None:
    recognizer = load_recognizer()
    path = socket_path()
    listener = open_listener(path)
    try:
        while accept_one(listener, recognizer):
            pass
    finally:
        path.unlink(missing_ok=True)


def request(payload: dict, timeout: float = 60) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(str(socket_path()))
        with sock.makefile("rw", encoding="utf-8") as stream:
            stream.write(json.dumps(payload) + "\n")
            stream.flush()
            return json.loads(stream.readline())


def is_running() -> bool:
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.connect(str(socket_path()))
        return True
    except OSError:
        return False


def spawn(wait: float = 120) -> None:
    """Start the daemon detached and block until its socket accepts connections."""
    log = open(Path(socket_path()).with_suffix(".log"), "ab")
    subprocess.Popen([sys.executable, "-m", "okra", "serve"], stdout=log, stderr=log,
                     stdin=subprocess.DEVNULL, start_new_session=True)
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if is_running():
            return
        time.sleep(0.1)
    raise TimeoutError("okra daemon did not start; see " + log.name)
