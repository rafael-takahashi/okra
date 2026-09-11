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


def socket_path() -> Path:
    base = os.environ.get("XDG_RUNTIME_DIR") or f"/tmp/okra-{os.getuid()}"
    Path(base).mkdir(parents=True, exist_ok=True)
    return Path(base) / "okra.sock"


def serve() -> None:
    from PIL import Image

    from .ocr import Recognizer

    rec = Recognizer()
    print(f"okra: model loaded in {rec.engine.load_seconds:.1f}s", file=sys.stderr, flush=True)

    path = socket_path()
    path.unlink(missing_ok=True)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(path))
    os.chmod(path, 0o600)
    srv.listen(4)
    try:
        while True:
            conn, _ = srv.accept()
            try:
                with conn, conn.makefile("rw", encoding="utf-8") as f:
                    line = f.readline()
                    if not line.strip():
                        continue  # liveness probe from is_running()
                    try:
                        req = json.loads(line)
                        if req.get("cmd") == "stop":
                            f.write('{"ok": true}\n')
                            return
                        img = Image.open(req["image"]).convert("RGB")
                        reply = rec.run(img, req.get("debug_dir")).to_dict()
                    except Exception as e:  # report bad requests, keep serving
                        reply = {"error": repr(e)}
                    f.write(json.dumps(reply, ensure_ascii=False) + "\n")
            except OSError as e:  # client went away mid-reply
                print(f"okra: connection error: {e!r}", file=sys.stderr, flush=True)
    finally:
        path.unlink(missing_ok=True)


def request(payload: dict, timeout: float = 60) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(str(socket_path()))
        with s.makefile("rw", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")
            f.flush()
            return json.loads(f.readline())


def is_running() -> bool:
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.connect(str(socket_path()))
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
