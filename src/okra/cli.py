"""okra -- select Japanese text on screen, OCR it, copy it.

  okra [snap]            select a region, recognize, copy to clipboard
  okra snap --popup      ...and show an editable window with the result
  okra file IMG...       recognize image files, print every candidate
  okra last              show the most recent run (debug dir + candidates)
  okra serve | stop      run / stop the warm-model daemon (auto-started)
"""

import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

from . import server

RUNS = Path.home() / ".cache" / "okra" / "runs"
KEEP_RUNS = 200

EXIT_OK = 0
EXIT_CANCELLED = 1
EXIT_FAILED = 2
EXIT_NO_TEXT = 3


def prune_runs() -> None:
    for old in sorted(RUNS.iterdir())[:-KEEP_RUNS]:
        shutil.rmtree(old, ignore_errors=True)


def next_run_name(existing: list[str], stamp: str) -> str:
    """A name that sorts after every existing run.

    Runs are pruned by sort order, so a name that does not sort last could be
    reused after its directory was pruned -- and then pruned again immediately.
    """
    newest = max(existing, default="")
    name = stamp
    for suffix in range(1, 1000):
        if name > newest:
            break
        name = f"{stamp}-{suffix}"
    return name


def new_run_dir() -> Path:
    RUNS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
    run = RUNS / next_run_name([p.name for p in RUNS.iterdir()], stamp)
    run.mkdir()
    prune_runs()
    return run


def recognize(image_path: Path, run_dir: Path | None) -> dict:
    if not server.is_running():
        from . import output

        output.notify("okra", "Loading OCR model (first run only)…", 2500)
        server.spawn()
    return server.request({"image": str(image_path),
                           "debug_dir": str(run_dir) if run_dir else None})


def capture_to_run_dir(geometry: str) -> tuple[Path, float]:
    from . import capture

    image = capture.grab(geometry)
    run = new_run_dir()
    image.save(run / "capture.png")
    return run, time.perf_counter()


def has_text(text: str) -> bool:
    # manga-ocr emits dots/punctuation when there is no text at all
    return any(char.isalnum() for char in text)


def deliver(result: dict, args, run: Path) -> int:
    """Clipboard + notification (or popup) for a finished recognition."""
    from . import output

    text = result["text"]
    print(text)
    if not has_text(text):
        output.notify("okra", "No text recognized")
        return EXIT_NO_TEXT
    if not result.get("confident", True):
        # don't put a likely hallucination on the clipboard; show it as a hint
        output.notify("okra: no confident text", f"best guess: {text}")
        return EXIT_NO_TEXT
    if not args.no_copy:
        output.copy(text)
    if args.popup:
        save_correction(output.popup(text), text, run)
    else:
        output.notify("okra", text)
    return EXIT_OK


def save_correction(edited: str | None, text: str, run: Path) -> None:
    if not edited or edited == text:
        return
    from . import output

    output.copy(edited)
    (run / "corrected.txt").write_text(edited)  # ground truth for later tuning


def record_run(result: dict, run: Path, geometry: str, timings: dict) -> None:
    result.setdefault("timings", {}).update(timings)
    result["geometry"] = geometry
    (run / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))


def cmd_snap(args) -> int:
    from . import capture, output

    started = time.perf_counter()
    try:
        geometry = args.geometry or capture.select_region()
    except capture.Cancelled:
        return EXIT_CANCELLED
    selected = time.perf_counter()
    run, captured = capture_to_run_dir(geometry)
    result = recognize(run / "capture.png", run)
    record_run(result, run, geometry,
               {"select": round(selected - started, 3),
                "capture": round(captured - selected, 3),
                "total_after_select": round(time.perf_counter() - selected, 3)})
    if "error" in result:
        output.notify("okra: OCR failed", result["error"])
        print(result["error"], file=sys.stderr)
        return EXIT_FAILED
    return deliver(result, args, run)


def print_candidates(path: str, result: dict, with_tesseract: bool) -> None:
    from PIL import Image

    from .ocr import tesseract

    flag = "" if result.get("confident", True) else "  (LOW CONFIDENCE)"
    print(f"{path}\n  => {result['text']}{flag}   [{result['variant']}, {result['timings']}]")
    for candidate in result["candidates"]:
        print(f"     {candidate['variant']:>10} {candidate['score']:8.3f}  {candidate['text']}")
    if with_tesseract:
        print(f"     {'tesseract':>10} {'':8}  {tesseract(Image.open(path))}")


def cmd_file(args) -> int:
    for path in args.images:
        run = new_run_dir() if args.debug else None
        result = recognize(Path(path).resolve(), run)
        if "error" in result:
            print(f"{path}: ERROR {result['error']}")
            continue
        print_candidates(path, result, args.tesseract)
        if run:
            print(f"  debug: {run}")
    return EXIT_OK


def cmd_last(args) -> int:
    runs = sorted(RUNS.iterdir()) if RUNS.exists() else []
    if not runs:
        print("no runs yet")
        return EXIT_CANCELLED
    last = runs[-1]
    print(last)
    result = last / "result.json"
    if result.exists():
        print(result.read_text())
    return EXIT_OK


def cmd_serve(args) -> int:
    server.serve()
    return EXIT_OK


def cmd_stop(args) -> int:
    if server.is_running():
        server.request({"cmd": "stop"})
    return EXIT_OK


def add_snap_parser(sub) -> argparse.ArgumentParser:
    snap = sub.add_parser("snap", help="select a screen region and OCR it (default)")
    snap.add_argument("--popup", action="store_true", help="show an editable result window")
    snap.add_argument("--no-copy", action="store_true", help="don't touch the clipboard")
    snap.add_argument("--geometry", metavar="'X,Y WxH'",
                      help="capture this region instead of asking (grim/slurp format)")
    return snap


def add_file_parser(sub) -> None:
    files = sub.add_parser("file", help="OCR image files")
    files.add_argument("images", nargs="+")
    files.add_argument("--tesseract", action="store_true", help="also show Tesseract output")
    files.add_argument("--debug", action="store_true", help="save variants to a run dir")


def build_parser() -> tuple[argparse.ArgumentParser, argparse.ArgumentParser]:
    """Returns (top-level parser, snap parser); snap doubles as the default command."""
    parser = argparse.ArgumentParser(prog="okra", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd")
    snap = add_snap_parser(sub)
    add_file_parser(sub)
    sub.add_parser("last", help="show the most recent run")
    sub.add_parser("serve", help="run the OCR daemon in the foreground")
    sub.add_parser("stop", help="stop the OCR daemon")
    return parser, snap


COMMANDS = {"file": cmd_file, "last": cmd_last, "serve": cmd_serve, "stop": cmd_stop}


def main(argv=None) -> int:
    parser, snap = build_parser()
    args = parser.parse_args(argv)
    if args.cmd in (None, "snap"):
        return cmd_snap(snap.parse_args([]) if args.cmd is None else args)
    return COMMANDS[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
