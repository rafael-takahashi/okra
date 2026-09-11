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


def new_run_dir() -> Path:
    d = RUNS / datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
    d.mkdir(parents=True)
    for old in sorted(RUNS.iterdir())[:-KEEP_RUNS]:
        shutil.rmtree(old, ignore_errors=True)
    return d


def recognize(image_path: Path, run_dir: Path | None) -> dict:
    if not server.is_running():
        from . import output
        output.notify("okra", "Loading OCR model (first run only)…", 2500)
        server.spawn()
    return server.request({"image": str(image_path), "debug_dir": str(run_dir) if run_dir else None})


def cmd_snap(args) -> int:
    from . import capture, output

    t0 = time.perf_counter()
    try:
        geom = args.geometry or capture.select_region()
    except capture.Cancelled:
        return 1
    t_sel = time.perf_counter()
    img = capture.grab(geom)
    run = new_run_dir()
    img.save(run / "capture.png")
    t_cap = time.perf_counter()

    res = recognize(run / "capture.png", run)
    t_ocr = time.perf_counter()
    res.setdefault("timings", {}).update(
        {"select": round(t_sel - t0, 3), "capture": round(t_cap - t_sel, 3),
         "total_after_select": round(t_ocr - t_sel, 3)})
    res["geometry"] = geom
    (run / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))

    if "error" in res:
        output.notify("okra: OCR failed", res["error"])
        print(res["error"], file=sys.stderr)
        return 2
    text = res["text"]
    print(text)
    # manga-ocr emits dots/punctuation when there is no text at all
    if not any(ch.isalnum() for ch in text):
        output.notify("okra", "No text recognized")
        return 3
    if not res.get("confident", True):
        # don't put a likely hallucination on the clipboard; show it as a hint
        output.notify("okra: no confident text", f"best guess: {text}")
        return 3
    if not args.no_copy:
        output.copy(text)
    if args.popup:
        edited = output.popup(text)
        if edited and edited != text:
            output.copy(edited)
            (run / "corrected.txt").write_text(edited)  # ground truth for later tuning
    else:
        output.notify("okra", text)
    return 0


def cmd_file(args) -> int:
    from PIL import Image

    from .ocr import tesseract

    for p in args.images:
        run = new_run_dir() if args.debug else None
        res = recognize(Path(p).resolve(), run)
        if "error" in res:
            print(f"{p}: ERROR {res['error']}")
            continue
        flag = "" if res.get("confident", True) else "  (LOW CONFIDENCE)"
        print(f"{p}\n  => {res['text']}{flag}   [{res['variant']}, {res['timings']}]")
        for c in res["candidates"]:
            print(f"     {c['variant']:>10} {c['score']:8.3f}  {c['text']}")
        if args.tesseract:
            print(f"     {'tesseract':>10} {'':8}  {tesseract(Image.open(p))}")
        if run:
            print(f"  debug: {run}")
    return 0


def cmd_last(args) -> int:
    runs = sorted(RUNS.iterdir()) if RUNS.exists() else []
    if not runs:
        print("no runs yet")
        return 1
    last = runs[-1]
    print(last)
    res = last / "result.json"
    if res.exists():
        print(res.read_text())
    return 0


def cmd_stop(args) -> int:
    if server.is_running():
        server.request({"cmd": "stop"})
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="okra", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    s = sub.add_parser("snap", help="select a screen region and OCR it (default)")
    s.add_argument("--popup", action="store_true", help="show an editable result window")
    s.add_argument("--no-copy", action="store_true", help="don't touch the clipboard")
    s.add_argument("--geometry", metavar="'X,Y WxH'",
                   help="capture this region instead of asking (grim/slurp format)")
    f = sub.add_parser("file", help="OCR image files")
    f.add_argument("images", nargs="+")
    f.add_argument("--tesseract", action="store_true", help="also show Tesseract output")
    f.add_argument("--debug", action="store_true", help="save variants to a run dir")
    sub.add_parser("last", help="show the most recent run")
    sub.add_parser("serve", help="run the OCR daemon in the foreground")
    sub.add_parser("stop", help="stop the OCR daemon")

    args = ap.parse_args(argv)
    if args.cmd in (None, "snap"):
        if args.cmd is None:
            args = s.parse_args([])
        return cmd_snap(args)
    if args.cmd == "serve":
        server.serve()
        return 0
    return {"file": cmd_file, "last": cmd_last, "stop": cmd_stop}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
