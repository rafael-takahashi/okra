"""Score every preprocessing variant (and Tesseract) against ground truth.

Usage: python tools/eval.py [samples_dir ...]   (default: samples/synthetic)

A sample is IMG.png plus either IMG.txt or an entry in the dir's truth.json.
Runs in-process (no daemon) so edits to okra/ocr.py take effect immediately.
"""

import json
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from okra.ocr import Recognizer, tesseract  # noqa: E402


def cer(ref: str, hyp: str) -> float:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1] / max(1, len(ref))


def load(dirs):
    for d in dirs:
        d = Path(d)
        truth = json.loads((d / "truth.json").read_text()) if (d / "truth.json").exists() else {}
        for img in sorted(d.glob("*.png")):
            txt = img.with_suffix(".txt")
            ref = txt.read_text().strip() if txt.exists() else truth.get(img.stem)
            if ref is not None:
                yield img, "".join(ref.split())


def main():
    from manga_ocr.ocr import post_process

    dirs = sys.argv[1:] or [Path(__file__).resolve().parent.parent / "samples" / "synthetic"]
    rec = Recognizer()
    totals: dict[str, list[float]] = {}
    for img_path, ref in load(dirs):
        ref = post_process(ref)  # same normalization as the model output (full-width etc.)
        img = Image.open(img_path).convert("RGB")
        t = time.perf_counter()
        res = rec.run(img)
        dt = time.perf_counter() - t
        print(f"\n{img_path.name}  ({dt:.2f}s)  ref: {ref}")
        rows = [(c.variant, c.text, c.score) for c in res.candidates]
        rows.append(("CHOSEN", res.text, None))
        rows.append(("tesseract", post_process(tesseract(img) or ""), None))
        for name, text, score in rows:
            e = cer(ref, text)
            totals.setdefault(name, []).append(e)
            s = f"{score:7.3f}" if score is not None else " " * 7
            print(f"  {name:>10} cer={e:5.2f} {s}  {text}")
    print("\nmean CER:")
    for name, errs in totals.items():
        print(f"  {name:>10} {sum(errs) / len(errs):.3f}")


if __name__ == "__main__":
    main()
