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


def cer(reference: str, hypothesis: str) -> float:
    """Character error rate: Levenshtein distance normalized by reference length."""
    previous = list(range(len(hypothesis) + 1))
    for row, want in enumerate(reference, 1):
        current = [row]
        for column, got in enumerate(hypothesis, 1):
            current.append(min(previous[column] + 1, current[column - 1] + 1,
                               previous[column - 1] + (want != got)))
        previous = current
    return previous[-1] / max(1, len(reference))


def load_samples(dirs):
    for directory in dirs:
        directory = Path(directory)
        truth_file = directory / "truth.json"
        truth = json.loads(truth_file.read_text()) if truth_file.exists() else {}
        for image_path in sorted(directory.glob("*.png")):
            sidecar = image_path.with_suffix(".txt")
            reference = sidecar.read_text().strip() if sidecar.exists() else truth.get(image_path.stem)
            if reference is not None:
                yield image_path, "".join(reference.split())


def score_rows(result, image, post_process) -> list[tuple[str, str, float | None]]:
    rows = [(c.variant, c.text, c.score) for c in result.candidates]
    rows.append(("CHOSEN", result.text, None))
    rows.append(("tesseract", post_process(tesseract(image) or ""), None))
    return rows


def report_sample(image_path, reference, result, elapsed, post_process, totals) -> None:
    print(f"\n{image_path.name}  ({elapsed:.2f}s)  ref: {reference}")
    image = Image.open(image_path).convert("RGB")
    for name, text, score in score_rows(result, image, post_process):
        error = cer(reference, text)
        totals.setdefault(name, []).append(error)
        shown = f"{score:7.3f}" if score is not None else " " * 7
        print(f"  {name:>10} cer={error:5.2f} {shown}  {text}")


def print_means(totals: dict[str, list[float]]) -> None:
    print("\nmean CER:")
    for name, errors in totals.items():
        print(f"  {name:>10} {sum(errors) / len(errors):.3f}")


def main():
    from manga_ocr.ocr import post_process

    dirs = sys.argv[1:] or [Path(__file__).resolve().parent.parent / "samples" / "synthetic"]
    recognizer = Recognizer()
    totals: dict[str, list[float]] = {}
    for image_path, reference in load_samples(dirs):
        reference = post_process(reference)  # same normalization the model output gets
        image = Image.open(image_path).convert("RGB")
        started = time.perf_counter()
        result = recognizer.run(image)
        report_sample(image_path, reference, result, time.perf_counter() - started,
                      post_process, totals)
    print_means(totals)


if __name__ == "__main__":
    main()
