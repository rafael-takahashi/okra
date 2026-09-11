"""Japanese text recognition.

Primary engine is manga-ocr (ViT encoder + BERT-ja decoder trained on manga):
it handles stylized fonts, outlines, busy backgrounds and vertical text far
better than Tesseract, and needs no separate detection stage when the user
has already boxed the text.

Game screenshots vary a lot, so each capture is expanded into several
preprocessed variants that are decoded in one batch; the candidate with the
highest mean token log-probability wins. Every variant and its score are
kept so failures can be inspected (see `okra last`).
"""

import difflib
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field

import numpy as np
from PIL import Image, ImageOps

from . import layout

# ---------------------------------------------------------------- variants


def border_color(gray: Image.Image) -> int:
    pixels = np.asarray(gray)
    edge = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
    return int(np.median(edge))


def pad(gray: Image.Image, frac: float = 0.06) -> Image.Image:
    """Breathing room in the border's own colour: the model expects a margin."""
    width = max(4, int(min(gray.size) * frac))
    return ImageOps.expand(gray, width, fill=border_color(gray))


def upscale_small(gray: Image.Image, min_side: int = 48) -> Image.Image:
    width, height = gray.size
    if min(width, height) >= min_side:
        return gray
    scale = min_side / min(width, height)
    return gray.resize((round(width * scale), round(height * scale)), Image.LANCZOS)


def v_gray(image: Image.Image) -> Image.Image:
    return pad(upscale_small(image.convert("L")))


def v_inverted(image: Image.Image) -> Image.Image:
    return pad(ImageOps.invert(upscale_small(image.convert("L"))))


def v_contrast(image: Image.Image) -> Image.Image:
    """Stretch contrast and make text dark-on-light, the manga convention."""
    gray = ImageOps.autocontrast(upscale_small(image.convert("L")), cutoff=2)
    if border_color(gray) < 128:  # dark background -> assume light text
        gray = ImageOps.invert(gray)
    return pad(gray)


# `inverted` never beat the others in tools/eval.py and costs a decode per line;
# it stays defined for experiments.
VARIANTS = {"gray": v_gray, "contrast": v_contrast}
LOOSE_VARIANT = "loose"  # uncropped fallback, in case segmentation misfires

# ------------------------------------------------------------------ result


@dataclass
class Candidate:
    variant: str
    text: str
    score: float  # mean token log-prob; closer to 0 = more confident


# On texture/noise the model hallucinates fluent Japanese, and its own score
# is only a weak tell (-0.03..-0.09 on garbage vs >= -0.02 on real text).
# The strong tell is disagreement: real text reads the same whatever the
# preprocessing, noise reads differently every time.
MIN_SCORE = -0.05
MIN_AGREEMENT = 0.5  # best candidate's max similarity to any other candidate


def agreement(best: Candidate, candidates: list[Candidate]) -> float:
    others = [c.text for c in candidates if c is not best and c.text]
    if not others:
        return 1.0
    return max(difflib.SequenceMatcher(None, best.text, other).ratio() for other in others)


def is_confident(best: Candidate, agreement_ratio: float) -> bool:
    return best.score >= MIN_SCORE and agreement_ratio >= MIN_AGREEMENT


@dataclass
class Result:
    text: str
    variant: str
    candidates: list[Candidate] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    agreement: float = 1.0
    confident: bool = True

    def to_dict(self):
        return asdict(self)


# ------------------------------------------------------------------ engines


class MangaOcrEngine:
    def __init__(self):
        started = time.perf_counter()
        import torch
        from manga_ocr import MangaOcr
        from manga_ocr.ocr import post_process

        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
        self.torch = torch
        self.post_process = post_process
        self.manga_ocr = MangaOcr()
        self.load_seconds = time.perf_counter() - started

    def decode(self, images: list[Image.Image]):
        pixels = self.manga_ocr.processor([i.convert("RGB") for i in images],
                                          return_tensors="pt").pixel_values
        with self.torch.inference_mode():
            return self.manga_ocr.model.generate(pixels.to(self.manga_ocr.model.device),
                                                 max_length=300, output_scores=True,
                                                 return_dict_in_generate=True)

    def sequence_scores(self, generated) -> list[float]:
        """One length-normalized log-prob per sequence."""
        if getattr(generated, "sequences_scores", None) is not None:
            return generated.sequences_scores.tolist()  # beam search: already normalized
        model, tokenizer = self.manga_ocr.model, self.manga_ocr.tokenizer
        steps = model.compute_transition_scores(generated.sequences, generated.scores,
                                                normalize_logits=True)
        keep = generated.sequences[:, 1:] != tokenizer.pad_token_id
        return [float(step[mask].mean()) if mask.any() else float("-inf")
                for step, mask in zip(steps, keep)]

    def recognize(self, images: list[Image.Image]) -> list[tuple[str, float]]:
        generated = self.decode(images)
        tokenizer = self.manga_ocr.tokenizer
        return [(self.post_process(tokenizer.decode(sequence, skip_special_tokens=True)), score)
                for sequence, score in zip(generated.sequences, self.sequence_scores(generated))]


def tesseract(image: Image.Image, vertical: bool = False) -> str | None:
    """Comparison engine for debugging; None if not installed."""
    if not shutil.which("tesseract"):
        return None
    with tempfile.NamedTemporaryFile(suffix=".png") as file:
        image.save(file.name)
        lang = "jpn_vert" if vertical else "jpn"
        completed = subprocess.run(["tesseract", file.name, "-", "-l", lang, "--psm", "6"],
                                   capture_output=True, text=True)
    return re.sub(r"\s+", "", completed.stdout)


# ---------------------------------------------------------------- pipeline


def text_regions(image: Image.Image) -> list[Image.Image]:
    """The pieces to recognize: each detected line, cut down to readable chunks."""
    _, lines = layout.segment(image)
    regions = [chunk for box in lines for chunk in layout.chunks(layout.crop(image, box))]
    return regions or [image]


def build_jobs(image: Image.Image, variants: dict) -> list[tuple[str, Image.Image]]:
    regions = text_regions(image)
    jobs = [(name, preprocess(region)) for name, preprocess in variants.items()
            for region in regions]
    jobs.append((LOOSE_VARIANT, v_gray(image)))
    return jobs


def collect_candidates(jobs, decoded: list[tuple[str, float]]) -> list[Candidate]:
    """One candidate per variant: its regions joined, its scores averaged."""
    grouped: dict[str, list[tuple[str, float]]] = {}
    for (name, _), output in zip(jobs, decoded):
        grouped.setdefault(name, []).append(output)
    return [Candidate(name, "".join(text for text, _ in outputs),
                      round(sum(score for _, score in outputs) / len(outputs), 4))
            for name, outputs in grouped.items()]


def save_debug_images(jobs, debug_dir: str) -> None:
    counts: dict[str, int] = {}
    for name, image in jobs:
        index = counts[name] = counts.get(name, 0) + 1
        image.save(os.path.join(debug_dir, f"{name}_{index}.png"))


class Recognizer:
    def __init__(self, variants: dict | None = None, engine=None):
        self.engine = engine or MangaOcrEngine()
        self.variants = variants or VARIANTS

    def run(self, image: Image.Image, debug_dir: str | None = None) -> Result:
        started = time.perf_counter()
        jobs = build_jobs(image, self.variants)
        prepared = time.perf_counter()
        decoded = self.engine.recognize([image for _, image in jobs])
        finished = time.perf_counter()

        candidates = collect_candidates(jobs, decoded)
        best = max((c for c in candidates if c.text), key=lambda c: c.score,
                   default=candidates[0])
        result = Result(best.text, best.variant, candidates,
                        {"preprocess": round(prepared - started, 3),
                         "ocr": round(finished - prepared, 3)})
        result.agreement = round(agreement(best, candidates), 3)
        result.confident = is_confident(best, result.agreement)
        if debug_dir:
            save_debug_images(jobs, debug_dir)
        return result
