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


def _border_color(gray: Image.Image) -> int:
    a = np.asarray(gray)
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    return int(np.median(edge))


def _pad(gray: Image.Image, frac: float = 0.06) -> Image.Image:
    p = max(4, int(min(gray.size) * frac))
    return ImageOps.expand(gray, p, fill=_border_color(gray))


def _upscale_small(gray: Image.Image, min_h: int = 48) -> Image.Image:
    w, h = gray.size
    if min(w, h) >= min_h:
        return gray
    s = min_h / min(w, h)
    return gray.resize((round(w * s), round(h * s)), Image.LANCZOS)


def v_gray(img):
    return _pad(_upscale_small(img.convert("L")))


def v_inverted(img):
    return _pad(ImageOps.invert(_upscale_small(img.convert("L"))))


def v_contrast(img):
    """Stretch contrast and make text dark-on-light, the manga convention."""
    g = ImageOps.autocontrast(_upscale_small(img.convert("L")), cutoff=2)
    if _border_color(g) < 128:  # dark background -> assume light text
        g = ImageOps.invert(g)
    return _pad(g)


# `inverted` never beat the others in tools/eval.py and costs a decode per line;
# it stays defined for experiments.
VARIANTS = {"gray": v_gray, "contrast": v_contrast}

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


def agreement(best: "Candidate", cands: list["Candidate"]) -> float:
    others = [c.text for c in cands if c is not best and c.text]
    if not others:
        return 1.0
    return max(difflib.SequenceMatcher(None, best.text, o).ratio() for o in others)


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
        t = time.perf_counter()
        import torch
        from manga_ocr import MangaOcr
        from manga_ocr.ocr import post_process

        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
        self.torch = torch
        self.post_process = post_process
        self.m = MangaOcr()
        self.load_seconds = time.perf_counter() - t

    def recognize(self, images: list[Image.Image]) -> list[tuple[str, float]]:
        torch, m = self.torch, self.m
        px = m.processor([i.convert("RGB") for i in images], return_tensors="pt").pixel_values
        with torch.inference_mode():
            out = m.model.generate(px.to(m.model.device), max_length=300,
                                   output_scores=True, return_dict_in_generate=True)
        if getattr(out, "sequences_scores", None) is not None:
            # beam search (the model's default config): length-normalized log-prob
            scores = out.sequences_scores.tolist()
        else:
            steps = m.model.compute_transition_scores(out.sequences, out.scores,
                                                      normalize_logits=True)
            keep = out.sequences[:, 1:] != m.tokenizer.pad_token_id
            scores = [float(s[k].mean()) if k.any() else float("-inf")
                      for s, k in zip(steps, keep)]
        return [(self.post_process(m.tokenizer.decode(seq, skip_special_tokens=True)), score)
                for seq, score in zip(out.sequences, scores)]


def tesseract(img: Image.Image, vertical: bool = False) -> str | None:
    """Comparison engine for debugging; None if not installed."""
    if not shutil.which("tesseract"):
        return None
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        img.save(f.name)
        lang = "jpn_vert" if vertical else "jpn"
        r = subprocess.run(["tesseract", f.name, "-", "-l", lang, "--psm", "6"],
                           capture_output=True, text=True)
    return re.sub(r"\s+", "", r.stdout)


# ---------------------------------------------------------------- pipeline


class Recognizer:
    def __init__(self, variants: dict | None = None):
        self.engine = MangaOcrEngine()
        self.variants = variants or VARIANTS

    def run(self, img: Image.Image, debug_dir: str | None = None) -> Result:
        t0 = time.perf_counter()
        _, lines = layout.segment(img)
        regions = [c for box in lines for c in layout.chunks(layout.crop(img, box))] or [img]

        # jobs: (candidate name, image); candidates with several lines are joined
        jobs = [(n, fn(r)) for n, fn in self.variants.items() for r in regions]
        jobs.append(("loose", v_gray(img)))  # uncropped fallback if segmentation misfires
        t1 = time.perf_counter()
        outs = self.engine.recognize([im for _, im in jobs])
        t2 = time.perf_counter()

        grouped: dict[str, list[tuple[str, float]]] = {}
        for (name, _), out in zip(jobs, outs):
            grouped.setdefault(name, []).append(out)
        cands = [Candidate(n, "".join(t for t, _ in o), round(sum(s for _, s in o) / len(o), 4))
                 for n, o in grouped.items()]
        best = max((c for c in cands if c.text), key=lambda c: c.score, default=cands[0])
        res = Result(best.text, best.variant, cands,
                     {"preprocess": round(t1 - t0, 3), "ocr": round(t2 - t1, 3)})
        res.agreement = round(agreement(best, cands), 3)
        res.confident = best.score >= MIN_SCORE and res.agreement >= MIN_AGREEMENT
        if debug_dir:
            counts: dict[str, int] = {}
            for name, im in jobs:
                i = counts[name] = counts.get(name, 0) + 1
                im.save(os.path.join(debug_dir, f"{name}_{i}.png"))
        return res
