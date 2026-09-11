"""Centralized test doubles.

Every fake lives here rather than inline in a test, so a change to a
collaborator's shape is fixed in one place.
"""

from dataclasses import dataclass, field

from PIL import Image, ImageDraw

from okra.ocr import Result


class FakeEngine:
    """Stands in for MangaOcrEngine: returns scripted readings, records inputs."""

    def __init__(self, texts=("テスト",), score=-0.01, scores=None):
        self.texts = list(texts)
        self.score = score
        self.scores = list(scores) if scores else None
        self.batches: list[list[Image.Image]] = []

    def recognize(self, images):
        self.batches.append(list(images))
        readings = []
        for index in range(len(images)):
            text = self.texts[index % len(self.texts)]
            score = self.scores[index % len(self.scores)] if self.scores else self.score
            readings.append((text, score))
        return readings


@dataclass
class FakeLoadedEngine:
    """Stands in for the engine handle a Recognizer exposes."""

    load_seconds: float = 1.5


class FakeRecognizer:
    """Stands in for ocr.Recognizer in daemon tests."""

    def __init__(self, text="テスト", error=None):
        self.engine = FakeLoadedEngine()
        self.text = text
        self.error = error
        self.calls: list[tuple] = []

    def run(self, image, debug_dir=None) -> Result:
        self.calls.append((image, debug_dir))
        if self.error:
            raise self.error
        return Result(self.text, "gray")


@dataclass
class FakeProcess:
    """Stands in for subprocess.CompletedProcess / Popen handles."""

    returncode: int = 0
    stdout: object = ""
    stderr: object = ""


class SubprocessRecorder:
    """Stands in for the subprocess module: records commands, returns canned results."""

    def __init__(self, result: FakeProcess | None = None):
        self.result = result or FakeProcess()
        self.commands: list[list[str]] = []
        self.inputs: list[object] = []

    def run(self, command, **kwargs) -> FakeProcess:
        self.commands.append(command)
        self.inputs.append(kwargs.get("input"))
        return self.result

    def Popen(self, command, **kwargs) -> FakeProcess:  # noqa: N802 - mirrors subprocess
        self.commands.append(command)
        return self.result


@dataclass
class FakeSnapArgs:
    """Stands in for the argparse namespace `snap` produces."""

    geometry: str | None = "0,0 10x10"
    popup: bool = False
    no_copy: bool = False


@dataclass
class OutputRecorder:
    """Stands in for okra.output: records what the user would have been shown."""

    popup_reply: str | None = None
    copied: list[str] = field(default_factory=list)
    notifications: list[tuple[str, str]] = field(default_factory=list)

    def copy(self, text: str) -> None:
        self.copied.append(text)

    def notify(self, title: str, body: str = "", timeout_ms: int = 4000) -> None:
        self.notifications.append((title, body))

    def popup(self, text: str) -> str | None:
        return self.popup_reply


def blank_image(width=80, height=40, color=255) -> Image.Image:
    return Image.new("RGB", (width, height), (color,) * 3)


def glyph_image(rows=1, glyphs=3, size=12, gap=6, margin=8) -> Image.Image:
    """Black squares on white: a predictable stand-in for rows of characters."""
    width = margin * 2 + glyphs * size + (glyphs - 1) * gap
    height = margin * 2 + rows * size + (rows - 1) * gap
    image = blank_image(width, height)
    draw = ImageDraw.Draw(image)
    for row in range(rows):
        top = margin + row * (size + gap)
        for glyph in range(glyphs):
            left = margin + glyph * (size + gap)
            draw.rectangle([left, top, left + size - 1, top + size - 1], fill=(0, 0, 0))
    return image


@dataclass
class FakeGenerated:
    """Stands in for a transformers generate() result."""

    sequences: object = None
    scores: object = None
    sequences_scores: object = None


class FakeTensor(list):
    """A list that answers tolist(), as the scoring code expects of a tensor."""

    def tolist(self):
        return list(self)


class FakeMangaOcr:
    """Stands in for the manga_ocr handle: only what the scoring path touches."""

    def __init__(self, transition_scores=None, pad_token_id=0):
        self.tokenizer = type("Tokenizer", (), {"pad_token_id": pad_token_id})()
        self.model = type("Model", (), {
            "compute_transition_scores": lambda _self, *args, **kwargs: transition_scores,
        })()
