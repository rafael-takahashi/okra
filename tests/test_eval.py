"""Tests for the offline scoring harness (tools/eval.py)."""

import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "okra_eval", Path(__file__).resolve().parent.parent / "tools" / "eval.py")
evaluate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluate)


@pytest.mark.parametrize("reference, hypothesis, expected", [
    ("あいう", "あいう", 0.0),
    ("あいう", "あXう", 1 / 3),   # substitution
    ("あいう", "あい", 1 / 3),    # deletion
    ("あいう", "あいうえ", 1 / 3),  # insertion
    ("あいう", "", 1.0),
    ("", "あ", 1.0),              # empty reference must not divide by zero
    ("", "", 0.0),
])
def test_cer_counts_character_edits(reference, hypothesis, expected):
    assert evaluate.cer(reference, hypothesis) == pytest.approx(expected)


def test_load_samples_reads_a_txt_sidecar(tmp_path):
    from .mocks import blank_image

    blank_image().save(tmp_path / "a.png")
    (tmp_path / "a.txt").write_text("あい\n")
    assert [text for _, text in evaluate.load_samples([tmp_path])] == ["あい"]


def test_load_samples_reads_truth_json(tmp_path):
    from .mocks import blank_image

    blank_image().save(tmp_path / "a.png")
    (tmp_path / "truth.json").write_text('{"a": "あい"}')
    assert [text for _, text in evaluate.load_samples([tmp_path])] == ["あい"]


def test_load_samples_strips_whitespace_from_the_reference(tmp_path):
    from .mocks import blank_image

    blank_image().save(tmp_path / "a.png")
    (tmp_path / "a.txt").write_text("あ い\nう")
    assert [text for _, text in evaluate.load_samples([tmp_path])] == ["あいう"]


def test_load_samples_skips_images_without_ground_truth(tmp_path):
    from .mocks import blank_image

    blank_image().save(tmp_path / "a.png")
    assert list(evaluate.load_samples([tmp_path])) == []


def test_print_means_averages_each_row(capsys):
    evaluate.print_means({"gray": [0.0, 0.5]})
    assert "0.250" in capsys.readouterr().out


def test_score_rows_lists_every_candidate_plus_the_chosen_reading(monkeypatch):
    from okra.ocr import Candidate, Result

    from .mocks import blank_image

    monkeypatch.setattr(evaluate, "tesseract", lambda image: None)
    result = Result("あい", "gray", [Candidate("gray", "あい", -0.01)])
    names = [name for name, _, _ in evaluate.score_rows(result, blank_image(), str)]
    assert names == ["gray", "CHOSEN", "tesseract"]


def test_report_sample_records_an_error_rate_for_every_row(monkeypatch, capsys, tmp_path):
    from okra.ocr import Candidate, Result

    from .mocks import blank_image

    image_path = tmp_path / "a.png"
    blank_image().save(image_path)
    monkeypatch.setattr(evaluate, "tesseract", lambda image: "あい")
    totals = {}
    result = Result("あい", "gray", [Candidate("gray", "あい", -0.01)])
    evaluate.report_sample(image_path, "あい", result, 0.5, str, totals)
    assert totals == {"gray": [0.0], "CHOSEN": [0.0], "tesseract": [0.0]}
    assert "ref: あい" in capsys.readouterr().out
