import numpy as np
import pytest
from PIL import Image

from okra import ocr

from .mocks import FakeEngine, blank_image, glyph_image


def test_border_color_reads_the_edge_not_the_middle():
    image = Image.new("L", (10, 10), 200)
    image.paste(Image.new("L", (4, 4), 0), (3, 3))
    assert ocr.border_color(image) == 200


def test_pad_grows_the_image_on_every_side():
    padded = ocr.pad(Image.new("L", (100, 100), 255))
    assert padded.size == (112, 112)


def test_pad_uses_at_least_four_pixels_on_tiny_images():
    assert ocr.pad(Image.new("L", (10, 10), 255)).size == (18, 18)


def test_upscale_small_lifts_the_short_side_to_the_minimum():
    assert ocr.upscale_small(Image.new("L", (100, 12)), min_side=48).size == (400, 48)


def test_upscale_small_leaves_a_large_image_untouched():
    image = Image.new("L", (100, 80))
    assert ocr.upscale_small(image, min_side=48) is image


def test_v_gray_returns_a_padded_grayscale_image():
    assert ocr.v_gray(blank_image(60, 60)).mode == "L"


def test_v_contrast_inverts_light_text_on_a_dark_background():
    dark = Image.new("RGB", (60, 60), (10, 10, 10))
    dark.paste(Image.new("RGB", (20, 20), (240, 240, 240)), (20, 20))
    assert ocr.border_color(ocr.v_contrast(dark)) > 128


def test_v_inverted_flips_the_image():
    white = blank_image(60, 60)
    assert ocr.border_color(ocr.v_inverted(white)) == 0


def test_agreement_is_one_when_there_is_nothing_to_compare_against():
    only = ocr.Candidate("gray", "あ", -0.01)
    assert ocr.agreement(only, [only]) == 1.0


def test_agreement_is_one_for_identical_readings():
    best = ocr.Candidate("gray", "あい", -0.01)
    other = ocr.Candidate("contrast", "あい", -0.02)
    assert ocr.agreement(best, [best, other]) == 1.0


def test_agreement_is_zero_for_completely_different_readings():
    best = ocr.Candidate("gray", "あい", -0.01)
    other = ocr.Candidate("contrast", "をん", -0.02)
    assert ocr.agreement(best, [best, other]) == 0.0


def test_agreement_takes_the_closest_of_several_readings():
    best = ocr.Candidate("gray", "あい", -0.01)
    near = ocr.Candidate("contrast", "あん", -0.02)
    far = ocr.Candidate("loose", "をん", -0.03)
    assert ocr.agreement(best, [best, near, far]) == 0.5


def test_agreement_ignores_empty_readings():
    best = ocr.Candidate("gray", "あい", -0.01)
    empty = ocr.Candidate("contrast", "", -0.02)
    assert ocr.agreement(best, [best, empty]) == 1.0


@pytest.mark.parametrize("score, ratio, confident", [
    (-0.01, 1.0, True),
    (-0.9, 1.0, False),          # fluent-sounding but improbable
    (-0.01, 0.1, False),         # variants disagree: likely hallucinated
    (ocr.MIN_SCORE, ocr.MIN_AGREEMENT, True),  # exactly on the thresholds
])
def test_is_confident_applies_both_thresholds(score, ratio, confident):
    assert ocr.is_confident(ocr.Candidate("gray", "あ", score), ratio) is confident


def test_result_to_dict_includes_the_candidates():
    result = ocr.Result("あ", "gray", [ocr.Candidate("gray", "あ", -0.01)])
    assert result.to_dict()["candidates"] == [{"variant": "gray", "text": "あ", "score": -0.01}]


def test_text_regions_falls_back_to_the_whole_image_when_nothing_is_found():
    blank = blank_image()
    assert ocr.text_regions(blank) == [blank]


def test_text_regions_returns_one_region_per_detected_line():
    assert len(ocr.text_regions(glyph_image(rows=2, glyphs=3, gap=10))) == 2


def test_build_jobs_covers_every_variant_plus_the_loose_fallback():
    jobs = ocr.build_jobs(glyph_image(), ocr.VARIANTS)
    names = [name for name, _ in jobs]
    assert names.count(ocr.LOOSE_VARIANT) == 1
    assert set(names) == set(ocr.VARIANTS) | {ocr.LOOSE_VARIANT}


def test_collect_candidates_joins_regions_and_averages_their_scores():
    jobs = [("gray", None), ("gray", None)]
    decoded = [("あ", -0.02), ("い", -0.04)]
    assert ocr.collect_candidates(jobs, decoded) == [ocr.Candidate("gray", "あい", -0.03)]


def test_collect_candidates_keeps_one_candidate_per_variant():
    jobs = [("gray", None), ("contrast", None)]
    decoded = [("あ", -0.01), ("い", -0.02)]
    assert [c.variant for c in ocr.collect_candidates(jobs, decoded)] == ["gray", "contrast"]


def test_save_debug_images_numbers_each_variant_from_one(tmp_path):
    jobs = [("gray", blank_image()), ("gray", blank_image()), ("loose", blank_image())]
    ocr.save_debug_images(jobs, str(tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["gray_1.png", "gray_2.png", "loose_1.png"]


def test_run_picks_the_reading_and_reports_timings():
    recognizer = ocr.Recognizer(engine=FakeEngine(texts=["あい"]))
    result = recognizer.run(glyph_image())
    assert result.text == "あい"
    assert set(result.timings) == {"preprocess", "ocr"}


def test_run_marks_agreeing_variants_confident():
    recognizer = ocr.Recognizer(engine=FakeEngine(texts=["あい"], score=-0.001))
    assert recognizer.run(glyph_image()).confident


def test_run_rejects_variants_that_disagree():
    engine = FakeEngine(texts=["あいうえお", "かきくけこ", "さしすせそ"], score=-0.001)
    result = ocr.Recognizer(engine=engine).run(glyph_image())
    assert not result.confident
    assert result.agreement < ocr.MIN_AGREEMENT


def test_run_rejects_an_improbable_reading():
    recognizer = ocr.Recognizer(engine=FakeEngine(texts=["あい"], score=-5.0))
    assert not recognizer.run(glyph_image()).confident


def test_run_decodes_every_job_in_one_batch():
    engine = FakeEngine()
    recognizer = ocr.Recognizer(engine=engine)
    recognizer.run(glyph_image())
    assert len(engine.batches) == 1


def test_run_writes_debug_images_only_when_asked(tmp_path):
    recognizer = ocr.Recognizer(engine=FakeEngine())
    recognizer.run(glyph_image())
    assert list(tmp_path.iterdir()) == []
    recognizer.run(glyph_image(), str(tmp_path))
    assert list(tmp_path.iterdir())


def test_run_survives_a_reading_that_is_entirely_empty():
    recognizer = ocr.Recognizer(engine=FakeEngine(texts=[""]))
    assert recognizer.run(blank_image()).text == ""


def test_tesseract_returns_none_when_not_installed(monkeypatch):
    monkeypatch.setattr(ocr.shutil, "which", lambda name: None)
    assert ocr.tesseract(blank_image()) is None


def _engine_with(manga_ocr) -> ocr.MangaOcrEngine:
    """A MangaOcrEngine without its (torch-loading) constructor."""
    engine = object.__new__(ocr.MangaOcrEngine)
    engine.manga_ocr = manga_ocr
    return engine


def test_sequence_scores_uses_beam_search_scores_when_present():
    from .mocks import FakeGenerated, FakeMangaOcr, FakeTensor

    generated = FakeGenerated(sequences_scores=FakeTensor([-0.01, -0.2]))
    assert _engine_with(FakeMangaOcr()).sequence_scores(generated) == [-0.01, -0.2]


def test_sequence_scores_averages_token_scores_without_beam_search():
    from .mocks import FakeGenerated, FakeMangaOcr

    transitions = np.array([[-0.2, -0.4], [-1.0, -3.0]])
    generated = FakeGenerated(sequences=np.array([[1, 5, 6], [1, 7, 8]]), scores=None)
    scores = _engine_with(FakeMangaOcr(transitions)).sequence_scores(generated)
    assert scores == [pytest.approx(-0.3), pytest.approx(-2.0)]


def test_sequence_scores_reports_an_all_padding_sequence_as_impossible():
    from .mocks import FakeGenerated, FakeMangaOcr

    transitions = np.array([[-0.2, -0.4]])
    generated = FakeGenerated(sequences=np.array([[1, 0, 0]]), scores=None)
    assert _engine_with(FakeMangaOcr(transitions)).sequence_scores(generated) == [float("-inf")]
