import pytest

from okra import capture

from .mocks import FakeProcess, SubprocessRecorder, blank_image


def png_bytes() -> bytes:
    import io

    buffer = io.BytesIO()
    blank_image(8, 8).save(buffer, format="PNG")
    return buffer.getvalue()


def test_select_region_returns_the_geometry_slurp_printed(monkeypatch):
    monkeypatch.setattr(capture, "subprocess",
                        SubprocessRecorder(FakeProcess(0, "10,20 300x40\n")))
    assert capture.select_region() == "10,20 300x40"


def test_select_region_raises_when_the_user_escapes(monkeypatch):
    monkeypatch.setattr(capture, "subprocess", SubprocessRecorder(FakeProcess(1, "")))
    with pytest.raises(capture.Cancelled):
        capture.select_region()


def test_select_region_raises_on_an_empty_selection(monkeypatch):
    monkeypatch.setattr(capture, "subprocess", SubprocessRecorder(FakeProcess(0, "  \n")))
    with pytest.raises(capture.Cancelled):
        capture.select_region()


def test_grab_decodes_the_png_grim_wrote(monkeypatch):
    monkeypatch.setattr(capture, "subprocess", SubprocessRecorder(FakeProcess(0, png_bytes())))
    image = capture.grab("0,0 8x8")
    assert image.size == (8, 8)
    assert image.mode == "RGB"


def test_grab_asks_grim_for_the_requested_geometry(monkeypatch):
    recorder = SubprocessRecorder(FakeProcess(0, png_bytes()))
    monkeypatch.setattr(capture, "subprocess", recorder)
    capture.grab("10,20 300x40")
    assert recorder.commands[0][:3] == ["grim", "-g", "10,20 300x40"]
