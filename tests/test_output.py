import pytest

from okra import output

from .mocks import FakeProcess, SubprocessRecorder


@pytest.fixture
def commands(monkeypatch):
    recorder = SubprocessRecorder()
    monkeypatch.setattr(output, "subprocess", recorder)
    monkeypatch.setattr(output.shutil, "which", lambda name: f"/usr/bin/{name}")
    return recorder


def test_copy_sends_the_text_to_the_wayland_clipboard(commands):
    output.copy("あい")
    assert commands.commands == [["wl-copy"]]
    assert commands.inputs == ["あい".encode()]


def test_notify_passes_the_title_and_body_to_notify_send(commands):
    output.notify("okra", "あい")
    assert commands.commands[0][:3] == ["notify-send", "-a", "okra"]
    assert commands.commands[0][-2:] == ["okra", "あい"]


def test_notify_is_a_no_op_when_notify_send_is_missing(commands, monkeypatch):
    monkeypatch.setattr(output.shutil, "which", lambda name: None)
    output.notify("okra", "あい")
    assert commands.commands == []


def test_popup_returns_none_when_zenity_is_missing(monkeypatch):
    monkeypatch.setattr(output.shutil, "which", lambda name: None)
    assert output.popup("あい") is None


def test_popup_returns_the_edited_text(monkeypatch):
    recorder = SubprocessRecorder(FakeProcess(returncode=0, stdout="あいうえ\n".encode()))
    monkeypatch.setattr(output, "subprocess", recorder)
    monkeypatch.setattr(output.shutil, "which", lambda name: "/usr/bin/zenity")
    assert output.popup("あい") == "あいうえ"


def test_popup_returns_none_when_dismissed(monkeypatch):
    recorder = SubprocessRecorder(FakeProcess(returncode=1, stdout=b""))
    monkeypatch.setattr(output, "subprocess", recorder)
    monkeypatch.setattr(output.shutil, "which", lambda name: "/usr/bin/zenity")
    assert output.popup("あい") is None
