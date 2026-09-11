import argparse
import json

import pytest

from okra import cli

from .mocks import FakeSnapArgs, OutputRecorder


@pytest.fixture
def runs_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "RUNS", tmp_path / "runs")
    return tmp_path / "runs"


@pytest.fixture
def recorder(monkeypatch):
    """Replace okra.output wherever cli imports it lazily."""
    from okra import output

    recorded = OutputRecorder()
    for name in ("copy", "notify", "popup"):
        monkeypatch.setattr(output, name, getattr(recorded, name))
    return recorded


def test_new_run_dir_creates_a_fresh_timestamped_dir(runs_dir):
    assert cli.new_run_dir().exists()


def test_new_run_dir_prunes_runs_beyond_the_limit(runs_dir, monkeypatch):
    monkeypatch.setattr(cli, "KEEP_RUNS", 2)
    made = [cli.new_run_dir() for _ in range(4)]
    assert len(list(runs_dir.iterdir())) <= 3
    assert made[-1].exists()


@pytest.mark.parametrize("text, expected", [
    ("あい", True),
    ("", False),
    ("...", False),     # what manga-ocr emits on an empty region
    ("。。。", False),
])
def test_has_text_rejects_punctuation_only_readings(text, expected):
    assert cli.has_text(text) is expected


def test_record_run_writes_the_result_with_geometry_and_timings(tmp_path):
    result = {"text": "あ"}
    cli.record_run(result, tmp_path, "0,0 10x10", {"select": 0.1})
    written = json.loads((tmp_path / "result.json").read_text())
    assert written["geometry"] == "0,0 10x10"
    assert written["timings"] == {"select": 0.1}


def test_record_run_keeps_timings_the_daemon_already_reported(tmp_path):
    result = {"text": "あ", "timings": {"ocr": 0.4}}
    cli.record_run(result, tmp_path, "0,0 10x10", {"select": 0.1})
    assert json.loads((tmp_path / "result.json").read_text())["timings"] == {
        "ocr": 0.4, "select": 0.1}


def test_deliver_copies_a_confident_reading(tmp_path, recorder):
    code = cli.deliver({"text": "あい", "confident": True}, FakeSnapArgs(), tmp_path)
    assert code == cli.EXIT_OK
    assert recorder.copied == ["あい"]


def test_deliver_notifies_instead_of_copying_when_nothing_was_read(tmp_path, recorder):
    code = cli.deliver({"text": "...", "confident": True}, FakeSnapArgs(), tmp_path)
    assert code == cli.EXIT_NO_TEXT
    assert recorder.copied == []


def test_deliver_withholds_a_low_confidence_reading_from_the_clipboard(tmp_path, recorder):
    code = cli.deliver({"text": "あい", "confident": False}, FakeSnapArgs(), tmp_path)
    assert code == cli.EXIT_NO_TEXT
    assert recorder.copied == []
    assert "best guess" in recorder.notifications[0][1]


def test_deliver_respects_no_copy(tmp_path, recorder):
    cli.deliver({"text": "あい"}, FakeSnapArgs(no_copy=True), tmp_path)
    assert recorder.copied == []


def test_deliver_shows_a_popup_instead_of_a_notification(tmp_path, recorder):
    cli.deliver({"text": "あい"}, FakeSnapArgs(popup=True), tmp_path)
    assert recorder.notifications == []


def test_deliver_saves_a_popup_correction_as_ground_truth(tmp_path, recorder):
    recorder.popup_reply = "あいうえ"
    cli.deliver({"text": "あい"}, FakeSnapArgs(popup=True), tmp_path)
    assert (tmp_path / "corrected.txt").read_text() == "あいうえ"
    assert recorder.copied == ["あい", "あいうえ"]


@pytest.mark.parametrize("edited", [None, "", "あい"])
def test_save_correction_ignores_a_dismissed_or_unchanged_popup(tmp_path, recorder, edited):
    cli.save_correction(edited, "あい", tmp_path)
    assert not (tmp_path / "corrected.txt").exists()


def test_cmd_snap_returns_cancelled_when_the_selection_is_aborted(monkeypatch):
    from okra import capture

    monkeypatch.setattr(capture, "select_region", _raise_cancelled)
    assert cli.cmd_snap(FakeSnapArgs(geometry=None)) == cli.EXIT_CANCELLED


def _raise_cancelled():
    from okra import capture

    raise capture.Cancelled()


def test_cmd_snap_reports_a_daemon_error(runs_dir, recorder, monkeypatch):
    from okra import capture

    from .mocks import blank_image

    monkeypatch.setattr(capture, "grab", lambda geometry: blank_image())
    monkeypatch.setattr(cli, "recognize", lambda path, run: {"error": "boom"})
    assert cli.cmd_snap(FakeSnapArgs()) == cli.EXIT_FAILED
    assert recorder.notifications[0][0] == "okra: OCR failed"


def test_cmd_last_reports_when_there_are_no_runs(runs_dir, capsys):
    assert cli.cmd_last(None) == cli.EXIT_CANCELLED
    assert "no runs yet" in capsys.readouterr().out


def test_cmd_last_prints_the_newest_result(runs_dir, capsys):
    run = cli.new_run_dir()
    (run / "result.json").write_text('{"text": "あい"}')
    cli.cmd_last(None)
    assert "あい" in capsys.readouterr().out


def test_cmd_stop_does_nothing_without_a_daemon(monkeypatch):
    from okra import server

    monkeypatch.setattr(server, "is_running", lambda: False)
    monkeypatch.setattr(server, "request", _fail_if_called)
    assert cli.cmd_stop(None) == cli.EXIT_OK


def _fail_if_called(*args, **kwargs):
    raise AssertionError("the daemon should not have been contacted")


def test_cmd_stop_asks_a_running_daemon_to_exit(monkeypatch):
    from okra import server

    sent = []
    monkeypatch.setattr(server, "is_running", lambda: True)
    monkeypatch.setattr(server, "request", lambda payload: sent.append(payload))
    cli.cmd_stop(None)
    assert sent == [{"cmd": "stop"}]


def test_print_candidates_shows_every_variant_and_flags_low_confidence(capsys):
    result = {"text": "あい", "variant": "gray", "timings": {}, "confident": False,
              "candidates": [{"variant": "gray", "score": -0.01, "text": "あい"}]}
    cli.print_candidates("a.png", result, with_tesseract=False)
    out = capsys.readouterr().out
    assert "LOW CONFIDENCE" in out
    assert "gray" in out


def test_build_parser_defaults_snap_to_clipboard_output():
    _, snap = cli.build_parser()
    args = snap.parse_args([])
    assert args.popup is False
    assert args.no_copy is False
    assert args.geometry is None


def test_build_parser_accepts_every_subcommand():
    parser, _ = cli.build_parser()
    for command in ("snap", "last", "serve", "stop"):
        assert parser.parse_args([command]).cmd == command
    assert parser.parse_args(["file", "a.png"]).images == ["a.png"]


def test_main_dispatches_to_the_named_command(monkeypatch):
    monkeypatch.setitem(cli.COMMANDS, "last", lambda args: 42)
    assert cli.main(["last"]) == 42


def test_main_runs_snap_when_no_command_is_given(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "cmd_snap", lambda args: seen.append(args) or 0)
    assert cli.main([]) == 0
    assert seen[0].geometry is None


def test_new_run_dir_never_reuses_a_dir_within_the_same_millisecond(runs_dir):
    made = {cli.new_run_dir() for _ in range(5)}
    assert len(made) == 5


def test_prune_runs_keeps_the_newest_runs(runs_dir, monkeypatch):
    runs_dir.mkdir(parents=True)
    for name in ("a", "b", "c"):
        (runs_dir / name).mkdir()
    monkeypatch.setattr(cli, "KEEP_RUNS", 2)
    cli.prune_runs()
    assert sorted(p.name for p in runs_dir.iterdir()) == ["b", "c"]


@pytest.mark.parametrize("existing, expected", [
    ([], "s"),
    (["s"], "s-1"),
    (["s", "s-1", "s-2"], "s-3"),
    (["older"], "s"),
])
def test_next_run_name_sorts_after_every_existing_run(existing, expected):
    assert cli.next_run_name(existing, "s") == expected


def test_capture_to_run_dir_saves_the_grab_as_capture_png(runs_dir, monkeypatch):
    from okra import capture

    from .mocks import blank_image

    monkeypatch.setattr(capture, "grab", lambda geometry: blank_image())
    run, _ = cli.capture_to_run_dir("0,0 10x10")
    assert (run / "capture.png").exists()


def test_cmd_file_prints_the_reading_for_each_image(monkeypatch, capsys):
    monkeypatch.setattr(cli, "recognize", lambda path, run: {
        "text": "あい", "variant": "gray", "timings": {}, "candidates": []})
    args = type("Args", (), {"images": ["a.png", "b.png"], "tesseract": False, "debug": False})()
    assert cli.cmd_file(args) == cli.EXIT_OK
    assert capsys.readouterr().out.count("あい") == 2


def test_cmd_file_reports_an_error_without_stopping(monkeypatch, capsys):
    monkeypatch.setattr(cli, "recognize", lambda path, run: {"error": "boom"})
    args = type("Args", (), {"images": ["a.png"], "tesseract": False, "debug": False})()
    cli.cmd_file(args)
    assert "ERROR boom" in capsys.readouterr().out


def test_cmd_serve_runs_the_daemon(monkeypatch):
    from okra import server

    served = []
    monkeypatch.setattr(server, "serve", lambda: served.append(True))
    assert cli.cmd_serve(None) == cli.EXIT_OK
    assert served == [True]


def test_add_snap_parser_registers_the_snap_flags():
    parser = argparse.ArgumentParser()
    snap = cli.add_snap_parser(parser.add_subparsers())
    assert snap.parse_args(["--popup", "--no-copy"]).popup


def test_add_file_parser_requires_at_least_one_image():
    parser = argparse.ArgumentParser()
    cli.add_file_parser(parser.add_subparsers())
    with pytest.raises(SystemExit):
        parser.parse_args(["file"])
