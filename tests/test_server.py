import json
import socket

import pytest

from okra import server

from .mocks import FakeRecognizer, blank_image


@pytest.fixture
def runtime_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    return tmp_path


def exchange(recognizer, payload: str) -> str:
    """Drive serve_connection over a real socket pair and return the raw reply."""
    client, server_side = socket.socketpair()
    with client:
        client.sendall(payload.encode())
        keep_serving = server.serve_connection(server_side, recognizer)
        reply = client.recv(65536).decode()
    return reply, keep_serving


def test_socket_path_lives_in_the_runtime_dir(runtime_dir):
    assert server.socket_path() == runtime_dir / "okra.sock"


def test_socket_path_falls_back_when_the_runtime_dir_is_unset(monkeypatch):
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    assert str(server.socket_path()).startswith("/tmp/okra-")


def test_open_listener_creates_a_socket_only_this_user_can_reach(runtime_dir):
    path = runtime_dir / "okra.sock"
    listener = server.open_listener(path)
    with listener:
        assert path.exists()
        assert path.stat().st_mode & 0o777 == 0o600


def test_open_listener_replaces_a_stale_socket_file(runtime_dir):
    path = runtime_dir / "okra.sock"
    path.write_text("stale")
    with server.open_listener(path):
        assert path.is_socket()


def test_build_reply_answers_the_stop_command_without_touching_the_model():
    recognizer = FakeRecognizer()
    assert server.build_reply({"cmd": "stop"}, recognizer) == {"ok": True}
    assert recognizer.calls == []


def test_build_reply_recognizes_the_requested_image(tmp_path):
    path = tmp_path / "capture.png"
    blank_image().save(path)
    reply = server.build_reply({"image": str(path)}, FakeRecognizer(text="あい"))
    assert reply["text"] == "あい"


def test_build_reply_passes_the_debug_dir_through(tmp_path):
    path = tmp_path / "capture.png"
    blank_image().save(path)
    recognizer = FakeRecognizer()
    server.build_reply({"image": str(path), "debug_dir": "/tmp/dbg"}, recognizer)
    assert recognizer.calls[0][1] == "/tmp/dbg"


def test_build_reply_raises_on_a_missing_image():
    with pytest.raises(Exception):
        server.build_reply({"image": "/no/such.png"}, FakeRecognizer())


def test_serve_connection_ignores_a_liveness_probe():
    reply, keep_serving = exchange(FakeRecognizer(), "\n")
    assert reply == ""
    assert keep_serving


def test_serve_connection_replies_with_the_recognized_text(tmp_path):
    path = tmp_path / "capture.png"
    blank_image().save(path)
    reply, keep_serving = exchange(FakeRecognizer(text="あい"),
                                   json.dumps({"image": str(path)}) + "\n")
    assert json.loads(reply)["text"] == "あい"
    assert keep_serving


def test_serve_connection_reports_a_malformed_request_and_keeps_serving():
    reply, keep_serving = exchange(FakeRecognizer(), "not json\n")
    assert "error" in json.loads(reply)
    assert keep_serving


def test_serve_connection_reports_a_recognition_failure_and_keeps_serving(tmp_path):
    path = tmp_path / "capture.png"
    blank_image().save(path)
    recognizer = FakeRecognizer(error=RuntimeError("model exploded"))
    reply, keep_serving = exchange(recognizer, json.dumps({"image": str(path)}) + "\n")
    assert "model exploded" in json.loads(reply)["error"]
    assert keep_serving


def test_serve_connection_stops_when_asked():
    reply, keep_serving = exchange(FakeRecognizer(), json.dumps({"cmd": "stop"}) + "\n")
    assert json.loads(reply) == {"ok": True}
    assert not keep_serving


def test_accept_one_survives_a_client_that_disappears(runtime_dir, capsys):
    listener = server.open_listener(runtime_dir / "okra.sock")
    with listener, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.connect(str(runtime_dir / "okra.sock"))
        client.sendall(b'{"cmd": "stop"}\n')
        client.close()
        assert server.accept_one(listener, FakeRecognizer()) in (True, False)


def test_is_running_is_false_without_a_daemon(runtime_dir):
    assert not server.is_running()


def test_is_running_is_true_while_the_listener_is_open(runtime_dir):
    with server.open_listener(runtime_dir / "okra.sock"):
        assert server.is_running()


def test_request_round_trips_json_over_the_socket(runtime_dir):
    listener = server.open_listener(runtime_dir / "okra.sock")
    import threading

    replies = []
    thread = threading.Thread(target=lambda: replies.append(
        server.accept_one(listener, FakeRecognizer(text="あい"))))
    thread.start()
    answer = server.request({"cmd": "stop"})
    thread.join()
    listener.close()
    assert answer == {"ok": True}


def test_spawn_gives_up_after_the_deadline(runtime_dir, monkeypatch):
    monkeypatch.setattr(server.subprocess, "Popen", lambda *a, **k: None)
    with pytest.raises(TimeoutError):
        server.spawn(wait=0.01)


def test_load_recognizer_reports_how_long_the_model_took(monkeypatch, capsys):
    from okra import ocr

    monkeypatch.setattr(ocr, "Recognizer", lambda: FakeRecognizer())
    recognizer = server.load_recognizer()
    assert isinstance(recognizer, FakeRecognizer)
    assert "model loaded in 1.5s" in capsys.readouterr().err
