"""Tests for examples/serve.py, with a fake backend and a fake audio reader."""

import importlib.util
import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from thai_codeswitch_asr.audio import AudioError
from thai_codeswitch_asr.backends import BACKENDS, AudioClip

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "serve.py"


def load_example() -> ModuleType:
    spec = importlib.util.spec_from_file_location("serve_example", EXAMPLE)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


serve = load_example()


class FakeBackend:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def describe(self) -> dict[str, Any]:
        return {"type": "fake", "model": "openai/whisper-tiny", "adapter": {"sha256": "ab"}}

    def transcribe(self, clips: Sequence[AudioClip]) -> list[str]:
        self.calls.append(len(clips))
        return ["เดี๋ยว deploy ก่อน"]


def read_fake(path: Path) -> AudioClip:
    data = path.read_bytes()
    if data == b"broken":
        raise AudioError(f"{path}: cannot decode audio")
    return AudioClip([0.0] * 16_000 * len(data), 16_000)


@pytest.fixture
def server() -> Iterator[tuple[str, FakeBackend, list[str]]]:
    backend = FakeBackend()
    suffixes: list[str] = []

    def read(path: Path) -> AudioClip:
        suffixes.append(path.suffix)
        return read_fake(path)

    instance = serve.create_server(None, "127.0.0.1", 0, backend=backend, read=read)
    instance.RequestHandlerClass.log_message = lambda *args: None
    thread = threading.Thread(target=instance.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{instance.server_port}", backend, suffixes
    finally:
        instance.shutdown()
        instance.server_close()


def request(
    url: str, *, data: bytes | None = None, headers: dict[str, str] | None = None
) -> tuple[int, dict[str, Any]]:
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, data=data, headers=headers or {})
        ) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


class TestService:
    def test_health_describes_the_model(self, server: tuple[str, FakeBackend, list[str]]) -> None:
        url, backend, _ = server
        status, body = request(f"{url}/health")
        assert status == 200
        assert body == {"status": "ok", "model": backend.describe()}

    def test_transcribes_the_body(self, server: tuple[str, FakeBackend, list[str]]) -> None:
        url, backend, suffixes = server
        status, body = request(
            f"{url}/transcribe", data=b"ab", headers={"Content-Type": "audio/flac"}
        )
        assert status == 200
        assert body == {"text": "เดี๋ยว deploy ก่อน", "seconds": 2.0}
        assert backend.calls == [1]
        assert suffixes == [".flac"]

    def test_unknown_content_type_is_sniffed(
        self, server: tuple[str, FakeBackend, list[str]]
    ) -> None:
        url, _, suffixes = server
        status, _ = request(f"{url}/transcribe", data=b"a")
        assert status == 200
        assert suffixes == [""]

    def test_empty_body(self, server: tuple[str, FakeBackend, list[str]]) -> None:
        url, backend, _ = server
        status, body = request(f"{url}/transcribe", data=b"")
        assert (status, body) == (400, {"error": "send an audio file as the body"})
        assert backend.calls == []

    def test_too_large(
        self, server: tuple[str, FakeBackend, list[str]], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(serve, "MAX_BYTES", 3)
        url, _, _ = server
        status, body = request(f"{url}/transcribe", data=b"abcd")
        assert (status, body) == (413, {"error": "the file is too large"})

    def test_undecodable_audio_hides_the_temporary_path(
        self, server: tuple[str, FakeBackend, list[str]]
    ) -> None:
        url, backend, _ = server
        status, body = request(f"{url}/transcribe", data=b"broken")
        assert (status, body) == (400, {"error": "the audio cannot be decoded"})
        assert backend.calls == []

    @pytest.mark.parametrize(("path", "data"), [("/", None), ("/transcribe", None), ("/x", b"a")])
    def test_unknown_routes(
        self, server: tuple[str, FakeBackend, list[str]], path: str, data: bytes | None
    ) -> None:
        url, _, _ = server
        status, body = request(f"{url}{path}", data=data)
        assert status == 404
        assert "error" in body

    def test_rejected_requests_never_reset_the_connection(
        self, server: tuple[str, FakeBackend, list[str]], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Replying before reading the body made Windows reset the connection.
        monkeypatch.setattr(serve, "MAX_BYTES", 1000)
        url, _, _ = server
        for _ in range(20):
            assert request(f"{url}/nowhere", data=b"x" * 500)[0] == 404
            assert request(f"{url}/transcribe", data=b"x" * 2000)[0] == 413


class TestCreateServer:
    def test_loads_the_backend_of_a_run_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        created: list[tuple[dict[str, Any], int]] = []

        def factory(options: Any, seed: int) -> FakeBackend:
            created.append((dict(options), seed))
            return FakeBackend()

        monkeypatch.setitem(BACKENDS, "fake", factory)
        config = tmp_path / "run.toml"
        config.write_text('name = "x"\nseed = 2\n[backend]\ntype = "fake"\n', encoding="utf-8")
        instance = serve.create_server(config, "127.0.0.1", 0)
        instance.server_close()
        assert created == [({"type": "fake"}, 2)]

    def test_needs_a_config_or_a_backend(self) -> None:
        with pytest.raises(ValueError, match="give a run config or a backend"):
            serve.create_server(None)


class TestMain:
    def test_serves_until_interrupted(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        events: list[str] = []

        class Server:
            server_port = 8123

            def serve_forever(self) -> None:
                events.append("serve")
                raise KeyboardInterrupt

            def server_close(self) -> None:
                events.append("close")

        arguments: list[Any] = []

        def create(*args: Any) -> Server:
            arguments.append(args)
            return Server()

        monkeypatch.setattr(serve, "create_server", create)
        assert serve.main(["run.toml", "--port", "8123"]) == 0
        assert arguments == [(Path("run.toml"), "127.0.0.1", 8123)]
        assert events == ["serve", "close"]
        assert "listening on http://127.0.0.1:8123" in capsys.readouterr().err
