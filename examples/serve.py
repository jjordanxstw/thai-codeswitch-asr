"""A small HTTP service that transcribes audio with a base model and a LoRA adapter.

This is an integration example, not a production server: it handles one
request at a time, has no authentication and listens on localhost by
default. It loads the model of any run config, such as the
``evaluate.toml`` that ``thai-codeswitch-asr train`` writes next to an
adapter::

    uv sync --extra train
    uv run python examples/serve.py outputs/train/lora-small-real/evaluate.toml
    curl --data-binary @speech.wav -H "Content-Type: audio/wav" \\
        http://127.0.0.1:8000/transcribe

Endpoints:

- ``GET /health``: ``{"status": "ok", "model": {...}}`` with the backend's
  description (model, revision, adapter and its hash);
- ``POST /transcribe`` with an audio file as the body (WAV, FLAC, MP3, Ogg
  or Opus): ``{"text": "...", "seconds": 3.2}``.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Callable, Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from thai_codeswitch_asr.audio import AudioError, read_audio
from thai_codeswitch_asr.backends import AsrBackend, AudioClip, create_backend
from thai_codeswitch_asr.config import load_run_config

MAX_BYTES = 25 * 1024 * 1024
"""Largest accepted request body."""
SUFFIXES = {
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/flac": ".flac",
    "audio/mpeg": ".mp3",
    "audio/ogg": ".ogg",
    "audio/opus": ".opus",
}
"""File extension to decode with, by request Content-Type."""

AudioReader = Callable[[Path], AudioClip]


def make_handler(backend: AsrBackend, read: AudioReader) -> type[BaseHTTPRequestHandler]:
    """Return a request handler class that serves ``backend``."""

    class Handler(BaseHTTPRequestHandler):
        server_version = "thai-codeswitch-asr-example"

        def _send(self, status: HTTPStatus, body: dict[str, Any]) -> None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _discard(self, length: int) -> None:
            while length > 0:
                chunk = self.rfile.read(min(length, 1 << 16))
                if not chunk:
                    break
                length -= len(chunk)

        def do_GET(self) -> None:
            if self.path != "/health":
                self._send(HTTPStatus.NOT_FOUND, {"error": "use GET /health or POST /transcribe"})
                return
            self._send(HTTPStatus.OK, {"status": "ok", "model": backend.describe()})

        def do_POST(self) -> None:
            # Read the body before any reply: closing a connection with unread
            # data resets it, and the client would miss the reply.
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BYTES:
                self._discard(min(length, 4 * MAX_BYTES))
                self.close_connection = True
                self._send(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "the file is too large"})
                return
            body = self.rfile.read(length) if length > 0 else b""
            if self.path != "/transcribe":
                self._send(HTTPStatus.NOT_FOUND, {"error": "use POST /transcribe"})
                return
            if not body:
                self._send(HTTPStatus.BAD_REQUEST, {"error": "send an audio file as the body"})
                return
            content_type = (self.headers.get("Content-Type") or "").split(";")[0].strip()
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / f"audio{SUFFIXES.get(content_type, '')}"
                path.write_bytes(body)
                try:
                    clip = read(path)
                except AudioError:
                    self._send(HTTPStatus.BAD_REQUEST, {"error": "the audio cannot be decoded"})
                    return
            (text,) = backend.transcribe([clip])
            self._send(HTTPStatus.OK, {"text": text, "seconds": round(clip.duration_seconds, 3)})

    return Handler


def create_server(
    config: Path | None,
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    backend: AsrBackend | None = None,
    read: AudioReader = read_audio,
) -> HTTPServer:
    """Load the backend of a run config (unless one is given) and bind a server."""
    if backend is None:
        if config is None:
            raise ValueError("give a run config or a backend")
        settings = load_run_config(config)
        backend = create_backend(settings.backend, seed=settings.seed)
    return HTTPServer((host, port), make_handler(backend, read))


def main(argv: Sequence[str] | None = None) -> int:
    """Run the service until interrupted."""
    parser = argparse.ArgumentParser(description="Serve speech recognition over HTTP.")
    parser.add_argument("config", type=Path, help="run config file (TOML)")
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on")
    parser.add_argument("--port", type=int, default=8000, help="port to listen on")
    args = parser.parse_args(argv)
    server = create_server(args.config, args.host, args.port)
    print(f"listening on http://{args.host}:{server.server_port}", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
