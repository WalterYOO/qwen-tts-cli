"""Streaming responses for the OpenAI speech endpoint and native downloads."""

from __future__ import annotations

import base64
import json
import socket
import struct
import time
from pathlib import Path

import qtts_cli.serve.http as serve_http
from qtts_cli.errors import CancelledError, ModelError

from test_serve_helpers import (
    AUDIO_BYTES,
    RecordingRunner,
    live_server,
    wait_job,
)

SPEECH = {"model": "tts-1", "input": "第一句。第二句。", "voice": "alloy"}


def _events(body: bytes) -> list[tuple[str, str]]:
    events: list[tuple[str, str]] = []
    for block in body.decode("utf-8").split("\n\n"):
        if not block.strip():
            continue
        name = ""
        data = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[len("event: ") :]
            elif line.startswith("data: "):
                data = line[len("data: ") :]
        events.append((name, data))
    return events


def test_sse_stream_emits_deltas_done_and_sentinel(monkeypatch, tmp_path: Path) -> None:
    runner = RecordingRunner()
    with live_server(monkeypatch, tmp_path, runner=runner) as server:
        client = server.client()
        response = client.request(
            "POST", "/v1/audio/speech", {**SPEECH, "stream_format": "sse"}
        )
        assert response.status == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["transfer-encoding"] == "chunked"
        assert "content-length" not in response.headers
        events = _events(response.body)
        deltas = [json.loads(data) for name, data in events if name == "speech.audio.delta"]
        assert len(deltas) == 2
        for delta in deltas:
            assert delta["type"] == "speech.audio.delta"
            assert base64.b64decode(delta["audio"]) == AUDIO_BYTES
            assert delta["response_format"] == "wav"
            assert delta["sample_rate"] == 24000
            assert delta["channels"] == 1
        dones = [json.loads(data) for name, data in events if name == "speech.audio.done"]
        assert len(dones) == 1
        assert dones[0]["type"] == "speech.audio.done"
        assert dones[0]["usage"]["total_tokens"] == 0
        assert events[-1] == ("", "[DONE]")


def test_chunked_audio_matches_buffered_bytes(monkeypatch, tmp_path: Path) -> None:
    with live_server(monkeypatch, tmp_path, runner=RecordingRunner()) as server:
        client = server.client()
        response = client.request(
            "POST",
            "/v1/audio/speech",
            {**SPEECH, "response_format": "pcm", "stream_format": "audio"},
        )
        assert response.status == 200
        assert response.headers["content-type"] == "audio/pcm"
        assert response.headers["transfer-encoding"] == "chunked"
        assert response.headers["x-sample-rate"] == "24000"
        assert response.body == AUDIO_BYTES * 2


def test_absent_stream_format_keeps_buffered_response(monkeypatch, tmp_path: Path) -> None:
    with live_server(monkeypatch, tmp_path, runner=RecordingRunner()) as server:
        client = server.client()
        response = client.request("POST", "/v1/audio/speech", SPEECH)
        assert response.status == 200
        assert response.headers["content-length"] == str(len(AUDIO_BYTES))
        assert "transfer-encoding" not in response.headers
        assert response.body == AUDIO_BYTES


def test_sse_runtime_failure_is_reported_in_band(monkeypatch, tmp_path: Path) -> None:
    runner = RecordingRunner(fail=ModelError("model exploded"))
    with live_server(monkeypatch, tmp_path, runner=runner) as server:
        client = server.client()
        response = client.request(
            "POST", "/v1/audio/speech", {**SPEECH, "stream_format": "sse"}
        )
        assert response.status == 200
        events = _events(response.body)
        errors = [json.loads(data) for name, data in events if name == "speech.audio.error"]
        assert len(errors) == 1
        assert errors[0]["error"]["message"] == "model exploded"
        assert errors[0]["error"]["code"] == "model_error"
        assert events[-1] == ("", "[DONE]")


def test_missing_ffmpeg_fails_before_headers(monkeypatch, tmp_path: Path) -> None:
    def unavailable(_fmt: str) -> str:
        raise ModelError("ffmpeg is required for mp3 output but was not found on PATH")

    monkeypatch.setattr(serve_http, "require_encoder", unavailable)
    with live_server(monkeypatch, tmp_path, runner=RecordingRunner()) as server:
        client = server.client()
        response = client.request(
            "POST",
            "/v1/audio/speech",
            {**SPEECH, "response_format": "mp3", "stream_format": "audio"},
        )
        assert response.status == 503
        assert response.headers["content-type"].startswith("application/json")
        assert response.json["error"]["code"] == "model_error"


def test_native_stream_download(monkeypatch, tmp_path: Path) -> None:
    with live_server(monkeypatch, tmp_path, runner=RecordingRunner()) as server:
        client = server.client()
        created = client.request(
            "POST",
            "/v1/jobs",
            {"text": "hello", "voice": "builtin:Vivian"},
        )
        assert created.status == 202
        job_id = created.json["job"]["id"]
        job = wait_job(client, job_id)
        assert job["status"] == "done"

        buffered = client.request("GET", f"/v1/jobs/{job_id}/audio")
        assert buffered.status == 200
        assert buffered.body == AUDIO_BYTES

        streamed = client.request(
            "GET", f"/v1/jobs/{job_id}/audio", params={"stream": "1"}
        )
        assert streamed.status == 200
        assert streamed.headers["transfer-encoding"] == "chunked"
        assert streamed.body == AUDIO_BYTES

        assert (
            client.request(
                "GET", f"/v1/jobs/{job_id}/audio", params={"stream": "1", "x": "y"}
            ).status
            == 400
        )


def test_in_process_runner_wires_encoder_sink(monkeypatch, tmp_path: Path) -> None:
    import numpy as np

    from qtts_cli.config import Config
    from qtts_cli.serve.runner import InProcessSayRunner

    def fake_run(cfg, args, *, engine_cache=None, aligner_cache=None,
                 cancel_check=None, sink=None):
        sink.begin(24000, 0)
        sink.segment(np.zeros(2400, dtype=np.float32))
        sink.end(0)
        Path(args.out).write_bytes(AUDIO_BYTES)
        return {"ok": True, "duration_s": 0.1, "sampling": {}, "cache": {}}

    monkeypatch.setattr("qtts_cli.commands.say.run", fake_run)
    events: list[tuple[str, object]] = []

    class Stream:
        def start(self, rate):
            events.append(("start", rate))

        def emit(self, data):
            events.append(("data", data))
            return True

    cfg = Config(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        model_dir=tmp_path / "models",
    )
    runner = InProcessSayRunner(cfg)
    payload = runner.submit(
        {"text": "hi", "voice": "builtin:Vivian", "format": "wav", "subtitle": []},
        tmp_path,
        lambda: False,
        stream=Stream(),
    )
    assert payload["ok"] is True
    assert ("start", 24000) in events
    assert any(kind == "data" for kind, _ in events)


def test_streamed_job_is_published_normally(monkeypatch, tmp_path: Path) -> None:
    with live_server(monkeypatch, tmp_path, runner=RecordingRunner()) as server:
        client = server.client()
        response = client.request(
            "POST", "/v1/audio/speech", {**SPEECH, "stream_format": "sse"}
        )
        assert response.status == 200
        jobs = client.request("GET", "/v1/jobs").json["jobs"]
        assert len(jobs) == 1
        assert jobs[0]["status"] == "done"
        assert jobs[0]["output"]["format"] == "wav"


class _EndlessStreamRunner:
    """Streams until cancelled, so a client disconnect is observable."""

    def submit(self, request, workdir, cancel_check, *, stream=None):
        stream.start(24000)
        for _ in range(600):
            if cancel_check():
                raise CancelledError("cancelled")
            stream.emit(AUDIO_BYTES)
            time.sleep(0.01)
        raise AssertionError("streaming job was never cancelled")


def test_client_disconnect_cancels_streaming_job(monkeypatch, tmp_path: Path) -> None:
    runner = _EndlessStreamRunner()
    with live_server(monkeypatch, tmp_path, runner=runner) as server:
        payload = json.dumps({**SPEECH, "stream_format": "sse"}).encode("utf-8")
        sock = socket.create_connection((server.host, server.port), timeout=5)
        try:
            head = (
                f"POST /v1/audio/speech HTTP/1.1\r\n"
                f"Host: {server.host}:{server.port}\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(payload)}\r\n"
                "Connection: close\r\n\r\n"
            ).encode("ascii")
            sock.sendall(head + payload)
            received = b""
            deadline = time.monotonic() + 5
            while b"speech.audio.delta" not in received:
                assert time.monotonic() < deadline, "no SSE delta before timeout"
                chunk = sock.recv(4096)
                assert chunk, "server closed the stream before the first delta"
                received += chunk
        finally:
            # SO_LINGER(1, 0) makes close() send RST so the handler sees the
            # disconnect on its next write instead of draining into a buffer.
            sock.setsockopt(
                socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
            )
            sock.close()

        client = server.client()
        deadline = time.monotonic() + 10
        job = None
        while time.monotonic() < deadline:
            jobs = client.request("GET", "/v1/jobs").json["jobs"]
            if jobs:
                job = jobs[0]
                if job["status"] in ("cancelled", "done", "failed"):
                    break
            time.sleep(0.02)
        assert job is not None
        assert job["status"] == "cancelled"
