"""True streaming for the ``sglang`` backend (raw PCM over chunked HTTP)."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile

from qtts_cli.backends import sglang as sg
from qtts_cli.cli import build_parser
from qtts_cli.commands import say as say_cmd
from qtts_cli.config import build_config
from qtts_cli.errors import CancelledError, InputError, ModelError


CUSTOM_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"


class RecordingSink:
    """Local copy so this module does not depend on pytest's tests-dir path."""

    def __init__(self) -> None:
        self.begun: list[tuple[int, int]] = []
        self.segments: list[np.ndarray] = []
        self.pauses: list[int] = []
        self.trailing: list[int] = []
        self.aborted = 0

    def begin(self, sample_rate: int, leading_pause_ms: int = 0) -> None:
        self.begun.append((sample_rate, leading_pause_ms))

    def segment(self, audio: np.ndarray) -> None:
        self.segments.append(np.asarray(audio))

    def pause(self, ms: int) -> None:
        self.pauses.append(int(ms))

    def end(self, trailing_pause_ms: int = 0) -> None:
        self.trailing.append(int(trailing_pause_ms))

    def abort(self) -> None:
        self.aborted += 1


@pytest.fixture(autouse=True)
def _clean_sglang_env(monkeypatch):
    for name in ("SGLANG_BASE_URL", "SGLANG_TIMEOUT", "SGLANG_API_KEY"):
        monkeypatch.delenv(name, raising=False)


class _StreamResponse:
    def __init__(self, chunks, headers=None, *, error=None):
        self._chunks = list(chunks)
        self._index = 0
        self.headers = headers or {}
        self._error = error
        self.closed = False

    def read1(self, n=-1):
        if self._error is not None and self._index >= len(self._chunks):
            raise self._error
        if self._index >= len(self._chunks):
            return b""
        chunk = self._chunks[self._index]
        self._index += 1
        return chunk

    def read(self, n=-1):
        return self.read1(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True
        return None


class _Transport:
    """Fake ``_urlopen``: one speech response per POST, JSON for outcome GETs."""

    def __init__(self, responses, *, outcome=None, outcome_error=None):
        self._responses = list(responses)
        self._outcome = {"finish_reason": "stop"} if outcome is None else outcome
        self._outcome_error = outcome_error
        self.requests = []

    def __call__(self, request, timeout):
        self.requests.append(request)
        if request.get_method() == "GET":
            if self._outcome_error is not None:
                raise self._outcome_error
            return _StreamResponse(
                [json.dumps(self._outcome).encode()],
                {"Content-Type": "application/json"},
            )
        return self._responses.pop(0)

    def speech_requests(self):
        return [r for r in self.requests if r.get_method() == "POST"]

    def body(self, index=-1):
        return json.loads(self.speech_requests()[index].data.decode("utf-8"))


def _backend(base_url="http://localhost:8000/v1"):
    model = sg.synthetic_model(CUSTOM_MODEL, base_url)
    return sg.SglangBackend(
        SimpleNamespace(),
        model,
        base_url=base_url,
        timeout=10.0,
        api_key=None,
    )


def _pcm(samples) -> bytes:
    return np.asarray(samples, dtype="<i2").tobytes()


def _speech_headers(**extra):
    headers = {
        "Content-Type": "audio/pcm",
        "X-Request-Id": "req-stream",
        "X-Sample-Rate": "24000",
        "X-Channels": "1",
        "X-Bit-Depth": "16",
    }
    headers.update(extra)
    return headers


# --------------------------------------------------------------------------- #
# Backend-level streaming
# --------------------------------------------------------------------------- #
def test_generate_stream_forwards_pcm_chunks(monkeypatch):
    transport = _Transport(
        [
            _StreamResponse(
                [_pcm([0, 16384]), _pcm([-16384]), _pcm([8192, -8192])],
                _speech_headers(),
            )
        ]
    )
    monkeypatch.setattr(sg, "_urlopen", transport)
    received: list[tuple[np.ndarray, int]] = []

    audio, sr, info = _backend().generate_stream(
        on_chunk=lambda chunk, rate: received.append((chunk, rate)),
        text="hi",
        language="English",
        mode="builtin",
        speaker="Vivian",
        seed=7,
    )

    assert sr == 24000
    assert info["streamed"] is True
    assert info["stream_format"] == "pcm"
    assert info["finish_reason"] == "stop"
    assert info["request_id"] == "req-stream"
    # Chunks reach the callback as they arrive, preserving sample alignment.
    assert [len(chunk) for chunk, _ in received] == [2, 1, 2]
    assert all(rate == 24000 for _, rate in received)
    expected = np.array([0.0, 0.5, -0.5, 0.25, -0.25], dtype=np.float32)
    assert np.allclose(audio, expected)
    assert np.allclose(np.concatenate([chunk for chunk, _ in received]), expected)

    body = transport.body()
    assert body["stream"] is True
    assert body["response_format"] == "pcm"
    assert body["input"] == "hi"
    assert transport.speech_requests()[0].full_url == (
        "http://localhost:8000/v1/audio/speech"
    )
    outcome = [r for r in transport.requests if r.get_method() == "GET"]
    assert outcome and outcome[0].full_url.endswith("/audio/speech/req-stream")


def test_generate_stream_handles_odd_chunk_split(monkeypatch):
    # A one-byte carry must not shift later samples.
    transport = _Transport(
        [
            _StreamResponse(
                [_pcm([1000, 2000])[:3], _pcm([1000, 2000])[3:]],
                _speech_headers(),
            )
        ]
    )
    monkeypatch.setattr(sg, "_urlopen", transport)
    chunks = []
    audio, _sr, _info = _backend().generate_stream(
        on_chunk=lambda chunk, rate: chunks.append(chunk),
        text="hi",
        language="English",
        mode="builtin",
        speaker="Vivian",
    )
    expected = np.array([1000 / 32768.0, 2000 / 32768.0], dtype=np.float32)
    assert np.allclose(audio, expected)
    assert np.allclose(np.concatenate(chunks), expected)


def test_generate_stream_falls_back_to_buffered_wav(monkeypatch):
    buffer = io.BytesIO()
    soundfile.write(buffer, np.full((480, 1), 0.1, dtype=np.float32), 24000, format="WAV")
    transport = _Transport(
        [
            _StreamResponse(
                [buffer.getvalue()],
                {
                    "Content-Type": "audio/wav",
                    "X-Request-Id": "req-wav",
                    "X-Sample-Rate": "24000",
                    "X-Finish-Reason": "stop",
                },
            )
        ]
    )
    monkeypatch.setattr(sg, "_urlopen", transport)
    calls = []
    audio, sr, info = _backend().generate_stream(
        on_chunk=lambda chunk, rate: calls.append((len(chunk), rate)),
        text="hi",
        language="English",
        mode="builtin",
        speaker="Vivian",
    )
    assert sr == 24000
    assert info["streamed"] is False
    assert info["finish_reason"] == "stop"
    assert calls == [(480, 24000)]
    assert len(audio) == 480


def test_generate_stream_midstream_failure_is_model_error(monkeypatch):
    transport = _Transport(
        [
            _StreamResponse(
                [_pcm([0, 1])],
                _speech_headers(),
                error=ConnectionResetError("peer reset"),
            )
        ]
    )
    monkeypatch.setattr(sg, "_urlopen", transport)
    with pytest.raises(ModelError) as excinfo:
        _backend().generate_stream(
            on_chunk=lambda chunk, rate: None,
            text="hi",
            language="English",
            mode="builtin",
            speaker="Vivian",
        )
    assert excinfo.value.code == 3
    assert excinfo.value.details["bytes_received"] == 4
    assert "interrupted" in excinfo.value.message


def test_generate_stream_http_error_maps_to_input_error(monkeypatch):
    error = urllib.error.HTTPError(
        "http://localhost:8000/v1/audio/speech",
        400,
        "bad",
        {"Content-Type": "application/json"},
        io.BytesIO(b'{"detail":"bad voice"}'),
    )
    monkeypatch.setattr(
        sg, "_urlopen", lambda request, timeout: (_ for _ in ()).throw(error)
    )
    with pytest.raises(InputError) as excinfo:
        _backend().generate_stream(
            on_chunk=lambda chunk, rate: None,
            text="hi",
            language="English",
            mode="builtin",
            speaker="Vivian",
        )
    assert excinfo.value.code == 4


def test_generate_stream_falls_back_when_server_rejects_stream(monkeypatch):
    wav = io.BytesIO()
    soundfile.write(wav, np.full((240, 1), 0.2, dtype=np.float32), 24000, format="WAV")
    calls = []

    def transport(request, timeout):
        calls.append(request)
        if request.get_method() == "GET":
            return _StreamResponse(
                [b'{"finish_reason": "stop"}'],
                {"Content-Type": "application/json"},
            )
        body = json.loads(request.data.decode("utf-8"))
        if body["stream"]:
            raise urllib.error.HTTPError(
                request.full_url,
                400,
                "bad request",
                {"Content-Type": "application/json"},
                io.BytesIO(b'{"detail":"stream is not supported"}'),
            )
        return _StreamResponse(
            [wav.getvalue()],
            {"Content-Type": "audio/wav", "X-Finish-Reason": "stop"},
        )

    monkeypatch.setattr(sg, "_urlopen", transport)
    chunks = []
    audio, sr, info = _backend().generate_stream(
        on_chunk=lambda chunk, rate: chunks.append(len(chunk)),
        text="hi",
        language="English",
        mode="builtin",
        speaker="Vivian",
    )
    assert sr == 24000
    assert len(audio) == 240
    assert chunks == [240]
    assert info["streamed"] is False
    assert info["stream_fallback"] is True
    assert [json.loads(c.data)["stream"] for c in calls if c.get_method() == "POST"] == [
        True,
        False,
    ]


@pytest.mark.parametrize(
    "rejection",
    [
        b'{"detail":[{"loc":["body","stream"],"msg":"extra fields not permitted"}]}',
        b'{"error":{"message":"unsupported","param":"body.stream"}}',
    ],
)
def test_generate_stream_retries_when_error_points_at_stream(
    monkeypatch, rejection
):
    wav = io.BytesIO()
    soundfile.write(wav, np.full((240, 1), 0.2, dtype=np.float32), 24000, format="WAV")
    calls = []

    def transport(request, timeout):
        calls.append(request)
        if request.get_method() == "GET":
            return _StreamResponse(
                [b'{"finish_reason": "stop"}'],
                {"Content-Type": "application/json"},
            )
        if json.loads(request.data.decode("utf-8"))["stream"]:
            raise urllib.error.HTTPError(
                request.full_url,
                400,
                "bad request",
                {"Content-Type": "application/json"},
                io.BytesIO(rejection),
            )
        return _StreamResponse(
            [wav.getvalue()],
            {"Content-Type": "audio/wav", "X-Finish-Reason": "stop"},
        )

    monkeypatch.setattr(sg, "_urlopen", transport)
    audio, sr, info = _backend().generate_stream(
        on_chunk=lambda chunk, rate: None,
        text="hi",
        language="English",
        mode="builtin",
        speaker="Vivian",
    )
    assert sr == 24000
    assert len(audio) == 240
    assert info["stream_fallback"] is True
    assert [json.loads(c.data)["stream"] for c in calls if c.get_method() == "POST"] == [
        True,
        False,
    ]


def test_generate_stream_empty_body_is_model_error(monkeypatch):
    monkeypatch.setattr(
        sg, "_urlopen", _Transport([_StreamResponse([], _speech_headers())])
    )
    with pytest.raises(ModelError) as excinfo:
        _backend().generate_stream(
            on_chunk=lambda chunk, rate: None,
            text="hi",
            language="English",
            mode="builtin",
            speaker="Vivian",
        )
    assert "no audio" in excinfo.value.message


def test_generate_stream_without_sample_rate_warns(monkeypatch, caplog):
    headers = _speech_headers()
    headers.pop("X-Sample-Rate")
    monkeypatch.setattr(
        sg,
        "_urlopen",
        _Transport([_StreamResponse([_pcm([0, 1])], headers)]),
    )
    with caplog.at_level("WARNING", logger="qtts_cli.backends.sglang"):
        audio, sr, info = _backend().generate_stream(
            on_chunk=lambda chunk, rate: None,
            text="hi",
            language="English",
            mode="builtin",
            speaker="Vivian",
        )
    assert sr == 24000
    assert info["header_sample_rate"] is None
    assert len(audio) == 2
    assert any("X-Sample-Rate" in record.message for record in caplog.records)


def test_generate_stream_empty_sample_rate_is_treated_as_missing(monkeypatch, caplog):
    headers = _speech_headers(**{"X-Sample-Rate": ""})
    monkeypatch.setattr(
        sg,
        "_urlopen",
        _Transport([_StreamResponse([_pcm([0, 1])], headers)]),
    )
    with caplog.at_level("WARNING", logger="qtts_cli.backends.sglang"):
        audio, sr, info = _backend().generate_stream(
            on_chunk=lambda chunk, rate: None,
            text="hi",
            language="English",
            mode="builtin",
            speaker="Vivian",
        )
    assert sr == 24000
    assert info["header_sample_rate"] is None
    assert len(audio) == 2
    assert any("X-Sample-Rate" in record.message for record in caplog.records)


@pytest.mark.parametrize(
    "headers",
    [
        {"X-Channels": "1", "X-Bit-Depth": "16"},
        {"X-Channels": "mono", "X-Bit-Depth": "s16"},
        {"X-Channels": "", "X-Bit-Depth": ""},
    ],
)
def test_generate_stream_accepts_common_header_spellings(monkeypatch, headers):
    merged = _speech_headers(**headers)
    monkeypatch.setattr(
        sg,
        "_urlopen",
        _Transport([_StreamResponse([_pcm([0, 1])], merged)]),
    )
    audio, sr, _info = _backend().generate_stream(
        on_chunk=lambda chunk, rate: None,
        text="hi",
        language="English",
        mode="builtin",
        speaker="Vivian",
    )
    assert sr == 24000
    assert len(audio) == 2


@pytest.mark.parametrize(
    "headers,needle",
    [
        ({"X-Channels": "2"}, "X-Channels"),
        ({"X-Bit-Depth": "8"}, "X-Bit-Depth"),
        ({"X-Sample-Rate": "abc"}, "X-Sample-Rate"),
    ],
)
def test_generate_stream_rejects_unsupported_pcm_headers(monkeypatch, headers, needle):
    merged = _speech_headers(**headers)
    monkeypatch.setattr(
        sg,
        "_urlopen",
        _Transport([_StreamResponse([_pcm([0, 1])], merged)]),
    )
    with pytest.raises(ModelError) as excinfo:
        _backend().generate_stream(
            on_chunk=lambda chunk, rate: None,
            text="hi",
            language="English",
            mode="builtin",
            speaker="Vivian",
        )
    assert needle in excinfo.value.message
    assert excinfo.value.code == 3


def test_generate_stream_outcome_lookup_failure_is_non_fatal(monkeypatch):
    monkeypatch.setattr(
        sg,
        "_urlopen",
        _Transport(
            [_StreamResponse([_pcm([0, 1])], _speech_headers())],
            outcome_error=urllib.error.URLError("outcome down"),
        ),
    )
    audio, _sr, info = _backend().generate_stream(
        on_chunk=lambda chunk, rate: None,
        text="hi",
        language="English",
        mode="builtin",
        speaker="Vivian",
    )
    assert len(audio) == 2
    assert info["streamed"] is True
    assert info["finish_reason"] is None


def test_generate_stream_caps_total_bytes(monkeypatch):
    monkeypatch.setattr(sg, "MAX_RESPONSE_BYTES", 4)
    monkeypatch.setattr(
        sg,
        "_urlopen",
        _Transport(
            [
                _StreamResponse(
                    [_pcm([0]), _pcm([1]), _pcm([2])], _speech_headers()
                )
            ]
        ),
    )
    with pytest.raises(ModelError) as excinfo:
        _backend().generate_stream(
            on_chunk=lambda chunk, rate: None,
            text="hi",
            language="English",
            mode="builtin",
            speaker="Vivian",
        )
    assert excinfo.value.details["bytes_received"] == 6


def test_generate_stream_drops_trailing_odd_byte(monkeypatch):
    monkeypatch.setattr(
        sg,
        "_urlopen",
        _Transport(
            [
                _StreamResponse(
                    [_pcm([1000, 2000]), b"\x7f"], _speech_headers()
                )
            ]
        ),
    )
    audio, _sr, info = _backend().generate_stream(
        on_chunk=lambda chunk, rate: None,
        text="hi",
        language="English",
        mode="builtin",
        speaker="Vivian",
    )
    assert len(audio) == 2
    assert info["streamed"] is True


def test_generate_stream_does_not_retry_non_stream_400(monkeypatch):
    attempts = []

    def transport(request, timeout):
        attempts.append(request)
        raise urllib.error.HTTPError(
            request.full_url,
            400,
            "bad request",
            {"Content-Type": "application/json"},
            io.BytesIO(b'{"detail":"Unknown voice \'X\'"}'),
        )

    monkeypatch.setattr(sg, "_urlopen", transport)
    with pytest.raises(InputError) as excinfo:
        _backend().generate_stream(
            on_chunk=lambda chunk, rate: None,
            text="hi",
            language="English",
            mode="builtin",
            speaker="X",
        )
    assert "Unknown voice" in excinfo.value.message
    assert len(attempts) == 1


@pytest.mark.parametrize(
    "status,cls",
    [(413, InputError), (401, ModelError), (429, ModelError), (500, ModelError)],
)
def test_generate_stream_status_mapping(monkeypatch, status, cls):
    def transport(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url,
            status,
            "err",
            {"Content-Type": "application/json"},
            io.BytesIO(b'{"detail":"boom"}'),
        )

    monkeypatch.setattr(sg, "_urlopen", transport)
    with pytest.raises(cls):
        _backend().generate_stream(
            on_chunk=lambda chunk, rate: None,
            text="hi",
            language="English",
            mode="builtin",
            speaker="Vivian",
        )


def test_generate_stream_sniffs_wav_behind_generic_content_type(monkeypatch):
    buffer = io.BytesIO()
    soundfile.write(buffer, np.full((240, 1), 0.1, dtype=np.float32), 24000, format="WAV")
    monkeypatch.setattr(
        sg,
        "_urlopen",
        _Transport(
            [
                _StreamResponse(
                    [buffer.getvalue()],
                    {
                        "Content-Type": "application/octet-stream",
                        "X-Finish-Reason": "stop",
                    },
                )
            ]
        ),
    )
    calls = []
    audio, sr, info = _backend().generate_stream(
        on_chunk=lambda chunk, rate: calls.append(len(chunk)),
        text="hi",
        language="English",
        mode="builtin",
        speaker="Vivian",
    )
    assert sr == 24000
    assert info["streamed"] is False
    assert calls == [240]
    assert len(audio) == 240


# --------------------------------------------------------------------------- #
# say.run(sink=...) integration
# --------------------------------------------------------------------------- #
def _args(tmp_path: Path, model_dir: Path, text: str, out: Path):
    argv = [
        "say",
        text,
        "--voice",
        "builtin:Vivian",
        "--backend",
        "sglang",
        "--backend-model",
        CUSTOM_MODEL,
        "--out",
        str(out),
        "--model-dir",
        str(model_dir),
        "--data-dir",
        str(tmp_path / "data"),
        "--cache-dir",
        str(tmp_path / "cache"),
    ]
    args = build_parser().parse_args(argv)
    return build_config(args), args


def test_say_streams_backend_chunks_into_sink(monkeypatch, tmp_path, model_dir):
    transport = _Transport(
        [
            _StreamResponse(
                [_pcm([0, 1000]), _pcm([2000, 3000])], _speech_headers()
            ),
            _StreamResponse(
                [_pcm([4000]), _pcm([5000, 6000])], _speech_headers()
            ),
        ]
    )
    monkeypatch.setattr(sg, "_urlopen", transport)
    out = tmp_path / "out.wav"
    cfg, args = _args(tmp_path, model_dir, "你好。世界。", out)
    sink = RecordingSink()

    result = say_cmd.run(cfg, args, sink=sink)

    assert result["ok"] is True
    assert out.is_file()
    assert sink.begun == [(24000, 0)]
    # Two sentences, two chunks each: the sink never waits for the full
    # sentence, and no chunk is fed twice.
    assert len(sink.segments) == 4
    assert [len(chunk) for chunk in sink.segments] == [2, 2, 1, 2]
    assert sink.pauses == [300]
    assert sink.trailing == [0]
    assert sink.aborted == 0
    assert [body["stream"] for body in (transport.body(0), transport.body(1))] == [
        True,
        True,
    ]


def test_say_without_sink_keeps_buffered_request(monkeypatch, tmp_path, model_dir):
    wav = io.BytesIO()
    soundfile.write(wav, np.zeros((240, 1), dtype=np.float32), 24000, format="WAV")
    transport = _Transport(
        [
            _StreamResponse([wav.getvalue()], {"Content-Type": "audio/wav"}),
            _StreamResponse([wav.getvalue()], {"Content-Type": "audio/wav"}),
        ]
    )
    monkeypatch.setattr(sg, "_urlopen", transport)
    out = tmp_path / "out.wav"
    cfg, args = _args(tmp_path, model_dir, "你好。世界。", out)

    result = say_cmd.run(cfg, args)

    assert result["ok"] is True
    assert [body["stream"] for body in (transport.body(0), transport.body(1))] == [
        False,
        False,
    ]
    assert all(
        body["response_format"] == "wav" for body in (transport.body(0), transport.body(1))
    )


def test_say_streams_leading_pause_before_first_chunk(monkeypatch, tmp_path, model_dir):
    transport = _Transport(
        [
            _StreamResponse([_pcm([0, 1]), _pcm([2, 3])], _speech_headers()),
            _StreamResponse([_pcm([4, 5])], _speech_headers()),
        ]
    )
    monkeypatch.setattr(sg, "_urlopen", transport)
    out = tmp_path / "out.wav"
    cfg, args = _args(
        tmp_path, model_dir, "[[pause:250]]你好。世界。", out
    )
    sink = RecordingSink()

    result = say_cmd.run(cfg, args, sink=sink)

    assert result["ok"] is True
    assert sink.begun == [(24000, 250)]
    assert sink.pauses == [300]


def test_say_mixes_cached_and_streamed_segments(monkeypatch, tmp_path, model_dir):
    wav = io.BytesIO()
    soundfile.write(wav, np.zeros((240, 1), dtype=np.float32), 24000, format="WAV")
    warm = _Transport([_StreamResponse([wav.getvalue()], {"Content-Type": "audio/wav"})])
    monkeypatch.setattr(sg, "_urlopen", warm)
    cfg, args = _args(tmp_path, model_dir, "你好。", tmp_path / "warm.wav")
    assert say_cmd.run(cfg, args)["ok"] is True

    transport = _Transport(
        [_StreamResponse([_pcm([0, 1]), _pcm([2, 3])], _speech_headers())]
    )
    monkeypatch.setattr(sg, "_urlopen", transport)
    sink = RecordingSink()
    cfg2, args2 = _args(tmp_path, model_dir, "你好。世界。", tmp_path / "out.wav")
    result = say_cmd.run(cfg2, args2, sink=sink)

    assert result["ok"] is True
    assert len(transport.speech_requests()) == 1
    assert sink.begun == [(24000, 0)]
    # Cached first sentence arrives whole, the second one in two chunks.
    assert [len(chunk) for chunk in sink.segments] == [240, 2, 2]
    assert sink.pauses == [300]


def test_say_streamed_sample_rate_mismatch_aborts_sink(
    monkeypatch, tmp_path, model_dir
):
    transport = _Transport(
        [
            _StreamResponse([_pcm([0, 1])], _speech_headers()),
            _StreamResponse(
                [_pcm([2, 3])], _speech_headers(**{"X-Sample-Rate": "16000"})
            ),
        ]
    )
    monkeypatch.setattr(sg, "_urlopen", transport)
    sink = RecordingSink()
    cfg, args = _args(tmp_path, model_dir, "你好。世界。", tmp_path / "out.wav")

    with pytest.raises(ModelError) as excinfo:
        say_cmd.run(cfg, args, sink=sink)

    assert "sample rate changed" in excinfo.value.message
    assert len(sink.segments) == 1  # only the first sentence reached the sink
    assert sink.aborted == 1


def test_say_cancel_check_runs_between_stream_chunks(monkeypatch, tmp_path, model_dir):
    transport = _Transport(
        [
            _StreamResponse(
                [_pcm([0, 1]), _pcm([2, 3]), _pcm([4, 5])], _speech_headers()
            )
        ]
    )
    monkeypatch.setattr(sg, "_urlopen", transport)
    calls = {"n": 0}

    def cancel_check():
        calls["n"] += 1
        return calls["n"] >= 3

    sink = RecordingSink()
    cfg, args = _args(tmp_path, model_dir, "你好。", tmp_path / "out.wav")

    with pytest.raises(CancelledError):
        say_cmd.run(cfg, args, cancel_check=cancel_check, sink=sink)

    # Loop checkpoint, then the check before each chunk; the second aborts.
    assert calls["n"] == 3
    assert sink.aborted == 1
