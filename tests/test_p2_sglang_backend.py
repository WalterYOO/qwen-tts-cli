"""Built-in ``sglang`` backend: metadata, request mapping, HTTP and preflight."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import sys
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile

from qtts_cli.backends import sglang as sg
from qtts_cli.backends.base import (
    ensure_instance_capabilities,
    ensure_instance_protocol,
)
from qtts_cli.backends.registry import preflight_voice_ref, resolve_backend
from qtts_cli.cache import cache_key
from qtts_cli.catalog import ModelInfo
from qtts_cli.errors import (
    CapabilityError,
    InputError,
    ModelError,
    UsageError,
)
from qtts_cli.plan import VoiceResolution, resolve_voice
from qtts_cli.capabilities import parse_voice_ref
from qtts_cli.voice_store import VoiceStore


BASE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"


# --------------------------------------------------------------------------- #
# Fixtures / helpers
# --------------------------------------------------------------------------- #
def _wav_bytes(sr=24000, samples=480, channels=1):
    data = np.zeros((samples, channels), dtype=np.float32)
    data[:, 0] = np.linspace(-0.25, 0.25, samples)
    if channels == 2:
        data[:, 1] = data[:, 0]
    buffer = io.BytesIO()
    soundfile.write(buffer, data, sr, format="WAV")
    return buffer.getvalue()


class _Response:
    status = 200

    def __init__(self, payload=b"", headers=None):
        self._payload = payload
        self._pos = 0
        self.headers = dict(headers or {})

    def read(self, n=-1):
        if n is None or n < 0:
            chunk = self._payload[self._pos :]
            self._pos = len(self._payload)
            return chunk
        chunk = self._payload[self._pos : self._pos + n]
        self._pos += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None


class _FakeHTTP:
    def __init__(self, payload=None, *, headers=None, error=None):
        self.calls = []
        self.payload = _wav_bytes() if payload is None else payload
        self.headers = {
            "X-Finish-Reason": "stop",
            "X-Request-Id": "req-1",
            "X-Sample-Rate": "24000",
            **(headers or {}),
        }
        self.error = error

    def __call__(self, request, timeout):
        self.calls.append((request, timeout))
        if self.error is not None:
            raise self.error
        return _Response(self.payload, self.headers)

    def body(self, index=-1):
        request = self.calls[index][0]
        return json.loads(request.data.decode("utf-8"))


def _backend(
    model_id="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    *,
    base_url="http://localhost:8000/v1",
    api_key=None,
    timeout=10.0,
):
    model = sg.synthetic_model(model_id, base_url)
    return sg.SglangBackend(
        SimpleNamespace(),
        model,
        base_url=base_url,
        timeout=timeout,
        api_key=api_key,
    )


def _model(kind="clone", size="1b7", name="Qwen3-TTS-12Hz-1.7B-Base"):
    return ModelInfo(
        path=Path("/tmp/definitely-not-a-model"),
        name=name,
        model_type="qwen3_tts",
        tts_model_type={
            "builtin": "custom_voice",
            "clone": "base",
            "design": "voice_design",
        }[kind],
        size=size,
        kind=kind,
        supports_instruct=(kind == "builtin" and size == "1b7") or kind == "design",
    )


def _voice(mode="clone", **kwargs):
    return VoiceResolution(
        ref=kwargs.pop("ref", f"{mode}:x"),
        mode=mode,
        model=kwargs.pop("model", _model(mode)),
        **kwargs,
    )


def _write_voice(
    store: VoiceStore,
    name: str,
    *,
    kind="clone",
    source=None,
    ref_bytes=b"RIFFxxxx",
    prompt=False,
):
    directory = store.dir_for(name)
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "name": name,
        "kind": kind,
        "source": source
        if source is not None
        else {"type": kind, "mode": "xvec", "ref_audio": "ref.wav"},
    }
    (directory / "voice.json").write_text(json.dumps(payload), encoding="utf-8")
    if ref_bytes is not None:
        (directory / "ref.wav").write_bytes(ref_bytes)
    if prompt:
        (directory / "prompt.safetensors").write_bytes(b"prompt")
    return directory


# --------------------------------------------------------------------------- #
# Model parsing / capabilities / identity
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "model_id,kind,tts_type,size,instruct",
    [
        ("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "builtin", "custom_voice", "1b7", True),
        ("Qwen3-TTS-12Hz-0.6B-CustomVoice", "builtin", "custom_voice", "0b6", False),
        ("Qwen3-TTS-12Hz-1.7B-Base", "clone", "base", "1b7", False),
        ("Qwen3-TTS-12Hz-0.6B-Base", "clone", "base", "0b6", False),
        ("Qwen3-TTS-12Hz-1.7B-VoiceDesign", "design", "voice_design", "1b7", True),
        ("qwen3_tts_12hz_1.7b_base", "clone", "base", "1b7", False),
        ("/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign", "design", "voice_design", "1b7", True),
    ],
)
def test_parse_model_id(model_id, kind, tts_type, size, instruct):
    parsed = sg.parse_model_id(model_id)
    assert parsed.kind == kind
    assert parsed.tts_model_type == tts_type
    assert parsed.size == size
    assert parsed.supports_instruct is instruct
    assert parsed.model_id == model_id


@pytest.mark.parametrize(
    "model_id",
    [
        "Qwen3-TTS-Base",
        "Qwen3-TTS-12Hz-1.7B",
        "Qwen3-ASR-0.6B",
        "Qwen3-TTS-12Hz-0.6B-VoiceDesign",
        "",
    ],
)
def test_parse_model_id_rejects(model_id):
    with pytest.raises(UsageError) as excinfo:
        sg.parse_model_id(model_id)
    assert excinfo.value.code == 2


def test_capabilities_are_per_checkpoint():
    builtin = sg.capabilities_for(
        sg.synthetic_model("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "http://h")
    )
    assert builtin.modes == frozenset({"builtin"})
    assert builtin.instruct_modes == frozenset({"builtin"})
    assert builtin.sampling == frozenset(sg.FORWARD_SAMPLING)
    assert "do_sample" not in builtin.sampling
    assert len(builtin.sampling) == 5
    assert builtin.languages == sg.SGLANG_LANGUAGES
    assert "Cantonese" not in builtin.languages
    assert builtin.remote is True

    small = sg.capabilities_for(
        sg.synthetic_model("Qwen3-TTS-12Hz-0.6B-CustomVoice", "http://h")
    )
    assert small.modes == frozenset({"builtin"})
    assert small.instruct_modes == frozenset()

    base = sg.capabilities_for(sg.synthetic_model("Qwen3-TTS-12Hz-1.7B-Base", "http://h"))
    assert base.modes == frozenset({"clone"})
    assert base.instruct_modes == frozenset()

    design = sg.capabilities_for(
        sg.synthetic_model("Qwen3-TTS-12Hz-1.7B-VoiceDesign", "http://h")
    )
    assert design.modes == frozenset({"design"})
    assert design.instruct_modes == frozenset({"design"})


def test_synthetic_model_fields_and_opaque_path():
    first = sg.synthetic_model(
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "http://a:8000"
    )
    second = sg.synthetic_model(
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "http://b:8000"
    )
    assert first.kind == "builtin"
    assert first.tts_model_type == "custom_voice"
    assert first.size == "1b7"
    assert first.speakers == list(sg.CUSTOMVOICE_SPEAKERS)
    assert first.languages == list(sg.SGLANG_LANGUAGES)
    assert first.supports_instruct is True
    assert first.fingerprint == "sglang:Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    # ``Path`` collapses ``//``; treat the path as an opaque slot key.
    assert first.path != second.path

    base = sg.synthetic_model("Qwen3-TTS-12Hz-1.7B-Base", "http://a:8000")
    assert base.speakers == []
    assert base.supports_instruct is False


def test_backend_identity_distinguishes_url_and_model():
    a = sg.backend_identity("http://a:8000", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    b = sg.backend_identity("http://b:8000", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    c = sg.backend_identity("http://a:8000", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")
    assert len({a, b, c}) == 3
    assert a == sg.backend_identity("http://a:8000", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    assert "secret" not in a


# --------------------------------------------------------------------------- #
# Configuration validation (B4 / nit 6 / nit 3)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "raw,expected",
    [
        (None, "http://localhost:8000/v1"),
        (" HTTP://LOCALHOST:8000/v1/ ", "http://localhost:8000/v1"),
        ("https://gw.example.com/sglang/v1/", "https://gw.example.com/sglang/v1"),
        ("http://[::1]:8000/v1", "http://[::1]:8000/v1"),
    ],
)
def test_normalize_base_url_valid(raw, expected):
    assert sg.normalize_base_url(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "localhost:8000",
        "ftp://host:8000",
        "http://",
        "http://host:8000",
        "https://gw.example.com/sglang",
        "http://host:8000/api/v2",
        "http://host:8000/path?x=1",
        "http://host:8000/path#frag",
        "http://user:pass@host:8000",
        "http://[::1",
        "http://host:abc",
        "http://host:99999",
    ],
)
def test_normalize_base_url_rejects(raw):
    with pytest.raises(UsageError) as excinfo:
        sg.normalize_base_url(raw)
    assert excinfo.value.code == 2
    assert "secret" not in excinfo.value.message


def test_timeout_and_api_key_validation(monkeypatch):
    monkeypatch.delenv("SGLANG_TIMEOUT", raising=False)
    assert sg.timeout_s() == sg.DEFAULT_TIMEOUT_S
    for value in ("abc", "", "-1", "0", "inf", "nan"):
        monkeypatch.setenv("SGLANG_TIMEOUT", value)
        with pytest.raises(UsageError) as excinfo:
            sg.timeout_s()
        assert excinfo.value.code == 2
    monkeypatch.setenv("SGLANG_TIMEOUT", "12.5")
    assert sg.timeout_s() == 12.5

    monkeypatch.delenv("SGLANG_API_KEY", raising=False)
    assert sg.api_key_from_env() is None
    monkeypatch.setenv("SGLANG_API_KEY", "")
    assert sg.api_key_from_env() is None
    monkeypatch.setenv("SGLANG_API_KEY", "abc\ndef")
    with pytest.raises(UsageError) as excinfo:
        sg.api_key_from_env()
    assert excinfo.value.code == 2
    monkeypatch.setenv("SGLANG_API_KEY", "secret")
    assert sg.api_key_from_env() == "secret"


def _args(**kwargs):
    values = {"backend": "sglang", "backend_model": None, "model": None}
    values.update(kwargs)
    return SimpleNamespace(**values)


def test_resolve_backend_defaults_and_overrides(monkeypatch):
    monkeypatch.setenv("SGLANG_BASE_URL", "http://sgl.test:8123/v1/")
    monkeypatch.delenv("SGLANG_TIMEOUT", raising=False)
    spec = resolve_backend("sglang", SimpleNamespace(), _args())
    assert spec.identity == (
        "sglang:http://sgl.test:8123/v1:Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    )
    assert spec.remote is True
    assert spec.capabilities.modes == frozenset({"builtin"})
    assert spec.require_clone_prompt is False

    spec = resolve_backend(
        "sglang",
        SimpleNamespace(),
        _args(backend_model="Qwen/Qwen3-TTS-12Hz-1.7B-Base"),
    )
    assert spec.models[0].kind == "clone"
    assert spec.capabilities.modes == frozenset({"clone"})

    for bad in ({"model": "local"}, {"backend_model": ""}):
        with pytest.raises(UsageError) as excinfo:
            resolve_backend("sglang", SimpleNamespace(), _args(**bad))
        assert excinfo.value.code == 2

    with pytest.raises(UsageError):
        resolve_backend(
            "sglang",
            SimpleNamespace(),
            _args(backend_model="Qwen3-TTS-12Hz-0.6B-VoiceDesign"),
        )


def test_resolve_backend_imports_no_optional_runtime():
    # Resolving the backend must not import the sglang runtime, nor any HTTP
    # client: the transport is stdlib urllib.  A subprocess keeps this immune
    # to modules other tests happen to have imported.
    import subprocess

    code = """
import sys
from types import SimpleNamespace
from qtts_cli.backends.registry import resolve_backend

spec = resolve_backend("sglang", SimpleNamespace(), SimpleNamespace(
    backend="sglang", backend_model=None, model=None))
assert spec.identity.startswith("sglang:")
for forbidden in ("sglang", "sglang_omni", "requests", "httpx", "torch"):
    assert forbidden not in sys.modules, forbidden
print("clean")
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "clean"


def test_snapshot_config_survives_later_env_changes(monkeypatch):
    monkeypatch.setenv("SGLANG_BASE_URL", "http://old:8000/v1")
    monkeypatch.setenv("SGLANG_TIMEOUT", "42")
    spec = resolve_backend("sglang", SimpleNamespace(), _args())
    monkeypatch.setenv("SGLANG_BASE_URL", "http://other:9999/v1")
    monkeypatch.setenv("SGLANG_TIMEOUT", "abc")
    backend = spec.create(SimpleNamespace(), spec.models[0])
    assert backend.base_url == "http://old:8000/v1"
    assert backend.timeout == 42.0
    fake = _FakeHTTP()
    monkeypatch.setattr(sg, "_urlopen", fake)
    backend.generate(text="hi", language="English", mode="builtin", speaker="Vivian")
    assert fake.calls[0][0].full_url == "http://old:8000/v1/audio/speech"


# --------------------------------------------------------------------------- #
# Request mapping
# --------------------------------------------------------------------------- #
def _generate(monkeypatch, backend, **kwargs):
    fake = _FakeHTTP()
    monkeypatch.setattr(sg, "_urlopen", fake)
    audio, sr, info = backend.generate(**kwargs)
    return fake, audio, sr, info


def test_builtin_body_is_exact(monkeypatch):
    backend = _backend()
    fake, audio, sr, info = _generate(
        monkeypatch,
        backend,
        text="你好，世界。",
        language="Chinese",
        mode="builtin",
        speaker="Vivian",
        instruct="用温柔的语气",
        sampling={
            "temperature": 0.5,
            "top_p": 0.9,
            "top_k": 7,
            "repetition_penalty": 1.1,
            "max_new_tokens": 256,
        },
        seed=7,
    )
    body = fake.body()
    assert body["model"] == "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    assert body["input"] == "你好，世界。"
    assert body["task_type"] == "CustomVoice"
    assert body["voice"] == "Vivian"
    assert body["instructions"] == "用温柔的语气"
    assert body["language"] == "Chinese"
    assert body["response_format"] == "wav"
    assert body["stream"] is False
    assert body["seed"] == 7
    assert body["temperature"] == 0.5
    assert body["top_p"] == 0.9
    assert body["top_k"] == 7
    assert body["repetition_penalty"] == 1.1
    assert body["max_new_tokens"] == 256
    for forbidden in (
        "references",
        "ref_audio",
        "ref_text",
        "x_vector_only_mode",
        "do_sample",
        "speed",
        "sample_rate",
        "epsilon_cutoff",
    ):
        assert forbidden not in body
    assert sr == 24000
    assert info["backend"] == "sglang"
    assert info["finish_reason"] == "stop"
    assert info["request_id"] == "req-1"


def test_builtin_omits_empty_instructions_and_rejects_06b_instruct(monkeypatch):
    backend = _backend()
    fake, *_ = _generate(
        monkeypatch,
        backend,
        text="hi",
        language="English",
        mode="builtin",
        speaker="Vivian",
        instruct="",
    )
    assert "instructions" not in fake.body()

    small = _backend("Qwen3-TTS-12Hz-0.6B-CustomVoice")
    fake = _FakeHTTP()
    monkeypatch.setattr(sg, "_urlopen", fake)
    with pytest.raises(CapabilityError) as excinfo:
        small.generate(
            text="hi", language="English", mode="builtin", speaker="Vivian",
            instruct="happy",
        )
    assert excinfo.value.code == 4
    assert fake.calls == []


def test_clone_icl_body(monkeypatch):
    backend = _backend("Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    payload = b"RIFF-reference"
    data_url = "data:audio/wav;base64," + base64.b64encode(payload).decode("ascii")
    prompt = {"data_url": data_url, "ref_text": "reference text", "x_vector_only_mode": False}
    fake, *_ = _generate(
        monkeypatch,
        backend,
        text="要合成的文本。",
        language="Chinese",
        mode="clone",
        prompt_items=prompt,
    )
    body = fake.body()
    assert body["task_type"] == "Base"
    reference = body["references"][0]
    assert reference["text"] == "reference text"
    assert reference["audio_path"].startswith("data:audio/")
    encoded = reference["audio_path"].split(",", 1)[1]
    assert base64.b64decode(encoded) == payload
    assert "x_vector_only_mode" not in body
    assert "voice" not in body
    assert "instructions" not in body
    assert "data" not in reference


def test_clone_xvec_body(monkeypatch):
    backend = _backend("Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    prompt = {
        "data_url": "data:audio/wav;base64,UklGRg==",
        "ref_text": "ignored",
        "x_vector_only_mode": True,
    }
    fake, *_ = _generate(
        monkeypatch,
        backend,
        text="hi",
        language="English",
        mode="clone",
        prompt_items=prompt,
    )
    body = fake.body()
    assert body["x_vector_only_mode"] is True
    assert "text" not in body["references"][0]


def test_design_body(monkeypatch):
    backend = _backend("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
    fake, *_ = _generate(
        monkeypatch,
        backend,
        text="你好。",
        language="Chinese",
        mode="design",
        instruct="温柔、自然的年轻女声",
    )
    body = fake.body()
    assert body["task_type"] == "VoiceDesign"
    assert body["instructions"] == "温柔、自然的年轻女声"
    assert "voice" not in body
    assert "references" not in body
    assert "ref_audio" not in body

    with pytest.raises(CapabilityError):
        backend.generate(text="hi", language="English", mode="design", instruct="")


def test_sampling_whitelist_drops_unknown_keys(monkeypatch):
    backend = _backend()
    fake, *_ = _generate(
        monkeypatch,
        backend,
        text="hi",
        language="English",
        mode="builtin",
        speaker="Vivian",
        sampling={
            "do_sample": True,
            "speed": 1.5,
            "sample_rate": 16000,
            "epsilon_cutoff": 0.1,
            "temperature": 0.7,
            "top_k": 3.8,
        },
        seed=99,
    )
    body = fake.body()
    assert body["temperature"] == 0.7
    assert body["top_k"] == 3  # int()-coerced
    assert body["seed"] == 99
    for forbidden in ("do_sample", "speed", "sample_rate", "epsilon_cutoff"):
        assert forbidden not in body


# --------------------------------------------------------------------------- #
# HTTP behaviour
# --------------------------------------------------------------------------- #
def _http_error(status, body):
    return urllib.error.HTTPError(
        "http://localhost:8000/v1/audio/speech",
        status,
        "err",
        {"Content-Type": "application/json"},
        io.BytesIO(body),
    )


@pytest.mark.parametrize(
    "status,cls,code",
    [
        (400, InputError, 4),
        (422, InputError, 4),
        (401, ModelError, 3),
        (403, ModelError, 3),
        (404, ModelError, 3),
        (407, ModelError, 3),
        (408, ModelError, 3),
        (429, ModelError, 3),
        (500, ModelError, 3),
        (502, ModelError, 3),
        (503, ModelError, 3),
        (418, InputError, 4),
    ],
)
def test_http_error_mapping(monkeypatch, status, cls, code):
    body = json.dumps(
        {"error": {"message": "boom", "type": "X", "param": "voice", "code": status}}
    ).encode()
    backend = _backend()
    monkeypatch.setattr(sg, "_urlopen", _FakeHTTP(error=_http_error(status, body)))
    with pytest.raises(cls) as excinfo:
        backend.generate(text="hi", language="English", mode="builtin", speaker="Vivian")
    assert excinfo.value.code == code


def test_404_hint_names_the_derived_speech_url(monkeypatch):
    backend = _backend()
    monkeypatch.setattr(
        sg, "_urlopen", _FakeHTTP(error=_http_error(404, b'{"error":"nf"}'))
    )
    with pytest.raises(ModelError) as excinfo:
        backend.generate(
            text="hi", language="English", mode="builtin", speaker="Vivian"
        )
    assert "http://localhost:8000/v1/audio/speech" in excinfo.value.message
    assert "/v1/v1/" not in excinfo.value.message


def test_http_400_message_and_details(monkeypatch):
    body = json.dumps(
        {
            "error": {
                "message": "Unknown voice 'X'. Supported voices: Vivian",
                "type": "BadRequestError",
                "param": "voice",
                "code": 400,
            }
        }
    ).encode()
    monkeypatch.setattr(sg, "_urlopen", _FakeHTTP(error=_http_error(400, body)))
    with pytest.raises(InputError) as excinfo:
        _backend().generate(
            text="hi", language="English", mode="builtin", speaker="X"
        )
    assert "Unknown voice" in excinfo.value.message
    assert excinfo.value.details["status"] == 400
    assert excinfo.value.details["param"] == "voice"


def test_http_422_detail_envelope_and_non_json(monkeypatch):
    detail = json.dumps({"detail": [{"loc": ["body", "input"], "msg": "bad"}]}).encode()
    monkeypatch.setattr(sg, "_urlopen", _FakeHTTP(error=_http_error(422, detail)))
    with pytest.raises(InputError) as excinfo:
        _backend().generate(text="hi", language="English", mode="builtin", speaker="Vivian")
    assert "request validation failed" in excinfo.value.message

    plain = b"<html>\n  gateway says no  </html>" + b"x" * 2000
    monkeypatch.setattr(sg, "_urlopen", _FakeHTTP(error=_http_error(400, plain)))
    with pytest.raises(InputError) as excinfo:
        _backend().generate(text="hi", language="English", mode="builtin", speaker="Vivian")
    assert len(excinfo.value.message) < 800
    assert "\n" not in excinfo.value.message


def test_http_413_has_proxy_hint(monkeypatch):
    monkeypatch.setattr(
        sg, "_urlopen", _FakeHTTP(error=_http_error(413, b"too large"))
    )
    with pytest.raises(InputError) as excinfo:
        _backend().generate(text="hi", language="English", mode="builtin", speaker="Vivian")
    assert excinfo.value.code == 4
    assert "client_max_body_size" in excinfo.value.message


class _TrackingBody(io.BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.read_sizes = []

    def read(self, n=-1):
        self.read_sizes.append(n)
        return super().read(n)


def test_http_error_body_read_is_bounded(monkeypatch):
    body = _TrackingBody(b"x" * (4 * 1024 * 1024))
    error = urllib.error.HTTPError(
        "http://localhost:8000/v1/audio/speech",
        500,
        "err",
        {"Content-Type": "text/html"},
        body,
    )
    monkeypatch.setattr(sg, "_urlopen", _FakeHTTP(error=error))
    with pytest.raises(ModelError) as excinfo:
        _backend().generate(
            text="hi", language="English", mode="builtin", speaker="Vivian"
        )
    assert body.read_sizes == [sg.MAX_ERROR_BODY_BYTES]
    assert len(excinfo.value.message) < 1024


def test_network_errors_are_model_errors(monkeypatch):
    for error in (
        urllib.error.URLError("refused"),
        TimeoutError("slow"),
    ):
        monkeypatch.setattr(sg, "_urlopen", _FakeHTTP(error=error))
        with pytest.raises(ModelError) as excinfo:
            _backend().generate(
                text="hi", language="English", mode="builtin", speaker="Vivian"
            )
        assert excinfo.value.code == 3
        assert "http://localhost:8000/health" in excinfo.value.message
        assert "/v1/health" not in excinfo.value.message


def test_empty_and_invalid_audio(monkeypatch):
    for payload in (b"", b"not audio"):
        monkeypatch.setattr(sg, "_urlopen", _FakeHTTP(payload=payload))
        with pytest.raises(ModelError) as excinfo:
            _backend().generate(
                text="hi", language="English", mode="builtin", speaker="Vivian"
            )
        assert excinfo.value.code == 3


def test_invalid_sample_rate(monkeypatch):
    class FakeSoundfile:
        @staticmethod
        def read(*args, **kwargs):
            return np.zeros((4, 1), dtype=np.float32), 0

    monkeypatch.setitem(sys.modules, "soundfile", FakeSoundfile)
    monkeypatch.setattr(sg, "_urlopen", _FakeHTTP(payload=b"whatever"))
    with pytest.raises(ModelError) as excinfo:
        _backend().generate(
            text="hi", language="English", mode="builtin", speaker="Vivian"
        )
    assert excinfo.value.code == 3


def test_response_size_cap(monkeypatch):
    monkeypatch.setattr(sg, "MAX_RESPONSE_BYTES", 8)
    monkeypatch.setattr(sg, "_urlopen", _FakeHTTP(payload=b"012345678"))
    with pytest.raises(ModelError) as excinfo:
        _backend().generate(
            text="hi", language="English", mode="builtin", speaker="Vivian"
        )
    assert excinfo.value.code == 3
    assert "exceeds" in excinfo.value.message


def test_finish_reason_length_and_sample_rate_cross_check(monkeypatch, caplog):
    headers = {"X-Finish-Reason": "length", "X-Sample-Rate": "24000"}
    monkeypatch.setattr(sg, "_urlopen", _FakeHTTP(headers=headers))
    with caplog.at_level("DEBUG", logger="qtts_cli.backends.sglang"):
        audio, sr, info = _backend().generate(
            text="hi", language="English", mode="builtin", speaker="Vivian"
        )
    assert audio.size == 480
    assert info["finish_reason"] == "length"
    assert info["header_sample_rate"] == 24000
    assert "disagrees" not in caplog.text

    caplog.clear()
    headers = {"X-Sample-Rate": "16000"}
    monkeypatch.setattr(sg, "_urlopen", _FakeHTTP(headers=headers))
    with caplog.at_level("DEBUG", logger="qtts_cli.backends.sglang"):
        _audio, sr, info = _backend().generate(
            text="hi", language="English", mode="builtin", speaker="Vivian"
        )
    assert sr == 24000
    assert info["header_sample_rate"] == 16000
    assert "disagrees" in caplog.text


def test_authorization_header_and_no_key_in_info(monkeypatch):
    backend = _backend(api_key="secret")
    fake, _audio, _sr, info = _generate(
        monkeypatch, backend, text="hi", language="English", mode="builtin",
        speaker="Vivian",
    )
    request = fake.calls[0][0]
    assert request.get_header("Authorization") == "Bearer secret"
    assert request.get_header("User-agent").startswith("qtts/")
    assert "secret" not in json.dumps(info)


# --------------------------------------------------------------------------- #
# Protocol / preflight
# --------------------------------------------------------------------------- #
def test_protocol_attributes_and_load_release(tmp_path):
    spec = resolve_backend(
        "sglang", SimpleNamespace(), _args()
    )
    backend = spec.create(SimpleNamespace(), spec.models[0])
    ensure_instance_protocol(backend, spec)
    ensure_instance_capabilities(backend, spec)
    assert backend.model_info is spec.models[0]
    assert backend.model is None
    assert backend.device is None
    assert backend.dtype_name is None
    assert backend.load_ms is None
    assert backend.capabilities.modes == frozenset({"builtin"})
    assert callable(backend.build_clone_prompt_items)

    assert backend.load() is backend
    assert backend.model is backend
    assert isinstance(backend.load_ms, float)
    backend.release()
    assert backend.model is None


def test_preflight_reference_checks(monkeypatch, tmp_path):
    store = VoiceStore(tmp_path / "data")
    cfg = SimpleNamespace(data_dir=tmp_path / "data", offline=False)
    plan = SimpleNamespace(
        voice=_voice("clone", voice_name="alice"), segments=[], instruct=None
    )

    with pytest.raises(InputError) as excinfo:
        sg.preflight(plan, cfg, None)
    assert excinfo.value.code == 4

    directory = _write_voice(store, "alice")
    sg.preflight(plan, cfg, None)

    _write_voice(store, "bob", source={"type": "clone", "mode": "xvec", "ref_audio": "../evil.wav"})
    (tmp_path / "data" / "voices" / "evil.wav").write_bytes(b"RIFF")
    with pytest.raises(InputError) as excinfo:
        sg.preflight(
            SimpleNamespace(voice=_voice("clone", voice_name="bob"), segments=[], instruct=None),
            cfg,
            None,
        )
    assert excinfo.value.code == 4

    monkeypatch.setattr(sg, "MAX_REFERENCE_AUDIO_BYTES", 4)
    (directory / "ref.wav").write_bytes(b"12345")
    with pytest.raises(InputError) as excinfo:
        sg.preflight(plan, cfg, None)
    assert excinfo.value.code == 4
    assert "4 bytes" in excinfo.value.message
    assert excinfo.value.details["limit"] == 4

    monkeypatch.setattr(sg, "MAX_REFERENCE_AUDIO_BYTES", 10 * 1024 * 1024)
    (directory / "ref.wav").write_bytes(b"1234")
    icl = SimpleNamespace(
        voice=_voice("clone", voice_name="alice", icl=True, ref_text=""),
        segments=[],
        instruct=None,
    )
    with pytest.raises(InputError) as excinfo:
        sg.preflight(icl, cfg, None)
    assert excinfo.value.code == 4
    sg.preflight(
        SimpleNamespace(
            voice=_voice("clone", voice_name="alice", icl=True, ref_text="hello"),
            segments=[],
            instruct=None,
        ),
        cfg,
        None,
    )


def test_preflight_offline_and_mode_checks(tmp_path):
    cfg = SimpleNamespace(data_dir=tmp_path / "data", offline=True)
    with pytest.raises(UsageError) as excinfo:
        sg.preflight(
            SimpleNamespace(voice=_voice("builtin", speaker="Vivian"), segments=[]),
            cfg,
            None,
        )
    assert excinfo.value.code == 2

    cfg = SimpleNamespace(data_dir=tmp_path / "data", offline=False)
    with pytest.raises(InputError):
        sg.preflight(
            SimpleNamespace(voice=_voice("builtin", speaker=None), segments=[]),
            cfg,
            None,
        )
    with pytest.raises(InputError):
        sg.preflight(
            SimpleNamespace(
                voice=_voice("design", description=None), segments=[], instruct=None
            ),
            cfg,
            None,
        )


# --------------------------------------------------------------------------- #
# B1 / B2 shared changes
# --------------------------------------------------------------------------- #
def test_preflight_voice_ref_store_mapping(tmp_path):
    store = VoiceStore(tmp_path / "data")
    _write_voice(store, "clone-v", kind="clone")
    _write_voice(
        store,
        "design-v",
        kind="design",
        source={"type": "design", "description": "warm"},
    )
    _write_voice(store, "ft-v", kind="finetune", source={"type": "finetune"})

    design_spec = resolve_backend(
        "sglang", SimpleNamespace(),
        _args(backend_model="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"),
    )
    preflight_voice_ref("voice:design-v", design_spec, store)
    with pytest.raises(CapabilityError):
        preflight_voice_ref("voice:clone-v", design_spec, store)
    with pytest.raises(CapabilityError) as excinfo:
        preflight_voice_ref("voice:ft-v", design_spec, store)
    assert "VoiceDesign" in excinfo.value.message
    assert "builtin:<speaker>" not in excinfo.value.message
    assert excinfo.value.details["model_kind"] == "design"
    assert excinfo.value.details["identity"] == design_spec.identity

    builtin_spec = resolve_backend("sglang", SimpleNamespace(), _args())
    with pytest.raises(CapabilityError) as excinfo:
        preflight_voice_ref("voice:ft-v", builtin_spec, store)
    assert "builtin:<speaker>" in excinfo.value.message

    base_spec = resolve_backend(
        "sglang", SimpleNamespace(),
        _args(backend_model="Qwen/Qwen3-TTS-12Hz-1.7B-Base"),
    )
    preflight_voice_ref("voice:clone-v", base_spec, store)
    with pytest.raises(CapabilityError) as excinfo:
        preflight_voice_ref("voice:ft-v", base_spec, store)
    assert "Base checkpoint" in excinfo.value.message

    with pytest.raises(InputError) as excinfo:
        preflight_voice_ref("voice:missing", base_spec, store)
    assert excinfo.value.code == 4

    # store=None keeps the historic behavior.
    with pytest.raises(CapabilityError):
        preflight_voice_ref("voice:design-v", design_spec)


def test_preflight_voice_ref_dashscope_finetune_hint(tmp_path):
    store = VoiceStore(tmp_path / "data")
    _write_voice(
        store, "ft", kind="finetune", source={"type": "finetune"}, ref_bytes=None
    )
    spec = resolve_backend("dashscope", SimpleNamespace(), _args())
    with pytest.raises(CapabilityError) as excinfo:
        preflight_voice_ref("voice:ft", spec, store)
    assert "dashscope cannot load local finetune checkpoints" in excinfo.value.message
    assert "builtin:<voice-id>" in excinfo.value.message
    assert excinfo.value.details["backend"] == "dashscope"
    assert excinfo.value.details["kind"] == "finetune"
    assert excinfo.value.details["identity"].startswith("dashscope:")


def test_clone_reference_hash_is_verified(tmp_path):
    store = VoiceStore(tmp_path / "data")
    original = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 64
    digest = hashlib.sha256(original).hexdigest()
    _write_voice(
        store,
        "alice",
        source={
            "type": "clone",
            "mode": "xvec",
            "ref_audio": "ref.wav",
            "ref_audio_sha256": digest,
        },
        ref_bytes=original,
    )
    backend = _backend(BASE_MODEL)
    items = backend.build_clone_prompt_items(store, "alice")
    assert items["data_url"].startswith("data:audio/wav;base64,")
    encoded = items["data_url"].split(",", 1)[1]
    assert base64.b64decode(encoded) == original

    tampered = original + b"tampered"
    (store.dir_for("alice") / "ref.wav").write_bytes(tampered)
    with pytest.raises(InputError) as excinfo:
        backend.build_clone_prompt_items(store, "alice")
    assert "voice add" in excinfo.value.message
    assert "--force" in excinfo.value.message
    assert excinfo.value.details["expected_ref_audio_sha256"] == digest
    assert excinfo.value.details["actual_ref_audio_sha256"] == hashlib.sha256(
        tampered
    ).hexdigest()

    # Profiles created before the field existed cannot be verified; keep
    # accepting them rather than breaking every legacy voice.
    _write_voice(
        store,
        "legacy",
        source={"type": "clone", "mode": "xvec", "ref_audio": "ref.wav"},
        ref_bytes=b"RIFF\x00\x00\x00\x00WAVElegacy",
    )
    backend.build_clone_prompt_items(store, "legacy")


@pytest.mark.parametrize(
    "payload,media_type",
    [
        (b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 64, "audio/wav"),
        (b"fLaC" + b"\x00" * 64, "audio/flac"),
        (b"OggS" + b"\x00" * 64, "audio/ogg"),
        (b"ID3\x04\x00\x00\x00\x00\x00\x00" + b"\x00" * 64, "audio/mpeg"),
        (b"\xff\xfb\x90\x00" + b"\x00" * 64, "audio/mpeg"),
        (b"not-audio", "audio/wav"),
    ],
)
def test_reference_media_type_sniffed_from_magic(tmp_path, payload, media_type):
    store = VoiceStore(tmp_path / "data")
    _write_voice(
        store,
        "v",
        source={"type": "clone", "mode": "xvec", "ref_audio": "ref.wav"},
        ref_bytes=payload,
    )
    items = _backend(BASE_MODEL).build_clone_prompt_items(store, "v")
    assert items["data_url"].startswith(f"data:{media_type};base64,")


def test_clone_identity_includes_ref_audio_when_prompt_less(tmp_path):
    store = VoiceStore(tmp_path / "data")
    source = {
        "type": "clone",
        "mode": "xvec",
        "ref_audio": "ref.wav",
        "ref_audio_sha256": "aaa",
    }
    _write_voice(store, "alice", source=source, ref_bytes=b"one")
    models = [_model("clone")]

    first = resolve_voice(
        models,
        store,
        parse_voice_ref("voice:alice"),
        require_clone_prompt=False,
    )
    assert first.identity["ref_audio_sha256"] == "aaa"

    source["ref_audio_sha256"] = "bbb"
    _write_voice(store, "alice", source=source, ref_bytes=b"two")
    second = resolve_voice(
        models,
        store,
        parse_voice_ref("voice:alice"),
        require_clone_prompt=False,
    )
    assert second.identity["ref_audio_sha256"] == "bbb"
    assert first.identity != second.identity

    def key(resolution):
        return cache_key(
            text_normalized="hi",
            voice_identity=resolution.identity,
            model_id=resolution.model.model_id,
            model_revision=resolution.model.revision,
            dtype="fp32",
            language="English",
            instruct=None,
            sampling={},
            seed=1,
            model_fingerprint=resolution.model.fingerprint,
        )

    assert key(first) != key(second)

    # With a frozen prompt the identity stays prompt-hash based (regression).
    _write_voice(store, "bob", source=source, ref_bytes=b"one", prompt=True)
    with_prompt = resolve_voice(
        models,
        store,
        parse_voice_ref("voice:bob"),
        require_clone_prompt=False,
    )
    assert with_prompt.prompt_sha256
    assert "ref_audio_sha256" not in with_prompt.identity
    source["ref_audio_sha256"] = "ccc"
    _write_voice(store, "bob", source=source, ref_bytes=b"two", prompt=True)
    with_prompt_two = resolve_voice(
        models,
        store,
        parse_voice_ref("voice:bob"),
        require_clone_prompt=False,
    )
    assert with_prompt_two.identity == with_prompt.identity
