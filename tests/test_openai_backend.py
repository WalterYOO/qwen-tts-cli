"""OpenAI-compatible TTS backend: request mapping, HTTP errors, registry."""

from __future__ import annotations

import base64
import io
import json
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile

from qtts_cli.backends import openai_compat as oc
from qtts_cli.backends.registry import resolve_backend
from qtts_cli.errors import ModelError, UsageError

BASE = "http://127.0.0.1:8001/v1"


@pytest.fixture()
def openai_env(monkeypatch):
    monkeypatch.setenv("QTTS_OPENAI_BASE_URL", BASE)
    for name in (
        "QTTS_OPENAI_API_KEY",
        "QTTS_OPENAI_MODEL",
        "QTTS_OPENAI_REF_AUDIO",
        "QTTS_OPENAI_TIMEOUT",
    ):
        monkeypatch.delenv(name, raising=False)


def _wav_bytes(sr=24000, samples=480, channels=1):
    data = np.zeros((samples, channels), dtype=np.float32)
    data[:, 0] = np.linspace(-0.25, 0.25, samples)
    if channels == 2:
        data[:, 1] = data[:, 0]
    buffer = io.BytesIO()
    soundfile.write(buffer, data, sr, format="WAV")
    return buffer.getvalue()


def _model(kind="builtin"):
    models = oc.synthetic_models("srv-model", BASE)
    return next(model for model in models if model.kind == kind)


class _Post:
    def __init__(self, response=None):
        self.response = _wav_bytes() if response is None else response
        self.calls = []

    def __call__(self, url, payload, key, timeout):
        self.calls.append((url, payload, key, timeout))
        return self.response


def _backend(kind="builtin", backend_model="srv-model"):
    cfg = SimpleNamespace(backend_model=backend_model)
    return oc.OpenAICompatBackend(cfg, _model(kind))


def test_synthetic_models_cover_all_modes():
    models = oc.synthetic_models("srv-model", BASE)
    assert [model.kind for model in models] == ["builtin", "clone", "design"]
    assert all(model.name == "srv-model" for model in models)
    assert all(model.fingerprint == oc.backend_identity(BASE, "srv-model") for model in models)
    by_kind = {model.kind: model for model in models}
    assert by_kind["builtin"].supports_instruct is True
    assert by_kind["builtin"].speakers == list(oc.BUILTIN_SPEAKERS)
    assert by_kind["clone"].supports_instruct is False
    assert by_kind["design"].supports_instruct is True


def test_builtin_request_mapping(monkeypatch, openai_env):
    post = _Post()
    monkeypatch.setattr(oc, "_post", post)
    backend = _backend("builtin")
    audio, sr, info = backend.generate(
        text="hello",
        language="auto",
        mode="builtin",
        speaker="Vivian",
        instruct="happy",
        sampling={"max_new_tokens": 64, "ignored": 1},
    )
    url, payload, key, timeout = post.calls[0]
    assert url == f"{BASE}/audio/speech"
    assert payload == {
        "input": "hello",
        "language": "Auto",
        "response_format": "wav",
        "model": "srv-model",
        "task_type": "CustomVoice",
        "voice": "Vivian",
        "instructions": "happy",
        "max_new_tokens": 64,
    }
    assert key is None
    assert timeout == oc.DEFAULT_TIMEOUT_S
    assert sr == 24000
    assert audio.shape == (480,)
    assert info["backend"] == "openai"
    assert info["mode"] == "builtin"


def test_design_request_mapping(monkeypatch, openai_env):
    post = _Post()
    monkeypatch.setattr(oc, "_post", post)
    backend = _backend("design")
    backend.generate(
        text="hello",
        language="Chinese",
        mode="design",
        instruct="warm narrator",
        sampling={"max_new_tokens": 32},
    )
    _url, payload, _key, _timeout = post.calls[0]
    assert payload["task_type"] == "VoiceDesign"
    assert payload["instructions"] == "warm narrator"
    assert payload["language"] == "Chinese"
    assert "voice" not in payload


def test_clone_request_uses_data_url_by_default(monkeypatch, openai_env, tmp_path):
    ref = tmp_path / "ref.wav"
    payload = _wav_bytes()
    ref.write_bytes(payload)
    post = _Post()
    monkeypatch.setattr(oc, "_post", post)
    backend = _backend("clone")
    backend.generate(
        text="hello",
        language="English",
        mode="clone",
        prompt_items={
            "ref_audio": str(ref),
            "ref_text": "hi",
            "x_vector_only_mode": False,
        },
        sampling={"max_new_tokens": 16},
    )
    body = post.calls[0][1]
    assert body["task_type"] == "Base"
    assert body["ref_text"] == "hi"
    assert body["x_vector_only_mode"] is False
    prefix = "data:audio/wav;base64,"
    assert body["ref_audio"].startswith(prefix)
    assert base64.b64decode(body["ref_audio"][len(prefix) :]) == payload


def test_clone_request_can_send_file_uri(monkeypatch, openai_env, tmp_path):
    ref = tmp_path / "ref.wav"
    ref.write_bytes(_wav_bytes())
    monkeypatch.setenv("QTTS_OPENAI_REF_AUDIO", "file")
    post = _Post()
    monkeypatch.setattr(oc, "_post", post)
    backend = _backend("clone")
    backend.generate(
        text="hello",
        language="English",
        mode="clone",
        prompt_items={"ref_audio": str(ref), "x_vector_only_mode": True},
    )
    body = post.calls[0][1]
    assert body["ref_audio"] == ref.resolve().as_uri()
    assert body["x_vector_only_mode"] is True


def test_api_key_is_bearer_token(monkeypatch, openai_env):
    monkeypatch.setenv("QTTS_OPENAI_API_KEY", "secret")
    post = _Post()
    monkeypatch.setattr(oc, "_post", post)
    _backend().generate(
        text="hello", language="auto", mode="builtin", speaker="Vivian"
    )
    assert post.calls[0][2] == "secret"


def test_missing_model_field_when_unset(monkeypatch, openai_env):
    post = _Post()
    monkeypatch.setattr(oc, "_post", post)
    model = next(
        item for item in oc.synthetic_models("", BASE) if item.kind == "builtin"
    )
    backend = oc.OpenAICompatBackend(SimpleNamespace(backend_model=None), model)
    backend.generate(text="hello", language="auto", mode="builtin", speaker="Vivian")
    assert "model" not in post.calls[0][1]


def test_bad_audio_payload_is_a_model_error(monkeypatch, openai_env):
    post = _Post(response=b"not audio")
    monkeypatch.setattr(oc, "_post", post)
    with pytest.raises(ModelError):
        _backend().generate(
            text="hello", language="auto", mode="builtin", speaker="Vivian"
        )


def test_missing_base_url_fails_at_load(monkeypatch):
    monkeypatch.delenv("QTTS_OPENAI_BASE_URL", raising=False)
    with pytest.raises(ModelError, match="QTTS_OPENAI_BASE_URL"):
        _backend().generate(
            text="hello", language="auto", mode="builtin", speaker="Vivian"
        )


def test_http_error_body_is_surfaced(monkeypatch, openai_env):
    body = json.dumps({"error": {"message": "voice not found"}}).encode()
    error = urllib.error.HTTPError(BASE, 400, "Bad Request", {}, io.BytesIO(body))

    def fake_urlopen(request, timeout=None):
        raise error

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(ModelError) as excinfo:
        oc._default_post(f"{BASE}/audio/speech", {}, None, 1.0)
    assert "HTTP 400" in str(excinfo.value)
    assert "voice not found" in str(excinfo.value)


def test_connection_error_is_a_model_error(monkeypatch, openai_env):
    def fake_urlopen(request, timeout=None):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(ModelError, match="cannot reach"):
        oc._default_post(f"{BASE}/audio/speech", {}, None, 1.0)


def test_registry_spec_is_remote_and_concurrent(openai_env):
    cfg = SimpleNamespace(backend="openai", backend_model="srv-model")
    args = SimpleNamespace(backend="openai", backend_model=None, model=None)
    spec = resolve_backend("openai", cfg, args)
    assert spec.remote is True
    assert spec.strict_speakers is False
    assert spec.require_clone_prompt is False
    assert spec.capabilities.modes == {"builtin", "clone", "design"}
    assert spec.identity == f"openai:{BASE}:srv-model"
    assert spec.configured is not None and spec.configured() is True
    assert {model.kind for model in spec.models} == {"builtin", "clone", "design"}


def test_registry_identity_includes_cache_tag(openai_env, monkeypatch):
    monkeypatch.setenv("QTTS_OPENAI_CACHE_TAG", "ckpt2")
    cfg = SimpleNamespace(backend="openai", backend_model="srv-model")
    args = SimpleNamespace(backend="openai", backend_model=None, model=None)
    spec = resolve_backend("openai", cfg, args)
    assert spec.identity.endswith(":srv-model#ckpt2")
    assert all(model.fingerprint == spec.identity for model in spec.models)


def test_registry_rejects_local_model_flag(openai_env):
    cfg = SimpleNamespace(backend="openai", backend_model=None)
    args = SimpleNamespace(backend="openai", backend_model=None, model="local")
    with pytest.raises(UsageError):
        resolve_backend("openai", cfg, args)


def test_preflight_requires_base_url_unless_dry_run(monkeypatch):
    monkeypatch.delenv("QTTS_OPENAI_BASE_URL", raising=False)
    plan = SimpleNamespace(
        voice=SimpleNamespace(mode="builtin", voice_name=None),
        segments=[],
        instruct=None,
    )
    cfg = SimpleNamespace(offline=False, data_dir=Path("/tmp/nope"))
    with pytest.raises(ModelError, match="QTTS_OPENAI_BASE_URL"):
        oc.preflight(plan, cfg, SimpleNamespace(dry_run=False))
    oc.preflight(plan, cfg, SimpleNamespace(dry_run=True))


def test_preflight_rejects_offline_and_bad_transport(openai_env, monkeypatch):
    plan = SimpleNamespace(
        voice=SimpleNamespace(mode="builtin", voice_name=None),
        segments=[],
        instruct=None,
    )
    with pytest.raises(UsageError, match="offline"):
        oc.preflight(
            plan,
            SimpleNamespace(offline=True, data_dir=Path("/tmp/nope")),
            SimpleNamespace(dry_run=True),
        )
    monkeypatch.setenv("QTTS_OPENAI_REF_AUDIO", "s3")
    with pytest.raises(UsageError, match="QTTS_OPENAI_REF_AUDIO"):
        oc.preflight(
            plan,
            SimpleNamespace(offline=False, data_dir=Path("/tmp/nope")),
            SimpleNamespace(dry_run=True),
        )


def test_bad_timeout_env_is_rejected(openai_env, monkeypatch):
    monkeypatch.setenv("QTTS_OPENAI_TIMEOUT", "0")
    with pytest.raises(UsageError, match="QTTS_OPENAI_TIMEOUT"):
        oc.timeout_s()


def test_base_url_must_be_http():
    with pytest.raises(UsageError, match="http"):
        oc.validate_base_url("127.0.0.1:8001/v1")
    assert oc.validate_base_url(BASE) == BASE


def test_identity_strips_credentials_and_rejects_bad_url(monkeypatch):
    assert (
        oc.backend_identity("http://user:hunter2-do-not-log@host:8001/v1?token=x", "m")
        == "openai:http://host:8001/v1:m"
    )
    monkeypatch.setenv("QTTS_OPENAI_BASE_URL", "127.0.0.1:8001/v1")
    with pytest.raises(UsageError, match="http"):
        _backend().load()


def test_cache_tag_participates_in_identity(monkeypatch):
    monkeypatch.setenv("QTTS_OPENAI_CACHE_TAG", "ckpt2")
    assert oc.cache_tag() == "ckpt2"
    assert oc.backend_identity(BASE, "m") == f"openai:{BASE}:m"
    assert (
        oc.backend_identity(BASE, "m", oc.cache_tag()) == f"openai:{BASE}:m#ckpt2"
    )


def test_http_error_message_shapes():
    assert (
        oc._http_error_message(b'{"message": "plain message"}') == "plain message"
    )
    assert (
        oc._http_error_message(
            b'{"detail": [{"loc": ["body"], "msg": "field required"}, '
            b'{"msg": "bad voice"}]}'
        )
        == "field required; bad voice"
    )
    assert oc._http_error_message(b'{"error": {"message": "x"}}') == "x"
    assert oc._http_error_message(b'{"unrelated": 1}') is None


def test_json_error_body_with_http_200_is_surfaced(monkeypatch, openai_env):
    post = _Post(response=b'{"error": {"message": "unsupported task_type"}}')
    monkeypatch.setattr(oc, "_post", post)
    with pytest.raises(ModelError, match="unsupported task_type"):
        _backend().generate(
            text="hello", language="auto", mode="builtin", speaker="Vivian"
        )


def test_connection_error_hides_url_credentials(monkeypatch):
    def fake_urlopen(request, timeout=None):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    url = "http://user:hunter2-do-not-log@host:1/v1/audio/speech"
    with pytest.raises(ModelError) as excinfo:
        oc._default_post(url, {}, None, 1.0)
    message = str(excinfo.value)
    assert "hunter2-do-not-log" not in message
    assert "user@" not in message
    assert "http://host:1/v1/audio/speech" in message
