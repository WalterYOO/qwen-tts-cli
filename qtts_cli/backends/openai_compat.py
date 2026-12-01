"""OpenAI-compatible TTS backend (remote HTTP, e.g. ``vllm-omni serve``).

The backend speaks ``POST {base}/audio/speech`` and never imports an SDK, so
module import, ``--dry-run``, completion and ``plugins list`` stay
runtime-free.  Builtin/design voices map to ``voice`` + ``instructions``;
clone voices send the reference audio as a data URL (default) or a ``file:``
URI for same-host servers.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ..catalog import ModelInfo
from ..errors import InputError, ModelError, QttsError, UsageError
from .base import BackendCapabilities
from .vllm_omni import _ref_audio_path, preflight as _clone_preflight

DEFAULT_TIMEOUT_S = 120.0
FALLBACK_MODEL_NAME = "openai-compatible"
REF_AUDIO_TRANSPORTS = frozenset({"data", "file"})
# Qwen3-TTS built-in speakers; strict speaker validation stays off so custom
# deployments can pass extra voices through.
BUILTIN_SPEAKERS = (
    "Vivian",
    "Serena",
    "Uncle_Fu",
    "Ryan",
    "Aiden",
    "Ono_Anna",
    "Sohee",
    "Eric",
    "Dylan",
)
_AUDIO_MIME = {
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
}

CAPABILITIES = BackendCapabilities(
    modes=frozenset({"builtin", "clone", "design"}),
    instruct_modes=frozenset({"builtin", "design"}),
    sampling=frozenset({"max_new_tokens"}),
    remote=True,
    notes=("OpenAI-compatible /v1/audio/speech", "e.g. vllm-omni serve"),
)


def base_url() -> str:
    return (os.environ.get("QTTS_OPENAI_BASE_URL") or "").strip()


def _safe_url(value: str) -> str:
    """Drop userinfo and query/fragment so identities never carry secrets."""
    parts = urllib.parse.urlsplit(value)
    if not parts.scheme or not parts.netloc:
        return value
    try:
        port = parts.port
    except ValueError:
        port = None
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{port}" if port else host
    return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def validate_base_url(base: str) -> str:
    parts = urllib.parse.urlsplit(base)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise UsageError(
            "QTTS_OPENAI_BASE_URL must be an http(s) URL, "
            "e.g. http://127.0.0.1:8000/v1",
            details={"env": "QTTS_OPENAI_BASE_URL", "got": _safe_url(base)},
        )
    return base


def api_key() -> Optional[str]:
    value = (os.environ.get("QTTS_OPENAI_API_KEY") or "").strip()
    return value or None


def server_model(cfg: Any = None) -> str:
    value = getattr(cfg, "backend_model", None) if cfg is not None else None
    return str(value or os.environ.get("QTTS_OPENAI_MODEL") or "").strip()


def cache_tag() -> str:
    return (os.environ.get("QTTS_OPENAI_CACHE_TAG") or "").strip()


def ref_audio_transport() -> str:
    value = (os.environ.get("QTTS_OPENAI_REF_AUDIO") or "data").strip().lower()
    if value not in REF_AUDIO_TRANSPORTS:
        raise UsageError(
            "QTTS_OPENAI_REF_AUDIO must be 'data' or 'file'",
            details={
                "env": "QTTS_OPENAI_REF_AUDIO",
                "got": value,
                "supported": sorted(REF_AUDIO_TRANSPORTS),
            },
        )
    return value


def timeout_s() -> float:
    raw = os.environ.get("QTTS_OPENAI_TIMEOUT")
    if raw is None or not str(raw).strip():
        return DEFAULT_TIMEOUT_S
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise UsageError(
            f"QTTS_OPENAI_TIMEOUT must be a number, got {raw!r}",
            details={"env": "QTTS_OPENAI_TIMEOUT"},
        ) from exc
    if not math.isfinite(value) or value <= 0:
        raise UsageError(
            f"QTTS_OPENAI_TIMEOUT must be positive, got {raw!r}",
            details={"env": "QTTS_OPENAI_TIMEOUT"},
        )
    return value


def backend_identity(base: str, model: str, tag: str = "") -> str:
    identity = f"openai:{_safe_url(base) or '-'}:{model or '-'}"
    tag = tag.strip()
    return f"{identity}#{tag}" if tag else identity


def synthetic_models(
    model: str, base: str = "", tag: str = ""
) -> list[ModelInfo]:
    """One synthetic model per voice mode; the server validates the checkpoint.

    The HTTP protocol supports all three tasks, but which one a deployment can
    actually run depends on the loaded checkpoint.  Exposing all three keeps
    ``say``/``batch`` usable against any server; a mismatch surfaces as the
    server's own error instead of a misleading "no local model" error.
    """
    name = model or FALLBACK_MODEL_NAME
    path = Path(f"<openai:{name}>")
    fingerprint = backend_identity(base, model, tag)
    kinds = (
        ("builtin", "custom_voice", True, list(BUILTIN_SPEAKERS)),
        ("clone", "base", False, []),
        ("design", "voice_design", True, []),
    )
    return [
        ModelInfo(
            path=path,
            name=name,
            model_type="qwen3_tts",
            tts_model_type=tts_model_type,
            size="1b7",
            kind=kind,
            speakers=speakers,
            supports_instruct=supports_instruct,
            fingerprint=fingerprint,
        )
        for kind, tts_model_type, supports_instruct, speakers in kinds
    ]


def _http_error_message(body: bytes) -> Optional[str]:
    try:
        data = json.loads(body.decode("utf-8", "replace"))
    except (ValueError, UnicodeDecodeError):
        text = body[:200].decode("utf-8", "replace").strip()
        return text or None
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return error["message"]
        if isinstance(error, str):
            return error
        detail = data.get("detail")
        if isinstance(detail, str):
            return detail
        if isinstance(detail, list):
            messages = [
                item["msg"]
                for item in detail
                if isinstance(item, dict) and isinstance(item.get("msg"), str)
            ]
            if messages:
                return "; ".join(messages)
        if isinstance(data.get("message"), str):
            return data["message"]
    return None


def _default_post(
    url: str, payload: dict[str, Any], key: Optional[str], timeout: float
) -> bytes:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "audio/wav"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read(8192)
        except Exception:  # pragma: no cover - body already consumed
            body = b""
        message = _http_error_message(body) or str(exc.reason)
        raise ModelError(
            f"openai-compatible TTS server returned HTTP {exc.code}: {message}",
            details={"status": int(exc.code), "url": _safe_url(url)},
        ) from exc
    except urllib.error.URLError as exc:
        raise ModelError(
            f"cannot reach openai-compatible TTS server at {_safe_url(url)}: "
            f"{exc.reason}",
            details={"url": _safe_url(url)},
        ) from exc
    except TimeoutError as exc:
        raise ModelError(
            f"openai-compatible TTS request timed out after {timeout:g}s",
            details={"url": _safe_url(url), "timeout_s": timeout},
        ) from exc


# Tests replace this seam.
_post = _default_post


def _decode_audio(payload: bytes) -> tuple[np.ndarray, int]:
    if not payload:
        raise ModelError("openai-compatible server returned an empty audio payload")
    if payload.lstrip()[:1] in (b"{", b"["):
        message = _http_error_message(payload)
        raise ModelError(
            "openai-compatible server returned JSON instead of audio"
            + (f": {message}" if message else ""),
            details={"bytes": len(payload)},
        )
    try:
        import soundfile

        data, sr = soundfile.read(
            io.BytesIO(payload), dtype="float32", always_2d=True
        )
    except Exception as exc:
        raise ModelError(
            f"openai-compatible audio could not be decoded: {exc}",
            details={"bytes": len(payload)},
        ) from exc
    array = np.asarray(data, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ModelError(
            "openai-compatible server returned empty audio",
            details={"shape": list(array.shape), "bytes": len(payload)},
        )
    mono = array.mean(axis=1, dtype=np.float64).astype(np.float32)
    if not np.all(np.isfinite(mono)):
        raise ModelError("openai-compatible server returned non-finite audio")
    if float(sr) <= 0.0 or not float(sr).is_integer():
        raise ModelError(
            f"openai-compatible server returned invalid sample rate: {sr!r}"
        )
    return np.ascontiguousarray(mono, dtype=np.float32), int(sr)


def _ref_audio_value(path: Path, transport: str) -> str:
    if transport == "file":
        try:
            return path.resolve().as_uri()
        except (OSError, ValueError) as exc:
            raise InputError(
                f"cannot encode reference audio path: {exc}",
                details={"path": str(path)},
            ) from exc
    mime = _AUDIO_MIME.get(path.suffix.lower())
    if mime is None:
        raise InputError(
            f"reference audio format is not supported: {path.suffix or '(none)'}",
            details={"path": str(path), "supported": sorted(_AUDIO_MIME)},
        )
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise InputError(
            f"cannot read reference audio: {exc}",
            details={"path": str(path)},
        ) from exc
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def _language_value(language: str) -> str:
    return "Auto" if str(language).strip().lower() == "auto" else str(language)


class OpenAICompatBackend:
    name = "openai"
    capabilities = CAPABILITIES

    def __init__(self, cfg, model: ModelInfo) -> None:
        self.cfg = cfg
        self.model_info = model
        self.model: Any = None
        self.device: Optional[str] = None
        self.dtype_name: Optional[str] = None
        self.load_ms: Optional[float] = None
        self.base_url = ""
        self.timeout = DEFAULT_TIMEOUT_S
        self.transport = "data"
        self.server_model = ""

    def load(self) -> "OpenAICompatBackend":
        if self.model is not None:
            return self
        base = base_url()
        if not base:
            raise ModelError(
                "QTTS_OPENAI_BASE_URL is required for the openai backend",
                details={"env": "QTTS_OPENAI_BASE_URL"},
            )
        self.base_url = validate_base_url(base).rstrip("/")
        self.timeout = timeout_s()
        self.transport = ref_audio_transport()
        self.server_model = server_model(self.cfg)
        if not self.server_model and self.model_info.name != FALLBACK_MODEL_NAME:
            # batch/serve pass the resolved spec models but not args, so cfg
            # may lack backend_model; the synthetic model still carries it.
            self.server_model = self.model_info.name
        self.model = self
        return self

    def build_clone_prompt_items(self, store, voice_name: str) -> Any:
        meta = store.require(voice_name)
        source = meta.get("source") or {}
        mode = str(source.get("mode") or "icl").lower()
        return {
            "ref_audio": str(_ref_audio_path(store, voice_name)),
            "ref_text": source.get("ref_text"),
            "x_vector_only_mode": mode != "icl",
        }

    def _payload(
        self,
        *,
        text: str,
        language: str,
        mode: str,
        speaker: Optional[str],
        instruct: Optional[str],
        prompt_items: Any,
        sampling: Optional[dict[str, Any]],
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "input": text,
            "language": _language_value(language),
            "response_format": "wav",
        }
        if self.server_model:
            payload["model"] = self.server_model
        if mode == "builtin":
            if not speaker:
                raise InputError("builtin generation requires a speaker")
            payload["task_type"] = "CustomVoice"
            payload["voice"] = speaker
            if instruct:
                payload["instructions"] = instruct
        elif mode == "design":
            payload["task_type"] = "VoiceDesign"
            if instruct:
                payload["instructions"] = instruct
        elif mode == "clone":
            if not isinstance(prompt_items, dict) or not prompt_items.get(
                "ref_audio"
            ):
                raise ModelError(
                    "clone mode requires a vllm-omni ref audio prompt"
                )
            ref = Path(str(prompt_items["ref_audio"]))
            payload["task_type"] = "Base"
            payload["ref_audio"] = _ref_audio_value(ref, self.transport)
            ref_text = prompt_items.get("ref_text")
            if ref_text:
                payload["ref_text"] = ref_text
            payload["x_vector_only_mode"] = bool(
                prompt_items.get("x_vector_only_mode", False)
            )
        else:
            raise ModelError(f"unknown generation mode: {mode}")

        max_new_tokens = (sampling or {}).get("max_new_tokens")
        if max_new_tokens is not None:
            payload["max_new_tokens"] = int(max_new_tokens)
        return payload

    def generate(
        self,
        *,
        text: str,
        language: str,
        mode: str,
        speaker: Optional[str] = None,
        instruct: Optional[str] = None,
        prompt_items: Any = None,
        sampling: Optional[dict[str, Any]] = None,
        seed: int = 1234,
    ) -> tuple[np.ndarray, int, dict[str, Any]]:
        self.load()
        payload = self._payload(
            text=text,
            language=language,
            mode=mode,
            speaker=speaker,
            instruct=instruct,
            prompt_items=prompt_items,
            sampling=sampling,
        )
        url = f"{self.base_url}/audio/speech"
        started = time.perf_counter()
        try:
            response = _post(url, payload, api_key(), self.timeout)
        except QttsError:
            raise
        except Exception as exc:
            raise ModelError(
                f"openai-compatible TTS request failed: {exc}",
                details={"url": _safe_url(url)},
            ) from exc
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        audio, sr = _decode_audio(response)
        info = {
            "generate_ms": round(elapsed_ms, 1),
            "sample_rate": sr,
            "duration_s": round(len(audio) / float(sr), 3),
            "mode": mode,
            "language": language,
            "backend": self.name,
        }
        return audio, sr, info

    def release(self) -> None:
        self.model = None


def preflight(plan, cfg, args) -> None:
    """Metadata-only checks; ``--dry-run`` never requires the endpoint."""
    if getattr(cfg, "offline", False):
        raise UsageError(
            "openai backend cannot be used with --offline",
            details={"backend": "openai"},
        )
    ref_audio_transport()
    timeout_s()
    base = base_url()
    if base:
        validate_base_url(base)
    elif not bool(getattr(args, "dry_run", False)):
        raise ModelError(
            "QTTS_OPENAI_BASE_URL is required for the openai backend",
            details={"env": "QTTS_OPENAI_BASE_URL"},
        )
    _clone_preflight(plan, cfg, args)
