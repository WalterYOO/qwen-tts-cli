"""SGLang-Omni OpenAI-compatible TTS backend (built-in).

Qwen3-TTS is served by ``sglang-omni``'s ``POST /v1/audio/speech``.
``SGLANG_BASE_URL`` points at the API root and includes ``/v1`` (the same
convention as ``QTTS_OPENAI_BASE_URL``).  This
module never imports ``sglang`` / ``sglang_omni``: the transport is the
standard library's ``urllib``, and ``soundfile`` is imported lazily inside the
WAV decoder.  Importing this module, resolving the backend and ``--dry-run``
therefore stay runtime-free and network-free.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import http.client
import io
import json
import logging
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from .. import __version__
from ..catalog import ModelInfo
from ..errors import (
    CapabilityError,
    InputError,
    ModelError,
    QttsError,
    UsageError,
)
from ..voice_store import VoiceStore
from .base import BackendCapabilities

logger = logging.getLogger(__name__)

NAME = "sglang"
DEFAULT_BASE_URL = "http://localhost:8000/v1"
DEFAULT_TIMEOUT_S = 600.0
DEFAULT_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
MAX_REFERENCE_AUDIO_BYTES = 10 * 1024 * 1024
MAX_RESPONSE_BYTES = 512 * 1024 * 1024
# Error bodies are diagnostic only; bound them like the success path so a
# misbehaving gateway cannot force an unbounded read.
MAX_ERROR_BODY_BYTES = 64 * 1024
_READ_CHUNK_BYTES = 64 * 1024
# Streaming reads stay small so ``read1`` hands each server chunk onward
# quickly instead of accumulating a large block.
_STREAM_READ_BYTES = 8 * 1024
# sglang-omni's DEFAULT_SAMPLE_RATE; only used if X-Sample-Rate is absent.
_STREAM_FALLBACK_SAMPLE_RATE = 24000
_STREAM_OUTCOME_TIMEOUT_S = 1.0
# A 400/422 only triggers the buffered retry when the server's message points
# at the streaming extension; other input errors are reported as-is.
_STREAM_REJECTION_HINTS = ("stream", "pcm", "response_format", "stream_format")
# Servers spell the same header values differently; accept the common forms.
_MONO_HEADER_VALUES = frozenset({"1", "mono"})
_S16_HEADER_VALUES = frozenset({"16", "s16", "16-bit", "s16le", "int16"})

SGLANG_LANGUAGES: tuple[str, ...] = (
    "Chinese",
    "English",
    "Japanese",
    "Korean",
    "German",
    "French",
    "Russian",
    "Portuguese",
    "Spanish",
    "Italian",
)

CUSTOMVOICE_SPEAKERS: tuple[str, ...] = (
    "Serena",
    "Vivian",
    "Uncle_Fu",
    "Ryan",
    "Aiden",
    "Ono_Anna",
    "Sohee",
    "Eric",
    "Dylan",
    "default",
)

TASK_TYPE = {"builtin": "CustomVoice", "clone": "Base", "design": "VoiceDesign"}

# qtts forwards only these sampling knobs.  ``do_sample`` and the knobs qtts
# does not expose (speed/sample_rate/epsilon_cutoff) never reach the server.
FORWARD_SAMPLING = (
    "temperature",
    "top_p",
    "top_k",
    "repetition_penalty",
    "max_new_tokens",
)

_MODEL_ID_RE = re.compile(
    r"^(?:.*/)?Qwen3[-_]TTS[-_].+[-_](?P<size>0\.6B|1\.7B)[-_]"
    r"(?P<variant>CustomVoice|Base|VoiceDesign)$",
    re.IGNORECASE,
)

@dataclass(frozen=True)
class ParsedModel:
    model_id: str
    kind: str  # builtin / clone / design
    tts_model_type: str  # custom_voice / base / voice_design
    size: str  # 1b7 / 0b6
    supports_instruct: bool
    variant: str  # CustomVoice / Base / VoiceDesign


def parse_model_id(model_id: str) -> ParsedModel:
    value = str(model_id).strip()
    match = _MODEL_ID_RE.match(value)
    if not match:
        raise UsageError(
            "--backend-model must name a Qwen3-TTS checkpoint: "
            "Qwen3-TTS-12Hz-{0.6B|1.7B}-{CustomVoice|Base} or "
            "Qwen3-TTS-12Hz-1.7B-VoiceDesign",
            details={"backend": NAME, "model": value},
        )
    size = "0b6" if match.group("size").lower() == "0.6b" else "1b7"
    variant = match.group("variant").lower()
    if size == "0b6" and variant == "voicedesign":
        raise UsageError(
            "Qwen3-TTS-12Hz-0.6B-VoiceDesign does not exist upstream; "
            "VoiceDesign requires the 1.7B checkpoint",
            details={"backend": NAME, "model": value},
        )
    if variant == "customvoice":
        kind, tts_model_type = "builtin", "custom_voice"
        supports_instruct = size == "1b7"
    elif variant == "base":
        kind, tts_model_type = "clone", "base"
        supports_instruct = False
    else:
        kind, tts_model_type = "design", "voice_design"
        supports_instruct = True
    return ParsedModel(
        model_id=value,
        kind=kind,
        tts_model_type=tts_model_type,
        size=size,
        supports_instruct=supports_instruct,
        variant=(
            "CustomVoice"
            if variant == "customvoice"
            else "VoiceDesign"
            if variant == "voicedesign"
            else "Base"
        ),
    )


def normalize_base_url(raw: Optional[str]) -> str:
    """Validate and canonicalize ``SGLANG_BASE_URL`` (exit 2 on bad shape)."""
    value = DEFAULT_BASE_URL if raw is None else str(raw).strip()
    if not value:
        raise UsageError(
            "SGLANG_BASE_URL must not be empty",
            details={"variable": "SGLANG_BASE_URL"},
        )
    try:
        parsed = urllib.parse.urlsplit(value)
        # Accessing ``port`` performs the range/numeric validation that
        # ``urlsplit`` itself defers.
        parsed.port
    except ValueError as exc:
        raise UsageError(
            f"SGLANG_BASE_URL is not a valid URL: {exc}",
            details={"variable": "SGLANG_BASE_URL"},
        ) from None
    if parsed.scheme.lower() not in ("http", "https"):
        raise UsageError(
            "SGLANG_BASE_URL must use http:// or https://",
            details={"variable": "SGLANG_BASE_URL"},
        )
    if not parsed.netloc:
        raise UsageError(
            "SGLANG_BASE_URL must include a host",
            details={"variable": "SGLANG_BASE_URL"},
        )
    if "@" in parsed.netloc:
        raise UsageError(
            "SGLANG_BASE_URL must not contain userinfo; use SGLANG_API_KEY instead",
            details={"variable": "SGLANG_BASE_URL"},
        )
    if parsed.query or parsed.fragment:
        raise UsageError(
            "SGLANG_BASE_URL must not contain a query string or fragment",
            details={"variable": "SGLANG_BASE_URL"},
        )
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/")
    if not path.endswith("/v1"):
        raise UsageError(
            "SGLANG_BASE_URL must include the /v1 prefix, e.g. "
            "http://127.0.0.1:8000/v1",
            details={"variable": "SGLANG_BASE_URL"},
        )
    return urllib.parse.urlunsplit((scheme, netloc, path, "", ""))


def _server_root(base_url: str) -> str:
    """Return scheme://host[:port], where ``/health`` lives."""
    parsed = urllib.parse.urlsplit(base_url)
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, "", "", ""))


def timeout_s() -> float:
    raw = os.environ.get("SGLANG_TIMEOUT")
    if raw is None:
        return DEFAULT_TIMEOUT_S
    text = str(raw).strip()
    if not text:
        raise UsageError(
            "SGLANG_TIMEOUT must be a finite positive number",
            details={"variable": "SGLANG_TIMEOUT"},
        )
    try:
        value = float(text)
    except (TypeError, ValueError):
        raise UsageError(
            "SGLANG_TIMEOUT must be a finite positive number",
            details={"variable": "SGLANG_TIMEOUT"},
        ) from None
    if not math.isfinite(value) or value <= 0.0:
        raise UsageError(
            "SGLANG_TIMEOUT must be a finite positive number",
            details={"variable": "SGLANG_TIMEOUT"},
        )
    return value


def api_key_from_env() -> Optional[str]:
    value = os.environ.get("SGLANG_API_KEY")
    if value is None or value == "":
        return None
    if "\r" in value or "\n" in value:
        raise UsageError(
            "SGLANG_API_KEY must not contain CR or LF",
            details={"variable": "SGLANG_API_KEY"},
        )
    return value


def backend_identity(base_url: str, model_id: str) -> str:
    return f"{NAME}:{base_url}:{model_id}"


def synthetic_model(model_id: str, base_url: str) -> ModelInfo:
    parsed = parse_model_id(model_id)
    return ModelInfo(
        path=Path(f"<{NAME}:{base_url}:{parsed.model_id}>"),
        name=parsed.model_id,
        model_type="qwen3_tts",
        tts_model_type=parsed.tts_model_type,
        kind=parsed.kind,
        size=parsed.size,
        speakers=(
            list(CUSTOMVOICE_SPEAKERS) if parsed.kind == "builtin" else []
        ),
        languages=list(SGLANG_LANGUAGES),
        supports_instruct=parsed.supports_instruct,
        tokenizer_type=None,
        revision=None,
        fingerprint=f"{NAME}:{parsed.model_id}",
    )


def capabilities_for(model: ModelInfo) -> BackendCapabilities:
    kind = model.kind
    if kind == "builtin" and model.supports_instruct:
        instruct_modes = frozenset({"builtin"})
    elif kind == "design":
        instruct_modes = frozenset({"design"})
    else:
        instruct_modes = frozenset()
    return BackendCapabilities(
        modes=frozenset({kind}),
        instruct_modes=instruct_modes,
        sampling=frozenset(FORWARD_SAMPLING),
        languages=SGLANG_LANGUAGES,
        remote=True,
        notes=(
            "one checkpoint per server",
            "streaming PCM over /v1/audio/speech (serve); buffer WAV otherwise",
            "requires sglang-omni 0.2.0",
            "reference audio <= 10 MiB",
        ),
    )


# Tests replace this seam; nothing at module import opens a socket.
def _urlopen(request: urllib.request.Request, timeout: float):
    return urllib.request.urlopen(request, timeout=timeout)


def _decode_wav(payload: bytes) -> tuple[np.ndarray, int]:
    try:
        import soundfile

        data, sr = soundfile.read(
            io.BytesIO(payload), dtype="float32", always_2d=True
        )
    except Exception as exc:
        raise ModelError(
            f"sglang audio could not be decoded: {exc}",
            details={"backend": NAME, "bytes": len(payload)},
        ) from exc
    array = np.asarray(data, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ModelError(
            "sglang returned empty audio",
            details={"backend": NAME, "shape": list(array.shape)},
        )
    mono = array.mean(axis=1, dtype=np.float64).astype(np.float32)
    if not np.all(np.isfinite(mono)):
        raise ModelError(
            "sglang returned non-finite audio", details={"backend": NAME}
        )
    if float(sr) <= 0.0 or not float(sr).is_integer():
        raise ModelError(
            f"sglang returned invalid sample rate: {sr!r}",
            details={"backend": NAME},
        )
    return np.ascontiguousarray(mono, dtype=np.float32), int(sr)


def _ref_audio_path(store: VoiceStore, name: str) -> Path:
    meta = store.require(name)
    source = meta.get("source") or {}
    ref = source.get("ref_audio")
    if not ref:
        raise InputError(
            f"voice {name} has no reference audio for sglang cloning",
            details={"backend": NAME, "voice": name},
        )
    base = store.dir_for(name).resolve()
    try:
        candidate = (base / str(ref)).resolve()
    except OSError as exc:
        raise InputError(
            f"voice {name} reference audio cannot be resolved: {exc}",
            details={"backend": NAME, "voice": name},
        ) from exc
    if candidate != base and base not in candidate.parents:
        raise InputError(
            f"voice {name} reference audio escapes the voice directory",
            details={"backend": NAME, "voice": name, "path": str(candidate)},
        )
    if not candidate.is_file():
        raise InputError(
            f"voice {name} reference audio not found: {candidate}",
            details={"backend": NAME, "voice": name, "path": str(candidate)},
        )
    return candidate


def _media_type(payload: bytes) -> str:
    """Sniff the container from magic bytes; never depend on soundfile."""
    if len(payload) >= 12 and payload[:4] == b"RIFF" and payload[8:12] == b"WAVE":
        return "audio/wav"
    if payload[:4] == b"fLaC":
        return "audio/flac"
    if payload[:4] == b"OggS":
        return "audio/ogg"
    if payload[:3] == b"ID3":
        return "audio/mpeg"
    # MPEG audio frame sync (11 set bits); catches headerless MP3 frames.
    if len(payload) >= 2 and payload[0] == 0xFF and (payload[1] & 0xE0) == 0xE0:
        return "audio/mpeg"
    return "audio/wav"


def _read_reference(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise InputError(
            f"cannot read reference audio {path}: {exc}",
            details={"backend": NAME, "path": str(path)},
        ) from exc


def _data_url(payload: bytes) -> str:
    encoded = base64.b64encode(payload).decode("ascii")
    return f"data:{_media_type(payload)};base64,{encoded}"


def _check_reference_size(path: Path) -> None:
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise InputError(
            f"cannot stat reference audio {path}: {exc}",
            details={"backend": NAME, "path": str(path)},
        ) from exc
    if size > MAX_REFERENCE_AUDIO_BYTES:
        raise InputError(
            f"reference audio is {size} bytes; sglang accepts at most "
            f"{MAX_REFERENCE_AUDIO_BYTES} bytes (10 MiB)",
            details={
                "backend": NAME,
                "path": str(path),
                "bytes": size,
                "limit": MAX_REFERENCE_AUDIO_BYTES,
            },
        )


def _parse_header_sample_rate(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _short_text(value: Any) -> str:
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False)
        except Exception:
            text = str(value)
    return " ".join(text.split())[:500]


def _server_error(raw: bytes, status: int) -> tuple[str, dict[str, Any]]:
    """Extract a safe, bounded message from an error body (never the request)."""
    text = raw.decode("utf-8", "replace")
    message: Optional[str] = None
    details: dict[str, Any] = {"backend": NAME, "status": status}
    try:
        data = json.loads(text)
    except Exception:
        data = None
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            message = _short_text(error.get("message") or "")
            details["server_type"] = error.get("type")
            details["param"] = error.get("param")
            details["code"] = error.get("code")
        elif "detail" in data:
            message = "request validation failed: " + _short_text(data["detail"])
        else:
            message = _short_text(data)
    if not message:
        message = _short_text(text) or f"HTTP {status}"
    return message, details


def _read_capped(response: Any) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = response.read(_READ_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_RESPONSE_BYTES:
            raise ModelError(
                f"sglang response exceeds {MAX_RESPONSE_BYTES} bytes",
                details={"backend": NAME, "limit": MAX_RESPONSE_BYTES},
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _read_stream_chunk(response: Any) -> bytes:
    """Return the bytes currently available, without filling a fixed size."""
    read1 = getattr(response, "read1", None)
    if read1 is not None:
        return read1(_STREAM_READ_BYTES)
    return response.read(_STREAM_READ_BYTES)


def _pcm16_to_float(payload: bytes) -> np.ndarray:
    samples = np.frombuffer(payload, dtype="<i2").astype(np.float32)
    return np.ascontiguousarray(samples / 32768.0, dtype=np.float32)


def _transport_error(
    exc: BaseException, base_url: str, *, received: int = 0
) -> ModelError:
    reason = getattr(exc, "reason", exc)
    suffix = (
        f" after {received} audio bytes; the stream was interrupted"
        if received
        else f"; check the server is reachable at {_server_root(base_url)}/health"
    )
    return ModelError(
        f"sglang stream failed: {reason}{suffix}",
        details={"backend": NAME, "bytes_received": received},
    )


def _looks_like_wav(content_type: str, first: bytes) -> bool:
    """Detect the buffered-WAV fallback even behind a generic media type."""
    if "wav" in content_type:
        return True
    if "pcm" in content_type:
        return False
    return first[:4] == b"RIFF"


def _validate_pcm_headers(headers: Any) -> int:
    """Return the stream sample rate and refuse non-mono/s16 payloads."""
    channels = (headers.get("X-Channels") or "").strip().lower()
    if channels and channels not in _MONO_HEADER_VALUES:
        raise ModelError(
            f"sglang stream is not mono (X-Channels={channels})",
            details={"backend": NAME, "channels": channels},
        )
    depth = (headers.get("X-Bit-Depth") or "").strip().lower()
    if depth and depth not in _S16_HEADER_VALUES:
        raise ModelError(
            f"sglang stream is not 16-bit (X-Bit-Depth={depth})",
            details={"backend": NAME, "bit_depth": depth},
        )
    raw = (headers.get("X-Sample-Rate") or "").strip() or None
    sample_rate = _parse_header_sample_rate(raw)
    if raw is not None and sample_rate is None:
        raise ModelError(
            f"sglang returned invalid X-Sample-Rate: {_short_text(raw)}",
            details={"backend": NAME, "sample_rate": _short_text(raw)},
        )
    if sample_rate is None:
        logger.warning(
            "sglang stream has no X-Sample-Rate; assuming %d Hz",
            _STREAM_FALLBACK_SAMPLE_RATE,
        )
        return _STREAM_FALLBACK_SAMPLE_RATE
    return sample_rate


def _stream_rejection_hint(error: QttsError) -> bool:
    """Whether a 400/422 looks like an unsupported streaming extension."""
    message = (getattr(error, "message", "") or "").lower()
    if any(hint in message for hint in _STREAM_REJECTION_HINTS):
        return True
    param = (getattr(error, "details", None) or {}).get("param")
    return isinstance(param, str) and any(
        hint in param.lower() for hint in _STREAM_REJECTION_HINTS
    )


def _stream_finish_reason(
    base_url: str,
    request_id: Optional[str],
    api_key: Optional[str],
    timeout: float,
) -> Optional[str]:
    """Best-effort ``finish_reason`` for a finished raw-audio stream.

    A raw audio response cannot carry trailing metadata, so sglang-omni keeps
    it for ``GET /v1/audio/speech/{request_id}``.  Older servers may not have
    the endpoint; that is not an error.
    """
    if not request_id:
        return None
    url = f"{base_url}/audio/speech/{urllib.parse.quote(request_id, safe='')}"
    headers = {"Accept": "application/json", "User-Agent": f"qtts/{__version__}"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with _urlopen(request, min(timeout, _STREAM_OUTCOME_TIMEOUT_S)) as response:
            payload = _read_capped(response)
        data = json.loads(payload.decode("utf-8", "replace"))
    except Exception as exc:  # diagnostic only; never fail a good stream
        logger.debug("sglang stream outcome lookup failed: %s", exc)
        return None
    value = data.get("finish_reason") if isinstance(data, dict) else None
    return value if isinstance(value, str) and value else None


def _http_error(exc: urllib.error.HTTPError, base_url: str) -> QttsError:
    status = int(exc.code)
    try:
        raw = exc.read(MAX_ERROR_BODY_BYTES)
    except Exception:
        raw = b""
    finally:
        try:
            exc.close()
        except Exception:
            pass
    message, details = _server_error(raw, status)
    prefix = f"sglang request failed (HTTP {status}): {message}"
    if status in (400, 422):
        return InputError(prefix, details=details)
    if status == 413:
        return InputError(
            prefix
            + "; the request body was too large: reduce the reference audio "
            "size or raise the reverse proxy client_max_body_size",
            details=details,
        )
    if status in (401, 403):
        return ModelError(
            prefix + "; check SGLANG_API_KEY and gateway credentials",
            details=details,
        )
    if status == 404:
        return ModelError(
            prefix + f"; check SGLANG_BASE_URL and that "
            f"{base_url}/audio/speech exists",
            details=details,
        )
    if status == 407:
        return ModelError(
            prefix + "; check the HTTP proxy credentials",
            details=details,
        )
    if status in (408, 429) or 500 <= status <= 599:
        return ModelError(prefix, details=details)
    if 400 <= status <= 499:
        return InputError(prefix, details=details)
    return ModelError(prefix, details=details)


def preflight(plan, cfg, args) -> None:
    """Metadata-only checks: offline, reference files, instruct/description."""
    if getattr(cfg, "offline", False):
        raise UsageError(
            "sglang backend cannot be used with --offline",
            details={"backend": NAME},
        )
    store = VoiceStore(cfg.data_dir)
    voices = [plan.voice, *[seg.voice for seg in plan.segments if seg.voice is not None]]
    seen: set[int] = set()
    for voice in voices:
        if id(voice) in seen:
            continue
        seen.add(id(voice))
        if voice.mode == "clone":
            if not voice.voice_name:
                raise InputError(
                    "clone voice is missing its profile name",
                    details={"backend": NAME},
                )
            path = _ref_audio_path(store, voice.voice_name)
            _check_reference_size(path)
            if voice.icl and not (voice.ref_text and voice.ref_text.strip()):
                raise InputError(
                    f"ICL voice {voice.voice_name} requires ref_text for sglang",
                    details={
                        "backend": NAME,
                        "voice": voice.voice_name,
                        "mode": "icl",
                    },
                )
        elif voice.mode == "builtin":
            if not voice.speaker:
                raise InputError(
                    "builtin generation requires a speaker",
                    details={"backend": NAME},
                )
        elif voice.mode == "design":
            if not (voice.description or getattr(plan, "instruct", None)):
                raise InputError(
                    "design generation requires a description",
                    details={"backend": NAME},
                )


def configured() -> bool:
    return True


class SglangBackend:
    name = NAME
    # ``say`` only calls generate_stream() when this explicit flag is set, so
    # an unrelated plugin method with the same name is never invoked.
    supports_streaming = True

    def __init__(
        self,
        cfg,
        model: ModelInfo,
        *,
        base_url: str,
        timeout: float,
        api_key: Optional[str],
    ) -> None:
        self.cfg = cfg
        self.model_info = model
        self.model: Any = None
        self.device: Optional[str] = None
        self.dtype_name: Optional[str] = None
        self.load_ms: Optional[float] = None
        self.capabilities = capabilities_for(model)
        self.base_url = base_url
        self.timeout = timeout
        self.api_key = api_key

    def load(self) -> "SglangBackend":
        if self.model is None:
            started = time.perf_counter()
            self.model = self  # sentinel: a remote backend has no local engine
            self.load_ms = (time.perf_counter() - started) * 1000.0
        return self

    def build_clone_prompt_items(self, store, voice_name: str) -> Any:
        path = _ref_audio_path(store, voice_name)
        _check_reference_size(path)
        meta = store.require(voice_name)
        source = meta.get("source") or {}
        payload = _read_reference(path)
        expected = source.get("ref_audio_sha256")
        if isinstance(expected, str) and expected:
            actual = hashlib.sha256(payload).hexdigest()
            if not hmac.compare_digest(actual, expected):
                raise InputError(
                    f"voice {voice_name} reference audio changed since it was "
                    "added; re-run `qtts voice add ... --force` to refresh the "
                    "profile before generating",
                    details={
                        "backend": NAME,
                        "voice": voice_name,
                        "path": str(path),
                        "expected_ref_audio_sha256": expected,
                        "actual_ref_audio_sha256": actual,
                    },
                )
        mode = str(source.get("mode") or "icl").lower()
        return {
            "data_url": _data_url(payload),
            "ref_text": source.get("ref_text"),
            "x_vector_only_mode": mode != "icl",
        }

    def _body(
        self,
        *,
        text: str,
        language: str,
        mode: str,
        speaker: Optional[str],
        instruct: Optional[str],
        prompt_items: Any,
        sampling: Optional[dict[str, Any]],
        seed: int,
        stream: bool = False,
        response_format: str = "wav",
    ) -> dict[str, Any]:
        task_type = TASK_TYPE.get(mode)
        if task_type is None:
            raise CapabilityError(
                f"sglang backend does not support mode {mode!r}",
                details={"backend": NAME, "mode": mode},
            )
        body: dict[str, Any] = {
            "model": self.model_info.name,
            "input": text,
            "task_type": task_type,
            "language": language,
            "response_format": response_format,
            "stream": bool(stream),
            "seed": int(seed),
        }
        values = sampling or {}
        for key in FORWARD_SAMPLING:
            if key not in values:
                continue
            value = values[key]
            body[key] = int(value) if key in ("top_k", "max_new_tokens") else value
        if mode == "builtin":
            if not speaker:
                raise InputError(
                    "builtin generation requires a speaker",
                    details={"backend": NAME},
                )
            body["voice"] = speaker
            if instruct:
                if not self.model_info.supports_instruct:
                    raise CapabilityError(
                        f"{self.model_info.name} does not support --instruct",
                        details={"backend": NAME, "model": self.model_info.name},
                    )
                body["instructions"] = instruct
        elif mode == "design":
            if not instruct:
                raise CapabilityError(
                    "design generation requires a description",
                    details={"backend": NAME},
                )
            body["instructions"] = instruct
        else:
            if not isinstance(prompt_items, dict) or not prompt_items.get("data_url"):
                raise ModelError(
                    "sglang clone mode requires reference audio prompt items",
                    details={"backend": NAME},
                )
            reference: dict[str, Any] = {
                "audio_path": prompt_items["data_url"]
            }
            if prompt_items.get("x_vector_only_mode"):
                body["x_vector_only_mode"] = True
            else:
                ref_text = prompt_items.get("ref_text")
                if not (isinstance(ref_text, str) and ref_text.strip()):
                    raise InputError(
                        "ICL clone mode requires a reference transcript",
                        details={"backend": NAME},
                    )
                reference["text"] = ref_text
            body["references"] = [reference]
        return body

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
        body = self._body(
            text=text,
            language=language,
            mode=mode,
            speaker=speaker,
            instruct=instruct,
            prompt_items=prompt_items,
            sampling=sampling,
            seed=seed,
        )
        headers = {
            "Content-Type": "application/json",
            "Accept": "audio/wav",
            "User-Agent": f"qtts/{__version__}",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/audio/speech",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        started = time.perf_counter()
        try:
            with _urlopen(request, self.timeout) as response:
                payload = _read_capped(response)
                finish_reason = response.headers.get("X-Finish-Reason")
                request_id = response.headers.get("X-Request-Id")
                header_sr = _parse_header_sample_rate(
                    response.headers.get("X-Sample-Rate")
                )
        except urllib.error.HTTPError as exc:
            raise _http_error(exc, self.base_url) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            reason = getattr(exc, "reason", exc)
            raise ModelError(
                f"sglang request failed: {reason}; check the server is "
                f"reachable at {_server_root(self.base_url)}/health",
                details={"backend": NAME, "timeout_s": self.timeout},
            ) from exc
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        audio, sr = _decode_wav(payload)
        if header_sr is not None and header_sr != sr:
            logger.debug(
                "sglang X-Sample-Rate %s disagrees with WAV header %s", header_sr, sr
            )
        info = {
            "generate_ms": round(elapsed_ms, 1),
            "sample_rate": sr,
            "duration_s": round(len(audio) / float(sr), 3),
            "mode": mode,
            "language": language,
            "backend": NAME,
            "request_id": request_id,
            "finish_reason": finish_reason,
            "header_sample_rate": header_sr,
        }
        return audio, sr, info

    def generate_stream(
        self,
        *,
        on_chunk: Callable[[np.ndarray, int], None],
        text: str,
        language: str,
        mode: str,
        speaker: Optional[str] = None,
        instruct: Optional[str] = None,
        prompt_items: Any = None,
        sampling: Optional[dict[str, Any]] = None,
        seed: int = 1234,
    ) -> tuple[np.ndarray, int, dict[str, Any]]:
        """Stream raw PCM from sglang-omni, forwarding chunks as they arrive.

        Returns the same ``(audio, sample_rate, info)`` tuple as
        :meth:`generate`, so callers can keep caching and subtitle alignment.
        ``on_chunk`` is called on the calling thread for every decoded chunk,
        before the complete audio is known.
        """
        self.load()
        body = self._body(
            text=text,
            language=language,
            mode=mode,
            speaker=speaker,
            instruct=instruct,
            prompt_items=prompt_items,
            sampling=sampling,
            seed=seed,
            stream=True,
            response_format="pcm",
        )
        headers = {
            "Content-Type": "application/json",
            "Accept": "audio/pcm",
            "User-Agent": f"qtts/{__version__}",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/audio/speech",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        started = time.perf_counter()
        chunks: list[np.ndarray] = []
        carry = b""
        received = 0
        request_id: Optional[str] = None
        finish_reason: Optional[str] = None
        header_sr: Optional[int] = None
        try:
            with _urlopen(request, self.timeout) as response:
                request_id = response.headers.get(
                    "X-Request-Id"
                ) or response.headers.get("X-SGLang-Omni-Speech-Id")
                header_sr = _parse_header_sample_rate(
                    response.headers.get("X-Sample-Rate")
                )
                content_type = (response.headers.get("Content-Type") or "").lower()
                first = _read_stream_chunk(response)
                if _looks_like_wav(content_type, first):
                    # A server without streaming support ignored ``stream`` and
                    # returned a complete WAV; deliver it as one chunk.
                    payload = first + _read_capped(response)
                    audio, sr = _decode_wav(payload)
                    finish_reason = response.headers.get("X-Finish-Reason")
                    on_chunk(audio, sr)
                    chunks.append(audio)
                    info = {
                        "generate_ms": round(
                            (time.perf_counter() - started) * 1000.0, 1
                        ),
                        "sample_rate": sr,
                        "duration_s": round(len(audio) / float(sr), 3),
                        "mode": mode,
                        "language": language,
                        "backend": NAME,
                        "request_id": request_id,
                        "finish_reason": finish_reason,
                        "header_sample_rate": header_sr,
                        "streamed": False,
                        "stream_format": "wav",
                    }
                    return audio, sr, info
                sr = _validate_pcm_headers(response.headers)
                pending = first
                while True:
                    raw = pending if pending else _read_stream_chunk(response)
                    pending = b""
                    if not raw:
                        break
                    received += len(raw)
                    if received > MAX_RESPONSE_BYTES:
                        raise ModelError(
                            f"sglang response exceeds {MAX_RESPONSE_BYTES} bytes",
                            details={
                                "backend": NAME,
                                "limit": MAX_RESPONSE_BYTES,
                                "bytes_received": received,
                            },
                        )
                    data = carry + raw
                    usable = len(data) - (len(data) % 2)
                    carry = data[usable:]
                    if not usable:
                        continue
                    chunk = _pcm16_to_float(data[:usable])
                    chunks.append(chunk)
                    on_chunk(chunk, sr)
        except urllib.error.HTTPError as exc:
            mapped = _http_error(exc, self.base_url)
            if (
                int(exc.code) in (400, 422)
                and received == 0
                and _stream_rejection_hint(mapped)
            ):
                # Older sglang-omni builds may reject ``stream``/``pcm``;
                # fall back to the buffered WAV path rather than failing a
                # request that would otherwise work.
                logger.debug(
                    "sglang rejected the streaming request (%s); retrying buffered",
                    exc.code,
                )
                audio, sr, info = self.generate(
                    text=text,
                    language=language,
                    mode=mode,
                    speaker=speaker,
                    instruct=instruct,
                    prompt_items=prompt_items,
                    sampling=sampling,
                    seed=seed,
                )
                info = dict(info, streamed=False, stream_fallback=True)
                on_chunk(audio, sr)
                return audio, sr, info
            raise mapped from exc
        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            http.client.HTTPException,
        ) as exc:
            raise _transport_error(exc, self.base_url, received=received) from exc
        if carry:
            logger.debug("sglang stream ended mid-sample; dropping %d byte", len(carry))
        if not chunks:
            raise ModelError(
                "sglang returned no audio",
                details={"backend": NAME, "sample_rate": sr},
            )
        audio = np.concatenate(chunks).astype(np.float32, copy=False)
        if not np.all(np.isfinite(audio)):
            raise ModelError(
                "sglang returned non-finite audio", details={"backend": NAME}
            )
        # Measure generation before the diagnostic outcome lookup so a slow
        # or blackholed endpoint does not inflate generate_ms.
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        finish_reason = _stream_finish_reason(
            self.base_url, request_id, self.api_key, self.timeout
        )
        info = {
            "generate_ms": round(elapsed_ms, 1),
            "sample_rate": sr,
            "duration_s": round(len(audio) / float(sr), 3),
            "mode": mode,
            "language": language,
            "backend": NAME,
            "request_id": request_id,
            "finish_reason": finish_reason,
            "header_sample_rate": header_sr,
            "streamed": True,
            "stream_format": "pcm",
        }
        return audio, sr, info

    def release(self) -> None:
        self.model = None
