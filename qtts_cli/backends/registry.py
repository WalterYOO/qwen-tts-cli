"""Backend registry and built-in specs (FR-P2-02).

``resolve_backend`` is metadata-only: it scans local model directories, builds
synthetic remote models and reads plugin objects, but never imports a runtime
or loads weights.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Callable, Optional

from ..catalog import ModelInfo, scan
from ..errors import CapabilityError, ModelError, UsageError
from . import dashscope as dashscope_backend
from . import openai_compat as openai_backend
from . import sglang as sglang_backend
from . import vllm_omni as vllm_backend
from .base import TTS_MODES, BackendSpec, validate_spec_models
from .transformers import CAPABILITIES as TRANSFORMERS_CAPABILITIES
from .transformers import TransformersBackend

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..voice_store import VoiceStore

BUILTIN_NAMES = ("transformers", "dashscope", "vllm-omni", "openai", "sglang")


def builtin_backends() -> dict[str, Callable[[Any, Any], BackendSpec]]:
    return {
        "transformers": _transformers_spec,
        "dashscope": _dashscope_spec,
        "vllm-omni": _vllm_spec,
        "openai": _openai_spec,
        "sglang": _sglang_spec,
    }


def _local_tts_models(cfg) -> list[ModelInfo]:
    return [model for model in scan(cfg.model_dir) if model.kind in TTS_MODES]


def _requested_name(name: Optional[str], cfg, args) -> str:
    value = name
    if value is None:
        value = getattr(args, "backend", None)
    if value is None:
        value = getattr(cfg, "backend", None)
    if value is None:
        value = "transformers"
    value = str(value).strip()
    if not value:
        raise UsageError("--backend must not be empty")
    return value


def _check_model_flags(name: str, args, cfg=None) -> Optional[str]:
    """Validate --model/--backend-model for a backend name; return backend model."""
    local_model = getattr(args, "model", None)
    backend_model = getattr(args, "backend_model", None)
    if backend_model is None and cfg is not None:
        backend_model = getattr(cfg, "backend_model", None)
    if backend_model is not None:
        backend_model = str(backend_model)
        if not backend_model.strip():
            raise UsageError("--backend-model must not be empty")
    if local_model is not None and backend_model is not None:
        raise UsageError("--model and --backend-model are mutually exclusive")
    if name == "transformers":
        if backend_model is not None:
            raise UsageError("--backend-model is not valid for the transformers backend")
        return None
    if name == "vllm-omni":
        if backend_model is not None:
            raise UsageError("--backend-model is not valid for the vllm-omni backend")
        return None
    if name in ("dashscope", "openai"):
        if local_model is not None:
            raise UsageError(
                "--model selects a local model; use --backend-model for "
                f"{name}"
            )
        return backend_model
    if local_model is not None:
        raise UsageError(
            f"--model selects a local model; use --backend-model for backend {name!r}"
        )
    return backend_model


def _transformers_spec(cfg, args) -> BackendSpec:
    models = _local_tts_models(cfg)
    if not models:
        raise ModelError(
            "no local models found; pass --model-dir DIR or run `qtts models pull`",
            details={"model_dir": str(cfg.model_dir) if cfg.model_dir else None},
        )
    return BackendSpec(
        name="transformers",
        identity="transformers",
        models=models,
        capabilities=TRANSFORMERS_CAPABILITIES,
        create=lambda cfg_, model: TransformersBackend(cfg_, model),
        remote=False,
        strict_speakers=True,
        require_clone_prompt=True,
        runtime_module="qwen_tts",
    )


def _dashscope_spec(cfg, args) -> BackendSpec:
    model_id = (
        _check_model_flags("dashscope", args, cfg)
        or dashscope_backend.DEFAULT_MODEL_ID
    )
    region = os.environ.get("DASHSCOPE_REGION") or dashscope_backend.DEFAULT_REGION
    workspace = os.environ.get("DASHSCOPE_WORKSPACE") or None
    model = dashscope_backend.synthetic_model(model_id)
    return BackendSpec(
        name="dashscope",
        identity=dashscope_backend.backend_identity(model_id, region, workspace),
        models=[model],
        capabilities=dashscope_backend.CAPABILITIES,
        create=lambda cfg_, model_: dashscope_backend.DashScopeBackend(cfg_, model_),
        remote=True,
        strict_speakers=False,
        require_clone_prompt=True,  # clone is blocked by modes before this matters
        preflight_voice_ref=dashscope_backend.preflight_voice_ref,
        preflight=dashscope_backend.preflight,
        runtime_module="dashscope",
        configured=lambda: bool(os.environ.get("DASHSCOPE_API_KEY")),
    )


def _openai_spec(cfg, args) -> BackendSpec:
    backend_model = _check_model_flags("openai", args, cfg)
    base = openai_backend.base_url()
    if base:
        openai_backend.validate_base_url(base)
    model_id = backend_model or os.environ.get("QTTS_OPENAI_MODEL") or ""
    tag = openai_backend.cache_tag()
    return BackendSpec(
        name="openai",
        identity=openai_backend.backend_identity(base, model_id, tag),
        models=openai_backend.synthetic_models(model_id, base, tag),
        capabilities=openai_backend.CAPABILITIES,
        create=lambda cfg_, model_: openai_backend.OpenAICompatBackend(
            cfg_, model_
        ),
        remote=True,
        strict_speakers=False,
        require_clone_prompt=False,
        preflight=openai_backend.preflight,
        runtime_module=None,
        configured=lambda: bool(openai_backend.base_url()),
    )


def _vllm_spec(cfg, args) -> BackendSpec:
    models = _local_tts_models(cfg)
    if not models:
        raise ModelError(
            "no local models found for vllm-omni; pass --model-dir DIR, install "
            "vllm-omni on Linux GPU, or use --backend transformers",
            details={
                "model_dir": str(cfg.model_dir) if cfg.model_dir else None,
                "hint": "pip install vllm-omni",
            },
        )
    return BackendSpec(
        name="vllm-omni",
        identity="vllm-omni",
        models=models,
        capabilities=vllm_backend.CAPABILITIES,
        create=lambda cfg_, model: vllm_backend.VllmOmniBackend(cfg_, model),
        remote=False,
        strict_speakers=True,
        require_clone_prompt=False,
        preflight=vllm_backend.preflight,
        runtime_module="vllm_omni",
    )


def _sglang_spec(cfg, args) -> BackendSpec:
    model_id = (
        _check_model_flags("sglang", args, cfg)
        or sglang_backend.DEFAULT_MODEL_ID
    )
    base_url = sglang_backend.normalize_base_url(
        os.environ.get("SGLANG_BASE_URL")
    )
    timeout = sglang_backend.timeout_s()
    api_key = sglang_backend.api_key_from_env()
    model = sglang_backend.synthetic_model(model_id, base_url)
    return BackendSpec(
        name="sglang",
        identity=sglang_backend.backend_identity(base_url, model_id),
        models=[model],
        capabilities=sglang_backend.capabilities_for(model),
        create=lambda cfg_, model_: sglang_backend.SglangBackend(
            cfg_,
            model_,
            base_url=base_url,
            timeout=timeout,
            api_key=api_key,
        ),
        remote=True,
        strict_speakers=False,
        require_clone_prompt=False,
        preflight=sglang_backend.preflight,
        preflight_resolved=True,
        runtime_module=None,
        configured=sglang_backend.configured,
    )


def _plugin_spec(cfg, args, name: str) -> BackendSpec:
    from .. import plugins

    backend_model = _check_model_flags(name, args, cfg)
    records, _warnings = plugins.discover_plugins()
    record = plugins.resolve_backend_plugin(name, records)
    capabilities = plugins.plugin_default_capabilities(record)
    try:
        returned_models = record.obj.models(cfg, backend_model)
        models = list(returned_models)
    except Exception as exc:
        raise ModelError(
            f"backend plugin {name!r} models() failed: "
            f"{type(exc).__name__}: {exc}",
            details={"backend": name},
        ) from exc
    for index, model in enumerate(models):
        if not isinstance(model, ModelInfo):
            raise ModelError(
                f"backend plugin {name!r} models() must return ModelInfo "
                f"objects, got {type(model).__name__} at index {index}",
                details={
                    "backend": name,
                    "index": index,
                    "returned": type(model).__name__,
                },
            )
    version = record.version or "?"
    spec = BackendSpec(
        name=name,
        identity=f"plugin:{name}@{version}:{backend_model or '-'}",
        models=models,
        capabilities=capabilities,
        create=record.obj.create,
        remote=bool(capabilities.remote),
        strict_speakers=False,
        require_clone_prompt=False,
        preflight=getattr(record.obj, "preflight", None),
        runtime_module=None,
        configured=None,
    )
    validate_spec_models(spec)
    return spec


def resolve_backend(
    name: Optional[str] = None, cfg: Any = None, args: Any = None
) -> BackendSpec:
    """Resolve a backend name to a metadata-only :class:`BackendSpec`."""
    if cfg is None:
        raise UsageError("resolve_backend requires a config")
    requested = _requested_name(name, cfg, args)
    if requested in BUILTIN_NAMES:
        # Flag compatibility is validated even before building local specs.
        _check_model_flags(requested, args, cfg)
        spec = builtin_backends()[requested](cfg, args)
    else:
        spec = _plugin_spec(cfg, args, requested)
    validate_spec_models(spec)
    return spec


def _model_kind(spec: BackendSpec) -> Optional[str]:
    return spec.models[0].kind if spec.models else None


def _finetune_hint(spec: BackendSpec) -> str:
    """Explain how to reference a finetune speaker on *this* backend."""
    if spec.name == "dashscope":
        return (
            "dashscope cannot load local finetune checkpoints; reference the "
            "enrolled voice id as builtin:<voice-id>"
        )
    kind = _model_kind(spec)
    if kind == "builtin":
        return (
            "Use builtin:<speaker> with the checkpoint served by this backend."
        )
    if kind == "clone":
        return (
            "This backend serves a Base checkpoint, which does not accept "
            "finetune voices; use a clone voice or a CustomVoice server."
        )
    if kind == "design":
        return (
            "This backend serves a VoiceDesign checkpoint, which does not "
            "accept finetune voices; use design:<description> or a "
            "CustomVoice server."
        )
    return (
        "Use a backend that can load the finetune checkpoint, or reference "
        "the served speaker explicitly."
    )


def preflight_voice_ref(
    raw_ref: str,
    spec: BackendSpec,
    store: Optional["VoiceStore"] = None,
) -> None:
    """Reject a voice kind before ``resolve_voice``/``select`` runs.

    ``voice:<name>`` is classified from the stored ``voice.json.kind`` when a
    store is supplied: clone voices map to ``clone``, stored design voices to
    ``design`` and finetune voices to ``builtin`` (local backends only).
    ``store=None`` keeps the historic "voice means clone" behavior for
    third-party callers.
    """
    from ..capabilities import parse_voice_ref

    parsed = parse_voice_ref(raw_ref)
    mode = parsed.kind
    if parsed.kind == "voice":
        mode = "clone"
        if store is not None:
            meta = store.require(parsed.value)
            kind = str(meta.get("kind") or "clone")
            if kind == "finetune":
                if spec.remote:
                    raise CapabilityError(
                        f"backend {spec.name} cannot use stored finetune voice "
                        f"{parsed.value!r}; finetune voices are bound to a "
                        f"local checkpoint. {_finetune_hint(spec)}",
                        details={
                            "backend": spec.name,
                            "voice": parsed.value,
                            "kind": kind,
                            "identity": spec.identity,
                            "model_kind": _model_kind(spec),
                        },
                    )
                mode = "builtin"
            elif kind == "design":
                mode = "design"
            else:
                mode = "clone"
    if mode not in spec.capabilities.modes:
        raise CapabilityError(
            f"backend {spec.name} does not support {mode} voices",
            details={
                "backend": spec.name,
                "mode": mode,
                "supported": sorted(spec.capabilities.modes),
                "identity": spec.identity,
                "model_kind": _model_kind(spec),
            },
        )
    if spec.preflight_voice_ref is not None:
        spec.preflight_voice_ref(raw_ref)


def preflight_instruct(plan, spec: BackendSpec) -> None:
    """A backend may accept a mode but still not forward instruction.

    Only voices that actually carry an instruction are checked; a structured
    script may mix an instructed voice with a clone segment that has none.
    """
    affected: list[Any] = []
    if getattr(plan, "instruct", None):
        affected.append(plan.voice)
    for seg in getattr(plan, "segments", ()):
        if seg.instruct and seg.voice is not None:
            affected.append(seg.voice)
    seen: set[int] = set()
    for voice in affected:
        if id(voice) in seen:
            continue
        seen.add(id(voice))
        if voice.mode not in spec.capabilities.instruct_modes:
            raise CapabilityError(
                f"backend {spec.name} does not forward instruction for "
                f"mode {voice.mode!r}",
                details={
                    "backend": spec.name,
                    "mode": voice.mode,
                    "supported": sorted(spec.capabilities.instruct_modes),
                },
            )


def plan_voices(plan) -> list[Any]:
    voices = [plan.voice]
    voices.extend(seg.voice for seg in plan.segments if seg.voice is not None)
    unique: list[Any] = []
    seen: set[int] = set()
    for voice in voices:
        if id(voice) in seen:
            continue
        seen.add(id(voice))
        unique.append(voice)
    return unique


def run_preflight(plan, cfg, args, spec: BackendSpec) -> None:
    preflight_instruct(plan, spec)
    if spec.preflight is not None:
        from ..errors import QttsError

        try:
            spec.preflight(plan, cfg, args)
        except QttsError:
            raise
        except Exception as exc:
            raise ModelError(
                f"backend {spec.name} preflight failed: "
                f"{type(exc).__name__}: {exc}",
                details={"backend": spec.name},
            ) from exc


def preflight_resolved_voices(voices, cfg, args, spec: BackendSpec) -> None:
    """Run backend preflight for already-resolved voices.

    ``audiobook build --dry-run`` and ``dub build --dry-run`` resolve voices
    but never build a ``GenerationPlan``. Backends that opt in via
    ``spec.preflight_resolved`` are validated against a synthetic one-voice
    plan so missing/oversized reference audio and bad ICL settings still fail
    before any work starts.
    """
    if spec.preflight is None or not spec.preflight_resolved:
        return
    from types import SimpleNamespace

    seen: set[int] = set()
    for voice in voices:
        if id(voice) in seen:
            continue
        seen.add(id(voice))
        run_preflight(
            SimpleNamespace(voice=voice, segments=[], instruct=None),
            cfg,
            args,
            spec,
        )
