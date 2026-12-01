"""CLI integration for the built-in ``sglang`` backend.

Everything here is offline: ``sglang._urlopen`` is replaced by a fake, and the
tests assert that fail-fast paths make zero HTTP calls.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile

from qtts_cli import plugins
from qtts_cli.backends import sglang as sg
from qtts_cli.cli import main
from qtts_cli.completion import engine as completion_engine


BASE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
DESIGN_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
CUSTOM_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
@pytest.fixture(autouse=True)
def _clean_sglang_env(monkeypatch):
    for name in ("SGLANG_BASE_URL", "SGLANG_TIMEOUT", "SGLANG_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def _wav_bytes(sr=24000, samples=480, channels=1):
    data = np.zeros((samples, channels), dtype=np.float32)
    data[:, 0] = np.linspace(-0.25, 0.25, samples)
    if channels == 2:
        data[:, 1] = data[:, 0]
    buffer = io.BytesIO()
    soundfile.write(buffer, data, sr, format="WAV")
    return buffer.getvalue()


class _Response:
    def __init__(self, payload, headers):
        self._payload = payload
        self._pos = 0
        self.headers = headers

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


class _FakeSglang:
    def __init__(self, payload=None, *, finish_reason="stop"):
        self.calls = []
        self.payload = _wav_bytes() if payload is None else payload
        self.finish_reason = finish_reason

    def __call__(self, request, timeout):
        self.calls.append((request, timeout))
        return _Response(
            self.payload,
            {
                "X-Finish-Reason": self.finish_reason,
                "X-Request-Id": "req-cli",
                "X-Sample-Rate": "24000",
            },
        )

    def body(self, index=-1):
        return json.loads(self.calls[index][0].data.decode("utf-8"))


def _run(monkeypatch, tmp_path, *args, model_dir=None):
    return main(
        [
            *args,
            "--model-dir",
            str(model_dir if model_dir is not None else tmp_path / "models"),
            "--data-dir",
            str(tmp_path / "data"),
            "--cache-dir",
            str(tmp_path / "cache"),
        ]
    )


def _write_voice(tmp_path, name, *, kind="clone", source=None, ref=b"RIFF-ref"):
    directory = tmp_path / "data" / "voices" / name
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "name": name,
        "kind": kind,
        "source": source or {"type": kind, "mode": "xvec", "ref_audio": "ref.wav"},
    }
    (directory / "voice.json").write_text(json.dumps(payload), encoding="utf-8")
    if ref is not None:
        (directory / "ref.wav").write_bytes(ref)
    return directory


def _write_script(tmp_path, voice, *, instruct=None):
    path = tmp_path / "script.yaml"
    lines = [
        "schema_version: 1",
        "defaults:",
        "  language: Chinese",
    ]
    if instruct is not None:
        lines.append(f"  instruct: {json.dumps(instruct)}")
    lines += [
        "segments:",
        "  - id: one",
        '    text: "你好。"',
        f"    voice: {json.dumps(voice)}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _error_json(capsys):
    captured = capsys.readouterr()
    assert captured.out == ""
    return json.loads(captured.err)


# --------------------------------------------------------------------------- #
# Fail-fast: offline, URL/key validation, voice-kind diagnostics
# --------------------------------------------------------------------------- #
def test_serve_offline_with_sglang_is_exit_two(monkeypatch, tmp_path, capsys):
    rc = _run(
        monkeypatch,
        tmp_path,
        "serve",
        "--backend",
        "sglang",
        "--offline",
        "--json",
    )
    assert rc == 2
    payload = _error_json(capsys)
    assert payload["code"] == 2
    assert "offline" in payload["message"]


def test_say_offline_with_sglang_is_exit_two(monkeypatch, tmp_path, capsys):
    calls = _FakeSglang()
    monkeypatch.setattr(sg, "_urlopen", calls)
    out = tmp_path / "out.wav"
    rc = _run(
        monkeypatch,
        tmp_path,
        "say",
        "你好",
        "--offline",
        "--backend",
        "sglang",
        "--voice",
        "builtin:Vivian",
        "--out",
        str(out),
        "--json",
    )
    assert rc == 2
    assert calls.calls == []
    assert not out.is_file()
    assert _error_json(capsys)["code"] == 2


@pytest.mark.parametrize(
    "base_url",
    [
        "http://[::1",
        "http://host:abc",
        "http://host:99999",
        "ftp://host:8000",
        "http://host:8000",
        "http://host:8000?x=1",
        "",
    ],
)
def test_invalid_base_url_is_exit_two(monkeypatch, tmp_path, capsys, base_url):
    monkeypatch.setenv("SGLANG_BASE_URL", base_url)
    rc = _run(
        monkeypatch,
        tmp_path,
        "say",
        "--dry-run",
        "--backend",
        "sglang",
        "--voice",
        "builtin:Vivian",
        "你好",
        "--json",
    )
    assert rc == 2
    payload = _error_json(capsys)
    assert payload["code"] == 2
    assert payload["details"]["variable"] == "SGLANG_BASE_URL"


def test_userinfo_url_error_never_leaks_credentials(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("SGLANG_BASE_URL", "http://user:p@host:8000")
    rc = _run(
        monkeypatch,
        tmp_path,
        "say",
        "--dry-run",
        "--backend",
        "sglang",
        "--voice",
        "builtin:Vivian",
        "你好",
        "--json",
    )
    assert rc == 2
    captured = capsys.readouterr()
    assert "user:p@" not in captured.err
    assert "user:p@" not in captured.out
    payload = json.loads(captured.err)
    assert payload["details"]["variable"] == "SGLANG_BASE_URL"


def test_crlf_api_key_is_rejected(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("SGLANG_API_KEY", "abc\ndef")
    rc = _run(
        monkeypatch,
        tmp_path,
        "say",
        "--dry-run",
        "--backend",
        "sglang",
        "--voice",
        "builtin:Vivian",
        "你好",
        "--json",
    )
    assert rc == 2
    payload = _error_json(capsys)
    assert payload["details"]["variable"] == "SGLANG_API_KEY"


def test_stored_design_voice_on_customvoice_is_exit_four(
    monkeypatch, tmp_path, capsys
):
    _write_voice(
        tmp_path,
        "warm",
        kind="design",
        source={"type": "design", "description": "warm"},
        ref=None,
    )
    calls = _FakeSglang()
    monkeypatch.setattr(sg, "_urlopen", calls)
    out = tmp_path / "out.wav"
    rc = _run(
        monkeypatch,
        tmp_path,
        "say",
        "你好",
        "--backend",
        "sglang",
        "--voice",
        "voice:warm",
        "--out",
        str(out),
        "--json",
    )
    assert rc == 4
    assert calls.calls == []
    payload = _error_json(capsys)
    assert payload["code"] == 4
    assert payload["details"]["mode"] == "design"
    assert payload["details"]["supported"] == ["builtin"]
    assert payload["details"]["model_kind"] == "builtin"
    assert payload["details"]["identity"].startswith("sglang:")


def test_stored_finetune_on_base_gets_a_base_specific_hint(
    monkeypatch, tmp_path, capsys
):
    _write_voice(
        tmp_path,
        "ft",
        kind="finetune",
        source={"type": "finetune"},
        ref=None,
    )
    calls = _FakeSglang()
    monkeypatch.setattr(sg, "_urlopen", calls)
    rc = _run(
        monkeypatch,
        tmp_path,
        "say",
        "你好",
        "--backend",
        "sglang",
        "--backend-model",
        BASE_MODEL,
        "--voice",
        "voice:ft",
        "--out",
        str(tmp_path / "out.wav"),
        "--json",
    )
    assert rc == 4
    assert calls.calls == []
    payload = _error_json(capsys)
    assert "Base checkpoint" in payload["message"]
    assert "builtin:<speaker>" not in payload["message"]
    assert payload["details"]["kind"] == "finetune"
    assert payload["details"]["model_kind"] == "clone"


def test_stored_clone_on_design_checkpoint_is_exit_four(
    monkeypatch, tmp_path, capsys
):
    _write_voice(tmp_path, "alice")
    rc = _run(
        monkeypatch,
        tmp_path,
        "say",
        "你好",
        "--backend",
        "sglang",
        "--backend-model",
        DESIGN_MODEL,
        "--voice",
        "voice:alice",
        "--out",
        str(tmp_path / "out.wav"),
        "--json",
    )
    assert rc == 4
    payload = _error_json(capsys)
    assert payload["details"]["mode"] == "clone"
    assert payload["details"]["supported"] == ["design"]


def test_script_clone_with_instruct_is_exit_four_and_never_posts(
    monkeypatch, tmp_path, capsys
):
    _write_voice(tmp_path, "alice")
    script = _write_script(tmp_path, "voice:alice", instruct="happy")
    calls = _FakeSglang()
    monkeypatch.setattr(sg, "_urlopen", calls)
    out = tmp_path / "out.wav"
    rc = _run(
        monkeypatch,
        tmp_path,
        "say",
        "--script",
        str(script),
        "--backend",
        "sglang",
        "--backend-model",
        BASE_MODEL,
        "--out",
        str(out),
        "--json",
    )
    assert rc == 4
    assert calls.calls == []
    assert not out.exists()
    payload = _error_json(capsys)
    assert "instruct" in payload["message"]


# --------------------------------------------------------------------------- #
# Happy paths over the fake transport
# --------------------------------------------------------------------------- #
def test_say_dry_run_reports_sglang_metadata(monkeypatch, tmp_path, capsys):
    calls = _FakeSglang()
    monkeypatch.setattr(sg, "_urlopen", calls)
    monkeypatch.setenv("SGLANG_BASE_URL", "http://sgl.test:8123/v1/")
    rc = _run(
        monkeypatch,
        tmp_path,
        "say",
        "--dry-run",
        "--backend",
        "sglang",
        "--voice",
        "builtin:Vivian",
        "你好",
        "--json",
    )
    assert rc == 0
    assert calls.calls == []
    payload = json.loads(capsys.readouterr().out)
    assert payload["backend"]["name"] == "sglang"
    assert payload["backend"]["remote"] is True
    assert payload["backend"]["identity"] == (
        f"sglang:http://sgl.test:8123/v1:{CUSTOM_MODEL}"
    )
    assert payload["backend"]["configured"] is True
    assert payload["device"] == "remote"
    assert payload["dtype"] is None
    assert payload["backend"]["model"] == CUSTOM_MODEL
    assert payload["plan"]["voice"]["model"] == CUSTOM_MODEL
    assert payload["dependencies"]["tts"] is None


def test_say_dry_run_imports_no_optional_runtimes(monkeypatch, tmp_path):
    code = f"""
import sys
from qtts_cli.cli import main

rc = main([
    "say", "--dry-run", "--backend", "sglang",
    "--voice", "builtin:Vivian", "你好", "--json",
    "--model-dir", {str(tmp_path / "models")!r},
    "--data-dir", {str(tmp_path / "data")!r},
    "--cache-dir", {str(tmp_path / "cache")!r},
])
assert rc == 0, rc
forbidden = {{"torch", "qwen_tts", "qwen_asr", "vllm_omni"}} & set(sys.modules)
assert not forbidden, forbidden
print("clean")
"""
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("SGLANG_")
    }
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(Path(__file__).resolve().parents[1]),
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.rstrip().endswith("clean")


def test_say_builtin_end_to_end_writes_audio_and_recipe(
    monkeypatch, tmp_path, capsys
):
    calls = _FakeSglang()
    monkeypatch.setattr(sg, "_urlopen", calls)
    out = tmp_path / "out.wav"
    rc = _run(
        monkeypatch,
        tmp_path,
        "say",
        "你好",
        "--backend",
        "sglang",
        "--voice",
        "builtin:Vivian",
        "--out",
        str(out),
        "--json",
    )
    assert rc == 0
    capsys.readouterr()
    assert out.is_file()
    assert len(calls.calls) == 1
    request, timeout = calls.calls[0]
    assert request.full_url == "http://localhost:8000/v1/audio/speech"
    assert timeout == 600.0
    body = calls.body()
    assert body["task_type"] == "CustomVoice"
    assert body["voice"] == "Vivian"
    assert body["response_format"] == "wav"
    recipe = json.loads(out.with_suffix(".recipe.json").read_text(encoding="utf-8"))
    assert recipe["backend"]["name"] == "sglang"
    assert recipe["backend"]["identity"] == f"sglang:http://localhost:8000/v1:{CUSTOM_MODEL}"
    assert recipe["device"] == "remote"


def test_say_clone_end_to_end_sends_reference_data_url(
    monkeypatch, tmp_path, capsys
):
    _write_voice(tmp_path, "alice", ref=b"RIFF-reference-clip")
    calls = _FakeSglang()
    monkeypatch.setattr(sg, "_urlopen", calls)
    out = tmp_path / "out.wav"
    rc = _run(
        monkeypatch,
        tmp_path,
        "say",
        "要合成的文本。",
        "--backend",
        "sglang",
        "--backend-model",
        BASE_MODEL,
        "--voice",
        "voice:alice",
        "--out",
        str(out),
    )
    assert rc == 0
    capsys.readouterr()
    body = calls.body()
    assert body["task_type"] == "Base"
    assert body["x_vector_only_mode"] is True
    assert "voice" not in body
    reference = body["references"][0]
    assert reference["audio_path"].startswith("data:")
    assert "text" not in reference


def test_say_stored_design_on_voicedesign_sends_description(
    monkeypatch, tmp_path, capsys
):
    description = "温柔、自然的年轻女声"
    _write_voice(
        tmp_path,
        "design-v",
        kind="design",
        source={"type": "design", "description": description},
        ref=None,
    )
    calls = _FakeSglang()
    monkeypatch.setattr(sg, "_urlopen", calls)
    out = tmp_path / "out.wav"
    rc = _run(
        monkeypatch,
        tmp_path,
        "say",
        "你好",
        "--backend",
        "sglang",
        "--backend-model",
        DESIGN_MODEL,
        "--voice",
        "voice:design-v",
        "--out",
        str(out),
        "--json",
    )
    assert rc == 0
    capsys.readouterr()
    assert out.is_file()
    body = calls.body()
    assert body["task_type"] == "VoiceDesign"
    assert body["instructions"] == description
    assert "voice" not in body
    assert "references" not in body


def test_say_clone_with_instruct_is_rejected(
    monkeypatch, tmp_path, capsys
):
    """R10: ``say`` does not silently drop instruct on Base checkpoints."""
    _write_voice(tmp_path, "alice")
    calls = _FakeSglang()
    monkeypatch.setattr(sg, "_urlopen", calls)
    rc = _run(
        monkeypatch,
        tmp_path,
        "say",
        "你好",
        "--backend",
        "sglang",
        "--backend-model",
        BASE_MODEL,
        "--voice",
        "voice:alice",
        "--instruct",
        "happy",
        "--out",
        str(tmp_path / "out.wav"),
        "--json",
    )
    assert rc == 4
    assert calls.calls == []
    payload = _error_json(capsys)
    assert "--instruct" in payload["message"]


def test_finish_reason_length_emits_user_visible_warning(
    monkeypatch, tmp_path, capsys
):
    calls = _FakeSglang(finish_reason="length")
    monkeypatch.setattr(sg, "_urlopen", calls)
    common = [
        "say",
        "你好",
        "--backend",
        "sglang",
        "--voice",
        "builtin:Vivian",
        "--no-cache",
    ]
    out = tmp_path / "out.wav"
    rc = _run(monkeypatch, tmp_path, *common, "--out", str(out), "--json")
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert any(
        "finish_reason=length" in warning and "--max-new-tokens" in warning
        for warning in payload["warnings"]
    )

    out2 = tmp_path / "out2.wav"
    rc = _run(monkeypatch, tmp_path, *common, "--out", str(out2))
    assert rc == 0
    captured = capsys.readouterr()
    # The existing human formatter appends plan/generation warnings after the
    # summary; ``--json`` carries them in ``warnings`` (asserted above).
    assert "finish_reason=length" in captured.out
    assert "--max-new-tokens" in captured.out


@pytest.mark.parametrize(
    "voice,model",
    [
        ("voice:alice", BASE_MODEL),
        ("design:温柔的女声", DESIGN_MODEL),
    ],
)
def test_script_compile_accepts_sglang_modes(
    monkeypatch, tmp_path, capsys, voice, model
):
    _write_voice(tmp_path, "alice")
    script = _write_script(tmp_path, voice)
    out = tmp_path / "plan.json"
    rc = _run(
        monkeypatch,
        tmp_path,
        "script",
        "compile",
        str(script),
        "-o",
        str(out),
        "--backend",
        "sglang",
        "--backend-model",
        model,
    )
    assert rc == 0
    capsys.readouterr()
    plan = json.loads(out.read_text(encoding="utf-8"))
    assert plan["segments"][0]["cache_key"]
    assert plan["segments"][0]["voice"]["mode"] == (
        "clone" if voice.startswith("voice:") else "design"
    )


# --------------------------------------------------------------------------- #
# batch and audiobook
# --------------------------------------------------------------------------- #
def test_batch_plan_records_sglang_identity(monkeypatch, tmp_path, capsys):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"id": "a", "text": "你好", "voice": "builtin:Vivian"}) + "\n",
        encoding="utf-8",
    )
    run_dir = tmp_path / "run"
    rc = _run(
        monkeypatch,
        tmp_path,
        "batch",
        "plan",
        str(manifest),
        "--out-dir",
        str(run_dir),
        "--backend",
        "sglang",
        "--json",
    )
    assert rc == 0
    capsys.readouterr()
    plan = json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))
    assert plan["backend"] == "sglang"
    assert plan["backend_identity"] == f"sglang:http://localhost:8000/v1:{CUSTOM_MODEL}"
    job = plan["jobs"][0]
    assert job["backend_identity"] == plan["backend_identity"]
    assert job["voice"] == "builtin:Vivian"


def test_batch_missing_voice_keeps_manifest_line_and_id(
    monkeypatch, tmp_path, capsys
):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"id": "a", "text": "你好", "voice": "voice:missing"}) + "\n",
        encoding="utf-8",
    )
    run_dir = tmp_path / "run"
    rc = _run(
        monkeypatch,
        tmp_path,
        "batch",
        "plan",
        str(manifest),
        "--out-dir",
        str(run_dir),
        "--backend",
        "sglang",
        "--backend-model",
        BASE_MODEL,
        "--json",
    )
    assert rc == 4
    payload = _error_json(capsys)
    assert payload["message"].startswith("manifest line 1 (a):")
    assert "voice not found: missing" in payload["message"]
    assert payload["details"]["line"] == 1
    assert payload["details"]["id"] == "a"
    assert not run_dir.exists()


def _batch_manifest(tmp_path):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"id": "a", "text": "你好", "voice": "builtin:Vivian"}) + "\n",
        encoding="utf-8",
    )
    return manifest


def test_batch_plan_offline_with_sglang_is_exit_two(
    monkeypatch, tmp_path, capsys
):
    manifest = _batch_manifest(tmp_path)
    run_dir = tmp_path / "run"
    rc = _run(
        monkeypatch,
        tmp_path,
        "batch",
        "plan",
        str(manifest),
        "--out-dir",
        str(run_dir),
        "--backend",
        "sglang",
        "--offline",
        "--json",
    )
    assert rc == 2
    assert not run_dir.exists()
    assert _error_json(capsys)["code"] == 2


def test_batch_resume_rejects_sglang_identity_change(
    monkeypatch, tmp_path, capsys
):
    manifest = _batch_manifest(tmp_path)
    run_dir = tmp_path / "run"
    rc = _run(
        monkeypatch,
        tmp_path,
        "batch",
        "plan",
        str(manifest),
        "--out-dir",
        str(run_dir),
        "--backend",
        "sglang",
        "--json",
    )
    assert rc == 0
    capsys.readouterr()
    plan_before = (run_dir / "plan.json").read_bytes()
    status_before = (run_dir / "status.jsonl").read_bytes()

    monkeypatch.setenv("SGLANG_BASE_URL", "http://other:9999/v1")
    rc = _run(
        monkeypatch,
        tmp_path,
        "batch",
        "run",
        str(manifest),
        "--out-dir",
        str(run_dir),
        "--resume",
        "--backend",
        "sglang",
        "--json",
    )
    assert rc == 2
    assert (run_dir / "plan.json").read_bytes() == plan_before
    assert (run_dir / "status.jsonl").read_bytes() == status_before
    capsys.readouterr()

    monkeypatch.delenv("SGLANG_BASE_URL", raising=False)
    rc = _run(
        monkeypatch,
        tmp_path,
        "batch",
        "run",
        str(manifest),
        "--out-dir",
        str(run_dir),
        "--resume",
        "--backend",
        "sglang",
        "--backend-model",
        BASE_MODEL,
        "--json",
    )
    assert rc == 2
    assert (run_dir / "plan.json").read_bytes() == plan_before
    assert (run_dir / "status.jsonl").read_bytes() == status_before
    capsys.readouterr()


def test_audiobook_offline_with_sglang_is_exit_two(monkeypatch, tmp_path, capsys):
    from audiobook_utils import inline_project

    project = inline_project(tmp_path)
    rc = _run(
        monkeypatch,
        tmp_path,
        "audiobook",
        "build",
        str(project),
        "--offline",
        "--backend",
        "sglang",
        "--json",
    )
    assert rc == 2
    payload = _error_json(capsys)
    assert "offline" in payload["message"]


def test_dub_offline_with_sglang_is_exit_two(monkeypatch, tmp_path, capsys):
    from dub_utils import write_srt

    timeline = write_srt(tmp_path / "t.srt", [(1, 0.0, 1.0, "hello")])
    rc = _run(
        monkeypatch,
        tmp_path,
        "dub",
        "build",
        str(timeline),
        "--voice",
        "builtin:Vivian",
        "--out",
        str(tmp_path / "out.wav"),
        "--offline",
        "--backend",
        "sglang",
        "--json",
    )
    assert rc == 2
    payload = _error_json(capsys)
    assert "offline" in payload["message"]
    assert not (tmp_path / "out.wav").exists()


def test_audiobook_dry_run_runs_sglang_preflight(
    monkeypatch, tmp_path, capsys
):
    from audiobook_utils import inline_project

    project = inline_project(
        tmp_path,
        chapters=[{"title": "Chapter 1", "text": "Hello.", "voice": "voice:alice"}],
    )
    _write_voice(tmp_path, "alice", ref=None)
    args = [
        "audiobook",
        "build",
        str(project),
        "--dry-run",
        "--backend",
        "sglang",
        "--backend-model",
        BASE_MODEL,
        "--json",
    ]
    rc = _run(monkeypatch, tmp_path, *args)
    assert rc == 4
    assert "reference audio not found" in _error_json(capsys)["message"]

    (tmp_path / "data" / "voices" / "alice" / "ref.wav").write_bytes(
        _wav_bytes(samples=48)
    )
    rc = _run(monkeypatch, tmp_path, *args)
    assert rc == 0
    capsys.readouterr()


def test_dub_dry_run_runs_sglang_preflight(monkeypatch, tmp_path, capsys):
    from dub_utils import write_srt

    timeline = write_srt(tmp_path / "t.srt", [(1, 0.0, 1.0, "hello")])
    _write_voice(tmp_path, "alice", ref=None)
    args = [
        "dub",
        "build",
        str(timeline),
        "--voice",
        "voice:alice",
        "--out",
        str(tmp_path / "out.wav"),
        "--dry-run",
        "--backend",
        "sglang",
        "--backend-model",
        BASE_MODEL,
        "--json",
    ]
    rc = _run(monkeypatch, tmp_path, *args)
    assert rc == 4
    assert "reference audio not found" in _error_json(capsys)["message"]

    (tmp_path / "data" / "voices" / "alice" / "ref.wav").write_bytes(
        _wav_bytes(samples=48)
    )
    rc = _run(monkeypatch, tmp_path, *args)
    assert rc == 0
    capsys.readouterr()


# --------------------------------------------------------------------------- #
# Registration surfaces
# --------------------------------------------------------------------------- #
def test_completion_and_plugin_errors_list_sglang(monkeypatch):
    assert "sglang" in completion_engine._BACKENDS
    monkeypatch.setattr(plugins, "_entry_points", lambda group: [])
    with pytest.raises(Exception) as excinfo:
        plugins.resolve_backend_plugin("nope", [])
    message = str(getattr(excinfo.value, "message", excinfo.value))
    assert "sglang" in message
