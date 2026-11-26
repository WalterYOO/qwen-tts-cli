"""audio_io supports the six public formats (wav/flac/mp3/opus/aac/pcm)."""

from __future__ import annotations

import shutil

import numpy as np
import pytest

from qtts_cli import audio_io, codecs
from qtts_cli.errors import ModelError, UsageError


def tone(seconds: float = 0.2, sr: int = 24000) -> np.ndarray:
    t = np.arange(int(sr * seconds), dtype=np.float32) / sr
    return (0.2 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)


def test_supported_formats_and_aliases() -> None:
    assert audio_io.SUPPORTED_FORMATS == ("wav", "flac", "mp3", "opus", "aac", "pcm")
    for fmt in audio_io.SUPPORTED_FORMATS:
        assert audio_io.normalize_format(fmt) == fmt
    assert audio_io.format_from_path("x.ogg") == "opus"
    with pytest.raises(UsageError, match="unknown suffix"):
        audio_io.format_from_path("x.m4a")


def test_pcm_roundtrip_via_write_and_read(tmp_path) -> None:
    target = audio_io.write_audio(tmp_path / "a.pcm", tone(seconds=0.1), 24000)
    assert target.stat().st_size == int(0.1 * 24000) * 2
    samples, sr = audio_io.read_audio(target)
    assert sr == 24000
    assert samples.shape[0] == int(0.1 * 24000)


def test_pcm_encode_respects_explicit_format(tmp_path) -> None:
    payload = audio_io.encode_audio(tone(seconds=0.1), 24000, "pcm")
    assert len(payload) == int(0.1 * 24000) * 2
    audio_io.write_audio(tmp_path / "a.wav", tone(seconds=0.1), 24000, "wav")


def test_missing_ffmpeg_raises_model_error(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(codecs, "find_ffmpeg", lambda: None)
    with pytest.raises(ModelError, match="ffmpeg is required"):
        audio_io.write_audio(tmp_path / "a.mp3", tone(), 24000, "mp3")


needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="ffmpeg not installed"
)


@needs_ffmpeg
@pytest.mark.parametrize(
    ("fmt", "prefix"),
    [("mp3", b"ID3"), ("opus", b"OggS"), ("aac", b"\xff"), ("flac", b"fLaC")],
)
def test_lossy_write_and_read_back(fmt: str, prefix: bytes, tmp_path) -> None:
    target = audio_io.write_audio(tmp_path / f"a.{fmt}", tone(seconds=0.3), 24000, fmt)
    payload = target.read_bytes()
    assert payload.startswith(prefix)
    samples, sr = audio_io.read_audio(target)
    assert sr > 0
    assert 0.2 < samples.shape[0] / sr < 0.6


def test_cli_exposes_all_formats() -> None:
    from qtts_cli.cli import build_parser

    for fmt in audio_io.SUPPORTED_FORMATS:
        args = build_parser().parse_args(["say", "hi", "--format", fmt])
        assert args.format == fmt
        args = build_parser().parse_args(
            ["project", "init", str("/tmp/x"), "--format", fmt]
        )
        assert args.format == fmt


def test_takes_promote_accepts_matching_lossy_format(tmp_path) -> None:
    from types import SimpleNamespace

    from qtts_cli.commands.takes import _resolve_format

    target = tmp_path / "take.mp3"
    fmt, path = _resolve_format(
        SimpleNamespace(format=None, out=str(target)), {"format": "mp3"}
    )
    assert fmt == "mp3" and path == target
    with pytest.raises(UsageError, match="does not transcode"):
        _resolve_format(
            SimpleNamespace(format=None, out=str(target)), {"format": "wav"}
        )
    assert _resolve_format(
        SimpleNamespace(format="opus", out="-"), {"format": "opus"}
    ) == ("opus", None)
