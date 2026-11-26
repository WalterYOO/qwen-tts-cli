"""ffmpeg/codec helpers: pcm, lossy encoding and incremental streaming."""

from __future__ import annotations

import shutil
import time

import numpy as np
import pytest

from qtts_cli import codecs
from qtts_cli.errors import ModelError


def tone(seconds: float = 0.2, sr: int = 24000) -> np.ndarray:
    t = np.arange(int(sr * seconds), dtype=np.float32) / sr
    return (0.2 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)


def test_pcm16_bytes_are_little_endian_s16() -> None:
    payload = codecs.pcm16_bytes(np.array([0.0, 0.25, -0.25], dtype=np.float32))
    assert np.frombuffer(payload, dtype="<i2").tolist() == [0, 8192, -8192]


def test_missing_ffmpeg_raises_model_error(monkeypatch) -> None:
    monkeypatch.setattr(codecs, "find_ffmpeg", lambda: None)
    with pytest.raises(ModelError, match="ffmpeg is required"):
        codecs.require_encoder("mp3")


def test_missing_encoder_raises_model_error(monkeypatch) -> None:
    monkeypatch.setattr(codecs, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(codecs, "_available_encoders", lambda _exe: frozenset({"aac"}))
    with pytest.raises(ModelError, match="libmp3lame"):
        codecs.require_encoder("mp3")


def test_require_encoder_accepts_aac(monkeypatch) -> None:
    monkeypatch.setattr(codecs, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(codecs, "_available_encoders", lambda _exe: frozenset({"aac"}))
    assert codecs.require_encoder("aac") == "/usr/bin/ffmpeg"


needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="ffmpeg not installed"
)


@needs_ffmpeg
@pytest.mark.parametrize(
    ("fmt", "prefix"),
    [("mp3", b"ID3"), ("opus", b"OggS"), ("flac", b"fLaC")],
)
def test_encode_bytes_lossy_magic(fmt: str, prefix: bytes) -> None:
    data = codecs.encode_bytes(tone(), 24000, fmt)
    assert data.startswith(prefix)
    assert len(data) > 100


@needs_ffmpeg
def test_encode_bytes_aac_starts_with_adts_syncword() -> None:
    data = codecs.encode_bytes(tone(), 24000, "aac")
    assert data[0] == 0xFF and (data[1] & 0xF0) == 0xF0


def test_pcm_encode_resamples_to_24k() -> None:
    data = codecs.encode_bytes(tone(seconds=1.0, sr=16000), 16000, "pcm")
    assert len(data) == 24000 * 2


class Collector:
    def __init__(self) -> None:
        self.sample_rate = None
        self.chunks: list[bytes] = []

    def start(self, rate: int) -> None:
        self.sample_rate = rate

    def emit(self, data: bytes) -> None:
        self.chunks.append(data)

    @property
    def payload(self) -> bytes:
        return b"".join(self.chunks)


def test_stream_wav_header_uses_unknown_length_and_16bit_pcm() -> None:
    sink = Collector()
    encoder = codecs.StreamEncoder(
        "wav", on_start=sink.start, on_bytes=sink.emit
    )
    encoder.start(24000)
    encoder.feed(tone(seconds=0.1))
    encoder.finish()
    payload = sink.payload
    assert sink.sample_rate == 24000
    assert payload[:4] == b"RIFF"
    assert payload[4:8] == b"\xff\xff\xff\xff"
    assert payload[8:12] == b"WAVE"
    assert len(payload) == 44 + int(0.1 * 24000) * 2


def test_stream_pcm_reports_24k_and_raw_frames() -> None:
    sink = Collector()
    encoder = codecs.StreamEncoder(
        "pcm", on_start=sink.start, on_bytes=sink.emit
    )
    encoder.start(16000)
    encoder.feed(tone(seconds=0.5, sr=16000))
    encoder.finish()
    assert sink.sample_rate == 24000
    assert len(sink.payload) == 12000 * 2


needs_ffprobe = pytest.mark.skipif(
    shutil.which("ffprobe") is None, reason="ffprobe not installed"
)


@needs_ffmpeg
@needs_ffprobe
@pytest.mark.parametrize("fmt", ["mp3", "opus", "aac", "flac"])
def test_stream_lossy_emits_early_and_decodes(fmt: str, tmp_path) -> None:
    sink = Collector()
    encoder = codecs.StreamEncoder(
        fmt, on_start=sink.start, on_bytes=sink.emit
    )
    encoder.start(24000)
    encoder.feed(tone(seconds=0.3))
    # ffmpeg encodes asynchronously; a packet must still arrive before finish.
    deadline = time.monotonic() + 3.0
    while not sink.payload and time.monotonic() < deadline:
        time.sleep(0.02)
    assert sink.payload, f"ffmpeg produced no incremental {fmt} bytes"
    encoder.feed(tone(seconds=0.3))
    encoder.finish()
    assert sink.sample_rate == 24000

    path = tmp_path / f"stream.{fmt}"
    path.write_bytes(sink.payload)
    samples, sr = codecs.decode_audio(str(path))
    assert sr > 0
    duration = samples.shape[0] / sr
    assert 0.3 < duration < 1.2


@needs_ffmpeg
def test_stream_opus_is_one_continuous_ogg_stream() -> None:
    sink = Collector()
    encoder = codecs.StreamEncoder(
        "opus", on_start=sink.start, on_bytes=sink.emit
    )
    encoder.start(24000)
    encoder.feed(tone(seconds=0.2))
    encoder.feed(tone(seconds=0.2))
    encoder.finish()
    payload = sink.payload
    assert payload.startswith(b"OggS")
    # One logical stream => exactly one beginning-of-stream page.
    bos = sum(
        1
        for index in range(len(payload) - 5)
        if payload[index : index + 4] == b"OggS" and payload[index + 5] & 0x02
    )
    assert bos == 1
    assert payload.count(b"OggS") >= 2


def test_stream_abort_is_idempotent_and_silent() -> None:
    sink = Collector()
    encoder = codecs.StreamEncoder(
        "mp3", on_start=sink.start, on_bytes=sink.emit
    )
    encoder.start(24000)
    encoder.abort()
    encoder.abort()
    encoder.feed(tone())
    encoder.finish()


@needs_ffmpeg
def test_stream_abort_terminates_ffmpeg() -> None:
    sink = Collector()
    encoder = codecs.StreamEncoder(
        "mp3", on_start=sink.start, on_bytes=sink.emit
    )
    encoder.start(24000)
    encoder.feed(tone(seconds=0.2))
    deadline = time.monotonic() + 3.0
    while not sink.payload and time.monotonic() < deadline:
        time.sleep(0.02)
    encoder.abort()
    assert encoder._proc is not None
    assert encoder._proc.poll() is not None


def test_encoder_sink_emits_pauses_and_trailing_silence() -> None:
    sink = Collector()
    encoder_sink = codecs.EncoderSink(
        "pcm", on_start=sink.start, on_bytes=sink.emit
    )
    encoder_sink.begin(24000, leading_pause_ms=100)
    encoder_sink.segment(tone(seconds=0.1))
    encoder_sink.pause(200)
    encoder_sink.end(trailing_pause_ms=50)
    expected = int(0.1 * 24000) + int(0.1 * 24000) + int(0.2 * 24000) + int(0.05 * 24000)
    assert len(sink.payload) == expected * 2
