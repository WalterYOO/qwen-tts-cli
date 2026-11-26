"""Audio codec helpers: ffmpeg-backed lossy encoding and live streaming.

``wav``/``flac`` whole-file encoding stays in :mod:`qtts_cli.audio_io` (soundfile).
This module covers the formats that need ffmpeg (``mp3``/``opus``/``aac`` and
streamed ``flac``), plus raw ``pcm`` which is pure numpy.

ffmpeg is an optional external binary.  Nothing here runs at import time; a
missing binary or encoder raises :class:`~qtts_cli.errors.ModelError` (exit 3)
only when a caller actually asks for an affected format.
"""

from __future__ import annotations

import functools
import re
import shutil
import struct
import subprocess
import tempfile
import threading
from typing import Callable, Optional

import numpy as np

from .errors import ModelError, UsageError

FORMATS = ("wav", "flac", "mp3", "opus", "aac", "pcm")
LOSSY_FORMATS = ("mp3", "opus", "aac")
STREAM_FFMPEG_FORMATS = ("flac", "mp3", "opus", "aac")

# OpenAI's raw ``pcm`` response is signed 16-bit little-endian mono at 24 kHz.
PCM_SAMPLE_RATE = 24000

_ENCODER = {"mp3": "libmp3lame", "opus": "libopus", "aac": "aac", "flac": "flac"}
_MUXER = {"mp3": "mp3", "opus": "ogg", "aac": "adts", "flac": "flac"}
_BITRATE = {"mp3": "192k", "opus": "96k", "aac": "192k"}

_READ_SIZE = 1 << 16


def normalize_format(fmt: str) -> str:
    value = (fmt or "").lower().strip().lstrip(".")
    if value not in FORMATS:
        raise UsageError(
            f"unsupported audio format: {fmt!r}; supported: {', '.join(FORMATS)}",
            details={"format": fmt, "supported": list(FORMATS)},
        )
    return value


@functools.lru_cache(maxsize=1)
def find_ffmpeg() -> Optional[str]:
    return shutil.which("ffmpeg")


@functools.lru_cache(maxsize=1)
def find_ffprobe() -> Optional[str]:
    return shutil.which("ffprobe")


@functools.lru_cache(maxsize=4)
def _available_encoders(executable: str) -> frozenset[str]:
    try:
        completed = subprocess.run(
            [executable, "-hide_banner", "-encoders"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ModelError(f"cannot inspect ffmpeg encoders: {exc}") from exc
    if completed.returncode != 0:
        raise ModelError("cannot inspect ffmpeg encoders (ffmpeg -encoders failed)")
    names: set[str] = set()
    for line in completed.stdout.splitlines():
        # Encoder rows look like " A....D libmp3lame  MP3 (MPEG audio layer 3)".
        match = re.match(r"^\s[A-Z.]{6}\s+(\S+)", line)
        if match:
            names.add(match.group(1))
    return frozenset(names)


def require_encoder(fmt: str) -> str:
    """Return the ffmpeg path, or raise ``ModelError`` with a useful message."""
    fmt = normalize_format(fmt)
    if fmt not in _ENCODER:
        raise UsageError(f"format {fmt!r} does not use ffmpeg")
    executable = find_ffmpeg()
    if executable is None:
        raise ModelError(
            f"ffmpeg is required for {fmt} output but was not found on PATH"
        )
    encoder = _ENCODER[fmt]
    if encoder not in _available_encoders(executable):
        raise ModelError(
            f"ffmpeg does not provide the {encoder} encoder required for {fmt} output"
        )
    return executable


def require_ffmpeg() -> str:
    executable = find_ffmpeg()
    if executable is None:
        raise ModelError("ffmpeg was not found on PATH")
    return executable


def resample_to(samples: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    data = np.asarray(samples, dtype=np.float32)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if int(sr) == int(target_sr):
        return np.ascontiguousarray(data, dtype=np.float32)
    from .postprocess import resample

    out, _ = resample(data, int(sr), int(target_sr))
    return np.ascontiguousarray(np.asarray(out)[:, 0], dtype=np.float32)


def pcm16_bytes(samples: np.ndarray) -> bytes:
    data = np.asarray(samples, dtype=np.float32)
    if data.ndim > 1:
        data = data.mean(axis=1)
    clipped = np.clip(data, -1.0, 1.0)
    ints = np.round(clipped * 32767.0).astype("<i2")
    return ints.tobytes()


def _ffmpeg_output_args(fmt: str) -> list[str]:
    args = ["-c:a", _ENCODER[fmt]]
    bitrate = _BITRATE.get(fmt)
    if bitrate:
        args += ["-b:a", bitrate]
    args += ["-f", _MUXER[fmt], "pipe:1"]
    return args


def encode_bytes(samples: np.ndarray, sr: int, fmt: str) -> bytes:
    """Encode a complete mono buffer (pcm/lossy/flac); wav is soundfile's job."""
    fmt = normalize_format(fmt)
    data = np.asarray(samples, dtype=np.float32)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if fmt == "pcm":
        return pcm16_bytes(resample_to(data, int(sr), PCM_SAMPLE_RATE))
    if fmt == "wav":
        raise UsageError("wav encoding uses soundfile, not codecs.encode_bytes")
    executable = require_encoder(fmt)
    payload = np.ascontiguousarray(data, dtype="<f4").tobytes()
    command = [
        executable,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "f32le",
        "-ar",
        str(int(sr)),
        "-ac",
        "1",
        "-i",
        "pipe:0",
        *_ffmpeg_output_args(fmt),
    ]
    completed = subprocess.run(
        command,
        input=payload,
        capture_output=True,
        timeout=600,
    )
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", "replace").strip()
        raise ModelError(
            f"ffmpeg failed to encode {fmt}"
            + (f": {detail[-400:]}" if detail else "")
        )
    return completed.stdout


def _probe_rate(path: str) -> int:
    executable = find_ffprobe()
    if executable is None:
        raise ModelError("ffprobe is required to read lossy audio but was not found on PATH")
    completed = subprocess.run(
        [
            executable,
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate",
            "-of",
            "default=nw=1:nk=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    raw = completed.stdout.strip().splitlines()
    try:
        return int(raw[0])
    except (IndexError, ValueError):
        raise ModelError(f"cannot probe sample rate of {path}") from None


def decode_audio(path: str, *, sample_rate: Optional[int] = None) -> tuple[np.ndarray, int]:
    """Decode any ffmpeg-readable file to mono float32 (fallback for takes)."""
    executable = require_ffmpeg()
    sr = int(sample_rate or _probe_rate(path))
    completed = subprocess.run(
        [
            executable,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            str(sr),
            "pipe:1",
        ],
        capture_output=True,
        timeout=600,
    )
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", "replace").strip()
        raise ModelError(
            f"ffmpeg failed to decode {path}"
            + (f": {detail[-400:]}" if detail else "")
        )
    data = np.frombuffer(completed.stdout, dtype="<f4").astype(np.float32)
    return np.ascontiguousarray(data), sr


def _wav_stream_header(sr: int) -> bytes:
    # Streaming WAV cannot seek back to patch lengths; 0xFFFFFFFF is the
    # conventional "read until close" placeholder (same as ffmpeg's pipe output).
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        0xFFFFFFFF,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        int(sr),
        int(sr) * 2,
        2,
        16,
        b"data",
        0xFFFFFFFF,
    )


class StreamEncoder:
    """Incremental encoder: feed float32 blocks, receive encoded bytes.

    ``on_start`` is called once with the output sample rate before any bytes.
    ``on_bytes`` must be non-blocking; it may be called from a reader thread.
    """

    def __init__(
        self,
        fmt: str,
        *,
        on_start: Callable[[int], None],
        on_bytes: Callable[[bytes], None],
    ) -> None:
        self.fmt = normalize_format(fmt)
        self._on_start = on_start
        self._on_bytes = on_bytes
        self._source_sr: Optional[int] = None
        self._output_sr: Optional[int] = None
        self._started = False
        self._finished = False
        self._aborted = False
        self._proc: Optional[subprocess.Popen] = None
        self._reader: Optional[threading.Thread] = None
        self._log: Optional[tempfile.TemporaryFile] = None
        self._reader_error: Optional[BaseException] = None
        self._write_lock = threading.Lock()

    # -- lifecycle ---------------------------------------------------------- #
    def start(self, sample_rate: int) -> None:
        if self._started:
            if int(sample_rate) != self._source_sr:
                raise ModelError(
                    f"stream sample rate changed: {self._source_sr} -> {sample_rate}"
                )
            return
        self._started = True
        self._source_sr = int(sample_rate)
        self._output_sr = (
            PCM_SAMPLE_RATE if self.fmt == "pcm" else self._source_sr
        )
        self._on_start(self._output_sr)
        if self.fmt == "wav":
            self._on_bytes(_wav_stream_header(self._output_sr))
        elif self.fmt in STREAM_FFMPEG_FORMATS:
            self._spawn()

    def _spawn(self) -> None:
        executable = require_encoder(self.fmt)
        self._log = tempfile.TemporaryFile()
        self._proc = subprocess.Popen(
            [
                executable,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-fflags",
                "+flush_packets",
                "-f",
                "f32le",
                "-ar",
                str(self._source_sr),
                "-ac",
                "1",
                "-i",
                "pipe:0",
                "-flush_packets",
                "1",
                *_ffmpeg_output_args(self.fmt),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
            bufsize=0,
        )
        self._reader = threading.Thread(
            target=self._read_loop,
            name=f"qtts-stream-{self.fmt}",
            daemon=True,
        )
        self._reader.start()

    def _read_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        descriptor = self._proc.stdout.fileno()
        try:
            while not self._aborted:
                block = self._proc.stdout.read(_READ_SIZE)
                if not block:
                    break
                self._on_bytes(block)
        except BaseException as exc:  # noqa: BLE001 - surfaced by finish()
            self._reader_error = exc

    def feed(self, samples: np.ndarray) -> None:
        if self._aborted or self._finished:
            return
        if not self._started:
            raise ModelError("stream encoder used before start()")
        data = np.asarray(samples, dtype=np.float32)
        if data.size == 0:
            return
        if self.fmt == "pcm":
            data = resample_to(data, self._source_sr or PCM_SAMPLE_RATE, PCM_SAMPLE_RATE)
            self._on_bytes(pcm16_bytes(data))
            return
        if self.fmt == "wav":
            self._on_bytes(pcm16_bytes(data))
            return
        assert self._proc is not None and self._proc.stdin is not None
        payload = np.ascontiguousarray(
            data if data.ndim == 1 else data.mean(axis=1), dtype="<f4"
        ).tobytes()
        try:
            with self._write_lock:
                self._proc.stdin.write(payload)
                self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise ModelError(f"ffmpeg {self.fmt} encoder closed its input: {exc}") from exc

    def finish(self) -> None:
        if self._finished or self._aborted:
            return
        self._finished = True
        if self.fmt in ("pcm", "wav") or self._proc is None:
            return
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
        except OSError:
            pass
        if self._reader is not None:
            self._reader.join(timeout=30.0)
            if self._reader.is_alive():
                self.abort()
                raise ModelError(f"ffmpeg {self.fmt} encoder did not finish in time")
        try:
            code = self._proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            self.abort()
            raise ModelError(f"ffmpeg {self.fmt} encoder did not exit in time") from None
        detail = ""
        try:
            if self._log is not None:
                self._log.seek(0)
                detail = self._log.read().decode("utf-8", "replace").strip()
        except OSError:
            pass
        if code != 0:
            raise ModelError(
                f"ffmpeg failed to encode {self.fmt}"
                + (f": {detail[-400:]}" if detail else "")
            )
        if self._reader_error is not None:
            raise ModelError(
                f"streaming {self.fmt} encoder failed: {self._reader_error}"
            )

    def abort(self) -> None:
        if self._aborted:
            return
        self._aborted = True
        self._finished = True
        proc = self._proc
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except OSError:
                pass
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except (OSError, subprocess.SubprocessError):
                try:
                    proc.kill()
                except OSError:
                    pass
        if self._reader is not None:
            self._reader.join(timeout=2.0)
        try:
            if self._log is not None:
                self._log.close()
        except OSError:
            pass


class EncoderSink:
    """``say.run`` sink: silence + segment audio -> :class:`StreamEncoder`."""

    def __init__(
        self,
        fmt: str,
        *,
        on_start: Callable[[int], None],
        on_bytes: Callable[[bytes], None],
    ) -> None:
        self._encoder = StreamEncoder(
            fmt, on_start=on_start, on_bytes=on_bytes
        )
        self._source_sr: Optional[int] = None

    def begin(self, sample_rate: int, leading_pause_ms: int = 0) -> None:
        self._source_sr = int(sample_rate)
        self._encoder.start(int(sample_rate))
        self.pause(leading_pause_ms)

    def segment(self, audio: np.ndarray) -> None:
        self._encoder.feed(audio)

    def pause(self, ms: int) -> None:
        if not ms or self._source_sr is None:
            return
        count = max(0, int(round(self._source_sr * int(ms) / 1000.0)))
        if count:
            self._encoder.feed(np.zeros(count, dtype=np.float32))

    def end(self, trailing_pause_ms: int = 0) -> None:
        self.pause(trailing_pause_ms)
        self._encoder.finish()

    def abort(self) -> None:
        self._encoder.abort()
