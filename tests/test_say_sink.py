"""``say.run(sink=...)`` emits the same timeline the final file contains."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from qtts_cli.commands import say as say_cmd

from test_serve_cancel import FakeSayEngine, _args


class RecordingSink:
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


@pytest.fixture()
def engine(monkeypatch):
    FakeSayEngine.loads = 0
    FakeSayEngine.generated = 0
    monkeypatch.setattr(say_cmd, "TtsEngine", FakeSayEngine)
    return FakeSayEngine


def test_sink_matches_segment_timeline(engine, tmp_path: Path, model_dir: Path):
    out = tmp_path / "out.wav"
    cfg, args = _args(tmp_path, model_dir, "你好。世界。", out)
    sink = RecordingSink()
    result = say_cmd.run(cfg, args, sink=sink)

    assert result["ok"] is True
    assert out.is_file()
    assert sink.begun == [(24000, 0)]
    assert len(sink.segments) == 2
    assert engine.generated == 2
    # Default 300 ms pause is inserted between segments, never after the last.
    assert sink.pauses == [300]
    assert sink.trailing == [0]
    assert sink.aborted == 0


def test_sink_absent_is_unchanged(engine, tmp_path: Path, model_dir: Path):
    out = tmp_path / "out.wav"
    cfg, args = _args(tmp_path, model_dir, "你好。世界。", out)
    result = say_cmd.run(cfg, args)
    assert result["ok"] is True
    assert out.is_file()
