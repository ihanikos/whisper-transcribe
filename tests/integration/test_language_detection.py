"""Language detection through the real client and a server that keeps fields."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests.fake_server import FakeServer, wav
from tests.mp3gen import write_mp3
from whisper_transcribe.audio import WHISPER_SAMPLE_RATE
from whisper_transcribe.core import TranscribeOptions, transcribe_file

if TYPE_CHECKING:
    from pathlib import Path

MUSIC, FINNISH, GERMAN = 1, 2, 3
PROBABILITIES = {
    MUSIC: {"en": 0.91, "fi": 0.02},
    FINNISH: {"en": 0.01, "fi": 0.99},
    GERMAN: {"en": 0.01, "de": 0.99},
}


def _transcribe(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    server: FakeServer,
    *chunks: bytes,
) -> str:
    """Transcribe the given WAV chunks and return the written transcript."""

    class Stream(list[tuple[float, bytes]]):
        duration_seconds = 600.0

    stream = Stream((index * 300.0, chunk) for index, chunk in enumerate(chunks))
    monkeypatch.setattr("whisper_transcribe.core.iter_wav_chunks", lambda _p: stream)
    with server.client() as client:
        result = transcribe_file(tmp_path / "a.mp3", client, TranscribeOptions())
    assert result.status == "written"
    return result.output.read_text()


def _languages(server: FakeServer) -> list[str]:
    return [request["language"] for request in server.transcriptions]


@pytest.mark.parametrize("music_seconds", [0, 30, 60, 90, 120, 180, 270])
def test_language_is_found_after_a_music_opening(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    music_seconds: int,
) -> None:
    """Detection listens to different parts of the chunk, up to its end."""
    server = FakeServer(PROBABILITIES)
    chunk = wav((music_seconds, MUSIC), (300 - music_seconds, FINNISH))
    _transcribe(monkeypatch, tmp_path, server, chunk)
    assert _languages(server) == ["fi"]


@pytest.mark.parametrize("seconds", [40, 130, 250, 290, 330, 355])
def test_language_is_found_in_the_last_part_of_a_chunk(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    seconds: int,
) -> None:
    """The last detection window ends with the chunk, whatever its length."""
    server = FakeServer(PROBABILITIES)
    chunk = wav((seconds - 30, MUSIC), (30, FINNISH))
    _transcribe(monkeypatch, tmp_path, server, chunk)
    assert _languages(server) == ["fi"]
    assert len(server.detections) <= 4


def test_each_chunk_is_transcribed_in_its_own_language(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The start of each chunk decides when its language is certain."""
    server = FakeServer(PROBABILITIES)
    chunks = wav((300, FINNISH)), wav((60, GERMAN)), wav((60, MUSIC))
    _transcribe(monkeypatch, tmp_path, server, *chunks)
    assert _languages(server) == ["fi", "de", "de"]


@pytest.mark.parametrize(
    ("probability", "language"),
    [(0.95, "fi"), (0.9499, "auto")],
)
def test_language_is_certain_from_95_percent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    probability: float,
    language: str,
) -> None:
    """The lowest accepted probability is exactly 0.95."""
    server = FakeServer({FINNISH: {"fi": probability}})
    _transcribe(monkeypatch, tmp_path, server, wav((30, FINNISH)))
    assert _languages(server) == [language]


def test_detection_requests_probabilities_for_any_language(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Only verbose_json carries probabilities, and no language is preset."""
    server = FakeServer(PROBABILITIES)
    _transcribe(monkeypatch, tmp_path, server, wav((30, FINNISH)))
    (request,) = server.detections
    assert request["language"] == "auto"
    assert request["response_format"] == "verbose_json"
    assert request["no_language_probabilities"] == "false"


@pytest.mark.parametrize("seconds", [300, 330, 360])
def test_uncertain_chunk_costs_at_most_four_detections(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    seconds: int,
) -> None:
    """Detection cost does not grow with the length of the chunk."""
    server = FakeServer(PROBABILITIES)
    _transcribe(monkeypatch, tmp_path, server, wav((seconds, MUSIC)))
    assert len(server.detections) == 4


@pytest.mark.parametrize(
    ("tail_seconds", "windows"),
    [(1 / WHISPER_SAMPLE_RATE, [30.0]), (0.99, [30.0]), (1.0, [30.0, 30.0])],
)
def test_detection_ignores_a_remainder_under_one_second(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    tail_seconds: float,
    windows: list[float],
) -> None:
    """A longer remainder is covered by a full window at the end of the chunk."""
    server = FakeServer(PROBABILITIES)
    _transcribe(monkeypatch, tmp_path, server, wav((30 + tail_seconds, MUSIC)))
    assert server.detected_seconds == windows


def test_audio_shorter_than_a_detection_window_is_transcribed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The server picks the language of audio that is too short to check."""
    server = FakeServer(PROBABILITIES)
    text = _transcribe(monkeypatch, tmp_path, server, wav((0.5, FINNISH)))
    assert "Hello world." in text
    assert server.detections == []
    assert _languages(server) == ["auto"]


def test_transcript_is_complete_after_a_failed_detection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A transcription does not inherit detection from the failed request."""
    server = FakeServer(PROBABILITIES, broken_detection=True)
    text = _transcribe(monkeypatch, tmp_path, server, wav((30, FINNISH)))
    assert len(server.detections) == 1
    assert "Hello world." in text


def test_transcription_replaces_fields_left_by_another_client() -> None:
    """Fields that select audio or output never come from an earlier request."""
    server = FakeServer(PROBABILITIES)
    stale = {
        "detect_language": "true",
        "translate": "true",
        "offset_t": "5000",
        "offset_n": "7",
        "duration": "1000",
        "audio_ctx": "64",
        "no_timestamps": "true",
        "diarize": "true",
        "tinydiarize": "true",
        "no_language_probabilities": "true",
        "max_context": "100",
        "language": "de",
        "response_format": "srt",
        "temperature": "1.0",
    }
    server.params.update(stale)
    with server.client() as client:
        assert "Hello world." in client.transcribe(wav((1, FINNISH)))
    (sent,) = server.transcriptions
    assert stale.keys() <= sent.keys()
    assert not stale.items() & sent.items()


def test_shortest_recording_is_transcribed(tmp_path: Path) -> None:
    """An MP3 with a few samples becomes a request that the server accepts."""
    write_mp3(tmp_path / "a.mp3", [(0.002, False)])
    server = FakeServer(PROBABILITIES)
    with server.client() as client:
        result = transcribe_file(tmp_path / "a.mp3", client, TranscribeOptions())
    assert "Hello world." in result.output.read_text()
