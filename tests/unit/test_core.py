"""Tests for batch transcription orchestration and chunk merging."""

from __future__ import annotations

import gc
import io
import json
import os
import struct
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Self

import av
import pytest
import structlog.testing

from tests.mp3gen import corrupt_mp3_packets, write_mp3
from whisper_transcribe.audio import (
    MAX_CHUNK_SECONDS,
    MIN_CHUNK_SAMPLES,
    WAV_HEADER_SIZE,
    WHISPER_SAMPLE_RATE,
    AudioConversionError,
)
from whisper_transcribe.client import DetectedLanguage, TranscriptionError
from whisper_transcribe.core import (
    FileResult,
    TranscribeOptions,
    find_mp3s,
    merge_transcripts,
    transcribe_directory,
    transcribe_file,
    transcript_path,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

CANNED_VTT = "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nHello world.\n"
CHUNK_VTT = "WEBVTT\n\n00:00:10.000 --> 00:00:11.000\nchunk text.\n"


class NoDetectionClient:
    """Base for stub transcribers that never recognize a language."""

    def detect_language(self, audio: bytes) -> DetectedLanguage | None:  # noqa: ARG002
        """Report no detected language."""
        return None


class LanguageClient(NoDetectionClient):
    """Replay detection results in order and record each requested language."""

    def __init__(self, detections: list[DetectedLanguage | None]) -> None:
        """Store the detection results for successive 30-second windows."""
        self.detections = iter(detections)
        self.languages: list[str] = []

    def detect_language(self, audio: bytes) -> DetectedLanguage | None:  # noqa: ARG002
        """Return the next detection result."""
        return next(self.detections)

    def transcribe(
        self,
        audio: bytes,  # noqa: ARG002
        *,
        response_format: str = "vtt",  # noqa: ARG002
        temperature: float = 0.0,  # noqa: ARG002
        language: str = "auto",
    ) -> str:
        """Record the requested language and return the canned VTT string."""
        self.languages.append(language)
        return CANNED_VTT


class FakeClient(NoDetectionClient):
    """Stub transcriber that returns a canned VTT string."""

    def __init__(self) -> None:
        """Track requests so single-chunk behavior can be asserted."""
        self.calls = 0

    def transcribe(
        self,
        audio: bytes,  # noqa: ARG002
        *,
        response_format: str = "vtt",  # noqa: ARG002
        temperature: float = 0.0,  # noqa: ARG002
        language: str = "auto",  # noqa: ARG002
    ) -> str:
        """Return the canned VTT string."""
        self.calls += 1
        return CANNED_VTT


class CapturingClient(FakeClient):
    """Keep request bytes so real input audio can be checked end to end."""

    def __init__(self) -> None:
        """Initialize the call counter and captured requests."""
        super().__init__()
        self.audio: list[bytes] = []

    def transcribe(
        self,
        audio: bytes,
        *,
        response_format: str = "vtt",
        temperature: float = 0.0,
        language: str = "auto",
    ) -> str:
        """Capture the submitted WAV and return the canned response."""
        self.audio.append(audio)
        return super().transcribe(
            audio,
            response_format=response_format,
            temperature=temperature,
            language=language,
        )


class ChunkVTTClient(NoDetectionClient):
    """Stub transcriber that returns the same chunk-relative VTT per call."""

    def __init__(self, *, calls: int | None = None) -> None:
        """Count calls; raise TranscriptionError after ``calls`` successful ones."""
        self.calls = 0
        self.max_calls = calls

    def transcribe(
        self,
        audio: bytes,  # noqa: ARG002
        *,
        response_format: str = "vtt",  # noqa: ARG002
        temperature: float = 0.0,  # noqa: ARG002
        language: str = "auto",  # noqa: ARG002
    ) -> str:
        """Return CHUNK_VTT, or raise once the call budget is spent."""
        self.calls += 1
        if self.max_calls is not None and self.calls > self.max_calls:
            msg = "server unreachable"
            raise TranscriptionError(msg)
        return CHUNK_VTT


class FailingClient(NoDetectionClient):
    """Stub transcriber that always raises TranscriptionError."""

    def transcribe(
        self,
        audio: bytes,  # noqa: ARG002
        *,
        response_format: str = "vtt",  # noqa: ARG002
        temperature: float = 0.0,  # noqa: ARG002
        language: str = "auto",  # noqa: ARG002
    ) -> str:
        """Raise TranscriptionError on every call."""
        msg = "server unreachable"
        raise TranscriptionError(msg)


class FakeChunkStream:
    """Yield stub chunks and expose the source timeline length."""

    def __init__(
        self,
        chunks: list[tuple[float, bytes]],
        duration_seconds: float | None,
    ) -> None:
        """Store chunk offsets and optional full recording duration."""
        self.chunks = chunks
        self.duration_seconds = duration_seconds

    def __iter__(self) -> Iterator[tuple[float, bytes]]:
        """Iterate over the configured chunk requests."""
        return iter(self.chunks)


class FixedResponseClient(NoDetectionClient):
    """Return a response body unchanged for every request."""

    def __init__(self, response: str) -> None:
        """Store the response and initialize the call counter."""
        self.response = response
        self.calls = 0

    def transcribe(
        self,
        audio: bytes,  # noqa: ARG002
        *,
        response_format: str = "vtt",  # noqa: ARG002
        temperature: float = 0.0,  # noqa: ARG002
        language: str = "auto",  # noqa: ARG002
    ) -> str:
        """Return the configured response and count the request."""
        self.calls += 1
        return self.response


@pytest.fixture()
def _short_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide one in-memory audio chunk to core orchestration tests."""
    monkeypatch.setattr(
        "whisper_transcribe.core.iter_wav_chunks",
        lambda _p: FakeChunkStream([(0.0, b"\x00" * 46)], 1.0),
    )


def test_find_mp3s_returns_sorted_list(tmp_path: Path) -> None:
    """find_mp3s returns lowercase .mp3 files in sorted order."""
    (tmp_path / "b.mp3").touch()
    (tmp_path / "a.mp3").touch()
    (tmp_path / "other.txt").touch()
    result = find_mp3s(tmp_path)
    assert [p.name for p in result] == ["a.mp3", "b.mp3"]


def test_find_mp3s_matches_uppercase_extension(tmp_path: Path) -> None:
    """find_mp3s includes files with .MP3 extension."""
    (tmp_path / "UPPER.MP3").touch()
    (tmp_path / "lower.mp3").touch()
    result = find_mp3s(tmp_path)
    assert len(result) == 2


def test_find_mp3s_recurses_when_requested(tmp_path: Path) -> None:
    """find_mp3s descends into subdirectories when recursive=True."""
    subdir = tmp_path / "sub"
    subdir.mkdir()
    (subdir / "nested.mp3").touch()
    assert find_mp3s(tmp_path, recursive=False) == []
    assert len(find_mp3s(tmp_path, recursive=True)) == 1


def test_transcript_path_uses_correct_extension(tmp_path: Path) -> None:
    """transcript_path returns a path with the right extension for each format."""
    mp3 = tmp_path / "recording.mp3"
    assert transcript_path(mp3, "vtt").suffix == ".vtt"
    assert transcript_path(mp3, "srt").suffix == ".srt"
    assert transcript_path(mp3, "text").suffix == ".txt"
    assert transcript_path(mp3, "json").suffix == ".json"


def test_transcribe_file_writes_only_the_transcript(
    _short_file: None,
    tmp_path: Path,
) -> None:
    """transcribe_file writes the transcript and no other files."""
    mp3 = tmp_path / "audio.mp3"
    mp3.touch()
    result = transcribe_file(mp3, FakeClient(), TranscribeOptions())
    files_written = list(tmp_path.iterdir())
    assert result.status == "written"
    assert result.output.suffix == ".vtt"
    assert result.output.read_text() == CANNED_VTT
    assert result.output.read_bytes() == CANNED_VTT.encode("utf-8")
    assert len(files_written) == 2  # mp3 + vtt only


def test_transcribe_file_keeps_short_mp3_in_one_verbatim_response(
    tmp_path: Path,
) -> None:
    """A real short MP3 is sent once and its response is kept verbatim."""
    mp3 = tmp_path / "short.mp3"
    write_mp3(mp3, [(274.0, False), (2.0, True), (4.0, False)])
    client = FakeClient()

    result = transcribe_file(mp3, client, TranscribeOptions())

    assert result.status == "written"
    assert client.calls == 1
    assert result.output.read_text() == CANNED_VTT


def test_transcribe_file_keeps_audio_with_non_utf8_metadata(
    tmp_path: Path,
) -> None:
    """A real MP3 with invalid UTF-8 metadata still sends all its audio."""
    mp3 = tmp_path / "invalid-metadata.mp3"
    write_mp3(mp3, [(2.0, False)], include_metadata=False)
    payload = b"\x03bad-utf8-\xff"
    frame = b"TIT2" + struct.pack(">I", len(payload)) + b"\x00\x00" + payload
    tag_size = len(frame)
    id3_header = b"ID3\x03\x00\x00" + bytes(
        (
            (tag_size >> 21) & 0x7F,
            (tag_size >> 14) & 0x7F,
            (tag_size >> 7) & 0x7F,
            tag_size & 0x7F,
        ),
    )
    mp3.write_bytes(id3_header + frame + mp3.read_bytes())

    client = CapturingClient()

    result = transcribe_file(mp3, client, TranscribeOptions())

    assert result.status == "written"
    assert client.calls == 1
    assert _submitted_audio_seconds(client) == pytest.approx(2.0, abs=0.08)


def test_merge_text_omits_empty_chunk_responses() -> None:
    """Empty text chunks do not create blank transcript lines."""
    merged = merge_transcripts(
        ["first chunk", " \n", "last chunk"],
        [0.0, 300.0, 600.0],
        "text",
    )

    assert merged == "first chunk\nlast chunk\n"


def test_merge_cues_shifts_only_full_timing_lines() -> None:
    """SRT and VTT cue times shift, while timestamp-like text stays unchanged."""
    srt = merge_transcripts(
        [
            "1\n00:00:10,000 --> 00:00:11,000\nfirst\n",
            (
                "1\n00:00:10,000 --> 00:00:11,000\n"
                "Keep 00:00:12,000 --> 00:00:13,000 as text.\n"
            ),
        ],
        [0.0, 300.0],
        "srt",
    )
    vtt = merge_transcripts(
        [
            "WEBVTT\n\n00:00:10.000 --> 00:00:11.000\nfirst\n",
            (
                "WEBVTT\n\n"
                "00:00:10.000 --> 00:00:11.000 align:start position:20%\n"
                "Keep 00:00:12.000 --> 00:00:13.000 as text.\n"
            ),
        ],
        [0.0, 300.0],
        "vtt",
    )

    assert "00:05:10,000 --> 00:05:11,000" in srt
    assert "Keep 00:00:12,000 --> 00:00:13,000 as text." in srt
    assert "00:05:10.000 --> 00:05:11.000 align:start position:20%" in vtt
    assert "Keep 00:00:12.000 --> 00:00:13.000 as text." in vtt


def test_merge_cues_shifts_minute_second_timestamps() -> None:
    """Cue times without an hour field shift using an implicit zero hour."""
    srt = merge_transcripts(
        ["1\n05:10,000 --> 05:11,000\nspoken\n"],
        [300.0],
        "srt",
    )
    vtt = merge_transcripts(
        ["WEBVTT\n\n05:10.000 --> 05:11.000\nspoken\n"],
        [300.0],
        "vtt",
    )

    assert "00:10:10,000 --> 00:10:11,000" in srt
    assert "00:10:10.000 --> 00:10:11.000" in vtt


@pytest.mark.parametrize(
    ("response_format", "response"),
    [
        (
            "vtt",
            "WEBVTT\n\n00:00:40.000 --> 00:00:41.000\nspoken\n",
        ),
        ("srt", "1\n00:00:40,000 --> 00:00:41,000\nspoken\n"),
        (
            "verbose_json",
            json.dumps(
                {
                    "text": "spoken",
                    "duration": 300.0,
                    "segments": [{"id": 0, "start": 40.0, "end": 41.0}],
                },
            ),
        ),
    ],
)
def test_transcribe_file_shifts_single_chunk_after_initial_gap(
    response_format: str,
    response: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A lone response starting after a skipped gap gets absolute timestamps."""
    monkeypatch.setattr(
        "whisper_transcribe.core.iter_wav_chunks",
        lambda _p: FakeChunkStream([(300.0, bytes(10 * WINDOW_BYTES))], 600.0),
    )
    mp3 = tmp_path / "initial-gap.mp3"
    mp3.touch()
    client = FixedResponseClient(response)

    result = transcribe_file(
        mp3,
        client,
        TranscribeOptions(response_format=response_format),
    )

    assert result.status == "written"
    assert client.calls == 1
    if response_format == "verbose_json":
        merged = json.loads(result.output.read_text())
        assert merged["segments"][0]["start"] == 340.0
        assert merged["duration"] == 600.0
    else:
        separator = "," if response_format == "srt" else "."
        transcript = result.output.read_text()
        assert f"00:05:40{separator}000 --> 00:05:41{separator}000" in transcript


def test_transcribe_file_preserves_single_verbose_json_with_float32_duration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A float32-rounded duration does not rebuild a single JSON response."""
    full_duration = 123.456
    response_duration = struct.unpack("<f", struct.pack("<f", full_duration))[0]
    assert response_duration != full_duration
    response = json.dumps(
        {"text": "spoken", "duration": response_duration, "segments": []},
        separators=(",", ":"),
    )
    monkeypatch.setattr(
        "whisper_transcribe.core.iter_wav_chunks",
        lambda _p: FakeChunkStream([(0.0, b"\x00" * 46)], full_duration),
    )
    mp3 = tmp_path / "float32-duration.mp3"
    mp3.touch()

    result = transcribe_file(
        mp3,
        FixedResponseClient(response),
        TranscribeOptions(response_format="verbose_json"),
    )

    assert result.output.read_text() == response


def test_transcribe_file_reports_full_duration_across_packet_gaps(
    tmp_path: Path,
) -> None:
    """verbose_json duration includes skipped initial, middle and trailing gaps."""
    mp3 = tmp_path / "gapped-duration.mp3"
    write_mp3(mp3, [(900.0, False)], audio_format=(8_000, "mono"))
    assert corrupt_mp3_packets(mp3, start=0.0, end=340.0) > 0
    assert corrupt_mp3_packets(mp3, start=360.0, end=800.0) > 0
    assert corrupt_mp3_packets(mp3, start=810.0, end=900.0) > 0
    client = FixedResponseClient(
        json.dumps({"text": "spoken", "duration": 10.0, "segments": []}),
    )

    result = transcribe_file(
        mp3,
        client,
        TranscribeOptions(response_format="verbose_json"),
    )

    assert result.status == "written"
    assert client.calls >= 1
    assert json.loads(result.output.read_text())["duration"] == pytest.approx(
        900.0,
        abs=0.3,
    )


def test_transcribe_file_reports_trailing_gap_after_last_sent_chunk(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A skipped trailing gap contributes to a single chunk's JSON duration."""
    monkeypatch.setattr(
        "whisper_transcribe.core.iter_wav_chunks",
        lambda _p: FakeChunkStream([(0.0, b"\x00" * 46)], 600.0),
    )
    mp3 = tmp_path / "trailing-gap.mp3"
    mp3.touch()
    client = FixedResponseClient(
        json.dumps({"text": "spoken", "duration": 20.0, "segments": []}),
    )

    result = transcribe_file(
        mp3,
        client,
        TranscribeOptions(response_format="verbose_json"),
    )

    assert client.calls == 1
    assert json.loads(result.output.read_text())["duration"] == 600.0


def test_merge_cues_omits_empty_chunks_and_keeps_empty_vtt_header() -> None:
    """Empty SRT/VTT chunks add no blank blocks and empty VTT stays valid."""
    srt = merge_transcripts(
        ["", "1\n00:00:10,000 --> 00:00:11,000\nspoken\n"],
        [0.0, 300.0],
        "srt",
    )
    vtt = merge_transcripts(
        ["WEBVTT\n\n", "WEBVTT\n\n00:00:10.000 --> 00:00:11.000\nspoken\n"],
        [0.0, 300.0],
        "vtt",
    )
    empty_vtt = merge_transcripts(["", "WEBVTT\n\n"], [0.0, 300.0], "vtt")
    empty_srt = merge_transcripts(["", ""], [0.0, 300.0], "srt")

    assert srt == "1\n00:05:10,000 --> 00:05:11,000\nspoken\n"
    assert vtt == "WEBVTT\n\n00:05:10.000 --> 00:05:11.000\nspoken\n"
    assert empty_vtt == "WEBVTT\n\n"
    assert empty_srt == ""


def test_merge_vtt_rejects_content_without_header_separator() -> None:
    """Non-header text after WEBVTT requires a blank separator line."""
    with pytest.raises(TranscriptionError, match="header separator"):
        merge_transcripts(
            [
                "WEBVTT\n00:00:10.000 --> 00:00:11.000\nspoken\n",
                "WEBVTT\n\n00:00:10.000 --> 00:00:11.000\nsecond\n",
            ],
            [0.0, 300.0],
            "vtt",
        )


def test_merge_vtt_accepts_header_only_chunk() -> None:
    """A bare WEBVTT header contributes an empty chunk to the merge."""
    merged = merge_transcripts(["WEBVTT"], [300.0], "vtt")

    assert merged == "WEBVTT\n\n"


@pytest.mark.parametrize(
    "response",
    [
        '{"text":"x","segments":[{"start":null}]}',
        '{"text":"x","segments":5}',
        '{"text":"x","segments":["not an object"]}',
        '{"text":"x","segments":[{"words":[{"end":null}]}]}',
    ],
)
def test_merge_json_rejects_unexpected_segment_shapes(response: str) -> None:
    """Malformed JSON segment and timing shapes become transcription errors."""
    with pytest.raises(TranscriptionError):
        merge_transcripts([response], [0.0], "verbose_json")


@pytest.mark.parametrize(
    "kind",
    ["deeply nested", "oversized integer"],
)
def test_merge_json_reports_unreadable_responses_as_transcription_errors(
    kind: str,
) -> None:
    """Deep and oversized JSON values fail as per-file transcription errors."""
    if kind == "deeply nested":
        response = '{"text":"x","segments":' + "[" * 200_000 + "0" + "]" * 200_000 + "}"
    else:
        response = '{"text":"x","duration":' + "9" * 5_000 + "}"
    with pytest.raises(TranscriptionError, match="malformed JSON"):
        merge_transcripts([response], [0.0], "verbose_json")


def test_transcribe_file_rejects_unencodable_merged_text_before_writing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A lone surrogate fails the file without creating a partial transcript."""
    monkeypatch.setattr(
        "whisper_transcribe.core.iter_wav_chunks",
        lambda _p: FakeChunkStream(
            [(0.0, b"\x00" * 46), (300.0, b"\x00" * 46)],
            600.0,
        ),
    )

    class SurrogateClient(NoDetectionClient):
        def __init__(self) -> None:
            self.responses = [json.dumps({"text": "a\ud83d b"}), '{"text":"later"}']

        def transcribe(
            self,
            audio: bytes,  # noqa: ARG002
            *,
            response_format: str = "json",  # noqa: ARG002
            temperature: float = 0.0,  # noqa: ARG002
            language: str = "auto",  # noqa: ARG002
        ) -> str:
            return self.responses.pop(0)

    mp3 = tmp_path / "surrogate.mp3"
    mp3.touch()
    with pytest.raises(TranscriptionError, match="cannot be encoded as UTF-8"):
        transcribe_file(
            mp3,
            SurrogateClient(),
            TranscribeOptions(response_format="json"),
        )
    assert not (tmp_path / "surrogate.json").exists()


@pytest.mark.parametrize("response_format", ["json", "verbose_json"])
@pytest.mark.parametrize(
    "parts",
    [['{"error":"failed"}'], ['{"text":"ok"}', '{"error":"failed"}']],
)
def test_merge_json_requires_text_in_each_response(
    response_format: str,
    parts: list[str],
) -> None:
    """JSON chunk responses without text fail, including a lone response."""
    with pytest.raises(TranscriptionError, match="no text field"):
        merge_transcripts(parts, [0.0] * len(parts), response_format)


def test_transcribe_directory_continues_after_invalid_json_shape(
    _short_file: None,
    tmp_path: Path,
) -> None:
    """A malformed response fails only its file and the batch continues."""
    (tmp_path / "a.mp3").touch()
    (tmp_path / "b.mp3").touch()

    class SequencedClient(NoDetectionClient):
        def __init__(self) -> None:
            self.responses = [
                '{"text":"bad","segments":5}',
                '{"text":"good","segments":[]}',
            ]

        def transcribe(
            self,
            audio: bytes,  # noqa: ARG002
            *,
            response_format: str = "verbose_json",  # noqa: ARG002
            temperature: float = 0.0,  # noqa: ARG002
            language: str = "auto",  # noqa: ARG002
        ) -> str:
            return self.responses.pop(0)

    results = transcribe_directory(
        tmp_path,
        SequencedClient(),
        TranscribeOptions(response_format="verbose_json"),
    )

    assert [result.status for result in results] == ["failed", "written"]
    assert not (tmp_path / "a.json").exists()
    assert json.loads((tmp_path / "b.json").read_text())["text"] == "good"


@pytest.mark.parametrize(
    ("response_format", "response"),
    [
        ("vtt", f"WEBVTT\n\n{'9' * 5_000}:00:00.000 --> 00:00:01.000\nwords\n"),
        ("srt", f"1\n{'9' * 400}:00:00,000 --> 00:00:01,000\nwords\n"),
    ],
)
def test_transcribe_directory_continues_after_an_unexpected_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    response_format: str,
    response: str,
) -> None:
    """A response that no check expects fails its file and logs the traceback."""
    monkeypatch.setattr(
        "whisper_transcribe.core.iter_wav_chunks",
        lambda _p: FakeChunkStream([(300.0, bytes(WINDOW_BYTES))], 600.0),
    )
    (tmp_path / "a.mp3").touch()
    (tmp_path / "b.mp3").touch()
    with structlog.testing.capture_logs() as logs:
        monkeypatch.setattr("whisper_transcribe.core.log", structlog.get_logger())
        results = transcribe_directory(
            tmp_path,
            FixedResponseClient(response),
            TranscribeOptions(response_format=response_format),
        )
    assert [result.status for result in results] == ["failed", "failed"]
    assert all(result.detail.startswith("unexpected ") for result in results)
    failures = [entry for entry in logs if entry["event"] == "transcription_failed"]
    assert [entry["exc_info"] for entry in failures] == [True, True]


def test_transcribe_directory_stops_on_keyboard_interrupt(
    _short_file: None,
    tmp_path: Path,
) -> None:
    """Ctrl-C ends the batch instead of failing one file."""

    class InterruptedClient(NoDetectionClient):
        def transcribe(self, audio: bytes, **_options: object) -> str:  # noqa: ARG002
            raise KeyboardInterrupt

    (tmp_path / "a.mp3").touch()
    with pytest.raises(KeyboardInterrupt):
        transcribe_directory(tmp_path, InterruptedClient(), TranscribeOptions())


def test_merge_json_treats_null_text_as_empty() -> None:
    """A null response text contributes no literal None to merged JSON."""
    single = merge_transcripts(['{"text":null}'], [0.0], "json")
    merged = merge_transcripts(
        ['{"text":null}', '{"text":"spoken"}'],
        [0.0, 300.0],
        "json",
    )

    assert json.loads(single)["text"] == ""
    assert json.loads(merged)["text"] == "spoken"


@pytest.mark.parametrize("response", ['{"text":"","segments":[]}', '{"text":""}'])
def test_merge_json_accepts_empty_text_and_optional_segments(response: str) -> None:
    """Real empty server results pass with empty or missing segments."""
    assert merge_transcripts([response], [0.0], "verbose_json") == response


@pytest.mark.parametrize("second_rate", [48_000, 22_050])
def test_transcribe_file_keeps_audio_across_sample_rate_change(
    second_rate: int,
    tmp_path: Path,
) -> None:
    """A joined MP3 with two sample rates reaches the client in full."""
    result, client = _transcribe_joined_mp3(
        tmp_path,
        first_rate=44_100,
        second_rate=second_rate,
    )

    assert result.status == "written"
    assert client.calls == 1
    assert _submitted_audio_seconds(client) == pytest.approx(4.0, abs=0.12)


def test_transcribe_file_keeps_audio_across_channel_layout_change(
    tmp_path: Path,
) -> None:
    """A joined mono and stereo MP3 reaches the client in full."""
    result, client = _transcribe_joined_mp3(
        tmp_path,
        first_layout="mono",
        second_layout="stereo",
    )

    assert result.status == "written"
    assert client.calls == 1
    assert _submitted_audio_seconds(client) == pytest.approx(4.0, abs=0.12)


def test_merge_verbose_json_shifts_dtw_centiseconds_and_keeps_unset_values() -> None:
    """verbose_json DTW ticks shift in centiseconds but -1 remains unset."""
    response = json.dumps(
        {
            "text": "spoken words",
            "segments": [
                {
                    "id": 0,
                    "start": 0.1,
                    "end": 1.0,
                    "text": "spoken",
                    "words": [
                        {"word": "spoken", "start": 0.1, "end": 0.5, "t_dtw": 123},
                        {"word": "words", "start": 0.5, "end": 1.0, "t_dtw": -1},
                    ],
                },
            ],
        },
    )

    merged = json.loads(
        merge_transcripts([response, response], [0.0, 300.0], "verbose_json"),
    )
    words = merged["segments"][1]["words"]

    assert words[0]["t_dtw"] == 30_123
    assert words[1]["t_dtw"] == -1


def _transcribe_joined_mp3(
    tmp_path: Path,
    *,
    first_rate: int = 44_100,
    second_rate: int = 44_100,
    first_layout: str = "mono",
    second_layout: str = "mono",
) -> tuple[FileResult, CapturingClient]:
    """Join real MP3 segments with different input formats and transcribe."""
    first = tmp_path / "first.mp3"
    second = tmp_path / "second.mp3"
    joined = tmp_path / "joined.mp3"
    write_mp3(
        first,
        [(2.0, False)],
        audio_format=(first_rate, first_layout),
        include_metadata=False,
    )
    write_mp3(
        second,
        [(2.0, False)],
        audio_format=(second_rate, second_layout),
        include_metadata=False,
    )
    first_bytes = first.read_bytes()
    second_bytes = second.read_bytes()
    assert not first_bytes.startswith(b"ID3")
    assert not second_bytes.startswith(b"ID3")
    assert not any(marker in first_bytes[:1024] for marker in (b"Xing", b"Info"))
    assert not any(marker in second_bytes[:1024] for marker in (b"Xing", b"Info"))
    joined.write_bytes(first_bytes + second_bytes)
    client = CapturingClient()
    result = transcribe_file(joined, client, TranscribeOptions())
    return result, client


def _submitted_audio_seconds(client: CapturingClient) -> float:
    """Return the duration encoded in captured 16 kHz mono WAV requests."""
    return sum(
        struct.unpack_from("<I", audio, WAV_HEADER_SIZE - 4)[0]
        / (WHISPER_SAMPLE_RATE * 2)
        for audio in client.audio
    )


def test_transcribe_file_skips_existing_output(
    _short_file: None,
    tmp_path: Path,
) -> None:
    """transcribe_file skips a file whose transcript already exists."""
    mp3 = tmp_path / "audio.mp3"
    mp3.touch()
    vtt = tmp_path / "audio.vtt"
    vtt.write_text("existing")
    result = transcribe_file(mp3, FakeClient(), TranscribeOptions())
    assert result.status == "skipped"
    assert vtt.read_text() == "existing"


def test_transcribe_file_overwrites_when_flag_set(
    _short_file: None,
    tmp_path: Path,
) -> None:
    """transcribe_file replaces an existing transcript when overwrite=True."""
    mp3 = tmp_path / "audio.mp3"
    mp3.touch()
    vtt = tmp_path / "audio.vtt"
    vtt.write_text("old")
    result = transcribe_file(mp3, FakeClient(), TranscribeOptions(overwrite=True))
    assert result.status == "written"
    assert vtt.read_text() == CANNED_VTT


@pytest.mark.parametrize("error", [OSError(28, "No space left"), KeyboardInterrupt()])
def test_old_transcript_survives_a_failed_write(
    monkeypatch: pytest.MonkeyPatch,
    _short_file: None,
    tmp_path: Path,
    error: BaseException,
) -> None:
    """A write that does not finish leaves the folder as it was."""
    vtt = tmp_path / "audio.vtt"
    vtt.write_text("old")
    real_open = Path.open

    def open_full_disk(path: Path, mode: str, buffering: int = -1) -> IO[Any]:
        file = real_open(path, mode, buffering)
        if path.suffix == ".tmp":
            file.write(b"WEB")
            file.close()
            raise error
        return file

    monkeypatch.setattr(Path, "open", open_full_disk)
    expected = KeyboardInterrupt if isinstance(error, KeyboardInterrupt) else OSError
    options = TranscribeOptions(overwrite=True)
    with pytest.raises((expected, TranscriptionError)) as raised:
        transcribe_file(tmp_path / "audio.mp3", FakeClient(), options)
    if isinstance(error, OSError):
        assert str(raised.value) == f"cannot write {vtt}: No space left"
    assert list(tmp_path.iterdir()) == [vtt]
    assert vtt.read_bytes() == b"old"


def test_overwrite_keeps_file_mode_and_symlink(
    _short_file: None,
    tmp_path: Path,
) -> None:
    """Replacing a transcript changes only its content."""
    target = tmp_path / "elsewhere" / "target.vtt"
    target.parent.mkdir()
    target.write_text("old")
    target.chmod(0o640)
    link = tmp_path / "audio.vtt"
    link.symlink_to(target)
    options = TranscribeOptions(overwrite=True)
    transcribe_file(tmp_path / "audio.mp3", FakeClient(), options)
    assert link.is_symlink()
    assert target.read_text() == CANNED_VTT
    assert target.stat().st_mode & 0o777 == 0o640
    assert list(target.parent.iterdir()) == [target]


def test_text_is_written_next_to_the_target_with_its_mode(
    monkeypatch: pytest.MonkeyPatch,
    _short_file: None,
    tmp_path: Path,
) -> None:
    """A private transcript is never readable by others, also behind a symlink."""
    target = tmp_path / "elsewhere" / "target.vtt"
    target.parent.mkdir()
    target.write_text("old")
    target.chmod(0o600)
    (tmp_path / "audio.vtt").symlink_to(target)
    writes: list[tuple[Path, int]] = []
    real_open = Path.open

    class RecordingFile(io.FileIO):
        def write(self, data: Any) -> int:  # noqa: ANN401
            mode = os.fstat(self.fileno()).st_mode & 0o777
            writes.append((Path(str(self.name)).parent, mode))
            return super().write(data)

    def open_recorded(
        path: Path, mode: str, buffering: int = -1
    ) -> IO[Any] | io.FileIO:
        if path.suffix == ".tmp":
            return RecordingFile(path, mode)
        return real_open(path, mode, buffering)

    monkeypatch.setattr(Path, "open", open_recorded)
    options = TranscribeOptions(overwrite=True)
    transcribe_file(tmp_path / "audio.mp3", FakeClient(), options)
    assert writes == [(target.parent, 0o600)]


def test_new_transcript_gets_the_default_file_mode(
    _short_file: None,
    tmp_path: Path,
) -> None:
    """A new transcript has the same permissions as any new file."""
    transcribe_file(tmp_path / "audio.mp3", FakeClient(), TranscribeOptions())
    normal = tmp_path / "normal"
    normal.touch()
    assert (tmp_path / "audio.vtt").stat().st_mode == normal.stat().st_mode


@pytest.mark.parametrize("protected", ["audio.vtt", "."])
def test_write_protected_output_is_reported_and_kept(
    _short_file: None,
    tmp_path: Path,
    protected: str,
) -> None:
    """A read-only transcript or folder fails the file with a clear message."""
    vtt = tmp_path / "audio.vtt"
    vtt.write_text("old")
    path = tmp_path / protected
    mode = path.stat().st_mode
    path.chmod(mode & ~0o222)
    options = TranscribeOptions(overwrite=True)
    try:
        with pytest.raises(
            TranscriptionError, match=r"cannot write .*audio\.vtt: Perm"
        ):
            transcribe_file(tmp_path / "audio.mp3", FakeClient(), options)
    finally:
        path.chmod(mode)
    assert list(tmp_path.iterdir()) == [vtt]
    assert vtt.read_text() == "old"


def test_transcribe_file_merges_chunks_with_shifted_timestamps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Chunk responses are merged with timestamps shifted by chunk start."""
    monkeypatch.setattr(
        "whisper_transcribe.core.iter_wav_chunks",
        lambda _p: FakeChunkStream(
            [(0.0, bytes(10 * WINDOW_BYTES)), (300.0, bytes(10 * WINDOW_BYTES))],
            600.0,
        ),
    )
    mp3 = tmp_path / "long.mp3"
    mp3.touch()
    client = ChunkVTTClient()
    result = transcribe_file(mp3, client, TranscribeOptions())
    assert client.calls == 2
    assert result.status == "written"
    assert result.output.read_text() == (
        "WEBVTT\n\n"
        "00:00:10.000 --> 00:00:11.000\nchunk text.\n\n"
        "00:05:10.000 --> 00:05:11.000\nchunk text.\n"
    )


WINDOW_BYTES = 30 * WHISPER_SAMPLE_RATE * 2


def _transcribe_with_language(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    client: LanguageClient,
    chunk_windows: list[int],
    language: str = "auto",
) -> None:
    """Transcribe stub chunks that each hold a number of detection windows."""
    chunks = [
        (index * 300.0, bytes(WAV_HEADER_SIZE + windows * WINDOW_BYTES))
        for index, windows in enumerate(chunk_windows)
    ]
    monkeypatch.setattr(
        "whisper_transcribe.core.iter_wav_chunks",
        lambda _p: FakeChunkStream(chunks, 600.0),
    )
    mp3 = tmp_path / "speech.mp3"
    mp3.touch()
    transcribe_file(mp3, client, TranscribeOptions(language=language))


def test_transcribe_file_sends_the_language_detected_in_each_chunk(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A recording that changes language is transcribed in each language."""
    client = LanguageClient([DetectedLanguage("fi", 0.99), DetectedLanguage("de", 1.0)])
    _transcribe_with_language(monkeypatch, tmp_path, client, [3, 3])
    assert client.languages == ["fi", "de"]


def test_language_detection_looks_past_a_non_speech_opening(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Music labelled English with low probability does not set the language."""
    client = LanguageClient(
        [DetectedLanguage("en", 0.91), None, DetectedLanguage("fi", 0.99)],
    )
    _transcribe_with_language(monkeypatch, tmp_path, client, [3])
    assert client.languages == ["fi"]


def test_chunk_without_a_certain_language_keeps_the_previous_one(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The server guesses only until a language has been recognized."""
    unsure = DetectedLanguage("en", 0.5)
    client = LanguageClient([unsure, DetectedLanguage("fi", 0.99), unsure])
    _transcribe_with_language(monkeypatch, tmp_path, client, [1, 1, 1])
    assert client.languages == ["auto", "fi", "fi"]


def test_explicit_language_is_sent_without_detection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A chosen language applies to every chunk with no detection requests."""
    client = LanguageClient([])
    _transcribe_with_language(monkeypatch, tmp_path, client, [1, 1], language="fi")
    assert client.languages == ["fi", "fi"]


def test_transcription_continues_when_language_detection_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A server that cannot detect languages still transcribes the audio."""

    class DetectionFailsClient(LanguageClient):
        def detect_language(self, audio: bytes) -> DetectedLanguage | None:  # noqa: ARG002
            msg = "detection unavailable"
            raise TranscriptionError(msg)

    client = DetectionFailsClient([])
    with structlog.testing.capture_logs() as logs:
        monkeypatch.setattr("whisper_transcribe.core.log", structlog.get_logger())
        _transcribe_with_language(monkeypatch, tmp_path, client, [1])
    assert client.languages == ["auto"]
    assert [log["event"] for log in logs if log["log_level"] == "warning"] == [
        "language_detection_failed",
    ]


def test_transcribe_file_failure_mid_chunks_leaves_no_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A chunk failure fails the file and writes no partial transcript."""
    monkeypatch.setattr(
        "whisper_transcribe.core.iter_wav_chunks",
        lambda _p: FakeChunkStream(
            [(0.0, b"\x00" * 46), (300.0, b"\x00" * 46)],
            600.0,
        ),
    )
    mp3 = tmp_path / "long.mp3"
    mp3.touch()
    client = ChunkVTTClient(calls=1)
    with pytest.raises(TranscriptionError):
        transcribe_file(mp3, client, TranscribeOptions())
    assert not (tmp_path / "long.vtt").exists()


def test_transcribe_file_closes_decoder_when_transcription_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A failed request closes the active decoder without waiting for GC."""
    mp3 = tmp_path / "long-failure.mp3"
    assert (
        write_mp3(
            mp3,
            [(MAX_CHUNK_SECONDS + 5.0, False)],
            audio_format=(8_000, "mono"),
        )
        > MAX_CHUNK_SECONDS
    )
    real_open = av.open
    closed: list[bool] = []

    class TrackingContainer:
        def __init__(self, container: av.container.InputContainer) -> None:
            self.container = container

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            self.container.close()
            closed.append(True)

        def __getattr__(self, name: str) -> object:
            return getattr(self.container, name)

    def tracking_open(file: str) -> TrackingContainer:
        return TrackingContainer(real_open(file))

    monkeypatch.setattr(av, "open", tracking_open)
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        with pytest.raises(TranscriptionError):
            transcribe_file(mp3, FailingClient(), TranscribeOptions())
        assert closed == [True]
        assert not mp3.with_suffix(".vtt").exists()
    finally:
        if gc_was_enabled:
            gc.enable()


def test_transcribe_directory_continues_after_failure(
    _short_file: None,
    tmp_path: Path,
) -> None:
    """transcribe_directory marks failures and processes remaining files."""
    (tmp_path / "a.mp3").touch()
    (tmp_path / "b.mp3").touch()
    results = transcribe_directory(tmp_path, FailingClient(), TranscribeOptions())
    assert [(r.status, r.detail) for r in results] == [
        ("failed", "server unreachable"),
        ("failed", "server unreachable"),
    ]


def test_transcribe_directory_logs_batch_events(
    monkeypatch: pytest.MonkeyPatch,
    _short_file: None,
    tmp_path: Path,
) -> None:
    """transcribe_directory emits batch_started and file_processed log events."""
    mp3 = tmp_path / "audio.mp3"
    mp3.touch()
    with structlog.testing.capture_logs() as logs:
        monkeypatch.setattr("whisper_transcribe.core.log", structlog.get_logger())
        transcribe_directory(tmp_path, FakeClient(), TranscribeOptions())
    events = [entry["event"] for entry in logs]
    assert "batch_started" in events
    processed = [e for e in logs if e["event"] == "file_processed"]
    assert len(processed) == 1
    assert "elapsed_seconds" in processed[0]


def test_merge_transcripts_single_part_is_verbatim() -> None:
    """A single chunk response is returned unchanged."""
    assert merge_transcripts([CANNED_VTT], [0.0], "vtt") == CANNED_VTT


def test_merge_transcripts_srt_shifts_and_renumbers() -> None:
    """SRT cues across chunks get shifted and numbered in order."""
    first = (
        "1\n00:00:10,000 --> 00:00:11,000\nfirst\n\n"
        "2\n00:00:12,000 --> 00:00:13,000\nsecond\n"
    )
    second = (
        "1\n00:00:10,000 --> 00:00:11,000\nthird\n\n"
        "2\n00:00:12,000 --> 00:00:13,000\nfourth\n"
    )
    merged = merge_transcripts([first, second], [0.0, 60.0], "srt")
    assert merged == (
        "1\n00:00:10,000 --> 00:00:11,000\nfirst\n\n"
        "2\n00:00:12,000 --> 00:00:13,000\nsecond\n\n"
        "3\n00:01:10,000 --> 00:01:11,000\nthird\n\n"
        "4\n00:01:12,000 --> 00:01:13,000\nfourth\n"
    )


def test_transcribe_file_ends_cues_with_the_recording_when_it_is_padded(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Silence added to a very short last chunk is not part of the recording."""
    chunks = [
        (0.0, bytes(WAV_HEADER_SIZE + 10 * WINDOW_BYTES)),
        (300.0, bytes(WAV_HEADER_SIZE + MIN_CHUNK_SAMPLES * 2)),
    ]
    monkeypatch.setattr(
        "whisper_transcribe.core.iter_wav_chunks",
        lambda _p: FakeChunkStream(chunks, 300.02),
    )
    client = FixedResponseClient(_speech([("words", 0.0, 0.1)], "vtt"))
    result = transcribe_file(tmp_path / "a.mp3", client, TranscribeOptions())
    assert result.output.read_text() == _speech(
        [("words", 0.0, 0.1), ("words", 300.0, 300.02)],
        "vtt",
    )


def test_transcribe_file_ends_cues_before_a_trailing_gap(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The last audio sent limits its cues, not the later end of the recording."""
    audio = bytes(WAV_HEADER_SIZE + WINDOW_BYTES)
    monkeypatch.setattr(
        "whisper_transcribe.core.iter_wav_chunks",
        lambda _p: FakeChunkStream([(300.0, audio)], 900.0),
    )
    client = FixedResponseClient(_speech([("words", 28.0, 58.0)], "vtt"))
    result = transcribe_file(tmp_path / "a.mp3", client, TranscribeOptions())
    assert result.output.read_text() == _speech([("words", 328.0, 330.0)], "vtt")


def test_transcribe_file_reports_the_unpadded_duration(tmp_path: Path) -> None:
    """A recording under 100 ms keeps its own length in verbose_json."""
    mp3 = tmp_path / "a.mp3"
    duration = write_mp3(mp3, [(0.02, False)])
    client = FixedResponseClient(
        json.dumps(
            {"text": "a", "duration": 0.1, "segments": [{"start": 0.0, "end": 0.1}]},
        ),
    )
    options = TranscribeOptions(response_format="verbose_json")
    merged = json.loads(transcribe_file(mp3, client, options).output.read_text())
    assert merged["duration"] == pytest.approx(duration, abs=0.001)
    assert merged["segments"] == [{"start": 0.0, "end": merged["duration"]}]


LATE_SPEECH = [
    ("last words", 298.0, 329.0),
    ("late words", 331.0, 332.0),
    ("later words", 332.0, 333.0),
]
FITTED_SPEECH = [
    ("last words", 298.0, 299.13),
    ("late words", 299.13, 299.63),
    ("later words", 299.63, 300.13),
    ("next words", 300.13, 300.5),
]


def _clock(seconds: float, separator: str) -> str:
    minutes, rest = divmod(seconds, 60)
    return f"00:{int(minutes):02d}:{rest:06.3f}".replace(".", separator)


def _speech(cues: list[tuple[str, float, float]], response_format: str) -> str:
    """Render cues as the server does."""
    if response_format == "verbose_json":
        segments = [
            {
                "text": text,
                "start": start,
                "end": end,
                "words": [{"word": text, "start": start, "end": end}],
            }
            for text, start, end in cues
        ]
        return json.dumps({"text": " ".join(c[0] for c in cues), "segments": segments})
    separator = "," if response_format == "srt" else "."
    blocks = [
        (f"{number}\n" if response_format == "srt" else "")
        + f"{_clock(start, separator)} --> {_clock(end, separator)}\n{text}\n"
        for number, (text, start, end) in enumerate(cues, 1)
    ]
    header = "WEBVTT\n\n" if response_format == "vtt" else ""
    return header + "\n".join(blocks)


@pytest.mark.parametrize("response_format", ["vtt", "srt"])
def test_merged_cues_keep_all_words_within_their_chunk(response_format: str) -> None:
    """Cues beyond a chunk's audio are shown in order just before its end."""
    merged = merge_transcripts(
        [
            _speech(LATE_SPEECH, response_format),
            _speech([("next words", 0.0, 31.0)], response_format),
        ],
        [0.0, 300.13],
        response_format,
        ends=[300.13, 300.5],
    )
    assert merged == _speech(FITTED_SPEECH, response_format)


def test_merged_segments_keep_all_words_within_their_chunk() -> None:
    """verbose_json segments get the cue times, and words stay inside them."""
    merged = json.loads(
        merge_transcripts(
            [
                _speech(LATE_SPEECH, "verbose_json"),
                _speech([("next words", 0.0, 31.0)], "verbose_json"),
            ],
            [0.0, 300.13],
            "verbose_json",
            ends=[300.13, 300.5],
        ),
    )
    segments = merged["segments"]
    assert [s["text"] for s in segments] == [cue[0] for cue in FITTED_SPEECH]
    assert [(s["start"], s["end"]) for s in segments] == [
        pytest.approx(cue[1:]) for cue in FITTED_SPEECH
    ]
    for segment in segments:
        (word,) = segment["words"]
        assert segment["start"] <= word["start"] <= word["end"] <= segment["end"]


def test_merged_cue_within_a_millisecond_of_the_chunk_end_stays_visible() -> None:
    """A cue has a duration after its times are rounded for the output."""
    merged = merge_transcripts(
        [_speech([("words", 10.0, 11.0)], "vtt"), _speech([], "vtt")],
        [0.0, 10.0003],
        "vtt",
    )
    assert merged == _speech([("words", 9.5, 10.0)], "vtt")


@pytest.mark.parametrize("response_format", ["vtt", "srt", "verbose_json"])
@pytest.mark.parametrize(
    ("seconds", "cues", "expected"),
    [
        pytest.param(
            300.0,
            [(290.0, 298.98), (298.98, 300.0), (301.0, 302.0)],
            [(290.0, 298.98), (298.98, 299.5), (299.5, 300.0)],
            id="earlier cue has enough time",
        ),
        pytest.param(
            300.0,
            [(290.0, 299.25), (299.25, 299.75), (299.75, 300.0), (301.0, 302.0)],
            [(290.0, 298.5), (298.5, 299.0), (299.0, 299.5), (299.5, 300.0)],
            id="earlier cues start earlier",
        ),
        pytest.param(
            0.9,
            [(0.1, 0.8), (1.0, 2.0), (2.0, 3.0)],
            [(0.0, 0.3), (0.3, 0.6), (0.6, 0.9)],
            id="chunk shorter than a second",
        ),
        pytest.param(
            300.0,
            [(299.7, 299.8), (299.8, 330.0)],
            [(299.7, 299.8), (299.8, 300.0)],
            id="no late cue",
        ),
    ],
)
def test_every_cue_stays_visible_next_to_late_cues(
    response_format: str,
    seconds: float,
    cues: list[tuple[float, float]],
    expected: list[tuple[float, float]],
) -> None:
    """Late cues and the cues before them share the end of the chunk."""
    offset = 600.0
    merged = merge_transcripts(
        [
            _speech(
                [(f"words {i}", *times) for i, times in enumerate(cues)],
                response_format,
            ),
        ],
        [offset],
        response_format,
        ends=[offset + seconds],
    )
    spoken = [
        (f"words {i}", start + offset, end + offset)
        for i, (start, end) in enumerate(expected)
    ]
    if response_format != "verbose_json":
        assert merged == _speech(spoken, response_format)
        return
    assert [
        (s["text"], pytest.approx(s["start"]), pytest.approx(s["end"]))
        for s in json.loads(merged)["segments"]
    ] == spoken


def test_merged_cue_keeps_its_settings_when_its_end_is_capped() -> None:
    """Only the two times on a cue timing line change."""
    settings = "align:start position:00:00:01.000"
    response = f"WEBVTT\n\n00:01.000 --> 00:09.000 {settings}\nwords\n"
    merged = merge_transcripts([response, response], [0.0, 5.0], "vtt", ends=[3.0, 9.0])
    assert merged == (
        f"WEBVTT\n\n00:00:01.000 --> 00:00:03.000 {settings}\nwords\n\n"
        f"00:00:06.000 --> 00:00:09.000 {settings}\nwords\n"
    )


@pytest.mark.parametrize(
    ("segment", "words", "expected"),
    [
        pytest.param(
            (301.0, 302.0),
            [(301.0, 301.4), (301.4, 302.0)],
            [(299.5, 299.9), (299.9, 300.0)],
            id="segment moved earlier",
        ),
        pytest.param(
            (298.0, 328.0),
            [(298.5, 299.9), (299.9, 303.0), (303.0, 304.0)],
            [(298.5, 299.9), (299.9, 300.0), (300.0, 300.0)],
            id="segment end capped",
        ),
        pytest.param(
            (10.0, 12.0),
            [(10.0, 9.5), (10.0, 11.0), (12.0, 12.0)],
            [(10.0, 10.0), (10.0, 11.0), (12.0, 12.0)],
            id="word ends before it starts",
        ),
        pytest.param(
            (10.0, 12.0),
            [(9.0, 11.0), (11.0, 13.0), (13.0, 14.0)],
            [(10.0, 11.0), (11.0, 12.0), (12.0, 12.0)],
            id="words outside an unchanged segment",
        ),
        pytest.param(
            (None, None),
            [(298.0, 299.0), (301.0, 302.0)],
            [(298.0, 299.0), (300.0, 300.0)],
            id="segment without times",
        ),
    ],
)
def test_merged_words_stay_in_order_inside_their_segment(
    segment: tuple[float | None, float | None],
    words: list[tuple[float, float]],
    expected: list[tuple[float, float]],
) -> None:
    """Words move with their segment, and only wrong word times change."""
    times = {
        key: value
        for key, value in zip(("start", "end"), segment, strict=True)
        if value is not None
    }
    spoken = [{"word": "w", "start": a, "end": b, "t_dtw": 30_500} for a, b in words]
    response = json.dumps({"text": "w", "segments": [{**times, "words": spoken}]})
    merged = json.loads(
        merge_transcripts([response], [600.0], "verbose_json", ends=[900.0]),
    )
    (shifted,) = merged["segments"]
    assert shifted.keys() == {*times, "words"}
    assert [(w["start"] - 600, w["end"] - 600) for w in shifted["words"]] == [
        pytest.approx(pair) for pair in expected
    ]
    assert {w["t_dtw"] for w in shifted["words"]} == {90_000}


def test_merged_dtw_times_stay_inside_their_chunk() -> None:
    """A segment start beyond any real time does not break its words."""
    words = [{"word": "w", "start": 3.0, "t_dtw": 0}]
    segment = {"start": 1e308, "end": 3.0, "words": words}
    response = json.dumps({"text": "w", "segments": [segment]})
    merged = json.loads(
        merge_transcripts([response], [300.0], "verbose_json", ends=[600.0]),
    )
    (word,) = merged["segments"][0]["words"]
    assert 30_000 <= word["t_dtw"] <= 60_000


def test_merged_dtw_times_move_with_their_segment() -> None:
    """A late segment keeps the distance between its start and its DTW times."""
    words = [{"word": "w", "start": 301.0, "end": 301.4, "t_dtw": 30_120}]
    segment = {"start": 301.0, "end": 302.0, "words": words}
    response = json.dumps({"text": "w", "segments": [segment]})
    merged = json.loads(
        merge_transcripts([response], [300.0], "verbose_json", ends=[600.0]),
    )
    assert merged["segments"][0]["start"] == 599.5
    assert merged["segments"][0]["words"][0]["t_dtw"] == 59_970


def test_merged_words_without_times_stay_without_times() -> None:
    """A word gets no time that the server did not send."""
    words = [{"word": "a"}, {"word": "b", "start": 1.0}, {"word": "c", "end": 2.0}]
    response = json.dumps(
        {"text": "a b c", "segments": [{"start": 0.0, "end": 2.0, "words": words}]},
    )
    merged = json.loads(merge_transcripts([response], [300.0], "verbose_json"))
    assert merged["segments"][0]["words"] == [
        {"word": "a"},
        {"word": "b", "start": 301.0},
        {"word": "c", "end": 302.0},
    ]


def test_transcribe_file_ends_cues_with_the_audio_of_each_chunk(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Cues do not run into a skipped gap or past the end of the recording."""
    audio = bytes(WAV_HEADER_SIZE + WINDOW_BYTES)
    monkeypatch.setattr(
        "whisper_transcribe.core.iter_wav_chunks",
        lambda _p: FakeChunkStream([(0.0, audio), (600.0, audio)], 630.0),
    )
    client = FixedResponseClient(_speech([("words", 28.0, 58.0)], "vtt"))
    result = transcribe_file(tmp_path / "a.mp3", client, TranscribeOptions())
    assert result.output.read_text() == _speech(
        [("words", 28.0, 30.0), ("words", 628.0, 630.0)],
        "vtt",
    )


def test_merge_transcripts_text_joins_lines() -> None:
    """Text chunks are joined with newlines."""
    merged = merge_transcripts(["first", "second"], [0.0, 300.0], "text")
    assert merged == "first\nsecond\n"


def test_merge_transcripts_json_joins_text_without_segments() -> None:
    """Plain whisper.cpp JSON responses retain text from every chunk."""
    first = '{"text": "first chunk"}'
    second = '{"text": "second chunk"}'
    merged = json.loads(merge_transcripts([first, second], [0.0, 300.0], "json"))
    assert merged == {"text": "first chunk second chunk"}


def test_merge_transcripts_verbose_json_uses_latest_absolute_chunk_end() -> None:
    """verbose_json duration follows absolute chunk ends, including gaps."""
    first = json.dumps(
        {
            "task": "transcribe",
            "language": "en",
            "duration": 2.0,
            "text": "first",
            "segments": [
                {
                    "id": 0,
                    "start": 0.1,
                    "end": 1.2,
                    "text": "first",
                    "words": [{"word": "first", "start": 0.2, "end": 0.8}],
                },
            ],
        },
    )
    second = json.dumps(
        {
            "task": "transcribe",
            "language": "en",
            "duration": 3.0,
            "text": "second",
            "segments": [
                {
                    "id": 0,
                    "start": 0.3,
                    "end": 1.4,
                    "text": "second",
                    "words": [{"word": "second", "start": 0.4, "end": 1.0}],
                },
            ],
        },
    )
    merged = json.loads(
        merge_transcripts([first, second], [0.0, 300.0], "verbose_json"),
    )
    assert merged["text"] == "first second"
    assert merged["duration"] == 303.0
    assert [segment["id"] for segment in merged["segments"]] == [0, 1]
    assert merged["segments"][1]["start"] == 300.3
    assert merged["segments"][1]["end"] == 301.4
    assert merged["segments"][1]["words"] == [
        {"word": "second", "start": 300.4, "end": 301.0},
    ]


def test_merge_verbose_json_uses_language_fields_from_first_chunk_with_text() -> None:
    """All language fields come from the first chunk that contains speech."""
    empty = json.dumps(
        {
            "text": "",
            "language": "en",
            "detected_language": "English",
            "detected_language_probability": 0.31,
            "language_probabilities": {"en": 0.31},
        },
    )
    spoken = json.dumps(
        {
            "text": "Hei.",
            "language": "fi",
            "detected_language": "Finnish",
            "detected_language_probability": 0.98,
            "language_probabilities": {"fi": 0.98},
        },
    )

    merged = json.loads(
        merge_transcripts([empty, spoken], [0.0, 300.0], "verbose_json"),
    )

    assert merged["text"] == "Hei."
    assert merged["language"] == "fi"
    assert merged["detected_language"] == "Finnish"
    assert merged["detected_language_probability"] == 0.98
    assert merged["language_probabilities"] == {"fi": 0.98}


def test_merge_verbose_json_falls_back_to_first_language_fields_if_all_empty() -> None:
    """Language fields fall back to the first chunk when no chunk has text."""
    first = json.dumps(
        {
            "text": "",
            "language": "en",
            "detected_language": "English",
            "detected_language_probability": 0.31,
            "language_probabilities": {"en": 0.31},
        },
    )
    second = json.dumps(
        {
            "text": "  ",
            "language": "fi",
            "detected_language": "Finnish",
            "detected_language_probability": 0.98,
            "language_probabilities": {"fi": 0.98},
        },
    )

    merged = json.loads(
        merge_transcripts([first, second], [0.0, 300.0], "verbose_json"),
    )

    assert merged["language"] == "en"
    assert merged["detected_language"] == "English"
    assert merged["detected_language_probability"] == 0.31
    assert merged["language_probabilities"] == {"en": 0.31}


def test_transcribe_directory_fails_when_no_mp3_packet_decodes(
    tmp_path: Path,
) -> None:
    """A damaged MP3 fails without posting audio or writing a transcript."""
    mp3 = tmp_path / "undecodable.mp3"
    write_mp3(mp3, [(5.0, False)])
    assert corrupt_mp3_packets(mp3) > 0
    client = FakeClient()

    results = transcribe_directory(tmp_path, client, TranscribeOptions())

    assert results[0].status == "failed"
    assert "no decodable audio" in results[0].detail
    assert client.calls == 0
    assert not mp3.with_suffix(".vtt").exists()


def test_transcribe_directory_records_malformed_json_response(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A malformed chunk response marks its file failed and keeps the batch running."""
    monkeypatch.setattr(
        "whisper_transcribe.core.iter_wav_chunks",
        lambda _p: FakeChunkStream(
            [(0.0, b"\x00" * 46), (300.0, b"\x00" * 46)],
            600.0,
        ),
    )

    class MalformedJSONClient(NoDetectionClient):
        def __init__(self) -> None:
            self.calls = 0

        def transcribe(
            self,
            audio: bytes,  # noqa: ARG002
            *,
            response_format: str = "json",  # noqa: ARG002
            temperature: float = 0.0,  # noqa: ARG002
            language: str = "auto",  # noqa: ARG002
        ) -> str:
            self.calls += 1
            return '{"text":"first"}' if self.calls == 1 else "not json"

    (tmp_path / "a.mp3").touch()
    client = MalformedJSONClient()
    results = transcribe_directory(
        tmp_path,
        client,
        TranscribeOptions(response_format="json"),
    )

    assert client.calls == 2
    assert results[0].status == "failed"
    assert "malformed JSON" in results[0].detail
    assert not (tmp_path / "a.json").exists()


def test_transcribe_directory_records_conversion_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An audio conversion failure is recorded as a failed result."""

    def _boom(_path: Path) -> object:
        msg = "cannot decode"
        raise AudioConversionError(msg)

    monkeypatch.setattr("whisper_transcribe.core.iter_wav_chunks", _boom)
    (tmp_path / "a.mp3").touch()
    results = transcribe_directory(tmp_path, FakeClient(), TranscribeOptions())
    assert results[0].status == "failed"
