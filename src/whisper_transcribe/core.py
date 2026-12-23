"""Batch transcription orchestration: find mp3s, chunk, transcribe, merge, write."""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

import structlog

from whisper_transcribe.audio import (
    AudioConversionError,
    iter_wav_chunks,
)
from whisper_transcribe.client import TranscriptionError

if TYPE_CHECKING:
    from pathlib import Path

log = structlog.get_logger()

# Cue timestamps in vtt/srt: optional hours, minutes, seconds, ms.
_CLOCK_RE = re.compile(r"(?:(\d+):)?(\d+):(\d{2})([.,])(\d{3})")
# Length of "HH:MM:SS.mmm" after splitting; "MM:SS.mmm" has one part less.
_CLOCK_WITH_HOURS_PARTS = 4
_SRT_TIMESTAMP = r"(?:\d+:)?\d{2}:\d{2},\d{3}"
_VTT_TIMESTAMP = r"(?:\d+:)?\d{2}:\d{2}\.\d{3}"
_SRT_TIMING_LINE_RE = re.compile(rf"{_SRT_TIMESTAMP} --> {_SRT_TIMESTAMP}")
_VTT_TIMING_LINE_RE = re.compile(
    rf"{_VTT_TIMESTAMP} --> {_VTT_TIMESTAMP}(?:[ \t]+[A-Za-z]+:[^\s]+)*",
)


class Transcriber(Protocol):
    """Anything that can turn in-memory WAV bytes into a transcript string."""

    def transcribe(
        self,
        audio: bytes,
        *,
        response_format: str = ...,
        temperature: float = ...,
    ) -> str:
        """Return the transcript of ``audio`` in ``response_format``."""
        ...


# Maps a whisper.cpp response_format to the transcript file extension.
EXTENSION_BY_FORMAT: dict[str, str] = {
    "vtt": ".vtt",
    "srt": ".srt",
    "text": ".txt",
    "json": ".json",
    "verbose_json": ".json",
}

SUPPORTED_FORMATS: tuple[str, ...] = tuple(EXTENSION_BY_FORMAT)

FileStatus = Literal["written", "skipped", "failed"]


@dataclass(frozen=True)
class TranscribeOptions:
    """Settings controlling a batch transcription run."""

    response_format: str = "vtt"
    temperature: float = 0.0
    recursive: bool = False
    overwrite: bool = False


@dataclass(frozen=True)
class FileResult:
    """Outcome of transcribing a single mp3 file."""

    source: Path
    output: Path
    status: FileStatus
    detail: str = ""


def find_mp3s(directory: Path, *, recursive: bool = False) -> list[Path]:
    """Return sorted mp3 files in ``directory`` (recursively if requested)."""
    walker = directory.rglob("*") if recursive else directory.glob("*")
    return sorted(
        path for path in walker if path.is_file() and path.suffix.lower() == ".mp3"
    )


def transcript_path(mp3_path: Path, response_format: str) -> Path:
    """Return the transcript output path for ``mp3_path`` and ``response_format``."""
    return mp3_path.with_suffix(EXTENSION_BY_FORMAT[response_format])


def transcribe_file(
    mp3_path: Path,
    client: Transcriber,
    options: TranscribeOptions,
) -> FileResult:
    """Transcribe a single mp3 and write the transcript next to it.

    Long recordings are split into silence-aligned time chunks; each chunk
    is decoded to WAV in memory (never on disk) and posted separately, so
    memory stays bounded regardless of recording length. Chunk responses
    are merged with timestamps shifted to file-absolute positions. Existing
    transcripts are left untouched unless ``options.overwrite`` is set.
    """
    output = transcript_path(mp3_path, options.response_format)
    if output.exists() and not options.overwrite:
        return FileResult(mp3_path, output, "skipped", "output already exists")
    log.info("chunking", file=str(mp3_path))
    parts: list[str] = []
    starts: list[float] = []
    chunks = iter_wav_chunks(mp3_path)
    for start, wav_bytes in chunks:
        parts.append(
            client.transcribe(
                wav_bytes,
                response_format=options.response_format,
                temperature=options.temperature,
            ),
        )
        starts.append(start)
    if not parts:
        msg = f"{mp3_path} contains no decodable audio"
        raise AudioConversionError(msg)
    transcript = merge_transcripts(
        parts,
        starts,
        options.response_format,
        duration_seconds=chunks.duration_seconds,
    )
    output.write_text(transcript, encoding="utf-8")
    return FileResult(mp3_path, output, "written")


def merge_transcripts(
    parts: list[str],
    starts: list[float],
    response_format: str,
    *,
    duration_seconds: float | None = None,
) -> str:
    """Merge per-chunk server responses into one transcript.

    Timestamps in each part are shifted forward by the chunk's start offset
    so they point at file-absolute positions. A response starting at zero is
    returned verbatim when its format and duration need no adjustment.
    """
    if len(parts) == 1 and starts[0] == 0 and parts[0].strip():
        if response_format in ("json", "verbose_json"):
            response = _parse_json_response(parts[0])
            response_duration = response.get("duration")
            if (
                duration_seconds is None
                or not isinstance(response_duration, (int, float))
                or math.isclose(
                    response_duration,
                    duration_seconds,
                    rel_tol=0.0,
                    abs_tol=0.001,
                )
            ):
                return parts[0]
        else:
            return parts[0]
    if response_format in ("vtt", "srt"):
        return _merge_cues(parts, starts, vtt=response_format == "vtt")
    if response_format == "text":
        text_parts = [part.strip() for part in parts if part.strip()]
        return "\n".join(text_parts) + ("\n" if text_parts else "")
    return _merge_json(parts, starts, duration_seconds=duration_seconds)


def _merge_cues(parts: list[str], starts: list[float], *, vtt: bool) -> str:
    """Shift, strip headers from, and join vtt/srt cue blocks."""
    blocks: list[str] = []
    for part, start in zip(parts, starts, strict=True):
        lines = part.splitlines()
        if vtt:
            lines = _drop_vtt_header(lines)
        lines = [
            _shift_clock_line(line, start) if _is_timing_line(line, vtt=vtt) else line
            for line in lines
        ]
        block = "\n".join(lines).strip()
        if block:
            blocks.append(block)
    if not vtt:
        blocks = _renumber_srt(blocks)
    if not blocks:
        return "WEBVTT\n\n" if vtt else ""
    body = "\n\n".join(blocks) + "\n"
    return f"WEBVTT\n\n{body}" if vtt else body


def _drop_vtt_header(lines: list[str]) -> list[str]:
    """Drop the WEBVTT header line and everything up to the first blank line."""
    if lines and lines[0].startswith("WEBVTT"):
        for index, line in enumerate(lines[1:], 1):
            if not line.strip():
                return lines[index + 1 :]
        return []
    return lines


def _is_timing_line(line: str, *, vtt: bool) -> bool:
    """Return whether the whole line matches an SRT or WebVTT cue time."""
    timing_line_re = _VTT_TIMING_LINE_RE if vtt else _SRT_TIMING_LINE_RE
    return timing_line_re.fullmatch(line) is not None


def _renumber_srt(blocks: list[str]) -> list[str]:
    """Re-sequence srt cue indices so they stay unique after merging."""
    renumbered = []
    number = 1
    for block in blocks:
        cues = []
        for cue in re.split(r"\n\s*\n", block.strip()):
            lines = cue.splitlines()
            if lines and lines[0].isdigit():
                lines[0] = str(number)
                number += 1
            cues.append("\n".join(lines))
        renumbered.append("\n\n".join(cues))
    return renumbered


def _shift_clock_line(line: str, offset: float) -> str:
    """Shift every clock timestamp on a cue timing line by ``offset`` seconds."""

    def replace(match: re.Match[str]) -> str:
        seconds = _clock_to_seconds(
            f"{match.group(1) or 0}:{match.group(2)}:{match.group(3)}.{match.group(5)}",
        )
        return _seconds_to_clock(seconds + offset).replace(".", match.group(4))

    return _CLOCK_RE.sub(replace, line)


def _clock_to_seconds(clock: str) -> float:
    """Convert ``[HH:]MM:SS.mmm`` to seconds."""
    parts = re.split(r"[:.,]", clock)
    hours = int(parts[0]) if len(parts) == _CLOCK_WITH_HOURS_PARTS else 0
    minutes, seconds, millis = (int(part) for part in parts[-3:])
    return hours * 3600 + minutes * 60 + seconds + millis / 1000


def _seconds_to_clock(total: float) -> str:
    """Convert seconds to ``HH:MM:SS.mmm``."""
    whole, millis = divmod(round(total * 1000), 1000)
    hours, rem = divmod(whole, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def _merge_json(
    parts: list[str],
    starts: list[float],
    *,
    duration_seconds: float | None = None,
) -> str:
    """Merge json / verbose_json chunk responses into one object.

    Shifts segment and word times, combines text, uses the latest absolute
    chunk end unless the decoder's full duration is available, and resequences
    segment IDs.
    """
    responses = [_parse_json_response(part) for part in parts]
    merged = dict(responses[0])
    segments: list[Any] = []
    texts: list[str] = []
    chunk_ends: list[float] = []
    for data, start in zip(responses, starts, strict=True):
        texts.append(str(data.get("text", "")))
        if isinstance(data.get("duration"), (int, float)):
            chunk_ends.append(start + float(data["duration"]))
        for segment in data.get("segments") or []:
            shifted = _shift_segment(segment, start)
            if "id" in shifted:
                shifted["id"] = len(segments)
            segments.append(shifted)
    merged["text"] = " ".join(text.strip() for text in texts if text.strip())
    if segments:
        merged["segments"] = segments
    if chunk_ends:
        merged["duration"] = (
            duration_seconds if duration_seconds is not None else max(chunk_ends)
        )
    return json.dumps(merged, ensure_ascii=False, indent=2)


def _parse_json_response(part: str) -> dict[str, Any]:
    """Parse one whisper.cpp JSON response or raise a transcription error."""
    try:
        data = json.loads(part)
    except json.JSONDecodeError as exc:
        msg = "whisper server returned malformed JSON"
        raise TranscriptionError(msg) from exc
    if not isinstance(data, dict):
        msg = "whisper server returned a JSON value instead of an object"
        raise TranscriptionError(msg)
    return data


def _shift_segment(segment: dict[str, Any], start: float) -> dict[str, Any]:
    """Copy a json segment and its word times, shifted by ``start``."""
    shifted = dict(segment)
    for key in ("start", "end"):
        if key in shifted:
            shifted[key] = float(shifted[key]) + start
    words = shifted.get("words")
    if isinstance(words, list):
        shifted_words = []
        for word in words:
            if not isinstance(word, dict):
                shifted_words.append(word)
                continue
            shifted_word = {
                **word,
                **{
                    key: float(word[key]) + start
                    for key in ("start", "end")
                    if key in word
                },
            }
            t_dtw = word.get("t_dtw")
            if isinstance(t_dtw, (int, float)) and t_dtw >= 0:
                shifted_word["t_dtw"] = round(t_dtw + start * 100)
            shifted_words.append(shifted_word)
        shifted["words"] = shifted_words
    return shifted


def transcribe_directory(
    directory: Path,
    client: Transcriber,
    options: TranscribeOptions,
) -> list[FileResult]:
    """Transcribe every mp3 in ``directory``; a failure on one file is recorded.

    Logs the start of the batch, the start of each file, and the elapsed time
    once each file completes. A failure does not abort the batch: the offending
    file gets a ``failed`` result and processing continues with the next file.
    """
    mp3_paths = find_mp3s(directory, recursive=options.recursive)
    log.info(
        "batch_started",
        directory=str(directory),
        files=len(mp3_paths),
        response_format=options.response_format,
        recursive=options.recursive,
    )
    results: list[FileResult] = []
    for mp3_path in mp3_paths:
        log.info("processing", file=str(mp3_path))
        started = time.monotonic()
        try:
            result = transcribe_file(mp3_path, client, options)
        except (AudioConversionError, TranscriptionError) as exc:
            elapsed = round(time.monotonic() - started, 2)
            log.exception(
                "transcription_failed",
                file=str(mp3_path),
                error=str(exc),
                elapsed_seconds=elapsed,
            )
            output = transcript_path(mp3_path, options.response_format)
            result = FileResult(mp3_path, output, "failed", str(exc))
        else:
            elapsed = round(time.monotonic() - started, 2)
            log.info(
                "file_processed",
                file=str(mp3_path),
                status=result.status,
                elapsed_seconds=elapsed,
            )
        results.append(result)
    return results
