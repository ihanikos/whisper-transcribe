"""Batch transcription orchestration: find mp3s, chunk, transcribe, merge, write."""

from __future__ import annotations

import json
import math
import re
import shutil
import time
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

import structlog

from whisper_transcribe.audio import (
    AudioConversionError,
    iter_wav_chunks,
    iter_wav_windows,
    wav_seconds,
)
from whisper_transcribe.client import AUTO_LANGUAGE, TranscriptionError

if TYPE_CHECKING:
    from pathlib import Path

    from whisper_transcribe.client import DetectedLanguage

log = structlog.get_logger()

# whisper.cpp detects the language from 30 seconds of audio. It labels music,
# silence, and noise as English, but with a lower probability than speech.
DETECTION_WINDOW_SECONDS = 30.0
MIN_LANGUAGE_PROBABILITY = 0.95
# One second of speech was enough to avoid a certain but wrong result.
MIN_DETECTION_SECONDS = 1.0
# Spread over the chunk, four windows gave the same language as all of them in
# the English, German, and Finnish recordings. A less certain language can need
# more. They still find speech after a long opening of music.
MAX_DETECTION_WINDOWS = 4

# Time given to a cue that the server placed entirely after its chunk's audio,
# and kept for each cue that has to make room for it. Its words can be real, and
# players do not show a cue without a duration.
LATE_CUE_SECONDS = 0.5

# Cue timestamps in vtt/srt: optional hours, minutes, seconds, ms.
_CLOCK_RE = re.compile(r"(?:(\d+):)?(\d+):(\d{2})([.,])(\d{3})")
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
        language: str = ...,
    ) -> str:
        """Return the transcript of ``audio`` in ``response_format``."""
        ...

    def detect_language(self, audio: bytes) -> DetectedLanguage | None:
        """Return the likeliest language at the start of ``audio``, if known."""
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
    language: str = AUTO_LANGUAGE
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
    ends: list[float] = []
    language = options.language
    chunks = iter_wav_chunks(mp3_path)
    for start, wav_bytes in chunks:
        if options.language == AUTO_LANGUAGE:
            language = _detect_language(client, wav_bytes, fallback=language)
        parts.append(
            client.transcribe(
                wav_bytes,
                response_format=options.response_format,
                temperature=options.temperature,
                language=language,
            ),
        )
        starts.append(start)
        ends.append(start + wav_seconds(wav_bytes))
    if not parts:
        msg = f"{mp3_path} contains no decodable audio"
        raise AudioConversionError(msg)
    if chunks.duration_seconds is not None:
        # The last chunk can be padded beyond the end of the recording.
        ends[-1] = min(ends[-1], chunks.duration_seconds)
    transcript = merge_transcripts(
        parts,
        starts,
        options.response_format,
        ends=ends,
        duration_seconds=chunks.duration_seconds,
    )
    try:
        transcript_bytes = transcript.encode("utf-8")
    except UnicodeEncodeError as exc:
        msg = f"{mp3_path} transcript cannot be encoded as UTF-8"
        raise TranscriptionError(msg) from exc
    try:
        _write_whole_file(output, transcript_bytes)
    except OSError as exc:
        msg = f"cannot write {output}: {exc.strerror}"
        raise TranscriptionError(msg) from exc
    return FileResult(mp3_path, output, "written")


def _write_whole_file(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` completely, or leave ``path`` as it was."""
    target = path.resolve()  # keep a symlink, and replace the file it points to
    temporary = target.with_name(f".whisper-transcribe-{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as file:
            if target.exists():
                with target.open("r+b"):  # refuse a write-protected file
                    shutil.copymode(target, temporary)
            file.write(data)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def _detect_language(client: Transcriber, wav_bytes: bytes, *, fallback: str) -> str:
    """Return the first confidently detected language in a chunk.

    Each request is decoded independently, so a chunk that opens with music or
    silence would otherwise be transcribed as English. ``fallback`` is used when
    no window is certain: the previous chunk's language, or the server's guess.
    Audio too short for a detection window uses the fallback as well.
    """
    try:
        for window in iter_wav_windows(
            wav_bytes,
            DETECTION_WINDOW_SECONDS,
            min_seconds=MIN_DETECTION_SECONDS,
            limit=MAX_DETECTION_WINDOWS,
        ):
            detected = client.detect_language(window)
            if detected and detected.probability >= MIN_LANGUAGE_PROBABILITY:
                log.debug("language_detected", language=detected.code)
                return detected.code
    except TranscriptionError as exc:
        log.warning("language_detection_failed", error=str(exc), language=fallback)
    return fallback


def merge_transcripts(
    parts: list[str],
    starts: list[float],
    response_format: str,
    *,
    ends: list[float] | None = None,
    duration_seconds: float | None = None,
) -> str:
    """Merge per-chunk server responses into one transcript.

    Timestamps in each part are shifted forward by the chunk's start offset
    so they point at file-absolute positions, and kept before the chunk's end.
    Without ``ends``, each chunk lasts until the next one starts. A single
    response starting at zero is returned verbatim when its format and duration
    need no adjustment.
    """
    limits = [*starts[1:], math.inf] if ends is None else ends
    if len(parts) == 1 and starts[0] == 0 and parts[0].strip():
        if response_format in ("json", "verbose_json"):
            response = _parse_json_response(parts[0])
            response_duration = response.get("duration")
            if response["text"] is not None and (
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
        return _merge_cues(parts, starts, limits, vtt=response_format == "vtt")
    if response_format == "text":
        text_parts = [part.strip() for part in parts if part.strip()]
        return "\n".join(text_parts) + ("\n" if text_parts else "")
    return _merge_json(parts, starts, limits, duration_seconds=duration_seconds)


def _merge_cues(
    parts: list[str],
    starts: list[float],
    limits: list[float],
    *,
    vtt: bool,
) -> str:
    """Shift, strip headers from, and join vtt/srt cue blocks."""
    blocks: list[str] = []
    for part, start, limit in zip(parts, starts, limits, strict=True):
        lines = part.splitlines()
        if vtt:
            lines = _drop_vtt_header(lines)
        cues = [i for i, line in enumerate(lines) if _is_timing_line(line, vtt=vtt)]
        times = _fit_times(
            [_cue_times(lines[i], start) for i in cues],
            start,
            limit,
        )
        for i, fitted in zip(cues, times, strict=True):
            lines[i] = _replace_cue_times(lines[i], fitted)
        block = "\n".join(lines).strip()
        if block:
            blocks.append(block)
    if not vtt:
        blocks = _renumber_srt(blocks)
    if not blocks:
        return "WEBVTT\n\n" if vtt else ""
    body = "\n\n".join(blocks) + "\n"
    return f"WEBVTT\n\n{body}" if vtt else body


def _fit_times(
    times: list[tuple[float, float]],
    earliest: float,
    limit: float,
) -> list[tuple[float, float]]:
    """End the cues of a chunk by ``limit``.

    The server can report times beyond the audio it was sent. A cue that lies
    there entirely moves to just before ``limit``. Earlier cues make room, and
    start earlier when they would keep less time than the late cue gets. In a
    chunk too short for that, every cue gets an equal part of the chunk.
    """
    step = min(LATE_CUE_SECONDS, (limit - earliest) / max(1, len(times)))
    latest_end = limit
    fitted: list[tuple[float, float]] = []
    for start, reported_end in reversed(times):
        end = max(start, min(reported_end, latest_end))
        # Compare as written: vtt and srt times have whole milliseconds.
        is_late = round(start, 3) >= round(limit, 3)
        if is_late or (latest_end < limit and start > latest_end - step):
            fitted.append((latest_end - step, latest_end))
            latest_end -= step
        else:
            fitted.append((start, end))
    return fitted[::-1]


def _drop_vtt_header(lines: list[str]) -> list[str]:
    """Drop the WEBVTT header line and everything up to the first blank line."""
    if lines and lines[0].startswith("WEBVTT"):
        for index, line in enumerate(lines[1:], 1):
            if not line.strip():
                return lines[index + 1 :]
        if any(line.strip() for line in lines[1:]):
            msg = "VTT response has content without a header separator"
            raise TranscriptionError(msg)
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


def _cue_times(line: str, offset: float) -> tuple[float, float]:
    """Return the two times that open a cue timing line, shifted by ``offset``."""
    start, end = (
        _clock_to_seconds(f"{hours or 0}:{minutes}:{seconds}.{millis}") + offset
        for hours, minutes, seconds, _, millis in _CLOCK_RE.findall(line)[:2]
    )
    return start, end


def _replace_cue_times(line: str, times: tuple[float, float]) -> str:
    """Write new times on a cue timing line, keeping its separator and settings."""
    values = iter(times)
    return _CLOCK_RE.sub(
        lambda match: _seconds_to_clock(next(values)).replace(".", match.group(4)),
        line,
        count=2,
    )


def _clock_to_seconds(clock: str) -> float:
    """Convert ``HH:MM:SS.mmm`` to seconds."""
    parts = re.split(r"[:.,]", clock)
    hours, minutes, seconds, millis = (int(part) for part in parts)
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
    limits: list[float],
    *,
    duration_seconds: float | None = None,
) -> str:
    """Merge json / verbose_json chunk responses into one object.

    Shifts segment and word times and keeps them before the chunk's end, combines
    text, uses the latest absolute chunk end unless the decoder's full duration is
    available, and resequences segment IDs.
    """
    responses = [_parse_json_response(part) for part in parts]
    merged = dict(responses[0])
    metadata = next(
        (data for data in responses if (data["text"] or "").strip()),
        responses[0],
    )
    for field in (
        "language",
        "detected_language",
        "detected_language_probability",
        "language_probabilities",
    ):
        if field in metadata:
            merged[field] = metadata[field]
        else:
            merged.pop(field, None)
    segments: list[Any] = []
    texts: list[str] = []
    chunk_ends: list[float] = []
    for data, start, limit in zip(responses, starts, limits, strict=True):
        texts.append(data["text"] or "")
        if isinstance(data.get("duration"), (int, float)):
            chunk_ends.append(start + float(data["duration"]))
        chunk_segments = data.get("segments") or []
        times = _fit_times(
            [_json_times(segment, start) for segment in chunk_segments],
            start,
            limit,
        )
        for segment, fitted in zip(chunk_segments, times, strict=True):
            shifted = _shift_segment(segment, fitted, start, limit)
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
    """Parse and validate a whisper.cpp JSON response."""
    try:
        data = json.loads(part)
    except (ValueError, RecursionError) as exc:
        msg = "whisper server returned malformed JSON"
        raise TranscriptionError(msg) from exc
    if not isinstance(data, dict):
        msg = "whisper server returned a JSON value instead of an object"
        raise TranscriptionError(msg)
    _validate_json_response(data)
    return data


def _validate_json_response(data: dict[str, Any]) -> None:
    """Validate the response fields used by JSON transcript merging."""
    if "text" not in data:
        msg = "whisper server JSON response has no text field"
        raise TranscriptionError(msg)
    if data["text"] is not None and not isinstance(data["text"], str):
        msg = "whisper server JSON response text is not a string"
        raise TranscriptionError(msg)
    if "duration" in data:
        _validate_json_number(data["duration"], "duration")
    segments = data.get("segments")
    if segments is not None:
        if not isinstance(segments, list):
            msg = "whisper server JSON response segments are not a list"
            raise TranscriptionError(msg)
        for index, segment in enumerate(segments):
            _validate_json_segment(segment, index)


def _validate_json_segment(segment: object, index: int) -> None:
    """Validate one segment and its optional word timing objects."""
    if not isinstance(segment, dict):
        msg = f"whisper server JSON segment {index} is not an object"
        raise TranscriptionError(msg)
    for field in ("start", "end"):
        if field in segment:
            _validate_json_number(segment[field], f"segments[{index}].{field}")
    words = segment.get("words")
    if words is None:
        return
    if not isinstance(words, list):
        msg = f"whisper server JSON segment {index} words are not a list"
        raise TranscriptionError(msg)
    for word_index, word in enumerate(words):
        _validate_json_word(word, index, word_index)


def _validate_json_word(word: object, segment_index: int, word_index: int) -> None:
    """Validate one word object and its optional timing values."""
    if not isinstance(word, dict):
        msg = (
            f"whisper server JSON word {word_index} in segment "
            f"{segment_index} is not an object"
        )
        raise TranscriptionError(msg)
    for field in ("start", "end", "t_dtw"):
        if field in word:
            location = f"segments[{segment_index}].words[{word_index}].{field}"
            _validate_json_number(word[field], location)


def _validate_json_number(value: object, field: str) -> None:
    """Reject invalid JSON numeric fields with a transcription error."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        msg = f"whisper server JSON field {field} is not numeric"
        raise TranscriptionError(msg)
    try:
        is_finite = math.isfinite(float(value))
    except OverflowError:
        is_finite = False
    if not is_finite:
        msg = f"whisper server JSON field {field} is not finite"
        raise TranscriptionError(msg)


def _json_times(item: dict[str, Any], offset: float) -> tuple[float, float]:
    """Return a segment's or word's times, shifted by ``offset``.

    The server may omit either time. A missing one stands for the widest range.
    """
    start = float(item.get("start", 0.0)) + offset
    return start, float(item.get("end", math.inf)) + offset


def _replace_json_times(
    item: dict[str, Any],
    times: tuple[float, float],
) -> dict[str, Any]:
    """Copy a segment or word with new values for the times it has."""
    new_times = zip(("start", "end"), times, strict=True)
    return {**item, **{key: value for key, value in new_times if key in item}}


def _shift_segment(
    segment: dict[str, Any],
    times: tuple[float, float],
    offset: float,
    limit: float,
) -> dict[str, Any]:
    """Copy a validated json segment with new ``times`` and its words inside them.

    Words move with their segment. Those still outside it get zero length at its
    edge, as the server does itself, so that correct words keep their times.
    """
    shifted = _replace_json_times(segment, times)
    words = segment.get("words")
    if words is None:
        return shifted
    start, end = times
    word_offset = offset + (start - _json_times(segment, offset)[0])
    shifted["words"] = []
    for word in words:
        word_start, word_end = _json_times(word, word_offset)
        word_start = min(max(word_start, start), end)
        # The server sends some words that end before they start.
        word_end = min(max(word_end, word_start), end)
        shifted_word = _replace_json_times(word, (word_start, word_end))
        if word.get("t_dtw", -1) >= 0:
            dtw_seconds = word["t_dtw"] / 100 + word_offset
            shifted_word["t_dtw"] = round(min(max(dtw_seconds, offset), limit) * 100)
        shifted["words"].append(shifted_word)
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
        except Exception as exc:
            # An odd server response or file can raise anything. The traceback is
            # logged, so a programming error stays visible.
            elapsed = round(time.monotonic() - started, 2)
            log.exception(
                "transcription_failed",
                file=str(mp3_path),
                error=str(exc),
                elapsed_seconds=elapsed,
            )
            output = transcript_path(mp3_path, options.response_format)
            detail = str(exc)
            if not isinstance(exc, (AudioConversionError, TranscriptionError)):
                detail = f"unexpected {type(exc).__name__}: {exc}"
            result = FileResult(mp3_path, output, "failed", detail)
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
