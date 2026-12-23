"""Tests for sequential, bounded decoding and silence-aligned chunking."""

from __future__ import annotations

import array
import struct
from typing import TYPE_CHECKING

import av
import pytest

from tests.mp3gen import corrupt_mp3_packets, write_mp3
from whisper_transcribe.audio import (
    CHUNK_SECONDS,
    MAX_CHUNK_SECONDS,
    WAV_HEADER_SIZE,
    WHISPER_SAMPLE_RATE,
    AudioConversionError,
    _silence_midpoints,
    iter_wav_chunks,
)

if TYPE_CHECKING:
    from pathlib import Path

BYTES_PER_SECOND = WHISPER_SAMPLE_RATE * 2


def _sequential_pcm(source: Path) -> bytes:
    """Return a reference full decode for small, generated clean fixtures."""
    output: list[bytes] = []
    with av.open(str(source)) as container:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(
            format="s16",
            layout="mono",
            rate=WHISPER_SAMPLE_RATE,
        )
        for packet in container.demux(stream):
            for frame in packet.decode():
                output.extend(_resampled_bytes(resampler, frame))
        output.extend(_resampled_bytes(resampler, None))
    return b"".join(output)


def _resampled_bytes(
    resampler: av.AudioResampler,
    frame: av.AudioFrame | None,
) -> list[bytes]:
    """Read valid samples through typed array slicing, not byte trimming."""
    resampled = resampler.resample(frame)
    if resampled is None:
        return []
    frames = resampled if isinstance(resampled, list) else [resampled]
    output: list[bytes] = []
    for resampled_frame in frames:
        samples = array.array("h")
        samples.frombytes(bytes(resampled_frame.planes[0]))
        output.append(samples[: resampled_frame.samples].tobytes())
    return output


def test_wav_chunks_recombine_to_one_sequential_decode(tmp_path: Path) -> None:
    """Chunk payloads preserve every decoded sample, including 32 kbps starts."""
    path = tmp_path / "low-bitrate.mp3"
    write_mp3(path, [(372.0, False)], bit_rate=32_000)

    chunks = list(iter_wav_chunks(path))
    joined = b"".join(wav[WAV_HEADER_SIZE:] for _, wav in chunks)

    assert len(chunks) == 2
    assert joined == _sequential_pcm(path)
    assert chunks[0][0] == 0.0
    assert chunks[1][0] == pytest.approx(
        len(chunks[0][1][WAV_HEADER_SIZE:]) / BYTES_PER_SECOND,
    )


@pytest.mark.parametrize("seconds", [280.0, 360.0])
def test_recordings_that_fit_one_chunk_stay_in_one_chunk(
    seconds: float,
    tmp_path: Path,
) -> None:
    """A short or exactly maximum-length MP3 is yielded as one final chunk."""
    path = tmp_path / f"{seconds:.0f}.mp3"
    write_mp3(path, [(seconds, False)])

    chunks = list(iter_wav_chunks(path))

    assert len(chunks) == 1
    assert chunks[0][0] == 0.0


def test_chunk_boundary_lands_inside_nearby_silence(tmp_path: Path) -> None:
    """The production chunker cuts at a nearby silent run instead of the grid."""
    path = tmp_path / "silence-at-boundary.mp3"
    write_mp3(path, [(295.0, False), (10.0, True), (95.0, False)])

    chunks = list(iter_wav_chunks(path))

    assert len(chunks) == 2
    boundary = chunks[1][0]
    assert 299.0 < boundary < 301.0
    samples = array.array("h", chunks[0][1][WAV_HEADER_SIZE:])
    near_boundary = samples[int((boundary - 0.1) * WHISPER_SAMPLE_RATE) :]
    assert max(map(abs, near_boundary)) < 512


def test_later_chunk_uses_silence_after_a_long_recording_offset(
    tmp_path: Path,
) -> None:
    """Later boundaries stay silence-aligned without a probed duration."""
    path = tmp_path / "long-with-pause.mp3"
    write_mp3(path, [(611.0, False), (2.0, True), (187.0, False)])

    chunks = list(iter_wav_chunks(path))

    assert len(chunks) >= 3
    assert chunks[1][0] == CHUNK_SECONDS
    assert 611.0 < chunks[2][0] < 613.0


def test_chunks_keep_good_audio_after_a_long_undecodable_region(
    tmp_path: Path,
) -> None:
    """Damaged packets become silence and later audio keeps its file offset."""
    path = tmp_path / "damaged-middle.mp3"
    write_mp3(path, [(900.0, False)])
    assert corrupt_mp3_packets(path, start=290.0, end=700.0) > 10_000

    quiet = array.array("h")
    later_audio = array.array("h")
    last_chunk_end = 0
    for start, wav in iter_wav_chunks(path):
        pcm = wav[WAV_HEADER_SIZE:]
        chunk_start = round(start * WHISPER_SAMPLE_RATE)
        chunk_end = chunk_start + len(pcm) // 2
        assert chunk_start >= last_chunk_end
        assert len(pcm) / BYTES_PER_SECOND <= MAX_CHUNK_SECONDS
        for begin, end, selected in (
            (291 * WHISPER_SAMPLE_RATE, 294 * WHISPER_SAMPLE_RATE, quiet),
            (710 * WHISPER_SAMPLE_RATE, 720 * WHISPER_SAMPLE_RATE, later_audio),
        ):
            overlap_start = max(begin, chunk_start)
            overlap_end = min(end, chunk_end)
            if overlap_start < overlap_end:
                byte_start = (overlap_start - chunk_start) * 2
                byte_end = (overlap_end - chunk_start) * 2
                selected.extend(array.array("h", pcm[byte_start:byte_end]))
        last_chunk_end = chunk_end

    assert last_chunk_end / WHISPER_SAMPLE_RATE == pytest.approx(900.0, abs=0.15)
    assert len(quiet) == 3 * WHISPER_SAMPLE_RATE
    assert max(map(abs, quiet)) < 512
    assert max(map(abs, later_audio)) > 1_000


def test_long_packet_gaps_are_skipped_without_shifting_later_audio(
    tmp_path: Path,
) -> None:
    """Gap-only requests are skipped while later decoded audio keeps its offset."""
    path = tmp_path / "long-gap.mp3"
    write_mp3(path, [(30.0, False), (770.0, False), (100.0, False)])
    assert corrupt_mp3_packets(path, start=30.0, end=800.0) > 10_000

    chunks = list(iter_wav_chunks(path))

    assert len(chunks) == 2
    assert chunks[0][0] == 0.0
    assert chunks[1][0] == pytest.approx(600.0, abs=0.15)
    assert all(
        max(map(abs, array.array("h", wav[WAV_HEADER_SIZE:]))) > 1_000
        for _, wav in chunks
    )
    later_audio = array.array("h", chunks[1][1][WAV_HEADER_SIZE:])
    relative_start = round((810.0 - chunks[1][0]) * WHISPER_SAMPLE_RATE)
    assert (
        max(
            map(
                abs,
                later_audio[relative_start : relative_start + 10 * WHISPER_SAMPLE_RATE],
            )
        )
        > 1_000
    )


def test_decoded_silence_is_kept_as_audio(tmp_path: Path) -> None:
    """Quiet decoded PCM is not mistaken for a gap made from bad packets."""
    path = tmp_path / "decoded-silence.mp3"
    write_mp3(path, [(2.0, True)])

    chunks = list(iter_wav_chunks(path))

    assert len(chunks) == 1
    assert len(chunks[0][1][WAV_HEADER_SIZE:]) / BYTES_PER_SECOND == pytest.approx(
        2.0,
        abs=0.08,
    )
    assert max(map(abs, array.array("h", chunks[0][1][WAV_HEADER_SIZE:]))) < 512


def test_iter_wav_chunks_wraps_pcm_in_a_valid_wav_header(tmp_path: Path) -> None:
    """A generated MP3 chunk is a valid 16 kHz mono PCM WAV in memory."""
    path = tmp_path / "mixed.mp3"
    write_mp3(path, [(3.0, False), (3.0, True)])

    chunks = list(iter_wav_chunks(path))
    wav = chunks[0][1]
    data_size = struct.unpack_from("<I", wav, 40)[0]

    assert len(chunks) == 1
    assert wav[:4] == b"RIFF"
    assert wav[8:12] == b"WAVE"
    assert data_size == len(wav) - WAV_HEADER_SIZE
    assert struct.unpack_from("<H", wav, 22)[0] == 1
    assert struct.unpack_from("<I", wav, 24)[0] == WHISPER_SAMPLE_RATE
    assert struct.unpack_from("<H", wav, 34)[0] == 16


def test_iter_wav_chunks_rejects_a_non_audio_file(tmp_path: Path) -> None:
    """A file without a decodable audio stream raises AudioConversionError."""
    path = tmp_path / "broken.mp3"
    path.write_bytes(b"this is not audio")

    with pytest.raises(AudioConversionError):
        list(iter_wav_chunks(path))


def test_every_undecodable_packet_is_not_silently_treated_as_audio(
    tmp_path: Path,
) -> None:
    """A real MP3 with all packet payloads damaged raises a conversion error."""
    path = tmp_path / "all-undecodable.mp3"
    write_mp3(path, [(5.0, False)])
    assert corrupt_mp3_packets(path) > 0

    with pytest.raises(AudioConversionError, match="no decodable audio"):
        list(iter_wav_chunks(path))


def test_silence_midpoints_detects_a_quiet_run_across_window_boundaries() -> None:
    """A qualifying quiet run is found regardless of its sample offset."""
    samples = array.array("h", [1000] * 12_000)
    samples[4_600:9_400] = array.array("h", [0] * 4_800)

    midpoints = _silence_midpoints(samples.tobytes(), 5.0)

    assert midpoints == [pytest.approx(5.4375)]
