"""Tests for sequential, bounded decoding and silence-aligned chunking."""

from __future__ import annotations

import array
import hashlib
import struct
import zlib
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
    _ChunkBuffer,
    _iter_packet_results,
    _mpeg_audio_frame_info,
    _mpeg_audio_packet_info,
    _silence_midpoints,
    iter_wav_chunks,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from fractions import Fraction
    from pathlib import Path

    from av.audio.stream import AudioStream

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


def test_chunk_stream_yields_before_reading_mp3_eof(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The first chunk is emitted while packets remain unread."""
    path = tmp_path / "long.mp3"
    write_mp3(path, [(MAX_CHUNK_SECONDS + 2.0, False)], bit_rate=32_000)
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        total_packets = sum(1 for _ in container.demux(stream))

    packets_read = 0
    original_iter = _iter_packet_results

    def track_reads(
        packets: Iterator[av.Packet[AudioStream]],
    ) -> Iterator[tuple[list[av.AudioFrame], Fraction]]:
        def count_packets() -> Iterator[av.Packet[AudioStream]]:
            nonlocal packets_read
            for packet in packets:
                packets_read += 1
                yield packet

        yield from original_iter(count_packets())

    monkeypatch.setattr(
        "whisper_transcribe.audio._iter_packet_results",
        track_reads,
    )

    first = next(iter(iter_wav_chunks(path)))

    assert packets_read < total_packets
    assert len(first[1]) <= _ChunkBuffer().max_bytes + WAV_HEADER_SIZE


def test_gap_buffer_is_bounded_when_the_first_chunk_is_yielded() -> None:
    """A long missing region does not fill the PCM buffer before chunking."""
    chunk_buffer = _ChunkBuffer()
    list(chunk_buffer.append_pcm(bytes(WHISPER_SAMPLE_RATE * 2)))
    chunks = chunk_buffer.append_silence(chunk_buffer.max_samples * 3)

    first = next(chunks)

    assert first[0] == 0.0
    assert len(chunk_buffer.pcm) <= chunk_buffer.max_bytes
    assert len(first[1]) <= chunk_buffer.max_bytes + WAV_HEADER_SIZE


def test_joined_mp3_with_cover_art_does_not_shift_later_timestamps(
    tmp_path: Path,
) -> None:
    """Cover art bytes between MP3s add no silence to the audio timeline."""
    first_mp3 = tmp_path / "first.mp3"
    later_mp3 = tmp_path / "later.mp3"
    joined_mp3 = tmp_path / "joined.mp3"
    write_mp3(first_mp3, [(2.0, False)], include_metadata=False)
    write_mp3(later_mp3, [(2.0, False)], include_metadata=False)
    cover_art = _png_cover_art()
    valid_header_count = sum(
        _mpeg_audio_frame_info(cover_art[offset : offset + 4]) is not None
        for offset in range(len(cover_art) - 3)
    )
    joined_mp3.write_bytes(
        first_mp3.read_bytes() + _cover_art_tag(cover_art) + later_mp3.read_bytes(),
    )

    joined_stream = iter_wav_chunks(joined_mp3)
    list(joined_stream)
    expected_durations: list[float] = []
    for path in (first_mp3, later_mp3):
        source_stream = iter_wav_chunks(path)
        list(source_stream)
        assert source_stream.duration_seconds is not None
        expected_durations.append(source_stream.duration_seconds)
    expected_duration = sum(expected_durations)

    assert valid_header_count < 10
    assert joined_stream.duration_seconds == pytest.approx(
        expected_duration,
        abs=0.08,
    )


def test_mpeg_audio_packet_size_matches_intact_and_damaged_headers() -> None:
    """A valid header with a mismatched packet size is not treated as a frame."""
    header = bytes.fromhex("fffb9064")
    frame = _mpeg_audio_frame_info(header)

    assert frame is not None
    assert frame.sample_rate == 44_100
    assert frame.samples_per_frame == 1_152
    assert frame.frame_length == 417
    intact = av.Packet(header + bytes(frame.frame_length - len(header)))
    damaged = av.Packet(header + b"\xff" * (frame.frame_length - len(header)))
    false_packet = av.Packet(header + bytes(frame.frame_length - len(header) - 1))

    assert _mpeg_audio_packet_info(intact) == frame
    assert _mpeg_audio_packet_info(damaged) == frame
    assert _mpeg_audio_packet_info(false_packet) is None

    free_format = _mpeg_audio_frame_info(bytes.fromhex("fffb0064"))
    assert free_format is not None
    assert free_format.frame_length is None
    free_packet = av.Packet(bytes.fromhex("fffb0064") + bytes(20))
    assert _mpeg_audio_packet_info(free_packet) == free_format


def test_joined_mp3_with_different_sample_rates_keeps_damaged_frame_time(
    tmp_path: Path,
) -> None:
    """Damaged frames use their header rate even before the decoder switches."""
    first_mp3 = tmp_path / "44100.mp3"
    later_mp3 = tmp_path / "48000.mp3"
    joined_mp3 = tmp_path / "joined-different-rates.mp3"
    write_mp3(
        first_mp3,
        [(10.0, False)],
        audio_format=(44_100, "mono"),
        include_metadata=False,
    )
    write_mp3(
        later_mp3,
        [(20.0, False)],
        audio_format=(48_000, "mono"),
        include_metadata=False,
    )
    joined_mp3.write_bytes(first_mp3.read_bytes() + later_mp3.read_bytes())

    second_start_byte = first_mp3.stat().st_size
    with av.open(str(joined_mp3)) as container:
        stream = container.streams.audio[0]
        assert stream.time_base is not None
        intact_packets = [packet for packet in container.demux(stream) if packet.size]
        assert stream.codec_context.sample_rate == 44_100
        intact_sizes = [packet.size for packet in intact_packets]
        intact_frames = [_mpeg_audio_packet_info(packet) for packet in intact_packets]
        second_packets = [
            packet
            for packet in intact_packets
            if packet.pos is not None and packet.pos >= second_start_byte
        ]
        assert second_packets[0].pts is not None
        second_start_time = float(second_packets[0].pts * stream.time_base)
        damage_ranges = [
            (packet.pos, packet.size)
            for packet in second_packets
            if packet.pos is not None
            and packet.pts is not None
            and float(packet.pts * stream.time_base) < second_start_time + 10.0
        ]

    assert intact_frames[0] is not None
    assert intact_frames[0].sample_rate == 44_100
    assert intact_frames[-1] is not None
    assert intact_frames[-1].sample_rate == 48_000
    for packet_size, frame in zip(intact_sizes, intact_frames, strict=True):
        if frame is not None:
            assert frame.frame_length is None or frame.frame_length == packet_size

    damaged_packet_count = len(damage_ranges)
    contents = bytearray(joined_mp3.read_bytes())
    for position, size in damage_ranges:
        contents[position + 4 : position + size] = b"\xff" * (size - 4)
    joined_mp3.write_bytes(contents)
    assert damaged_packet_count > 300
    with av.open(str(joined_mp3)) as container:
        stream = container.streams.audio[0]
        damaged_packets = [packet for packet in container.demux(stream) if packet.size]
        assert [packet.size for packet in damaged_packets] == intact_sizes
        damaged_frames = [_mpeg_audio_packet_info(packet) for packet in damaged_packets]
        assert stream.time_base is not None
        damaged_segment = [
            (packet, frame)
            for packet, frame in zip(damaged_packets, damaged_frames, strict=True)
            if packet.pts is not None
            and second_start_time
            <= float(packet.pts * stream.time_base)
            < second_start_time + 10.0
            and frame is not None
        ]

    assert len(damaged_segment) == damaged_packet_count
    for packet, frame in damaged_segment:
        assert frame is not None
        assert frame.sample_rate == 48_000
        assert frame.frame_length == packet.size

    joined_stream = iter_wav_chunks(joined_mp3)
    list(joined_stream)
    expected_duration = _decoded_duration(first_mp3) + _decoded_duration(later_mp3)
    assert joined_stream.duration_seconds == pytest.approx(expected_duration, abs=0.12)


def _decoded_duration(source: Path) -> float:
    """Decode a small fixture and return its full timeline duration."""
    stream = iter_wav_chunks(source)
    list(stream)
    assert stream.duration_seconds is not None
    return stream.duration_seconds


def _png_cover_art() -> bytes:
    """Create a small valid PNG with deterministic noisy pixel data."""
    width = height = 128
    pixels = hashlib.shake_256(b"cover-art-test-0").digest(width * height * 3)
    scanlines = b"".join(
        b"\x00" + pixels[row * width * 3 : (row + 1) * width * 3]
        for row in range(height)
    )
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(scanlines))
        + _png_chunk(b"IEND", b"")
    )


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    """Encode one PNG chunk with its length and checksum."""
    checksum = zlib.crc32(kind + data)
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", checksum)


def _cover_art_tag(image: bytes) -> bytes:
    """Encode an ID3v2.4 APIC front-cover frame around PNG data."""
    picture = b"\x00image/png\x00\x03\x00" + image
    frame = b"APIC" + _synchsafe(len(picture)) + b"\x00\x00" + picture
    return b"ID3\x04\x00\x00" + _synchsafe(len(frame)) + frame


def _synchsafe(value: int) -> bytes:
    """Encode an ID3v2.4 synchsafe integer."""
    return bytes(
        (
            (value >> 21) & 0x7F,
            (value >> 14) & 0x7F,
            (value >> 7) & 0x7F,
            value & 0x7F,
        ),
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
