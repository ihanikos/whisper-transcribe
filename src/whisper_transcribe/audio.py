"""Decode MP3 audio once and yield bounded, silence-aligned WAV chunks."""

from __future__ import annotations

import array
import struct
from collections import deque
from fractions import Fraction
from typing import TYPE_CHECKING

import av

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from av.audio.stream import AudioStream

# whisper.cpp models operate on 16 kHz mono PCM audio.
WHISPER_SAMPLE_RATE = 16_000

# Chunking defaults: target chunk length and how far a boundary may move to
# reach silence. The maximum buffer allows one full tolerance on each side.
CHUNK_SECONDS = 300.0
CHUNK_TOLERANCE = 30.0
MAX_CHUNK_SECONDS = CHUNK_SECONDS + 2 * CHUNK_TOLERANCE

# Silence detection: peak absolute amplitude below threshold (16-bit PCM,
# ~ -36 dBFS) sustained for at least SILENCE_MIN_SECONDS.
SILENCE_THRESHOLD = 512
SILENCE_MIN_SECONDS = 0.3

# Canonical PCM WAV header length (RIFF + fmt + data chunk headers).
WAV_HEADER_SIZE = 44

MPEG_AUDIO_HEADER_SIZE = 4
MPEG_AUDIO_SYNC_MASK = 0xFFE00000
MPEG_AUDIO_RESERVED_BITRATE_INDEX = 0b1111
MPEG_AUDIO_RESERVED_SAMPLE_RATE_INDEX = 0b11


class AudioConversionError(RuntimeError):
    """Raised when an audio file cannot be decoded or chunked."""


class _ChunkBuffer:
    """Hold bounded PCM and split it at nearby silence when it grows full."""

    def __init__(self) -> None:
        """Initialize a buffer at absolute sample zero."""
        self.pcm = bytearray()
        self.start_samples = 0
        self.total_samples = 0
        self.max_samples = int(MAX_CHUNK_SECONDS * WHISPER_SAMPLE_RATE)
        self.max_bytes = self.max_samples * 2
        self.spans: deque[tuple[int, bool]] = deque()

    @property
    def has_samples(self) -> bool:
        """Return whether any decoded or gap samples have been retained."""
        return self.total_samples > 0

    def append_pcm(self, pcm: bytes) -> Iterator[tuple[float, bytes]]:
        """Append decoded PCM and yield full chunks as needed."""
        if pcm:
            self.pcm.extend(pcm)
            samples = len(pcm) // 2
            self.total_samples += samples
            self._append_span(samples, is_decoded=True)
            yield from self._emit_ready()

    def append_silence(self, samples: int) -> Iterator[tuple[float, bytes]]:
        """Append a long packet gap without creating an unbounded zero buffer."""
        while samples > 0:
            buffered_samples = len(self.pcm) // 2
            room = self.max_samples - buffered_samples
            count = min(samples, room + 1)
            self.pcm.extend(bytes(count * 2))
            self.total_samples += count
            self._append_span(count, is_decoded=False)
            samples -= count
            yield from self._emit_ready()

    def finish(self) -> Iterator[tuple[float, bytes]]:
        """Yield the final partial chunk at true decoder EOF."""
        if self.pcm and any(is_decoded for _, is_decoded in self.spans):
            start = self.start_samples / WHISPER_SAMPLE_RATE
            yield start, _wav_bytes(bytes(self.pcm))

    def _emit_ready(self) -> Iterator[tuple[float, bytes]]:
        while len(self.pcm) > self.max_bytes:
            size = min(self._cut_samples(), len(self.pcm) // 2)
            start = self.start_samples / WHISPER_SAMPLE_RATE
            chunk = bytes(self.pcm[: size * 2])
            has_decoded_audio = self._consume_spans(size)
            del self.pcm[: size * 2]
            self.start_samples += size
            if has_decoded_audio:
                yield start, _wav_bytes(chunk)

    def _append_span(self, samples: int, *, is_decoded: bool) -> None:
        """Track decoded audio separately from silence for missing packets."""
        if self.spans and self.spans[-1][1] == is_decoded:
            previous_samples, _ = self.spans[-1]
            self.spans[-1] = (previous_samples + samples, is_decoded)
        else:
            self.spans.append((samples, is_decoded))

    def _consume_spans(self, samples: int) -> bool:
        """Consume a PCM prefix and report whether it held decoded audio."""
        has_decoded_audio = False
        while samples:
            span_samples, is_decoded = self.spans.popleft()
            consumed = min(samples, span_samples)
            has_decoded_audio = has_decoded_audio or is_decoded
            if consumed < span_samples:
                self.spans.appendleft((span_samples - consumed, is_decoded))
            samples -= consumed
        return has_decoded_audio

    def _cut_samples(self) -> int:
        """Choose a nearby silent sample, or the target grid sample."""
        search_start = int(
            (CHUNK_SECONDS - CHUNK_TOLERANCE) * WHISPER_SAMPLE_RATE,
        )
        search_end = min(
            int((CHUNK_SECONDS + CHUNK_TOLERANCE) * WHISPER_SAMPLE_RATE),
            len(self.pcm) // 2,
        )
        window = bytes(self.pcm[search_start * 2 : search_end * 2])
        candidates = _silence_midpoints(
            window,
            CHUNK_SECONDS - CHUNK_TOLERANCE,
        )
        if not candidates:
            return int(CHUNK_SECONDS * WHISPER_SAMPLE_RATE)
        boundary = min(candidates, key=lambda point: abs(point - CHUNK_SECONDS))
        return round(boundary * WHISPER_SAMPLE_RATE)


class _FrameResampler:
    """Resample consecutive frames with matching source formats."""

    def __init__(self) -> None:
        """Start without an active source format."""
        self.resampler: av.AudioResampler | None = None
        self.signature: tuple[int, str, str] | None = None

    def append(
        self,
        frame: av.AudioFrame,
        chunk_buffer: _ChunkBuffer,
        source: Path,
    ) -> Iterator[tuple[float, bytes]]:
        """Flush on format changes before appending the next frame."""
        signature = (frame.sample_rate, frame.layout.name, frame.format.name)
        if self.resampler is not None and signature != self.signature:
            yield from self.flush(chunk_buffer, source)
        if self.resampler is None:
            self.resampler = _new_resampler()
            self.signature = signature
        try:
            pcm_chunks = _resampled_bytes(self.resampler, frame)
        except (TypeError, ValueError) as exc:
            msg = f"failed to resample decoded audio from {source}: {exc}"
            raise AudioConversionError(msg) from exc
        for pcm in pcm_chunks:
            yield from chunk_buffer.append_pcm(pcm)

    def flush(
        self,
        chunk_buffer: _ChunkBuffer,
        source: Path,
    ) -> Iterator[tuple[float, bytes]]:
        """Append delayed samples and clear the active source format."""
        if self.resampler is None:
            return
        resampler = self.resampler
        self.resampler = None
        self.signature = None
        try:
            pcm_chunks = _resampled_bytes(resampler, None)
        except (TypeError, ValueError) as exc:
            msg = f"failed to flush decoded audio from {source}: {exc}"
            raise AudioConversionError(msg) from exc
        for pcm in pcm_chunks:
            yield from chunk_buffer.append_pcm(pcm)


class _AudioChunkStream:
    """One-pass audio chunks with the decoded file's final timeline length."""

    def __init__(self, source: Path) -> None:
        """Create a stream whose total duration is set when decoding ends."""
        self._source = source
        self.duration_seconds: float | None = None

    def __iter__(self) -> Iterator[tuple[float, bytes]]:
        """Create a one-shot iterator without retaining its generator."""
        return _iter_wav_chunks(self._source, self)


def iter_wav_chunks(source: Path) -> _AudioChunkStream:
    """Decode once into bounded chunks and retain the full timeline duration."""
    return _AudioChunkStream(source)


def _iter_wav_chunks(
    source: Path,
    chunk_stream: _AudioChunkStream,
) -> Iterator[tuple[float, bytes]]:
    """Decode ``source`` once and yield absolute-start, in-memory WAV chunks.

    Decoded PCM stays in a bounded buffer while the MP3 demuxer and decoder
    advance sequentially. Undecodable packets with a valid MPEG audio header
    are represented by silence of their packet duration.
    """
    try:
        with av.open(str(source)) as container:
            if not container.streams.audio:
                msg = f"{source} contains no audio stream"
                raise AudioConversionError(msg)
            stream = container.streams.audio[0]
            if stream.time_base is None:
                msg = f"{source} reports no timebase"
                raise AudioConversionError(msg)

            yield from _iter_stream_chunks(
                source,
                container.demux(stream),
                stream,
                chunk_stream,
            )

    except av.FFmpegError as exc:
        msg = f"failed to decode {source}: {exc}"
        raise AudioConversionError(msg) from exc


def _iter_stream_chunks(
    source: Path,
    packets: Iterator[av.Packet[AudioStream]],
    stream: AudioStream,
    chunk_stream: _AudioChunkStream,
) -> Iterator[tuple[float, bytes]]:
    """Resample decoded packet groups and emit their bounded WAV chunks."""
    chunk_buffer = _ChunkBuffer()
    resampler = _FrameResampler()
    saw_decoded_frame = False
    for frames, gap_samples in _iter_packet_results(packets, stream, source):
        if frames:
            saw_decoded_frame = True
        if gap_samples and saw_decoded_frame:
            yield from _append_gap(
                chunk_buffer,
                resampler,
                round(gap_samples),
                source,
            )
        if not frames:
            continue
        for frame in frames:
            yield from resampler.append(frame, chunk_buffer, source)

    if not saw_decoded_frame:
        msg = f"{source} contains no decodable audio"
        raise AudioConversionError(msg)
    yield from resampler.flush(chunk_buffer, source)
    if not chunk_buffer.has_samples:
        msg = f"{source} contains no decodable audio"
        raise AudioConversionError(msg)
    chunk_stream.duration_seconds = chunk_buffer.total_samples / WHISPER_SAMPLE_RATE
    yield from chunk_buffer.finish()


def _iter_packet_results(
    packets: Iterator[av.Packet[AudioStream]],
    stream: AudioStream,
    source: Path,
) -> Iterator[tuple[list[av.AudioFrame], Fraction]]:
    """Attach missing packet duration to the next valid decoded frames."""
    pending_gap_samples = Fraction(0)
    for packet in packets:
        frames, gap_samples = _decode_packet(packet, stream, source)
        if gap_samples:
            pending_gap_samples += gap_samples
        elif frames:
            yield frames, pending_gap_samples
            pending_gap_samples = Fraction(0)
    if pending_gap_samples:
        yield [], pending_gap_samples


def _decode_packet(
    packet: av.Packet[AudioStream],
    stream: AudioStream,
    source: Path,
) -> tuple[list[av.AudioFrame], Fraction]:
    """Decode one packet, returning its duration only for damaged MP3 frames."""
    try:
        return packet.decode(), Fraction(0)
    except av.error.InvalidDataError as exc:
        if not packet.size:
            return [], Fraction(0)
        if not _is_valid_mpeg_audio_header(
            bytes(packet)[:4],
            stream.codec_context.sample_rate,
        ):
            return [], Fraction(0)
        if packet.duration and packet.duration > 0:
            time_base = packet.time_base or stream.time_base
            if time_base is None:
                msg = f"{source} reports no packet timebase"
                raise AudioConversionError(msg) from exc
            gap_samples = (
                Fraction(packet.duration)
                * Fraction(str(time_base))
                * WHISPER_SAMPLE_RATE
            )
            return [], gap_samples
        frame_size = stream.codec_context.frame_size
        sample_rate = stream.codec_context.sample_rate
        if frame_size <= 0 or sample_rate <= 0:
            msg = f"cannot preserve the duration of an undecodable packet in {source}"
            raise AudioConversionError(msg) from exc
        return [], Fraction(frame_size * WHISPER_SAMPLE_RATE, sample_rate)


def _is_valid_mpeg_audio_header(header: bytes, sample_rate: int) -> bool:
    """Check an MPEG Layer III frame header against the stream sample rate."""
    if len(header) < MPEG_AUDIO_HEADER_SIZE:
        return False
    bits = int.from_bytes(header[:MPEG_AUDIO_HEADER_SIZE], "big")
    if bits & MPEG_AUDIO_SYNC_MASK != MPEG_AUDIO_SYNC_MASK:
        return False

    version = (bits >> 19) & 0b11
    layer = (bits >> 17) & 0b11
    bit_rate_index = (bits >> 12) & 0b1111
    sample_rate_index = (bits >> 10) & 0b11
    if (
        version == 0b01
        or layer != 0b01
        or bit_rate_index == MPEG_AUDIO_RESERVED_BITRATE_INDEX
        or sample_rate_index == MPEG_AUDIO_RESERVED_SAMPLE_RATE_INDEX
    ):
        return False

    base_rates = (44_100, 48_000, 32_000)
    version_divisors = {0b11: 1, 0b10: 2, 0b00: 4}
    frame_rate = base_rates[sample_rate_index] // version_divisors[version]
    return frame_rate == sample_rate


def _append_gap(
    chunk_buffer: _ChunkBuffer,
    resampler: _FrameResampler,
    samples: int,
    source: Path,
) -> Iterator[tuple[float, bytes]]:
    """Flush delayed PCM before appending the missing packet duration."""
    yield from resampler.flush(chunk_buffer, source)
    yield from chunk_buffer.append_silence(samples)


def _new_resampler() -> av.AudioResampler:
    """Return the output resampler used for every continuous audio region."""
    return av.AudioResampler(
        format="s16",
        layout="mono",
        rate=WHISPER_SAMPLE_RATE,
    )


def _resampled_bytes(
    resampler: av.AudioResampler,
    frame: av.AudioFrame | None,
) -> list[bytes]:
    """Resample one frame (None flushes) and return its PCM byte chunks."""
    resampled = resampler.resample(frame)
    if resampled is None:
        return []
    frames = resampled if isinstance(resampled, list) else [resampled]
    # bytes(plane) over-reads buffer alignment padding, so cut to samples.
    return [bytes(rf.planes[0])[: rf.samples * 2] for rf in frames]


def _silence_midpoints(pcm: bytes, window_start: float) -> list[float]:
    """Return absolute times of silent windows of SILENCE_MIN_SECONDS.

    A window is silent when its peak absolute sample stays below
    SILENCE_THRESHOLD. Samples are little-endian s16; all supported
    platforms are little-endian, so ``array("h")`` reads them natively.
    """
    samples = array.array("h", pcm)
    size = int(WHISPER_SAMPLE_RATE * SILENCE_MIN_SECONDS)
    midpoints: list[float] = []

    def add_run(start: int, end: int) -> None:
        if end - start < size:
            return
        last_start = end - size
        last_sampled: int | None = None
        for sample_start in range(start, last_start + 1, size // 2):
            midpoint = window_start + (sample_start + size / 2) / WHISPER_SAMPLE_RATE
            midpoints.append(midpoint)
            last_sampled = sample_start
        if last_sampled != last_start:
            midpoint = window_start + (last_start + size / 2) / WHISPER_SAMPLE_RATE
            midpoints.append(midpoint)

    quiet_start: int | None = None
    for offset, sample in enumerate(samples):
        if abs(sample) < SILENCE_THRESHOLD:
            if quiet_start is None:
                quiet_start = offset
        elif quiet_start is not None:
            add_run(quiet_start, offset)
            quiet_start = None
    if quiet_start is not None and len(samples) - quiet_start >= size:
        add_run(quiet_start, len(samples))
    return midpoints


def _wav_bytes(pcm: bytes) -> bytes:
    """Wrap raw s16 mono 16 kHz PCM in a canonical WAV byte string."""
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        WAV_HEADER_SIZE - 8 + len(pcm),
        b"WAVE",
        b"fmt ",
        16,  # fmt chunk size
        1,  # PCM
        1,  # mono
        WHISPER_SAMPLE_RATE,
        WHISPER_SAMPLE_RATE * 2,  # byte rate
        2,  # block align
        16,  # bits per sample
        b"data",
        len(pcm),
    )
    return header + pcm
