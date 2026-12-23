"""Tiny mp3 generator for tests — encodes via PyAV, needs no external tools."""

from __future__ import annotations

from typing import TYPE_CHECKING

import av

if TYPE_CHECKING:
    from pathlib import Path

RATE = 44_100
AMPLITUDE = 12_000  # well above the silence threshold
_FRAME_BYTES = 2048
_FRAME_SAMPLES = _FRAME_BYTES // 2
_SQUARE_WAVE = AMPLITUDE.to_bytes(2, "little", signed=True) * 20 + (
    (-AMPLITUDE).to_bytes(2, "little", signed=True) * 20
)


def write_mp3(
    path: Path,
    segments: list[tuple[float, bool]],
    *,
    bit_rate: int | None = None,
    audio_format: tuple[int, str] = (RATE, "mono"),
    include_metadata: bool = True,
) -> float:
    """Write an MP3 of ``(seconds, silent)`` segments and return its duration."""
    sample_rate, layout = audio_format
    container = av.open(
        str(path),
        "w",
        options={
            "write_xing": str(int(include_metadata)),
            "id3v2_version": "4" if include_metadata else "0",
        },
    )
    stream = container.add_stream("libmp3lame", rate=sample_rate)
    stream.codec_context.layout = layout
    if bit_rate is not None:
        stream.codec_context.bit_rate = bit_rate
    channels = len(av.AudioLayout(layout).channels)
    total_samples = 0
    for seconds, silent in segments:
        segment_samples = int(seconds * sample_rate)
        for offset in range(0, segment_samples, _FRAME_SAMPLES):
            samples = min(_FRAME_SAMPLES, segment_samples - offset)
            chunk = _pcm(samples, silent=silent, offset=offset, channels=channels)
            frame = av.AudioFrame(format="s16", layout=layout, samples=samples)
            frame.planes[0].update(chunk)
            frame.sample_rate = sample_rate
            frame.pts = total_samples + offset
            for packet in stream.encode(frame):
                container.mux(packet)
        total_samples += segment_samples
    for packet in stream.encode(None):
        container.mux(packet)
    container.close()
    return total_samples / sample_rate


def corrupt_mp3_packets(
    path: Path,
    *,
    start: float = 0.0,
    end: float | None = None,
) -> int:
    """Corrupt packet payloads whose timestamps fall in ``[start, end)``."""
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        packets = [
            (packet.pos, packet.size)
            for packet in container.demux(stream)
            if packet.size
            and packet.pos is not None
            and packet.pts is not None
            and float(packet.pts * stream.time_base) >= start
            and (end is None or float(packet.pts * stream.time_base) < end)
        ]
    contents = bytearray(path.read_bytes())
    for position, size in packets:
        contents[position + 4 : position + size] = b"\xff" * (size - 4)
    path.write_bytes(contents)
    return len(packets)


def _pcm(count: int, *, silent: bool, offset: int, channels: int) -> bytes:
    """Return square-wave PCM, or silence, for one encoder frame."""
    if silent:
        return bytes(count * channels * 2)
    mono = _square_wave_chunk(count, offset)
    if channels == 1:
        return mono
    return b"".join(
        mono[index : index + 2] * channels for index in range(0, len(mono), 2)
    )


def _square_wave_chunk(count: int, offset: int) -> bytes:
    """Return a repeating 40-sample square wave without per-sample packing."""
    phase = offset % 40
    pattern = _SQUARE_WAVE[phase * 2 :] + _SQUARE_WAVE[: phase * 2]
    cycles, remainder = divmod(count, 40)
    return pattern * cycles + pattern[: remainder * 2]
