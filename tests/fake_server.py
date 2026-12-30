"""A stand-in for the whisper.cpp server that keeps fields after a failure."""

from __future__ import annotations

import array
import re

import httpx

from whisper_transcribe.audio import WAV_HEADER_SIZE, WHISPER_SAMPLE_RATE
from whisper_transcribe.client import WhisperClient

DETECTION_SAMPLES = 30 * WHISPER_SAMPLE_RATE
# whisper.cpp gets no spectrogram frames from this many samples or fewer.
UNDETECTABLE_SAMPLES = 40

_FIELD_RE = re.compile(rb'name="(\w+)"\r\n\r\n(.*?)\r\n--', re.DOTALL)
_DEFAULTS = {
    "language": "en",
    "response_format": "json",
    "detect_language": "false",
}


def wav(*spans: tuple[float, int]) -> bytes:
    """Return a WAV made of (seconds, constant sample value) spans."""
    pcm = array.array("h")
    for seconds, value in spans:
        pcm.extend([value] * round(seconds * WHISPER_SAMPLE_RATE))
    return bytes(WAV_HEADER_SIZE) + pcm.tobytes()


class FakeServer:
    """Recognize languages by sample value and keep fields until a success."""

    def __init__(
        self,
        probabilities: dict[int, dict[str, float]],
        *,
        broken_detection: bool = False,
    ) -> None:
        """Map sample values to language probabilities."""
        self.probabilities = probabilities
        self.broken_detection = broken_detection
        self.params = dict(_DEFAULTS)
        self.detections: list[dict[str, str]] = []
        self.detected_seconds: list[float] = []
        self.transcriptions: list[dict[str, str]] = []

    def client(self) -> WhisperClient:
        """Return a client connected to this server."""
        transport = httpx.MockTransport(self.handle)
        return WhisperClient(client=httpx.Client(transport=transport))

    def handle(self, request: httpx.Request) -> httpx.Response:
        """Answer like server.cpp: fields are reset only after a success."""
        body = request.read()
        _, _, upload = body.partition(b"audio/wav\r\n\r\n")
        audio, _, _ = upload.rpartition(b"\r\n--")
        head = body.replace(audio, b"")
        sent = {k.decode(): v.decode() for k, v in _FIELD_RE.findall(head)}
        self.params.update(sent)
        params = dict(self.params)
        detecting = params["detect_language"] == "true"
        samples = array.array("h", audio[WAV_HEADER_SIZE:])
        if detecting:
            self.detections.append(sent)
            self.detected_seconds.append(len(samples) / WHISPER_SAMPLE_RATE)
        else:
            self.transcriptions.append(sent)
        needs_language = detecting or params["language"] == "auto"
        if (detecting and self.broken_detection) or (
            needs_language and len(samples) <= UNDETECTABLE_SAMPLES
        ):
            return httpx.Response(500, json={"error": "failed to process audio"})
        self.params = dict(_DEFAULTS)
        text = "" if detecting else "Hello world."
        if params["response_format"] == "vtt":
            cue = f"00:00:00.000 --> 00:00:01.000\n{text}\n" if text else ""
            return httpx.Response(200, text=f"WEBVTT\n\n{cue}")
        response: dict[str, object] = {"text": text}
        if params["response_format"] == "verbose_json":
            response["language_probabilities"] = self.probabilities[samples[0]]
        return httpx.Response(200, json=response)
