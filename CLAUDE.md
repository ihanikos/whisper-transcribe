# whisper-transcribe

Batch-transcribes .mp3/.MP3 files via the local whisper.cpp server.

## Architecture

- `audio.py` — one sequential in-process PyAV decode; bounded silence-aligned chunks
- `client.py` — thin httpx wrapper for the `/inference` endpoint
- `core.py` — orchestration: find, chunk, transcribe, merge timestamps, write
- `__main__.py` — argparse CLI + rich summary table
- `logging_config.py` — stderr logging and rotating JSONL execution log

## Key invariants

**No temporary wav file is ever written to disk.**

**Memory stays bounded regardless of recording length.** PyAV decodes the
MP3 once in order. A bounded PCM buffer yields chunks at nearby silence, or
at the five-minute grid when no silence is available. The final buffer is
yielded only at decoder EOF. Undecodable packets with a valid MPEG audio
header add silence for one frame using the rate from that header. For standard
bitrates, the packet size must match the header-derived frame length. Damage
that destroys frame headers has no knowable duration, so later audio can move
earlier. A file with no decodable packet fails. Gap-only chunks are skipped
while their time remains in the file timeline, including the total duration
reported by JSON output.
WAV headers and payloads exist only in memory. Only the transcript output file
(`.vtt`, `.srt`, etc.) is written. It is first written as a hidden `.tmp` file in
the same folder and then moved into place, so a failed write leaves no partial
transcript and keeps the old one.

**Every chunk is sent with a language.** whisper.cpp treats each request
independently and assumes English when no language is given. With the default
`--language auto`, `core.py` asks the server to detect the language in up to
four 30-second windows spread over each chunk, from its start to its end, and
uses the first result with a probability of at least 0.95. Audio shorter than
one second is not sent for detection. Music, silence, and noise score lower than
speech. If no window is certain, the previous chunk's language is kept. An
explicit `--language CODE` is checked against `LANGUAGES` in the CLI, because
the server answers 200 with an unusable transcript for an unknown code.

**Requests do not inherit fields.** The server keeps the fields of a failed
request and applies them to the next request, from any client. `client.py`
therefore sends every field that selects the audio range or the output, such as
`detect_language=false`. Audio is padded to 100 ms, because whisper.cpp fails on
shorter input.

**Requests carry no text context.** `max_context=0` stops whisper.cpp from
prompting each 30-second decoding step with the text before it. With context, the
model got stuck repeating phrases and added text for the short tail before a
chunk boundary.

**Merged cue times stay inside their chunk.** The server can report an end
beyond the audio it was sent, so times are capped at the end of the chunk's
audio. A cue that starts after that end keeps its text: it gets the last half
second of the chunk, and earlier cues make room but keep at least as much. A
file that fits in one request keeps the server's times.

## Execution logs

The CLI writes structured JSON Lines logs to the per-user log directory chosen
by `platformdirs`. Run `whisper-transcribe --help` to see the resolved path.
See [docs/structured-logging.md](docs/structured-logging.md) for the format,
rotation policy, retention, and error lookup command.

## Dev commands

```bash
hatch run test        # run all tests
hatch run lint        # ruff check
hatch run format      # ruff format
hatch run typecheck   # mypy --strict
hatch run run         # run CLI
```

## Install

```bash
pipx install .          # first install
pipx install --force .  # reinstall after changes
```
