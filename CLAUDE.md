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
WAV headers and payloads exist only in memory, and only the transcript output
file (`.vtt`, `.srt`, etc.) is written.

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
