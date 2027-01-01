"""End-to-end tests for the whisper-transcribe CLI."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import httpx
import pytest

from tests.mp3gen import write_mp3
from whisper_transcribe.__main__ import EXIT_BAD_USAGE, EXIT_FAILURES, EXIT_OK, main
from whisper_transcribe.audio import MAX_CHUNK_SECONDS

CANNED_VTT = "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nHello world.\n"


@pytest.fixture()
def _mock_server(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Stub the HTTP transport and record the language of each transcription."""
    requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.read()
        if b'name="detect_language"\r\n\r\ntrue\r\n' in body:
            return httpx.Response(200, json={"language_probabilities": {"fi": 0.99}})
        _, _, language = body.partition(b'name="language"\r\n\r\n')
        requests.append(language.partition(b"\r\n")[0].decode())
        return httpx.Response(200, text=CANNED_VTT)

    # capture the real class before patching to avoid infinite recursion
    real_client = httpx.Client
    monkeypatch.setattr(
        "whisper_transcribe.client.httpx.Client",
        lambda **_kw: real_client(transport=httpx.MockTransport(handler)),
    )
    return requests


def test_cli_transcribes_mp3_and_exits_zero(
    tmp_path: Path,
    _mock_server: list[str],
) -> None:
    """CLI writes a VTT file and exits 0 when transcription succeeds."""
    write_mp3(tmp_path / "audio.mp3", [(1.0, False)])
    code = main([str(tmp_path)])
    assert code == EXIT_OK
    assert (tmp_path / "audio.vtt").read_text() == CANNED_VTT


@pytest.mark.parametrize(
    ("arguments", "language"),
    [([], "fi"), (["--language", "de"], "de"), (["-l", "DE"], "de")],
)
def test_cli_transcribes_in_the_chosen_or_detected_language(
    tmp_path: Path,
    _mock_server: list[str],
    arguments: list[str],
    language: str,
) -> None:
    """The default detects the language; --language overrides it."""
    write_mp3(tmp_path / "audio.mp3", [(1.0, False)])
    assert main([str(tmp_path), *arguments]) == EXIT_OK
    assert _mock_server == [language]


def test_cli_reports_an_unknown_language_before_transcribing(
    tmp_path: Path,
    _mock_server: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An unknown code is a usage error, because the server would accept it."""
    with pytest.raises(SystemExit) as error:
        main([str(tmp_path), "--language", "xx"])
    assert error.value.code == EXIT_BAD_USAGE
    assert "'xx'" in capsys.readouterr().err
    assert _mock_server == []


def test_cli_transcribes_chunked_mp3_without_temporary_wav_files(
    tmp_path: Path,
    _mock_server: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real decoder writes only a transcript, including for chunked audio."""
    recording_dir = tmp_path / "recordings"
    recording_dir.mkdir()
    system_temp = tmp_path / "system-temp"
    system_temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(system_temp))

    mp3 = recording_dir / "long.mp3"
    duration = write_mp3(
        mp3,
        [(MAX_CHUNK_SECONDS + 12.0, False)],
        bit_rate=32_000,
    )
    assert duration > MAX_CHUNK_SECONDS

    log_file = tmp_path / "whisper-transcribe.log"
    writes: list[Path] = []
    audit_active = True

    def audit_open(event: str, args: tuple[object, ...]) -> None:
        if not audit_active or event != "open" or len(args) < 3:
            return
        path, mode, flags = args[:3]
        is_write_mode = isinstance(mode, str) and any(c in mode for c in "wax+")
        is_write_flag = isinstance(flags, int) and bool(
            flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND),
        )
        if (is_write_mode or is_write_flag) and isinstance(path, (str, os.PathLike)):
            writes.append(Path(path).resolve())

    monkeypatch.setattr(
        "whisper_transcribe.logging_config.get_log_file_path",
        lambda: log_file,
    )
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    sys.addaudithook(audit_open)
    try:
        code = main([str(recording_dir)])
    finally:
        audit_active = False

    assert code == EXIT_OK
    assert len(_mock_server) > 1
    (temporary,) = set(writes) - {log_file.resolve()}
    assert temporary.parent == recording_dir.resolve()
    assert temporary.suffix == ".tmp"
    assert {path.name for path in recording_dir.iterdir()} == {"long.mp3", "long.vtt"}
    assert list(system_temp.iterdir()) == []


def test_cli_exits_bad_usage_for_nonexistent_directory() -> None:
    """CLI exits EXIT_BAD_USAGE when the directory argument does not exist."""
    code = main(["/nonexistent/path/that/cannot/exist"])
    assert code == EXIT_BAD_USAGE


def test_cli_reports_no_mp3s_and_exits_zero(tmp_path: Path) -> None:
    """CLI exits 0 and prints a message when no mp3 files are found."""
    code = main([str(tmp_path)])
    assert code == EXIT_OK


def test_cli_exits_one_when_a_file_fails(
    tmp_path: Path,
    _mock_server: list[str],
) -> None:
    """CLI exits EXIT_FAILURES when an mp3 cannot be decoded."""
    (tmp_path / "audio.mp3").write_bytes(b"not an mp3")
    code = main([str(tmp_path)])
    assert code == EXIT_FAILURES


def test_cli_summary_shows_file_names_and_errors_literally(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Square brackets in names and server errors are text, not markup."""
    write_mp3(tmp_path / "a[b].mp3", [(1.0, False)])
    error = httpx.Response(500, text="[/oops]")
    client = httpx.Client(transport=httpx.MockTransport(lambda _request: error))
    monkeypatch.setattr("whisper_transcribe.client.httpx.Client", lambda **_kw: client)
    assert main([str(tmp_path)]) == EXIT_FAILURES
    summary = capsys.readouterr().out
    assert "a[b].mp3" in summary
    assert "[/oops]" in summary


def test_cli_skips_existing_transcripts_by_default(
    tmp_path: Path,
    _mock_server: list[str],
) -> None:
    """CLI leaves existing transcripts untouched without --overwrite."""
    write_mp3(tmp_path / "audio.mp3", [(1.0, False)])
    vtt = tmp_path / "audio.vtt"
    vtt.write_text("existing content")
    main([str(tmp_path)])
    assert vtt.read_text() == "existing content"
