"""CLI entry point for batch mp3 transcription via a whisper.cpp server."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import structlog
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from whisper_transcribe.client import (
    AUTO_LANGUAGE,
    DEFAULT_SERVER_URL,
    LANGUAGES,
    WhisperClient,
)
from whisper_transcribe.core import (
    SUPPORTED_FORMATS,
    FileResult,
    TranscribeOptions,
    transcribe_directory,
)
from whisper_transcribe.logging_config import configure_logging, get_log_file_path

console = Console()
err_console = Console(stderr=True)

EXIT_OK = 0
EXIT_FAILURES = 1
EXIT_BAD_USAGE = 2


def _build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the CLI."""
    parser = argparse.ArgumentParser(
        prog="whisper-transcribe",
        description=(
            "Transcribe every .mp3 in a directory via a local whisper.cpp "
            "server, writing one transcript per file."
        ),
        epilog=f"Execution log: {get_log_file_path()}",
    )
    parser.add_argument(
        "directory",
        nargs="?",
        type=Path,
        default=Path(),
        help="directory to scan for .mp3 files (default: current directory)",
    )
    parser.add_argument(
        "-f",
        "--format",
        dest="response_format",
        choices=SUPPORTED_FORMATS,
        default="vtt",
        help="transcript format (default: vtt)",
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="recurse into subdirectories",
    )
    parser.add_argument(
        "--server",
        default=DEFAULT_SERVER_URL,
        help=f"whisper.cpp server URL (default: {DEFAULT_SERVER_URL})",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="sampling temperature (default: 0.0)",
    )
    parser.add_argument(
        "-l",
        "--language",
        type=str.lower,
        choices=(AUTO_LANGUAGE, *LANGUAGES),
        default=AUTO_LANGUAGE,
        metavar="CODE",
        help="spoken language code, such as en or fi (default: auto-detect)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="overwrite existing transcripts (default: skip them)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="enable debug logging",
    )
    return parser


def _render_summary(results: list[FileResult]) -> None:
    """Print a per-file results table and a one-line tally to stdout."""
    table = Table(title="Transcription results")
    table.add_column("File", overflow="fold")
    table.add_column("Status")
    table.add_column("Output / detail", overflow="fold")
    status_style = {"written": "green", "skipped": "yellow", "failed": "red"}
    for result in results:
        detail = result.detail or str(result.output)
        table.add_row(
            escape(result.source.name),
            f"[{status_style[result.status]}]{result.status}[/]",
            escape(detail),
        )
    console.print(table)
    tally = dict.fromkeys(status_style, 0)
    for result in results:
        tally[result.status] += 1
    console.print(
        f"[green]{tally['written']} written[/], "
        f"[yellow]{tally['skipped']} skipped[/], "
        f"[red]{tally['failed']} failed[/]",
    )


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    args = _build_parser().parse_args(argv)
    log_file_error = configure_logging(verbose=args.verbose)
    if log_file_error is not None:
        err_console.print(
            f"[yellow]warning:[/] could not write execution log to "
            f"{get_log_file_path()}: {log_file_error}",
        )

    directory: Path = args.directory
    if not directory.is_dir():
        structlog.get_logger(__name__).error(
            "invalid_directory",
            directory=str(directory),
        )
        err_console.print(f"[red]error:[/] not a directory: {directory}")
        return EXIT_BAD_USAGE

    options = TranscribeOptions(
        response_format=args.response_format,
        temperature=args.temperature,
        language=args.language,
        recursive=args.recursive,
        overwrite=args.overwrite,
    )
    with WhisperClient(args.server) as client:
        results = transcribe_directory(directory, client, options)

    if not results:
        console.print(f"No .mp3 files found in {directory}")
        return EXIT_OK

    _render_summary(results)
    failed = any(result.status == "failed" for result in results)
    return EXIT_FAILURES if failed else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
