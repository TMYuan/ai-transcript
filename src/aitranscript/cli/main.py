"""CLI interface for aitranscript

Provides commands for video/audio transcription with VAD + Whisper, and for
translation to Traditional Chinese.

Usage:
    aitranscript transcribe video.mp4
    aitranscript transcribe audio.wav -o output.srt --model tiny
    aitranscript transcribe video.mp4 --format vtt --device cpu
    aitranscript transcribe video.mp4 --translate
    aitranscript transcribe films/ --translate
    aitranscript translate video.srt
"""

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Optional

import click
from rich.console import Console
from rich.markup import escape
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from aitranscript.models.config import (
    MODEL_SIZES,
    ASRConfig,
    PipelineConfig,
    TranslationConfig,
)
from aitranscript.pipeline.transcription_pipeline import (
    BatchItem,
    PipelineError,
    TranscriptionPipeline,
    default_subtitle_path,
    default_translation_path,
    find_media_files,
    translate_file,
)

console = Console()

# An environment variable, because other users can see command-line arguments.
API_KEY_VARIABLE = "AITRANSCRIPT_API_KEY"


def translation_options(command: Callable) -> Callable:
    """Add the options that choose the translation model"""
    options = [
        click.option(
            "--translation-model",
            type=click.Path(dir_okay=False, path_type=Path),
            default=TranslationConfig.model_path,
            envvar="AITRANSCRIPT_TRANSLATION_MODEL",
            show_default=True,
            show_envvar=True,
            help="GGUF file for llama-server",
        ),
        click.option(
            "--llama-server",
            type=click.Path(dir_okay=False, path_type=Path),
            default=TranslationConfig.server_path,
            envvar="AITRANSCRIPT_LLAMA_SERVER",
            show_default=True,
            show_envvar=True,
            help="The llama-server program, which runs during the translation",
        ),
        click.option(
            "--api-url",
            help="Use a running OpenAI-compatible service instead of llama-server, "
            "for example http://127.0.0.1:8080/v1. The subtitles are sent to it. "
            f"Its key is read from {API_KEY_VARIABLE}",
        ),
        click.option("--api-model", help="Model name to send to --api-url"),
    ]
    for option in reversed(options):
        command = option(command)
    return command


def make_translation_config(
    translation_model: Path,
    llama_server: Path,
    api_url: Optional[str],
    api_model: Optional[str],
) -> TranslationConfig:
    """Build the configuration from the values of translation_options"""
    return TranslationConfig(
        server_path=llama_server,
        model_path=translation_model,
        api_url=api_url,
        api_model=api_model,
        api_key=os.environ.get(API_KEY_VARIABLE),
    )


def set_log_level(level: int) -> None:
    """Set the level of all aitranscript loggers, which exist after the import"""
    for logger_name in logging.root.manager.loggerDict:
        if logger_name.startswith("aitranscript"):
            logger_obj = logging.getLogger(logger_name)
            logger_obj.setLevel(level)
            # Also configure all handlers
            for handler in logger_obj.handlers:
                handler.setLevel(level)


@contextmanager
def show_status(text: str, quiet: bool) -> Iterator[Callable[[str], None]]:
    """Show a spinner with a text, and yield a function that changes the text"""
    if quiet:
        yield lambda _: None
        return
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task(escape(text), total=None)
        yield lambda new_text: progress.update(task, description=escape(new_text))


@click.group()
@click.version_option(version="0.1.0", prog_name="aitranscript")
@click.pass_context
def cli(ctx):
    """AI-powered video transcription with Whisper and VAD

    Generate accurate subtitles from video or audio files.

    \b
    Examples:
        aitranscript transcribe video.mp4
        aitranscript transcribe audio.wav -o output.srt
        aitranscript transcribe video.mp4 --model tiny --device cpu
        aitranscript transcribe /mnt/d/films --translate
    """
    ctx.ensure_object(dict)


def print_summary(items: list[BatchItem]) -> None:
    """Print what happened to each file of a folder"""
    colors = {"done": "green", "skipped": "yellow", "failed": "red"}
    table = Table("File", "Result", "Time")
    for item in items:
        minutes, seconds = divmod(round(item.processing_time_seconds), 60)
        table.add_row(
            escape(item.input_path.name),
            f"[{colors[item.status]}]{item.status.capitalize()}: "
            f"{escape(item.message)}[/]",
            "" if item.status == "skipped" else f"{minutes}:{seconds:02d}",
        )
    console.print(table)
    console.print(
        ", ".join(
            f"{sum(item.status == status for item in items)} {status}"
            for status in colors
        )
    )


def transcribe_file(
    pipeline: TranscriptionPipeline,
    input_path: Path,
    output: Optional[str],
    quiet: bool,
) -> None:
    """Transcribe one file and print the result"""
    if output is None:
        output = default_subtitle_path(input_path, pipeline.config.output_format)
        # It can be a subtitle file that came with the video.
        if output.exists():
            raise FileExistsError(
                f"{output} already exists. Use -o to replace it or to "
                f"choose another path."
            )

    with show_status(f"Transcribing {input_path.name}...", quiet) as status:
        result = pipeline.process(input_path, output, on_status=status)
    if not result.success:
        raise PipelineError(result.error)

    console.print("[green]✅ Success![/green]")
    console.print(f"Output: {result.output_path}")
    if result.translation_path:
        console.print(f"Translation: {result.translation_path}")
    console.print(f"Language: {result.language}")
    console.print(f"Segments: {result.segment_count}")
    console.print(f"Duration: {result.duration_seconds:.1f}s")
    console.print(f"Processing time: {result.processing_time_seconds:.1f}s")


def transcribe_folder(
    pipeline: TranscriptionPipeline, folder: Path, quiet: bool
) -> bool:
    """Transcribe the video and audio files in a folder and print a summary

    Returns:
        False if a file failed
    """
    files = find_media_files(folder)
    if not files:
        raise FileNotFoundError(f"No video or audio files in {folder}")

    with show_status(f"Processing {len(files)} files...", quiet) as status:
        items = pipeline.process_batch(files, on_status=status)
    print_summary(items)
    return all(item.status != "failed" for item in items)


@cli.command()
@click.argument(
    "input_path", metavar="INPUT", type=click.Path(exists=True, path_type=Path)
)
@click.option(
    "-o",
    "--output",
    type=click.Path(),
    help="Output file path, replaced if it exists (default: NAME.srt or NAME.vtt "
    "next to INPUT, only if it does not exist yet). Not for a folder",
)
@click.option(
    "--model",
    type=click.Choice(MODEL_SIZES),
    default="turbo",
    help="Whisper model size (default: turbo)",
)
@click.option(
    "--device",
    type=click.Choice(["cuda", "cpu"]),
    default="cuda",
    help="Compute device (default: cuda)",
)
@click.option(
    "--format",
    type=click.Choice(["srt", "vtt"]),
    default="srt",
    help="Subtitle format (default: srt)",
)
@click.option("--language", help="Spoken language code (default: detect)")
@click.option(
    "--batch-size",
    type=click.IntRange(min=1),
    default=4,
    help="Audio chunks processed at once; use less if GPU memory runs out (default: 4)",
)
@click.option(
    "--translate",
    is_flag=True,
    help="Also translate to Traditional Chinese, as NAME.zh-TW.srt next to the "
    "video (replaced if it exists, except in a folder)",
)
@translation_options
@click.option("--quiet", "-q", is_flag=True, help="Minimal output (no progress bars)")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output (detailed logging)")
def transcribe(
    input_path,
    output,
    model,
    device,
    format,
    language,
    batch_size,
    translate,
    translation_model,
    llama_server,
    api_url,
    api_model,
    quiet,
    verbose,
):
    """Transcribe a video or audio file, or all of them in a folder, to subtitles

    For a folder, the subtitles are written next to each file; subfolders are not
    searched. A file is skipped if it has NAME.zh-TW.srt (with --translate) or
    NAME.srt (without). With --translate, an existing NAME.srt is translated
    without transcribing again. A file that fails doesn't stop the others.

    \b
    Examples:
        aitranscript transcribe video.mp4
        aitranscript transcribe audio.wav -o output.srt --model tiny
        aitranscript transcribe video.mp4 --format vtt --device cpu
        aitranscript transcribe video.mp4 --translate
        aitranscript transcribe /mnt/d/films --translate
    """

    # Without --verbose, hide INFO messages because they break up the spinner
    set_log_level(logging.DEBUG if verbose else logging.WARNING)

    is_folder = input_path.is_dir()
    if is_folder and output:
        raise click.BadOptionUsage(
            "output",
            "-o can't be used with a folder: the subtitles are written next to "
            "each file.",
        )

    all_done = True
    try:
        config = PipelineConfig(
            asr=ASRConfig(
                model_size=model,
                device=device,
                language=language,
                batch_size=batch_size,
            ),
            translation=make_translation_config(
                translation_model, llama_server, api_url, api_model
            )
            if translate
            else None,
            output_format=format,
        )
        pipeline = TranscriptionPipeline(config)
        if is_folder:
            all_done = transcribe_folder(pipeline, input_path, quiet)
        else:
            transcribe_file(pipeline, input_path, output, quiet)
    except Exception as e:
        console.print(f"[red]❌ Error: {escape(str(e))}[/red]")
        raise click.Abort() from e

    # Outside the try, because the exception that click uses for this is caught.
    if not all_done:
        raise SystemExit(1)


@cli.command("translate")
@click.argument("input_file", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "-o",
    "--output",
    type=click.Path(),
    help="Output file path (default: NAME.zh-TW.srt next to INPUT_FILE)",
)
@translation_options
@click.option("--quiet", "-q", is_flag=True, help="Minimal output (no progress bars)")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output (detailed logging)")
def translate_command(
    input_file,
    output,
    translation_model,
    llama_server,
    api_url,
    api_model,
    quiet,
    verbose,
):
    """Translate an SRT file to Traditional Chinese

    \b
    Examples:
        aitranscript translate video.srt
        aitranscript translate video.srt -o /mnt/d/films/video.zh-TW.srt
    """
    set_log_level(logging.DEBUG if verbose else logging.WARNING)
    output = output or default_translation_path(input_file, "srt")

    try:
        config = make_translation_config(
            translation_model, llama_server, api_url, api_model
        )
        with show_status(f"Translating {Path(input_file).name}...", quiet) as status:
            count = translate_file(input_file, output, config, on_status=status)
        console.print("[green]✅ Success![/green]")
        console.print(f"Output: {output}")
        console.print(f"Segments: {count}")
    except Exception as e:
        console.print(f"[red]❌ Error: {escape(str(e))}[/red]")
        raise click.Abort() from e
