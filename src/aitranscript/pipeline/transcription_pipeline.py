"""End-to-end transcription pipeline orchestration

Provides seamless workflow from video/audio input to subtitle output.
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Optional, Union

from aitranscript.core.subtitle_generator import SubtitleGenerator
from aitranscript.core.subtitle_reader import read_srt
from aitranscript.core.transcriber import ModelManager, Transcriber
from aitranscript.core.translator import TranslationError, Translator
from aitranscript.models.config import PipelineConfig, TranslationConfig
from aitranscript.models.segment import TranscriptSegment
from aitranscript.utils.logger import get_logger
from aitranscript.utils.validators import validate_input_file, validate_output_path

logger = get_logger(__name__)

# Added to the name of the video, so that a video player finds the subtitles.
TRANSLATION_SUFFIX = ".zh-TW"

# The files that a folder is searched for. Other formats work too if FFmpeg can read
# them, but they can only be given one by one.
MEDIA_EXTENSIONS = frozenset(
    {
        *(".mp4", ".m4v", ".mkv", ".avi", ".mov", ".wmv", ".flv", ".webm"),
        *(".mpg", ".mpeg", ".ts"),
        *(".wav", ".mp3", ".flac", ".aac", ".ogg", ".opus", ".m4a"),
    }
)

StatusCallback = Callable[[str], None]

BatchStatus = Literal["done", "skipped", "failed"]


@dataclass
class PipelineResult:
    """Result of pipeline processing

    Attributes:
        success: Whether processing completed successfully
        output_path: Path to generated subtitle file
        segment_count: Number of transcript segments generated
        duration_seconds: Total duration of speech detected
        processing_time_seconds: Time taken to process
        language: Language code that was set or detected (None if failed)
        error: Error message if processing failed (None if successful)
        translation_path: Path to the translated subtitle file (None if there is no
            translation)

    Example:
        >>> result = PipelineResult(
        ...     success=True,
        ...     output_path=Path("output.srt"),
        ...     segment_count=10,
        ...     duration_seconds=30.5,
        ...     processing_time_seconds=45.2
        ... )
        >>> result.success
        True
    """

    success: bool
    output_path: Path
    segment_count: int
    duration_seconds: float
    processing_time_seconds: float
    error: Optional[str] = None
    language: Optional[str] = None
    translation_path: Optional[Path] = None


@dataclass
class BatchItem:
    """What happened to one file of a batch

    Attributes:
        input_path: The video or audio file
        status: Whether it was processed, skipped or failed
        message: The files written, the reason for skipping it, or the error
        processing_time_seconds: Time taken to process it
    """

    input_path: Path
    status: BatchStatus
    message: str
    processing_time_seconds: float


class PipelineError(Exception):
    """Raised when pipeline processing fails"""


def find_media_files(folder: Union[str, Path]) -> list[Path]:
    """Return the video and audio files in a folder, without subfolders, by name"""
    return sorted(
        path
        for path in Path(folder).iterdir()
        if path.is_file() and path.suffix.lower() in MEDIA_EXTENSIONS
    )


def default_subtitle_path(media_path: Union[str, Path], format: str) -> Path:
    """Return the path next to the video for the subtitles in the original language

    Example:
        >>> default_subtitle_path("films/movie.mp4", "srt")
        PosixPath('films/movie.srt')
    """
    media_path = Path(media_path)
    return media_path.with_name(f"{media_path.stem}.{format}")


def default_translation_path(media_path: Union[str, Path], format: str) -> Path:
    """Return the path next to the video where a video player looks for subtitles

    Example:
        >>> default_translation_path("films/movie.mp4", "srt")
        PosixPath('films/movie.zh-TW.srt')
    """
    media_path = Path(media_path)
    return media_path.with_name(f"{media_path.stem}{TRANSLATION_SUFFIX}.{format}")


def translate_file(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    config: Optional[TranslationConfig] = None,
    on_status: Optional[StatusCallback] = None,
) -> int:
    """Translate an SRT file to Traditional Chinese

    Args:
        input_path: SRT file in any language
        output_path: SRT file to write
        config: Translation settings (uses defaults if None)
        on_status: Called with a short text when the progress changes

    Returns:
        Number of subtitle lines

    Raises:
        ValidationError: If the input file does not exist
        SubtitleReaderError: If the input is not a valid SRT file
        TranslationError: If the translation fails
    """
    segments = read_srt(validate_input_file(input_path))
    output_path = validate_output_path(output_path)
    _translate_and_save(Translator(config), segments, output_path, "srt", on_status)
    return len(segments)


def _translate_and_save(
    translator: Translator,
    segments: list[TranscriptSegment],
    output_path: Path,
    format: str,
    on_status: Optional[StatusCallback],
    language: Optional[str] = None,
) -> None:
    """Translate subtitle lines and write them to a file"""

    def show_progress(done: int, total: int) -> None:
        if on_status:
            on_status(f"Translating line {done} of {total}...")

    translated = translator.translate(segments, language, show_progress)
    SubtitleGenerator().generate(translated, output_path, format=format)


class TranscriptionPipeline:
    """End-to-end transcription pipeline

    Orchestrates the complete workflow:
    1. Validate inputs
    2. Detect speech and transcribe it with Whisper
    3. Generate subtitle file (SRT or VTT)
    4. Translate to Traditional Chinese into a second file (if configured)

    Example:
        >>> pipeline = TranscriptionPipeline()
        >>> result = pipeline.process("video.mp4", "output.srt")
        >>> print(f"Processed {result.segment_count} segments")

        >>> # Custom configuration
        >>> from aitranscript.models.config import PipelineConfig, ASRConfig
        >>> config = PipelineConfig(
        ...     asr=ASRConfig(model_size="tiny", device="cpu"),
        ...     output_format="vtt"
        ... )
        >>> pipeline = TranscriptionPipeline(config)
        >>> result = pipeline.process("audio.wav", "output.vtt")
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        """Initialize transcription pipeline

        Args:
            config: Pipeline configuration (uses defaults if None)
        """
        self.config = config or PipelineConfig()
        logger.info(
            f"Pipeline initialized with {self.config.asr.model_size} "
            f"model, {self.config.output_format.upper()} output"
        )

    def process(
        self,
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        on_status: Optional[StatusCallback] = None,
    ) -> PipelineResult:
        """Process single file: video/audio → subtitles

        A translation is written next to the input file, because video players look
        for subtitles there. An existing file is replaced.

        Args:
            input_path: Path to video or audio file
            output_path: Path to output subtitle file (.srt or .vtt)
            on_status: Called with a short text when the progress changes

        Returns:
            PipelineResult with metrics and status

        Example:
            >>> pipeline = TranscriptionPipeline()
            >>> result = pipeline.process("video.mp4", "output.srt")
            >>> if result.success:
            ...     print(f"Success! {result.segment_count} segments")
            ... else:
            ...     print(f"Failed: {result.error}")
        """
        start_time = time.time()

        try:
            # 1. Validate inputs, also those of the translation, which comes last
            media_path = validate_input_file(input_path)
            output_path = validate_output_path(output_path)
            translator = None
            translation_path = None
            if self.config.translation:
                translator = Translator(self.config.translation)
                # From input_path, because media_path does not contain symbolic links.
                translation_path = validate_output_path(
                    default_translation_path(input_path, self.config.output_format)
                )
                if output_path == translation_path:
                    raise PipelineError(
                        f"The translation is saved as {translation_path}. Choose "
                        f"another output path for the subtitles in the original "
                        f"language."
                    )

            # 2. Transcription
            logger.info(f"Transcribing with {self.config.asr.model_size} model...")
            transcriber = Transcriber(
                self.config.asr, self.config.vad, self.config.subtitle
            )
            transcript = transcriber.transcribe(media_path)

            # 3. Generate subtitles
            logger.info(f"Generating {self.config.output_format.upper()} subtitles...")
            generator = SubtitleGenerator()
            generator.generate(
                transcript.segments, output_path, format=self.config.output_format
            )

            # 4. Translation
            if translator:
                # An 8 GB GPU has no room for both the Whisper and translation models.
                ModelManager.release_models()
                try:
                    _translate_and_save(
                        translator,
                        transcript.segments,
                        translation_path,
                        self.config.output_format,
                        on_status,
                        transcript.language,
                    )
                except TranslationError as e:
                    raise PipelineError(
                        f"{e}\nThe subtitles in the original language were saved: "
                        f"{output_path}"
                    ) from e

            processing_time = time.time() - start_time

            logger.info(
                f"✅ Success: {len(transcript.segments)} segments "
                f"in {processing_time:.1f}s"
            )

            return PipelineResult(
                success=True,
                output_path=output_path,
                segment_count=len(transcript.segments),
                duration_seconds=transcript.speech_seconds,
                processing_time_seconds=processing_time,
                language=transcript.language,
                translation_path=translation_path,
            )

        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            processing_time = time.time() - start_time
            return PipelineResult(
                success=False,
                output_path=Path(output_path) if output_path else Path(),
                segment_count=0,
                duration_seconds=0.0,
                processing_time_seconds=processing_time,
                error=str(e),
            )

    def process_batch(
        self,
        input_paths: list[Union[str, Path]],
        on_status: Optional[StatusCallback] = None,
    ) -> list[BatchItem]:
        """Process several files and write the subtitles next to each one

        A file whose subtitles exist already is skipped. With a translation, existing
        subtitles in the original language are translated instead of transcribing
        again: they are from a run that stopped during the translation, or they came
        with the video. A file that fails doesn't stop the others.

        With a translation, the models are loaded again for every file, because they
        don't fit on the GPU together.

        Args:
            input_paths: Video or audio files
            on_status: Called with a short text when the progress changes

        Returns:
            One BatchItem per input, in the same order
        """
        logger.info(f"Batch processing {len(input_paths)} files...")
        items = []

        for number, input_path in enumerate(input_paths, 1):
            input_path = Path(input_path)
            logger.info(f"[{number}/{len(input_paths)}] Processing {input_path}")
            prefix = f"[{number}/{len(input_paths)}] {input_path.name}: "

            def show_status(text: str, prefix: str = prefix) -> None:
                if on_status:
                    on_status(prefix + text)

            start_time = time.time()
            status, message = self._process_batch_file(input_path, show_status)
            items.append(
                BatchItem(input_path, status, message, time.time() - start_time)
            )

        done = sum(item.status == "done" for item in items)
        logger.info(f"Batch complete: {done}/{len(items)} done")
        return items

    def _process_batch_file(
        self, input_path: Path, on_status: StatusCallback
    ) -> tuple[BatchStatus, str]:
        """Process one file of a batch, unless its subtitles exist

        Returns:
            The status and the message for the BatchItem
        """
        format = self.config.output_format
        original = default_subtitle_path(input_path, format)
        translation = None
        if self.config.translation:
            translation = default_translation_path(input_path, format)
            if translation.exists():
                return "skipped", f"{translation.name} exists"

        if not original.exists():
            on_status("Transcribing...")
            result = self.process(input_path, original, on_status)
            if not result.success:
                return "failed", str(result.error)
            names = [original.name] + ([translation.name] if translation else [])
            return "done", ", ".join(names)

        if translation is None:
            return "skipped", f"{original.name} exists"
        # read_srt() can't read the other format.
        if format != "srt":
            return "failed", f"{original.name} exists, but only SRT can be translated"
        try:
            translate_file(original, translation, self.config.translation, on_status)
        except Exception as e:
            logger.error(f"Translation of {original} failed: {e}")
            return "failed", str(e)
        return "done", f"{translation.name}, from the existing {original.name}"
