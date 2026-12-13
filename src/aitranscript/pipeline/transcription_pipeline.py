"""End-to-end transcription pipeline orchestration

Provides seamless workflow from video/audio input to subtitle output.
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Union

from aitranscript.core.subtitle_generator import SubtitleGenerator
from aitranscript.core.subtitle_reader import read_srt
from aitranscript.core.transcriber import ModelManager, Transcriber
from aitranscript.core.translator import TranslationError, Translator
from aitranscript.models.config import PipelineConfig, TranslationConfig
from aitranscript.models.segment import TranscriptSegment
from aitranscript.utils.logger import get_logger
from aitranscript.utils.validators import (
    ensure_directory,
    validate_input_file,
    validate_output_path,
)

logger = get_logger(__name__)

# Added to the name of the video, so that a video player finds the subtitles.
TRANSLATION_SUFFIX = ".zh-TW"

StatusCallback = Callable[[str], None]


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


class PipelineError(Exception):
    """Raised when pipeline processing fails"""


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
        output_dir: Union[str, Path],
    ) -> list[PipelineResult]:
        """Process multiple files with model reuse

        With a translation, the models are loaded again for every file, because they
        don't fit on the GPU together.

        Args:
            input_paths: List of video/audio files
            output_dir: Directory for output subtitles

        Returns:
            List of PipelineResult (one per input)

        Example:
            >>> pipeline = TranscriptionPipeline()
            >>> files = ["video1.mp4", "video2.mp4", "video3.mp4"]
            >>> results = pipeline.process_batch(files, "output_dir")
            >>> successful = [r for r in results if r.success]
            >>> print(f"{len(successful)}/{len(results)} succeeded")
        """
        output_dir = ensure_directory(output_dir)
        results = []

        logger.info(f"Batch processing {len(input_paths)} files...")

        for i, input_path in enumerate(input_paths, 1):
            logger.info(f"[{i}/{len(input_paths)}] Processing {input_path}")

            # Determine output filename
            input_name = Path(input_path).stem
            output_name = f"{input_name}.{self.config.output_format}"
            output_path = output_dir / output_name

            # Process single file
            result = self.process(input_path, output_path)
            results.append(result)

        successful = sum(r.success for r in results)
        logger.info(f"Batch complete: {successful}/{len(results)} succeeded")

        return results
