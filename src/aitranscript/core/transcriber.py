"""Speech transcription using Faster-Whisper with GPU optimization"""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from faster_whisper import BatchedInferencePipeline, WhisperModel
from faster_whisper.audio import decode_audio
from faster_whisper.transcribe import Word
from faster_whisper.vad import VadOptions, get_speech_timestamps

from aitranscript.core.subtitle_lines import build_subtitle_lines
from aitranscript.models.config import ASRConfig, SubtitleConfig, VADConfig
from aitranscript.models.segment import TranscriptSegment
from aitranscript.utils.logger import get_logger

logger = get_logger(__name__)

SAMPLE_RATE = 16000

# Whisper reads audio in windows of this length.
MAX_CLIP_S = 30.0

# The first speech in a film can be too short or unclear to detect its language,
# so look at up to this many 30-second chunks of speech.
LANGUAGE_DETECTION_CHUNKS = 4


class TranscriptionError(Exception):
    """Raised when transcription fails"""

    pass


def detect_device(prefer: Optional[str] = None) -> str:
    """Detect CUDA availability and return appropriate device

    Args:
        prefer: Optional device preference ("cpu" or "cuda")

    Returns:
        Device string ("cpu" or "cuda")

    Example:
        >>> device = detect_device()
        >>> print(device)  # "cuda" if available, else "cpu"
        >>> device = detect_device(prefer="cpu")
        >>> print(device)  # Always "cpu"
    """
    if prefer == "cpu":
        return "cpu"

    return "cuda" if torch.cuda.is_available() else "cpu"


class ModelManager:
    """Singleton pattern for Whisper model caching

    Caches models by (model_size, device, compute_type) to avoid
    reloading on every transcription request.

    Example:
        >>> model1 = ModelManager.get_model("tiny", "cpu", "int8")
        >>> model2 = ModelManager.get_model("tiny", "cpu", "int8")
        >>> assert model1 is model2  # Same instance (cached)
    """

    _models: dict[str, WhisperModel] = {}

    @classmethod
    def get_model(cls, model_size: str, device: str, compute_type: str) -> WhisperModel:
        """Get or create cached Whisper model

        Args:
            model_size: Model size (tiny, base, small, medium, large, turbo)
            device: Device to use (cpu, cuda)
            compute_type: Compute type (int8, float16, float32)

        Returns:
            Cached or newly created WhisperModel instance
        """
        cache_key = f"{model_size}-{device}-{compute_type}"

        if cache_key not in cls._models:
            logger.info(
                f"Loading Whisper model: {model_size} on {device} ({compute_type})"
            )
            cls._models[cache_key] = WhisperModel(
                model_size, device=device, compute_type=compute_type
            )
            logger.info(f"Whisper model loaded: {cache_key}")

        return cls._models[cache_key]

    @classmethod
    def release_models(cls) -> None:
        """Free the memory of all cached models

        Transcribers that still hold one of these models can't be used any more.
        """
        for model in cls._models.values():
            model.model.unload_model()
        cls._models.clear()


@dataclass
class TranscriptionResult:
    """Subtitle lines of one file

    Attributes:
        segments: Subtitle lines in time order
        language: Language code that was set or detected (None if there was no
            speech to detect it from)
        speech_seconds: Duration of the detected speech
    """

    segments: list[TranscriptSegment]
    language: Optional[str]
    speech_seconds: float


def merge_into_clips(
    speech: list[tuple[float, float]], max_duration_s: float = MAX_CLIP_S
) -> list[tuple[float, float]]:
    """Merge neighbouring speech ranges into clips of limited length

    The silence between merged ranges stays in the clip. If it is cut out, Whisper
    puts some words on the wrong side of the cut, seconds away from their sentence.

    Args:
        speech: Start and end times in seconds, in time order
        max_duration_s: Maximum clip length

    Returns:
        Start and end times of the clips
    """
    clips: list[tuple[float, float]] = []
    for start, end in speech:
        if clips and end - clips[-1][0] <= max_duration_s:
            clips[-1] = (clips[-1][0], end)
        else:
            clips.append((start, end))
    return clips


def trim_to_speech(words: list[Word], speech: list[tuple[float, float]]) -> list[Word]:
    """Cut the silence off the start and end of words

    Whisper can stretch a word next to a pause over the whole pause, which would
    keep its subtitle on screen in silence.

    Args:
        words: Words in time order
        speech: Start and end times in seconds, in time order

    Returns:
        The same words. A word outside all speech ranges is not changed.
    """
    trimmed = []
    first = 0
    for word in words:
        # Words are in time order, so earlier ranges can't match any more.
        while first < len(speech) and speech[first][1] <= word.start:
            first += 1

        longest = 0.0
        trimmed_word = word
        for i in range(first, len(speech)):
            if speech[i][0] >= word.end:
                break
            start = max(word.start, speech[i][0])
            end = min(word.end, speech[i][1])
            if end - start > longest:
                longest = end - start
                trimmed_word = replace(word, start=start, end=end)
        trimmed.append(trimmed_word)
    return trimmed


class Transcriber:
    """Transcribe audio and video files using Faster-Whisper

    Reads the file once, finds the speech, and transcribes it in batches of clips
    of up to 30 seconds.

    Example:
        >>> transcriber = Transcriber()
        >>> result = transcriber.transcribe("video.mp4")
        >>> print(result.segments[0].text)
        "Hello world"
    """

    def __init__(
        self,
        config: Optional[ASRConfig] = None,
        vad_config: Optional[VADConfig] = None,
        subtitle_config: Optional[SubtitleConfig] = None,
    ):
        """Load the model, or use the CPU if CUDA is not available"""
        self.config = config or ASRConfig()
        self.vad_config = vad_config or VADConfig()
        self.subtitle_config = subtitle_config or SubtitleConfig()

        # Validate CUDA availability and fallback if needed
        if self.config.device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available, falling back to CPU")
            self.config.device = "cpu"
            self.config.compute_type = "int8"

        # Try to load model, fallback to int8 on error
        try:
            model = self._load_model()
        except ValueError as e:
            # Fallback if compute type not supported (e.g., float16 on old GPUs)
            if "float16" in str(e) and self.config.device == "cuda":
                logger.warning(f"float16 not supported, falling back to int8: {e}")
                self.config.compute_type = "int8"
                model = self._load_model()
            else:
                raise

        self.model = BatchedInferencePipeline(model)

        logger.info(f"Transcriber initialized with config: {self.config}")

    def _load_model(self) -> WhisperModel:
        """Get the cached model for the current config"""
        return ModelManager.get_model(
            self.config.model_size, self.config.device, self.config.compute_type
        )

    def transcribe(self, media_path: Union[str, Path]) -> TranscriptionResult:
        """Transcribe an audio or video file

        Args:
            media_path: Any file with an audio track that FFmpeg can read

        Raises:
            TranscriptionError: If the file can't be read or transcription fails
        """
        media_path = Path(media_path)

        if not media_path.exists():
            raise TranscriptionError(f"Media file not found: {media_path}")

        try:
            audio = decode_audio(str(media_path), sampling_rate=SAMPLE_RATE)
            speech = self._detect_speech(audio)
            if not speech:
                logger.warning(f"No speech found in {media_path}")
                return TranscriptionResult([], self.config.language, 0.0)

            segments, info = self.model.transcribe(
                audio,
                language=self.config.language,
                language_detection_segments=LANGUAGE_DETECTION_CHUNKS,
                beam_size=self.config.beam_size,
                batch_size=self.config.batch_size,
                word_timestamps=True,
                clip_timestamps=[
                    {"start": start, "end": end}
                    for start, end in merge_into_clips(speech)
                ],
            )
            # `segments` is a generator: the transcription runs in this loop.
            words = [word for segment in segments for word in segment.words or []]
        except RuntimeError as e:
            error_msg = str(e).lower()
            if "out of memory" in error_msg:
                raise TranscriptionError(
                    f"Not enough GPU memory. Close other programs that use the GPU, "
                    f"or use a smaller --batch-size or --model. Error: {e}"
                ) from e
            if "cuda" in error_msg or "cudnn" in error_msg or "gpu" in error_msg:
                raise TranscriptionError(
                    f"GPU/CUDA error during transcription. Your GPU may not be "
                    f"supported or drivers may be incompatible. "
                    f"Try using --device cpu. Error: {e}"
                ) from e
            raise TranscriptionError(f"Transcription failed: {e}") from e
        except Exception as e:
            raise TranscriptionError(f"Transcription failed: {e}") from e

        words = trim_to_speech(words, speech)
        lines = build_subtitle_lines(words, self.subtitle_config)
        logger.info(
            f"Transcription complete: {len(lines)} lines, language {info.language}"
        )

        return TranscriptionResult(
            segments=lines,
            language=info.language,
            speech_seconds=sum(end - start for start, end in speech),
        )

    def _detect_speech(self, audio: np.ndarray) -> list[tuple[float, float]]:
        """Return start and end times of the speech in seconds"""
        options = VadOptions(
            threshold=self.vad_config.threshold,
            min_speech_duration_ms=self.vad_config.min_speech_duration_ms,
            min_silence_duration_ms=self.vad_config.max_pause_duration_ms,
            max_speech_duration_s=MAX_CLIP_S,
        )
        return [
            (ts["start"] / SAMPLE_RATE, ts["end"] / SAMPLE_RATE)
            for ts in get_speech_timestamps(audio, options)
        ]
