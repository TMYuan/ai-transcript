"""Configuration data models for transcription pipeline"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

MODEL_SIZES = ["tiny", "base", "small", "medium", "large", "turbo"]


@dataclass
class VADConfig:
    """Configuration for Voice Activity Detection

    Attributes:
        min_speech_duration_ms: Minimum speech duration to keep (filters short sounds)
        max_pause_duration_ms: Maximum pause duration within same speech range
        threshold: VAD confidence threshold (0.0 to 1.0)

    Example:
        >>> config = VADConfig()
        >>> config.min_speech_duration_ms
        250
        >>> custom_config = VADConfig(min_speech_duration_ms=500)
    """

    min_speech_duration_ms: int = 250
    max_pause_duration_ms: int = 300
    threshold: float = 0.5

    def __post_init__(self):
        """Validate configuration parameters

        Raises:
            ValueError: If any parameter is invalid
        """
        if self.min_speech_duration_ms <= 0:
            raise ValueError("min_speech_duration_ms must be positive")
        if self.max_pause_duration_ms <= 0:
            raise ValueError("max_pause_duration_ms must be positive")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")


@dataclass
class ASRConfig:
    """Configuration for Automatic Speech Recognition (Whisper)

    Attributes:
        model_size: Whisper model size (tiny, base, small, medium, large, turbo)
        device: Compute device ('cuda' or 'cpu')
        compute_type: Precision type ('float16' for GPU, 'int8' for CPU)
        language: Spoken language code (e.g., 'en', 'zh'), or None to detect it
        beam_size: Beam search width for decoding
        batch_size: Audio chunks transcribed at the same time

    Example:
        >>> config = ASRConfig()
        >>> config.model_size
        'turbo'
        >>> cpu_config = ASRConfig(device='cpu')
        >>> cpu_config.compute_type  # Auto-configured to int8
        'int8'
    """

    model_size: str = "turbo"
    device: str = "cuda"
    compute_type: str = "int8"  # Default to int8 (works on all GPUs, including sm_61)
    language: Optional[str] = None
    beam_size: int = 5
    batch_size: int = 4

    def __post_init__(self):
        """Validate and auto-configure parameters

        Automatically sets compute_type to 'int8' for CPU or when not specified.
        Note: int8 works on all GPUs including older ones (sm_61+).
        float16 requires compute capability >= 7.0 (sm_70+).

        Raises:
            ValueError: If any parameter is invalid
        """
        # Validate device
        if self.device not in ["cuda", "cpu"]:
            raise ValueError("device must be 'cuda' or 'cpu'")

        # Validate model_size
        if self.model_size not in MODEL_SIZES:
            raise ValueError(f"model_size must be one of: {', '.join(MODEL_SIZES)}")

        # Validate beam_size
        if self.beam_size < 1:
            raise ValueError("beam_size must be at least 1")

        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        # Auto-configure compute_type for CPU
        if self.device == "cpu" and self.compute_type != "int8":
            self.compute_type = "int8"


@dataclass
class SubtitleConfig:
    """Limits for one subtitle line

    Attributes:
        max_duration_s: Maximum time on screen
        max_width: Maximum columns, where a CJK character takes two (84 is two
            rows of 42)
        max_gap_s: A pause of at least this length starts a new line
    """

    max_duration_s: float = 6.0
    max_width: int = 84
    max_gap_s: float = 1.0

    def __post_init__(self):
        """Validate configuration parameters

        Raises:
            ValueError: If any parameter is not positive
        """
        for name in ("max_duration_s", "max_width", "max_gap_s"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")


@dataclass
class TranslationConfig:
    """Configuration for the translation to Traditional Chinese

    Attributes:
        server_path: The llama-server program. It runs only during the translation
        model_path: Translation model (GGUF file) for llama-server
        api_url: Base URL of a running OpenAI-compatible service, such as
            'http://127.0.0.1:8080/v1'. If set, llama-server is not started
        api_model: Model name to send to the service
        api_key: Key for the service
        lines_per_request: Lines translated at the same time
        lines_before: Lines before them that are sent with their translation
        lines_after: Lines after them that are sent as context
        temperature: Randomness of the translation (0.0 for none)
        max_row_width: Maximum columns of one row, where a Chinese character takes
            two
    """

    server_path: Path = Path.home() / ".local/src/llama.cpp/build/bin/llama-server"
    model_path: Path = (
        Path.home() / "models/Index-Translate-9B-GGUF/Index-Translate-9B.Q4_K_M.gguf"
    )
    api_url: Optional[str] = None
    api_model: Optional[str] = None
    api_key: Optional[str] = field(default=None, repr=False)
    lines_per_request: int = 10
    lines_before: int = 12
    lines_after: int = 3
    temperature: float = 0.0
    max_row_width: int = 42

    def __post_init__(self):
        """Validate configuration parameters

        Raises:
            ValueError: If any parameter is out of range
        """
        for name in ("lines_per_request", "max_row_width"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        for name in ("lines_before", "lines_after", "temperature"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative")


@dataclass
class PipelineConfig:
    """Main pipeline configuration

    Attributes:
        vad: Voice Activity Detection configuration
        asr: Automatic Speech Recognition configuration
        subtitle: Subtitle line limits
        translation: Translation configuration, or None for no translation
        output_format: Subtitle output format ('srt' or 'vtt')

    Example:
        >>> config = PipelineConfig()
        >>> config.vad.min_speech_duration_ms
        250
        >>> config.asr.model_size
        'turbo'
        >>> custom_config = PipelineConfig(
        ...     vad=VADConfig(min_speech_duration_ms=500),
        ...     asr=ASRConfig(device='cpu'),
        ...     output_format='vtt'
        ... )
    """

    vad: VADConfig = field(default_factory=VADConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    subtitle: SubtitleConfig = field(default_factory=SubtitleConfig)
    translation: Optional[TranslationConfig] = None
    output_format: str = "srt"

    def __post_init__(self):
        """Validate configuration

        Raises:
            ValueError: If output_format is invalid
        """
        if self.output_format not in ["srt", "vtt"]:
            raise ValueError("output_format must be 'srt' or 'vtt'")
