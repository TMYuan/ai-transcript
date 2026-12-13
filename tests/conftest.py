"""Pytest fixtures for ai-transcript tests"""

from pathlib import Path

import pytest

from aitranscript.models.config import TranslationConfig


@pytest.fixture
def tmp_output_dir(tmp_path):
    """Provide temporary directory for test outputs with auto-cleanup

    Args:
        tmp_path: pytest built-in fixture for temporary directory

    Returns:
        Path object for temporary output directory
    """
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    return output_dir


@pytest.fixture
def sample_audio_path():
    """Return path to test audio fixture

    Returns:
        Path object for sample audio file (placeholder for now)

    Note:
        This is a placeholder. Actual audio file will be added in Phase 2
    """
    return Path("tests/fixtures/sample_audio.wav")


@pytest.fixture
def sample_audio_wav(tmp_path):
    """Generate 3-second test WAV file (16kHz mono)

    Args:
        tmp_path: pytest built-in fixture for temporary directory

    Returns:
        Path object for generated test audio file

    Note:
        Generates a 3-second 300Hz tone (speech-like frequency)
        at 16kHz sample rate, mono channel
    """
    from pydub.generators import Sine

    # Generate 3 seconds of 300Hz tone (speech-like frequency)
    tone = Sine(300).to_audio_segment(duration=3000)
    tone = tone.set_frame_rate(16000).set_channels(1)

    output = tmp_path / "fixtures" / "sample_audio.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    tone.export(str(output), format="wav")

    return output


@pytest.fixture
def test_vad_config():
    """Default VADConfig for tests

    Returns:
        VADConfig with default settings

    Note:
        Requires VADConfig to be importable. Will be used after
        models/config.py is implemented
    """
    from aitranscript.models.config import VADConfig

    return VADConfig()


@pytest.fixture
def test_asr_config():
    """Default ASRConfig for tests (CPU, base model for speed)

    Returns:
        ASRConfig configured for fast testing on CPU

    Note:
        Requires ASRConfig to be importable. Will be used after
        models/config.py is implemented
    """
    from aitranscript.models.config import ASRConfig

    return ASRConfig(model_size="base", device="cpu", compute_type="int8")


@pytest.fixture
def test_asr_config_fast():
    """Fast ASRConfig for testing (tiny model, CPU, optimized)

    Returns:
        ASRConfig configured for very fast testing with tiny model

    Note:
        Use this fixture for tests that need quick transcription.
        The tiny model is much faster but less accurate.
    """
    from aitranscript.models.config import ASRConfig

    return ASRConfig(model_size="tiny", device="cpu", compute_type="int8", beam_size=5)


@pytest.fixture
def local_translation_config(tmp_path):
    """TranslationConfig that runs tests/fake_llama_server.py as llama-server"""
    model = tmp_path / "model.gguf"
    model.write_text("fake model")
    return TranslationConfig(
        server_path=Path(__file__).parent / "fake_llama_server.py", model_path=model
    )
