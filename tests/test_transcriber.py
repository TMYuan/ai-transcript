"""Tests for speech transcription using Faster-Whisper"""

from unittest.mock import patch

import pytest
import torch
from faster_whisper.transcribe import Word
from pydub import AudioSegment

from aitranscript.core.transcriber import (
    ModelManager,
    Transcriber,
    TranscriptionError,
    detect_device,
    merge_into_clips,
    trim_to_speech,
)
from aitranscript.models.config import ASRConfig


class TestDetectDevice:
    """Test device detection for CUDA/CPU"""

    def test_detect_device_returns_string(self):
        """Test that detect_device returns a valid device string"""
        device = detect_device()

        assert isinstance(device, str)
        assert device in ["cpu", "cuda"]

    def test_detect_device_cpu_preference(self):
        """Test that prefer='cpu' always returns CPU"""
        device = detect_device(prefer="cpu")

        assert device == "cpu"

    def test_detect_device_cuda_when_available(self):
        """Test CUDA detection when available"""
        if torch.cuda.is_available():
            device = detect_device()
            assert device == "cuda"
        else:
            # Skip on systems without CUDA
            pytest.skip("CUDA not available")

    def test_detect_device_cpu_fallback(self):
        """Test CPU fallback when CUDA unavailable"""
        # This will be CPU on non-CUDA systems
        device = detect_device()
        assert device in ["cpu", "cuda"]


class TestModelManager:
    """Test ModelManager singleton pattern"""

    def test_model_manager_caches_model(self):
        """Test that same config returns cached model"""
        # Clear cache first
        ModelManager._models.clear()

        # Request model twice with same config
        model1 = ModelManager.get_model("tiny", "cpu", "int8")
        model2 = ModelManager.get_model("tiny", "cpu", "int8")

        # Should return same instance (cached)
        assert model1 is model2

    def test_model_manager_different_configs(self):
        """Test that different configs return different models"""
        ModelManager._models.clear()

        model1 = ModelManager.get_model("tiny", "cpu", "int8")
        model2 = ModelManager.get_model("base", "cpu", "int8")

        # Should be different instances
        assert model1 is not model2

    def test_model_manager_cache_key_includes_all_params(self):
        """Test that cache key includes model_size, device, compute_type"""
        ModelManager._models.clear()

        model1 = ModelManager.get_model("tiny", "cpu", "int8")
        model2 = ModelManager.get_model("tiny", "cpu", "float32")

        # Different compute_type should create different instance
        assert model1 is not model2

    def test_release_models(self):
        """Test that released models are unloaded and loaded again when needed"""
        model = ModelManager.get_model("tiny", "cpu", "int8")
        ModelManager.release_models()

        assert not model.model.model_is_loaded
        assert ModelManager.get_model("tiny", "cpu", "int8").model.model_is_loaded


@pytest.fixture
def cpu_transcriber() -> Transcriber:
    """Transcriber with the smallest model"""
    return Transcriber(ASRConfig(model_size="tiny", device="cpu"))


class TestTranscriber:
    """Test suite for Transcriber class"""

    def test_transcriber_initialization_default(self):
        """Test initialization with default ASRConfig"""
        transcriber = Transcriber()

        assert transcriber.config.model_size == "turbo"
        assert transcriber.config.device in ["cpu", "cuda"]
        assert transcriber.config.beam_size == 5
        assert transcriber.model is not None

    def test_transcriber_initialization_custom_config(self):
        """Test initialization with custom ASRConfig"""
        config = ASRConfig(
            model_size="tiny", device="cpu", compute_type="int8", beam_size=3
        )
        transcriber = Transcriber(config)

        assert transcriber.config.model_size == "tiny"
        assert transcriber.config.device == "cpu"
        assert transcriber.config.compute_type == "int8"
        assert transcriber.config.beam_size == 3

    def test_transcriber_model_loaded(self):
        """Test that model is loaded during initialization"""
        config = ASRConfig(model_size="tiny", device="cpu")
        transcriber = Transcriber(config)

        assert transcriber.model is not None
        assert hasattr(transcriber.model, "transcribe")

    def test_transcriber_cuda_fallback(self):
        """Test that transcriber handles CUDA unavailability"""
        # Request CUDA device
        config = ASRConfig(device="cuda")
        transcriber = Transcriber(config)

        # Should either use CUDA or fallback to CPU
        assert transcriber.config.device in ["cpu", "cuda"]

    def test_transcribe_missing_file(self, cpu_transcriber):
        """Test error handling for a file that doesn't exist"""
        with pytest.raises(TranscriptionError, match="not found"):
            cpu_transcriber.transcribe("nonexistent.wav")

    def test_transcribe_corrupted_file(self, cpu_transcriber, tmp_path):
        """Test error handling for a file that is not audio"""
        corrupted = tmp_path / "corrupted.wav"
        corrupted.write_bytes(b"not a wav file")

        with pytest.raises(TranscriptionError):
            cpu_transcriber.transcribe(corrupted)

    def test_transcribe_silence_gives_no_lines(self, cpu_transcriber, tmp_path):
        """Test that a file without speech gives an empty result"""
        silent_file = tmp_path / "silence.wav"
        AudioSegment.silent(duration=1000, frame_rate=16000).export(
            str(silent_file), format="wav"
        )

        result = cpu_transcriber.transcribe(silent_file)

        assert result.segments == []
        assert result.speech_seconds == 0.0

    @pytest.mark.parametrize(
        ("message", "expected"),
        [
            ("CUDA failed with error out of memory", "--batch-size"),
            ("CUDA error", "GPU/CUDA error.*--device cpu"),
            ("something else", "Transcription failed"),
        ],
    )
    def test_transcribe_runtime_errors(
        self, cpu_transcriber, sample_audio_wav, message, expected
    ):
        """Test that GPU errors explain what the user can change"""
        with (
            patch.object(cpu_transcriber, "_detect_speech", return_value=[(0.0, 1.0)]),
            patch.object(
                cpu_transcriber.model, "transcribe", side_effect=RuntimeError(message)
            ),
            pytest.raises(TranscriptionError, match=expected),
        ):
            cpu_transcriber.transcribe(sample_audio_wav)

    def test_transcribe_runs_model_on_audio(self, cpu_transcriber, sample_audio_wav):
        """Test a full model run on the CPU"""
        self._check_model_run(cpu_transcriber, sample_audio_wav)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
    def test_gpu_transcription_works(self, sample_audio_wav):
        """Test a full model run on the GPU (int8 also works on a GTX 1080)"""
        transcriber = Transcriber(ASRConfig(model_size="tiny", device="cuda"))
        self._check_model_run(transcriber, sample_audio_wav)

    @staticmethod
    def _check_model_run(transcriber, audio):
        """Run the model on a tone, which the speech detection would skip"""
        with patch.object(transcriber, "_detect_speech", return_value=[(0.0, 3.0)]):
            result = transcriber.transcribe(audio)

        assert result.speech_seconds == 3.0
        assert result.language
        assert all(0 <= line.start < line.end for line in result.segments)


class TestMergeIntoClips:
    """Test merging of speech ranges"""

    def test_no_speech(self):
        assert merge_into_clips([]) == []

    def test_keeps_silence_between_merged_ranges(self):
        assert merge_into_clips([(1.0, 2.0), (9.0, 12.0)]) == [(1.0, 12.0)]

    def test_starts_new_clip_at_the_limit(self):
        speech = [(0.0, 10.0), (15.0, 30.0), (31.0, 40.0)]
        assert merge_into_clips(speech) == [(0.0, 30.0), (31.0, 40.0)]

    def test_single_range_is_unchanged(self):
        assert merge_into_clips([(5.0, 35.0)]) == [(5.0, 35.0)]


class TestTrimToSpeech:
    """Test removal of silence from word times"""

    SPEECH = [(0.0, 4.0), (10.0, 12.0)]

    @pytest.mark.parametrize(
        ("word", "expected"),
        [
            ((1.0, 1.5), (1.0, 1.5)),  # inside speech
            ((3.0, 9.5), (3.0, 4.0)),  # stretched into the pause after it
            ((5.0, 11.0), (10.0, 11.0)),  # stretched into the pause before it
            ((3.8, 11.0), (10.0, 11.0)),  # over the pause: keep the larger part
            ((6.0, 7.0), (6.0, 7.0)),  # no speech detected here
            ((13.0, 14.0), (13.0, 14.0)),  # after the last speech
        ],
    )
    def test_word_times(self, word, expected):
        (trimmed,) = trim_to_speech([Word(*word, " hi", 0.9)], self.SPEECH)
        assert (trimmed.start, trimmed.end) == expected

    def test_words_in_several_ranges(self):
        words = [Word(3.0, 9.0, " one", 0.9), Word(9.0, 11.0, " two", 0.9)]
        trimmed = trim_to_speech(words, self.SPEECH)
        assert [(w.start, w.end) for w in trimmed] == [(3.0, 4.0), (10.0, 11.0)]
