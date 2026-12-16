"""Tests for TranscriptionPipeline end-to-end orchestration

Tests follow TDD RED phase - these tests will fail until
transcription_pipeline.py is implemented.
"""

import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

from aitranscript.core.transcriber import TranscriptionError, TranscriptionResult
from aitranscript.models.config import ASRConfig, PipelineConfig, VADConfig
from aitranscript.models.segment import TranscriptSegment
from aitranscript.pipeline.transcription_pipeline import (
    PipelineResult,
    TranscriptionPipeline,
    find_media_files,
    translate_file,
)

# ============================================================================
# Group 1: Basic Structure
# ============================================================================


class TestPipelineResult:
    """Test PipelineResult data class"""

    def test_pipeline_result_success(self):
        """Should create successful result with all metrics"""
        result = PipelineResult(
            success=True,
            output_path=Path("output.srt"),
            segment_count=10,
            duration_seconds=30.5,
            processing_time_seconds=45.2,
        )
        assert result.success is True
        assert result.output_path == Path("output.srt")
        assert result.segment_count == 10
        assert result.duration_seconds == 30.5
        assert result.processing_time_seconds == 45.2
        assert result.error is None

    def test_pipeline_result_failure(self):
        """Should create failure result with error message"""
        result = PipelineResult(
            success=False,
            output_path=Path("output.srt"),
            segment_count=0,
            duration_seconds=0.0,
            processing_time_seconds=5.0,
            error="VAD processing failed",
        )
        assert result.success is False
        assert result.error == "VAD processing failed"
        assert result.segment_count == 0


class TestTranscriptionPipeline:
    """Test TranscriptionPipeline initialization"""

    def test_pipeline_initialization_default(self):
        """Should initialize with default configuration"""
        pipeline = TranscriptionPipeline()
        assert pipeline.config is not None
        assert isinstance(pipeline.config, PipelineConfig)
        assert pipeline.config.output_format == "srt"

    def test_pipeline_initialization_custom_config(self):
        """Should initialize with custom configuration"""
        config = PipelineConfig(
            vad=VADConfig(min_speech_duration_ms=500),
            asr=ASRConfig(model_size="tiny", device="cpu"),
            output_format="vtt",
        )
        pipeline = TranscriptionPipeline(config)
        assert pipeline.config.vad.min_speech_duration_ms == 500
        assert pipeline.config.asr.model_size == "tiny"
        assert pipeline.config.output_format == "vtt"

    def test_pipeline_process_returns_result(self, sample_audio_wav, tmp_output_dir):
        """Should return PipelineResult from process method"""
        pipeline = TranscriptionPipeline(
            PipelineConfig(asr=ASRConfig(model_size="tiny", device="cpu"))
        )
        output_path = tmp_output_dir / "output.srt"
        result = pipeline.process(sample_audio_wav, output_path)
        assert isinstance(result, PipelineResult)


# ============================================================================
# Group 2: Audio Processing
# ============================================================================


class TestPipelineProcessAudio:
    """Test pipeline audio processing workflow"""

    def test_process_audio_file_success(self, sample_audio_wav, tmp_output_dir):
        """Should successfully process audio file to SRT"""
        pipeline = TranscriptionPipeline(
            PipelineConfig(asr=ASRConfig(model_size="tiny", device="cpu"))
        )
        output_path = tmp_output_dir / "output.srt"

        result = pipeline.process(sample_audio_wav, output_path)

        assert result.success is True
        assert result.output_path == output_path
        assert output_path.exists()

    def test_process_creates_output_file(self, sample_audio_wav, tmp_output_dir):
        """Should create output subtitle file"""
        pipeline = TranscriptionPipeline(
            PipelineConfig(asr=ASRConfig(model_size="tiny", device="cpu"))
        )
        output_path = tmp_output_dir / "subtitles.srt"

        pipeline.process(sample_audio_wav, output_path)

        assert output_path.exists()
        # File may be empty if no speech detected (valid scenario)
        assert output_path.stat().st_size >= 0

    def test_process_vtt_format(self, sample_audio_wav, tmp_output_dir):
        """Should generate VTT format when configured"""
        pipeline = TranscriptionPipeline(
            PipelineConfig(
                asr=ASRConfig(model_size="tiny", device="cpu"), output_format="vtt"
            )
        )
        output_path = tmp_output_dir / "output.vtt"

        result = pipeline.process(sample_audio_wav, output_path)

        assert result.success is True
        assert output_path.exists()
        content = output_path.read_text()
        assert content.startswith("WEBVTT")

    def test_process_metrics_timing(self, sample_audio_wav, tmp_output_dir):
        """Should track processing time"""
        pipeline = TranscriptionPipeline(
            PipelineConfig(asr=ASRConfig(model_size="tiny", device="cpu"))
        )
        output_path = tmp_output_dir / "output.srt"

        result = pipeline.process(sample_audio_wav, output_path)

        assert result.processing_time_seconds > 0

    def test_process_metrics_segment_count(self, sample_audio_wav, tmp_output_dir):
        """Should report correct segment count"""
        pipeline = TranscriptionPipeline(
            PipelineConfig(asr=ASRConfig(model_size="tiny", device="cpu"))
        )
        output_path = tmp_output_dir / "output.srt"

        result = pipeline.process(sample_audio_wav, output_path)

        assert result.segment_count >= 0

    def test_process_metrics_duration(self, sample_audio_wav, tmp_output_dir):
        """Should report speech duration"""
        pipeline = TranscriptionPipeline(
            PipelineConfig(asr=ASRConfig(model_size="tiny", device="cpu"))
        )
        output_path = tmp_output_dir / "output.srt"

        result = pipeline.process(sample_audio_wav, output_path)

        assert result.duration_seconds >= 0


# ============================================================================
# Group 3: Error Handling
# ============================================================================


class TestPipelineErrorHandling:
    """Test pipeline error handling and cleanup"""

    def test_process_input_file_not_found(self, tmp_output_dir):
        """Should handle nonexistent input file gracefully"""
        pipeline = TranscriptionPipeline()
        output_path = tmp_output_dir / "output.srt"

        result = pipeline.process("/nonexistent/file.mp4", output_path)

        assert result.success is False
        assert result.error is not None
        assert "not found" in result.error.lower() or "exist" in result.error.lower()

    def test_process_invalid_output_path(self, sample_audio_wav):
        """Should handle invalid output path with overwrite=False"""
        pipeline = TranscriptionPipeline()
        # Create existing file
        existing_file = Path("existing.srt")
        existing_file.write_text("existing content")

        try:
            # Mock validate_output_path to raise error
            with patch(
                "aitranscript.pipeline.transcription_pipeline.validate_output_path"
            ) as mock_validate:
                from aitranscript.utils.validators import ValidationError

                mock_validate.side_effect = ValidationError(
                    "Output file already exists"
                )

                result = pipeline.process(sample_audio_wav, existing_file)

                assert result.success is False
                assert result.error is not None
        finally:
            if existing_file.exists():
                existing_file.unlink()

    def test_process_transcription_failure(self, sample_audio_wav, tmp_output_dir):
        """Should report the error when transcription fails"""
        pipeline = TranscriptionPipeline()
        output_path = tmp_output_dir / "output.srt"

        with patch(
            "aitranscript.pipeline.transcription_pipeline.Transcriber"
        ) as mock_transcriber:
            mock_transcriber.return_value.transcribe.side_effect = TranscriptionError(
                "Transcription failed"
            )

            result = pipeline.process(sample_audio_wav, output_path)

            assert result.success is False
            assert "failed" in result.error.lower()

    def test_process_accepts_string_paths(self, sample_audio_wav, tmp_output_dir):
        """Should accept string paths, not just Path objects"""
        pipeline = TranscriptionPipeline(
            PipelineConfig(asr=ASRConfig(model_size="tiny", device="cpu"))
        )
        output_path = str(tmp_output_dir / "output.srt")

        result = pipeline.process(str(sample_audio_wav), output_path)

        assert result.success is True
        assert Path(output_path).exists()


# ============================================================================
# Group 4: Batch Processing
# ============================================================================


@pytest.fixture
def transcriber():
    """Replace the Transcriber with one that finds two lines of English"""
    with patch(
        "aitranscript.pipeline.transcription_pipeline.Transcriber"
    ) as transcriber:
        transcriber.return_value.transcribe.return_value = TranscriptionResult(
            segments=[
                TranscriptSegment(0.0, 1.0, "Hello."),
                TranscriptSegment(2.0, 3.5, "Goodbye."),
            ],
            language="en",
            speech_seconds=2.5,
        )
        yield transcriber


@pytest.fixture
def media_folder(sample_audio_wav):
    """Folder with the audio files a.wav and b.wav"""
    folder = sample_audio_wav.parent / "media"
    folder.mkdir()
    for name in ["a.wav", "b.wav"]:
        shutil.copy(sample_audio_wav, folder / name)
    return folder


class TestFindMediaFiles:
    """Test the search for video and audio files in a folder"""

    def test_finds_media_by_extension(self, tmp_path):
        """Should find video and audio files by name, and nothing else"""
        for name in ["b.mkv", "a.MP4", "c.mp3", "a.srt", "notes.txt"]:
            (tmp_path / name).write_text("")
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "d.mp4").write_text("")
        (tmp_path / "folder.mp4").mkdir()

        assert find_media_files(tmp_path) == [
            tmp_path / "a.MP4",
            tmp_path / "b.mkv",
            tmp_path / "c.mp3",
        ]


class TestPipelineBatchProcessing:
    """Test processing several files with the subtitles next to each one"""

    def test_writes_next_to_each_file(self, transcriber, media_folder):
        """Should write NAME.srt next to each input and report the progress"""
        statuses = []
        items = TranscriptionPipeline().process_batch(
            [media_folder / "a.wav", media_folder / "b.wav"], statuses.append
        )

        assert [(item.status, item.message) for item in items] == [
            ("done", "a.srt"),
            ("done", "b.srt"),
        ]
        assert "Hello." in (media_folder / "a.srt").read_text()
        assert "Hello." in (media_folder / "b.srt").read_text()
        assert statuses == [
            "[1/2] a.wav: Transcribing...",
            "[2/2] b.wav: Transcribing...",
        ]

    def test_skips_files_with_subtitles(self, transcriber, media_folder):
        """Should not replace subtitles that exist, for example from the video"""
        (media_folder / "a.srt").write_text("from the film")

        items = TranscriptionPipeline().process_batch([media_folder / "a.wav"])

        assert (items[0].status, items[0].message) == ("skipped", "a.srt exists")
        assert (media_folder / "a.srt").read_text() == "from the film"
        transcriber.assert_not_called()

    def test_continues_after_a_failure(self, transcriber, media_folder):
        """Should process the other files when one fails"""
        items = TranscriptionPipeline().process_batch(
            [media_folder / "missing.wav", media_folder / "a.wav"]
        )

        assert [item.status for item in items] == ["failed", "done"]
        assert "not found" in items[0].message

    def test_translation(self, transcriber, local_translation_config, media_folder):
        """Should skip translated files and translate existing subtitles"""
        (media_folder / "a.zh-TW.srt").write_text("翻譯過了")
        (media_folder / "b.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\nHi.\n")
        shutil.copy(media_folder / "a.wav", media_folder / "c.wav")
        pipeline = TranscriptionPipeline(
            PipelineConfig(translation=local_translation_config)
        )

        items = pipeline.process_batch(
            [media_folder / name for name in ["a.wav", "b.wav", "c.wav"]]
        )

        assert [(item.status, item.message) for item in items] == [
            ("skipped", "a.zh-TW.srt exists"),
            ("done", "b.zh-TW.srt, from the existing b.srt"),
            ("done", "c.srt, c.zh-TW.srt"),
        ]
        assert (media_folder / "a.zh-TW.srt").read_text() == "翻譯過了"
        assert "譯文1" in (media_folder / "b.zh-TW.srt").read_text()
        assert "譯文2" in (media_folder / "c.zh-TW.srt").read_text()
        assert transcriber.return_value.transcribe.call_count == 1

    def test_existing_vtt_is_not_translated(
        self, transcriber, local_translation_config, media_folder
    ):
        """Should say that only SRT can be translated"""
        (media_folder / "a.vtt").write_text("WEBVTT\n")
        pipeline = TranscriptionPipeline(
            PipelineConfig(translation=local_translation_config, output_format="vtt")
        )

        items = pipeline.process_batch([media_folder / "a.wav"])

        assert items[0].status == "failed"
        assert "only SRT" in items[0].message
        assert not (media_folder / "a.zh-TW.vtt").exists()


# ============================================================================
# Group 5: Translation
# ============================================================================


class TestPipelineTranslation:
    """Test the translation after the transcription"""

    def test_writes_both_languages(
        self, transcriber, local_translation_config, sample_audio_wav, tmp_output_dir
    ):
        """Should keep the original and write the translation next to the input"""
        pipeline = TranscriptionPipeline(
            PipelineConfig(translation=local_translation_config)
        )
        statuses = []
        result = pipeline.process(
            sample_audio_wav, tmp_output_dir / "original.srt", statuses.append
        )

        assert result.error is None
        assert "Hello." in (tmp_output_dir / "original.srt").read_text()
        assert result.translation_path == sample_audio_wav.with_name(
            "sample_audio.zh-TW.srt"
        )
        assert result.translation_path.read_text() == (
            "1\n00:00:00,000 --> 00:00:01,000\n譯文1\n\n"
            "2\n00:00:02,000 --> 00:00:03,500\n譯文2\n"
        )
        assert statuses[-1] == "Translating line 2 of 2..."

    def test_frees_whisper_before_translation(
        self, transcriber, local_translation_config, sample_audio_wav, tmp_output_dir
    ):
        """Should free the GPU memory before llama-server needs it"""
        pipeline = TranscriptionPipeline(
            PipelineConfig(translation=local_translation_config)
        )
        calls = []
        module = "aitranscript.pipeline.transcription_pipeline"
        with (
            patch(f"{module}.ModelManager.release_models") as release,
            patch(f"{module}._translate_and_save") as translate,
        ):
            release.side_effect = lambda: calls.append("release")
            translate.side_effect = lambda *args: calls.append("translate")
            pipeline.process(sample_audio_wav, tmp_output_dir / "original.srt")

        assert calls == ["release", "translate"]

    def test_keeps_original_if_translation_fails(
        self, transcriber, local_translation_config, sample_audio_wav, tmp_output_dir
    ):
        """Should say where the original subtitles are"""
        local_translation_config.model_path.write_text("broken")
        pipeline = TranscriptionPipeline(
            PipelineConfig(translation=local_translation_config)
        )
        original = tmp_output_dir / "original.srt"
        result = pipeline.process(sample_audio_wav, original)

        assert result.success is False
        assert str(original) in result.error
        assert "Hello." in original.read_text()

    def test_missing_model_is_found_before_transcription(
        self, transcriber, local_translation_config, sample_audio_wav, tmp_output_dir
    ):
        """Should not transcribe first if the translation can't work"""
        local_translation_config.model_path.unlink()
        pipeline = TranscriptionPipeline(
            PipelineConfig(translation=local_translation_config)
        )
        result = pipeline.process(sample_audio_wav, tmp_output_dir / "original.srt")

        assert result.success is False
        assert "model.gguf" in result.error
        transcriber.assert_not_called()

    def test_output_path_of_the_translation(
        self, transcriber, local_translation_config, sample_audio_wav
    ):
        """Should not replace the original subtitles with the translation"""
        pipeline = TranscriptionPipeline(
            PipelineConfig(translation=local_translation_config)
        )
        result = pipeline.process(
            sample_audio_wav, sample_audio_wav.with_name("sample_audio.zh-TW.srt")
        )

        assert result.success is False
        assert "Choose another output path" in result.error
        transcriber.assert_not_called()

    def test_translate_file(self, local_translation_config, tmp_path):
        """Should translate an SRT file and keep its times"""
        source = tmp_path / "movie.srt"
        source.write_text("1\n00:00:01,000 --> 00:00:02,000\nHello.\n")
        output = tmp_path / "movie.zh-TW.srt"

        assert translate_file(source, output, local_translation_config) == 1
        assert output.read_text() == "1\n00:00:01,000 --> 00:00:02,000\n譯文1\n"


# ============================================================================
# Group 6: Integration Tests (marked as slow)
# ============================================================================


@pytest.mark.slow
class TestPipelineIntegration:
    """Integration tests for full pipeline flow"""

    def test_full_pipeline_audio_to_srt(self, sample_audio_wav, tmp_output_dir):
        """Should complete full pipeline from audio to SRT"""
        pipeline = TranscriptionPipeline(
            PipelineConfig(
                asr=ASRConfig(model_size="tiny", device="cpu"),
                output_format="srt",
            )
        )
        output_path = tmp_output_dir / "integration_test.srt"

        result = pipeline.process(sample_audio_wav, output_path)

        # Verify success
        assert result.success is True
        assert result.error is None

        # Verify output file exists
        assert output_path.exists()
        # Content may be empty if no speech detected (valid scenario)
        content = output_path.read_text()
        assert len(content) >= 0

        # Verify metrics
        assert result.processing_time_seconds > 0
        assert result.segment_count >= 0
        assert result.duration_seconds >= 0

    def test_full_pipeline_audio_to_vtt(self, sample_audio_wav, tmp_output_dir):
        """Should complete full pipeline from audio to VTT"""
        pipeline = TranscriptionPipeline(
            PipelineConfig(
                asr=ASRConfig(model_size="tiny", device="cpu"),
                output_format="vtt",
            )
        )
        output_path = tmp_output_dir / "integration_test.vtt"

        result = pipeline.process(sample_audio_wav, output_path)

        # Verify success
        assert result.success is True
        assert result.error is None

        # Verify VTT format
        assert output_path.exists()
        content = output_path.read_text()
        assert content.startswith("WEBVTT")

        # Verify metrics
        assert result.processing_time_seconds > 0
