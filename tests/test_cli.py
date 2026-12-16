"""Tests for CLI interface

Tests follow TDD RED phase - these tests will fail until cli/main.py is implemented.
"""

import shutil

from click.testing import CliRunner

from aitranscript.cli.main import cli


def fake_server_options(config):
    """Return the options that select the fake llama-server"""
    return [
        "--llama-server",
        str(config.server_path),
        "--translation-model",
        str(config.model_path),
    ]


# ============================================================================
# Phase 4.1: CLI Core Tests
# ============================================================================


class TestCLICore:
    """Test basic CLI functionality"""

    def test_cli_help(self):
        """Should display help message"""
        runner = CliRunner()
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert (
            "aitranscript" in result.output.lower()
            or "transcribe" in result.output.lower()
        )

    def test_cli_version(self):
        """Should display version"""
        runner = CliRunner()
        result = runner.invoke(cli, ["--version"])
        assert result.exit_code == 0
        assert "0.1.0" in result.output or "version" in result.output.lower()

    def test_cli_no_args(self):
        """Should error when no command provided"""
        runner = CliRunner()
        result = runner.invoke(cli)
        # Click exits with code 2 when missing required command
        assert result.exit_code == 2

    def test_cli_transcribe_command_exists(self):
        """Should have transcribe command"""
        runner = CliRunner()
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "transcribe" in result.output.lower()

    def test_cli_invalid_command(self):
        """Should error on invalid command"""
        runner = CliRunner()
        result = runner.invoke(cli, ["invalid-command"])
        assert result.exit_code != 0

    def test_cli_help_shows_usage(self):
        """Should show usage instructions in help"""
        runner = CliRunner()
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "usage" in result.output.lower() or "commands" in result.output.lower()

    def test_cli_transcribe_help(self):
        """Should show transcribe command help"""
        runner = CliRunner()
        result = runner.invoke(cli, ["transcribe", "--help"])
        assert result.exit_code == 0
        assert "transcribe" in result.output.lower()

    def test_cli_creates_context(self):
        """Should create Click context object"""
        runner = CliRunner()
        # This tests that the CLI group properly initializes
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0


# ============================================================================
# Phase 4.2: Transcribe Command Tests - Basic
# ============================================================================


class TestTranscribeCommandBasic:
    """Test basic transcribe command functionality"""

    def test_transcribe_audio_file(self, sample_audio_wav, tmp_output_dir):
        """Should transcribe audio file successfully"""
        runner = CliRunner()
        output_file = tmp_output_dir / "output.srt"

        result = runner.invoke(
            cli, ["transcribe", str(sample_audio_wav), "-o", str(output_file)]
        )

        assert result.exit_code == 0
        assert output_file.exists()
        assert "Success" in result.output or "✅" in result.output

    def test_transcribe_default_output(self, sample_audio_wav):
        """Should write NAME.srt next to the input file"""
        result = CliRunner().invoke(
            cli,
            ["transcribe", str(sample_audio_wav), "--model", "tiny"],
        )

        assert result.exit_code == 0, result.output
        assert sample_audio_wav.with_suffix(".srt").exists()

    def test_transcribe_default_output_exists(self, sample_audio_wav):
        """Should not replace a subtitle file that came with the video"""
        existing = sample_audio_wav.with_suffix(".srt")
        existing.write_text("from the film")

        result = CliRunner().invoke(cli, ["transcribe", str(sample_audio_wav)])

        assert result.exit_code != 0
        assert "already exists" in result.output.replace("\n", " ")
        assert existing.read_text() == "from the film"

    def test_transcribe_with_model_size(self, sample_audio_wav, tmp_output_dir):
        """Should accept model size parameter"""
        runner = CliRunner()
        output_file = tmp_output_dir / "output.srt"

        result = runner.invoke(
            cli,
            [
                "transcribe",
                str(sample_audio_wav),
                "-o",
                str(output_file),
                "--model",
                "tiny",
            ],
        )

        assert result.exit_code == 0

    def test_transcribe_vtt_format(self, sample_audio_wav, tmp_output_dir):
        """Should support VTT format"""
        runner = CliRunner()
        output_file = tmp_output_dir / "output.vtt"

        result = runner.invoke(
            cli,
            [
                "transcribe",
                str(sample_audio_wav),
                "-o",
                str(output_file),
                "--format",
                "vtt",
            ],
        )

        assert result.exit_code == 0
        assert output_file.exists()
        content = output_file.read_text()
        assert content.startswith("WEBVTT")

    def test_transcribe_nonexistent_file(self, tmp_output_dir):
        """Should handle missing input file gracefully"""
        runner = CliRunner()

        result = runner.invoke(
            cli,
            [
                "transcribe",
                "/nonexistent/file.mp4",
                "-o",
                str(tmp_output_dir / "output.srt"),
            ],
        )

        assert result.exit_code != 0

    def test_transcribe_failure(self, tmp_path):
        """Should show the error once for a file that can't be decoded"""
        broken = tmp_path / "broken.mp4"
        broken.write_text("not a video")

        result = CliRunner().invoke(
            cli, ["transcribe", str(broken), "--model", "tiny", "--device", "cpu"]
        )

        assert result.exit_code != 0
        assert result.output.count("Error") == 1

    def test_transcribe_cpu_device(self, sample_audio_wav, tmp_output_dir):
        """Should accept device parameter"""
        runner = CliRunner()
        output_file = tmp_output_dir / "output.srt"

        result = runner.invoke(
            cli,
            [
                "transcribe",
                str(sample_audio_wav),
                "-o",
                str(output_file),
                "--device",
                "cpu",
            ],
        )

        assert result.exit_code == 0


# ============================================================================
# Phase 4.2: Transcribe Command Tests - Advanced
# ============================================================================


class TestTranscribeCommandAdvanced:
    """Test advanced transcribe command features"""

    def test_transcribe_language(self, sample_audio_wav, tmp_output_dir):
        """Should accept language parameter"""
        runner = CliRunner()
        output_file = tmp_output_dir / "output.srt"

        result = runner.invoke(
            cli,
            [
                "transcribe",
                str(sample_audio_wav),
                "-o",
                str(output_file),
                "--language",
                "en",
            ],
        )

        assert result.exit_code == 0

    def test_transcribe_quiet_mode(self, sample_audio_wav, tmp_output_dir):
        """Should support quiet mode"""
        runner = CliRunner()
        output_file = tmp_output_dir / "output.srt"

        result = runner.invoke(
            cli,
            [
                "transcribe",
                str(sample_audio_wav),
                "-o",
                str(output_file),
                "--quiet",
            ],
        )

        assert result.exit_code == 0
        # Quiet mode should have minimal output

    def test_transcribe_verbose_mode(self, sample_audio_wav, tmp_output_dir):
        """Should support verbose mode"""
        runner = CliRunner()
        output_file = tmp_output_dir / "output.srt"

        result = runner.invoke(
            cli,
            [
                "transcribe",
                str(sample_audio_wav),
                "-o",
                str(output_file),
                "--verbose",
            ],
        )

        assert result.exit_code == 0
        # Verbose mode should have detailed output

    def test_transcribe_combined_options(self, sample_audio_wav, tmp_output_dir):
        """Should handle multiple options together"""
        runner = CliRunner()
        output_file = tmp_output_dir / "output.vtt"

        result = runner.invoke(
            cli,
            [
                "transcribe",
                str(sample_audio_wav),
                "-o",
                str(output_file),
                "--model",
                "tiny",
                "--device",
                "cpu",
                "--format",
                "vtt",
                "--language",
                "en",
            ],
        )

        assert result.exit_code == 0
        assert output_file.exists()

    def test_transcribe_short_option_o(self, sample_audio_wav, tmp_output_dir):
        """Should accept short -o option for output"""
        runner = CliRunner()
        output_file = tmp_output_dir / "output.srt"

        result = runner.invoke(
            cli, ["transcribe", str(sample_audio_wav), "-o", str(output_file)]
        )

        assert result.exit_code == 0
        assert output_file.exists()

    def test_transcribe_short_option_q(self, sample_audio_wav, tmp_output_dir):
        """Should accept short -q option for quiet mode"""
        runner = CliRunner()
        output_file = tmp_output_dir / "output.srt"

        result = runner.invoke(
            cli, ["transcribe", str(sample_audio_wav), "-o", str(output_file), "-q"]
        )

        assert result.exit_code == 0


# ============================================================================
# Translation
# ============================================================================


class TestTranslate:
    """Test the translate command and the --translate option"""

    def test_translate_default_output(self, local_translation_config, tmp_path):
        """Should write NAME.zh-TW.srt next to the input file"""
        source = tmp_path / "movie.srt"
        source.write_text("1\n00:00:01,000 --> 00:00:02,000\nHello.\n")

        result = CliRunner().invoke(
            cli,
            ["translate", str(source), *fake_server_options(local_translation_config)],
        )

        assert result.exit_code == 0, result.output
        assert "譯文1" in (tmp_path / "movie.zh-TW.srt").read_text()
        assert "Hello." in source.read_text()

    def test_translate_error(self, local_translation_config, tmp_path):
        """Should show the error for a file that is not SRT"""
        source = tmp_path / "movie.srt"
        source.write_text("not a subtitle file")

        result = CliRunner().invoke(
            cli,
            ["translate", str(source), *fake_server_options(local_translation_config)],
        )

        assert result.exit_code != 0
        assert "Not a valid SRT file" in result.output

    def test_transcribe_with_translation(
        self, local_translation_config, sample_audio_wav, tmp_output_dir
    ):
        """Should report the path of the translation"""
        result = CliRunner().invoke(
            cli,
            [
                *("transcribe", str(sample_audio_wav), "--translate"),
                *("-o", str(tmp_output_dir / "original.srt")),
                *("--model", "tiny", "--device", "cpu"),
                *fake_server_options(local_translation_config),
            ],
        )

        assert result.exit_code == 0, result.output
        assert sample_audio_wav.with_name("sample_audio.zh-TW.srt").exists()
        assert "Translation:" in result.output


# ============================================================================
# Folders
# ============================================================================


class TestTranscribeFolder:
    """Test transcribe with a folder instead of a file"""

    def test_folder_with_translation(
        self, local_translation_config, sample_audio_wav, tmp_path
    ):
        """Should process the new files, skip finished ones and show a summary"""
        folder = tmp_path / "films"
        folder.mkdir()
        shutil.copy(sample_audio_wav, folder / "new.wav")
        shutil.copy(sample_audio_wav, folder / "seen.wav")
        (folder / "seen.zh-TW.srt").write_text("翻譯過了")
        (folder / "broken.mp4").write_text("not a video")

        result = CliRunner().invoke(
            cli,
            [
                *("transcribe", str(folder), "--translate"),
                *("--model", "tiny", "--device", "cpu"),
                *fake_server_options(local_translation_config),
            ],
        )

        assert result.exit_code == 1, result.output
        assert "1 done, 1 skipped, 1 failed" in result.output
        assert (folder / "new.srt").exists()
        assert (folder / "new.zh-TW.srt").exists()
        assert (folder / "seen.zh-TW.srt").read_text() == "翻譯過了"
        assert not (folder / "broken.srt").exists()

    def test_folder_with_output(self, tmp_path):
        """Should refuse -o, because each file gets its own subtitles"""
        result = CliRunner().invoke(
            cli, ["transcribe", str(tmp_path), "-o", str(tmp_path / "out.srt")]
        )

        assert result.exit_code == 2
        assert "can't be used with a folder" in result.output

    def test_folder_without_media(self, tmp_path):
        """Should say that there is nothing to transcribe"""
        (tmp_path / "notes.txt").write_text("")

        result = CliRunner().invoke(cli, ["transcribe", str(tmp_path)])

        assert result.exit_code != 0
        assert "No video or audio files" in result.output
