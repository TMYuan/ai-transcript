"""Tests for input/output validation utilities

Tests follow TDD RED phase - these tests will fail until validators.py is implemented.
"""

from pathlib import Path

import pytest

from aitranscript.utils.validators import (
    ValidationError,
    ensure_directory,
    validate_input_file,
    validate_output_path,
)


class TestValidateInputFile:
    """Test input file validation"""

    def test_validate_input_file_exists(self, sample_audio_wav):
        """Should accept existing audio file"""
        result = validate_input_file(sample_audio_wav)
        assert isinstance(result, Path)
        assert result.exists()
        assert result.is_file()

    def test_validate_input_file_nonexistent(self):
        """Should raise ValidationError for nonexistent file"""
        with pytest.raises(ValidationError, match="Input file not found"):
            validate_input_file("/nonexistent/file.mp4")

    def test_validate_input_file_accepts_string(self, sample_audio_wav):
        """Should accept string path and convert to Path"""
        result = validate_input_file(str(sample_audio_wav))
        assert isinstance(result, Path)
        assert result == sample_audio_wav

    def test_validate_input_file_directory_fails(self, tmp_path):
        """Should raise ValidationError when path is a directory"""
        with pytest.raises(ValidationError, match="Path is not a file"):
            validate_input_file(tmp_path)


class TestValidateOutputPath:
    """Test output path validation"""

    def test_validate_output_path_new_file(self, tmp_output_dir):
        """Should accept new file path"""
        output_file = tmp_output_dir / "output.srt"
        result = validate_output_path(output_file)
        assert isinstance(result, Path)
        assert result == output_file.resolve()

    def test_validate_output_path_creates_parent_dirs(self, tmp_path):
        """Should create parent directories when create_dirs=True"""
        output_file = tmp_path / "nested" / "dirs" / "output.srt"
        result = validate_output_path(output_file, create_dirs=True)
        assert result.parent.exists()
        assert result.parent.is_dir()

    def test_validate_output_path_overwrite_false(self, tmp_output_dir):
        """Should raise ValidationError when file exists and overwrite=False"""
        existing_file = tmp_output_dir / "existing.srt"
        existing_file.write_text("existing content")

        with pytest.raises(ValidationError, match="Output file already exists"):
            validate_output_path(existing_file, overwrite=False)

    def test_validate_output_path_overwrite_true(self, tmp_output_dir):
        """Should accept existing file when overwrite=True"""
        existing_file = tmp_output_dir / "existing.srt"
        existing_file.write_text("existing content")

        result = validate_output_path(existing_file, overwrite=True)
        assert isinstance(result, Path)
        assert result == existing_file.resolve()


class TestEnsureDirectory:
    """Test directory creation utility"""

    def test_ensure_directory_creates_new(self, tmp_path):
        """Should create new directory"""
        new_dir = tmp_path / "new_directory"
        result = ensure_directory(new_dir)
        assert result.exists()
        assert result.is_dir()
        assert result == new_dir

    def test_ensure_directory_idempotent(self, tmp_path):
        """Should not fail if directory already exists"""
        existing_dir = tmp_path / "existing"
        existing_dir.mkdir()

        result = ensure_directory(existing_dir)
        assert result.exists()
        assert result.is_dir()

    def test_ensure_directory_nested(self, tmp_path):
        """Should create nested directories"""
        nested_dir = tmp_path / "level1" / "level2" / "level3"
        result = ensure_directory(nested_dir)
        assert result.exists()
        assert result.is_dir()
        assert (tmp_path / "level1").exists()
        assert (tmp_path / "level1" / "level2").exists()
