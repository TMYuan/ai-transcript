"""Input/output validation utilities for pipeline processing

Provides validation functions for file paths and directory management.
"""

from pathlib import Path
from typing import Union


class ValidationError(Exception):
    """Raised when validation fails"""


def validate_input_file(path: Union[str, Path]) -> Path:
    """Validate input file exists and is readable

    Args:
        path: Path to input file (string or Path object)

    Returns:
        Path: Resolved absolute path to the file

    Raises:
        ValidationError: If file doesn't exist or is not a file

    Example:
        >>> validate_input_file("video.mp4")
        PosixPath('/absolute/path/to/video.mp4')
    """
    path = Path(path).resolve()

    if not path.exists():
        raise ValidationError(f"Input file not found: {path}")

    if not path.is_file():
        raise ValidationError(f"Path is not a file: {path}")

    return path


def validate_output_path(
    path: Union[str, Path], overwrite: bool = True, create_dirs: bool = True
) -> Path:
    """Validate output path is writable

    Args:
        path: Path to output file (string or Path object)
        overwrite: If True, allow overwriting existing files (default: True)
        create_dirs: If True, create parent directories if needed (default: True)

    Returns:
        Path: Resolved absolute path to the output file

    Raises:
        ValidationError: If file exists and overwrite=False

    Example:
        >>> validate_output_path("output/subtitles.srt")
        PosixPath('/absolute/path/to/output/subtitles.srt')
    """
    path = Path(path).resolve()

    if path.exists() and not overwrite:
        raise ValidationError(f"Output file already exists: {path}")

    if create_dirs:
        path.parent.mkdir(parents=True, exist_ok=True)

    return path


def ensure_directory(path: Union[str, Path]) -> Path:
    """Ensure directory exists, creating if needed

    Args:
        path: Directory path to create

    Returns:
        Path: Path to the created/existing directory

    Example:
        >>> ensure_directory("output/subtitles")
        PosixPath('/absolute/path/to/output/subtitles')
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
