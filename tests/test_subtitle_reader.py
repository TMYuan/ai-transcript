"""Tests for reading subtitle files"""

import pytest

from aitranscript.core.subtitle_generator import SubtitleGenerator
from aitranscript.core.subtitle_reader import SubtitleReaderError, read_srt
from aitranscript.models.segment import TranscriptSegment


def test_reads_generated_file(tmp_path):
    """Should return the lines that SubtitleGenerator wrote"""
    segments = [
        TranscriptSegment(0.0, 2.5, "Hello"),
        TranscriptSegment(3661.25, 3663.0, "第一行\n第二行"),
    ]
    path = SubtitleGenerator().generate_srt(segments, tmp_path / "movie.srt")
    assert read_srt(path) == segments


def test_reads_windows_file(tmp_path):
    """Should accept a byte order mark and Windows line ends"""
    path = tmp_path / "movie.srt"
    path.write_bytes("﻿1\r\n00:00:01,000 --> 00:00:02,000\r\nHello\r\n\r\n".encode())
    assert read_srt(path) == [TranscriptSegment(1.0, 2.0, "Hello")]


@pytest.mark.parametrize("content", [b"not a subtitle file", b"\xff\xfe1\x00"])
def test_rejects_other_files(tmp_path, content):
    """Should name the file that is not valid"""
    path = tmp_path / "movie.srt"
    path.write_bytes(content)
    with pytest.raises(SubtitleReaderError, match="movie.srt"):
        read_srt(path)
