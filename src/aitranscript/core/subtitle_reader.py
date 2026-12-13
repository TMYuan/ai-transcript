"""Read subtitle files"""

from pathlib import Path

import srt

from aitranscript.models.segment import TranscriptSegment


class SubtitleReaderError(Exception):
    """Raised when a subtitle file can't be read"""


def read_srt(path: Path) -> list[TranscriptSegment]:
    """Read the lines of an SRT file

    Raises:
        SubtitleReaderError: If the file is not a valid SRT file
    """
    try:
        # Subtitle files made on Windows often start with a byte order mark.
        content = path.read_text(encoding="utf-8-sig")
        return [
            TranscriptSegment(
                start=subtitle.start.total_seconds(),
                end=subtitle.end.total_seconds(),
                text=subtitle.content,
            )
            for subtitle in srt.parse(content)
        ]
    except (ValueError, srt.SRTParseError) as e:
        raise SubtitleReaderError(f"Not a valid SRT file: {path} ({e})") from e
