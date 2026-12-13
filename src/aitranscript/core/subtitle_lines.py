"""Group timed words into subtitle lines"""

import unicodedata
from typing import Optional, Protocol

from aitranscript.models.config import SubtitleConfig
from aitranscript.models.segment import TranscriptSegment

SENTENCE_END = tuple(".!?…。！？")
CLAUSE_END = tuple(",;:，、；：") + SENTENCE_END
CLOSING_MARKS = "\"'”’」』)]）"

# A sentence end in a shorter line does not start a new line. This keeps "Mr."
# and "No." together with the words that follow.
MIN_LINE_DURATION_S = 1.0


class TimedWord(Protocol):
    """A word with timing, as returned by faster-whisper"""

    start: float
    end: float
    word: str


def build_subtitle_lines(
    words: list[TimedWord], config: SubtitleConfig
) -> list[TranscriptSegment]:
    """Group words into lines that end at sentences or long pauses

    A line that gets too long is split after its last clause, or at its longest
    pause if it has no clause.

    Args:
        words: Words of the whole file in time order
        config: Limits for one subtitle line

    Returns:
        Subtitle lines in time order
    """
    lines: list[list[TimedWord]] = []
    current: list[TimedWord] = []

    for word in words:
        if current and _starts_new_line(current, word, config):
            lines.append(current)
            current = []
        current.append(word)
        while len(current) > 1 and _is_too_long(current, config):
            split = _best_split(current)
            lines.append(current[:split])
            current = current[split:]

    if current:
        lines.append(current)

    return [segment for line in lines if (segment := _to_segment(line, config))]


def _starts_new_line(
    current: list[TimedWord], word: TimedWord, config: SubtitleConfig
) -> bool:
    """Check whether a word belongs to the next line"""
    if word.start - current[-1].end >= config.max_gap_s:
        return True
    long_enough = current[-1].end - current[0].start >= MIN_LINE_DURATION_S
    return long_enough and _ends_with(current[-1], SENTENCE_END)


def _is_too_long(line: list[TimedWord], config: SubtitleConfig) -> bool:
    """Check whether a line exceeds the time or width limit"""
    duration = line[-1].end - line[0].start
    width = _display_width("".join(w.word for w in line).strip())
    return duration > config.max_duration_s or width > config.max_width


def _best_split(line: list[TimedWord]) -> int:
    """Return the index of the word that should start the next line"""
    # Skip the first third, so that the split does not leave a very short line.
    first = max(1, len(line) // 3)
    for i in range(len(line) - 1, first - 1, -1):
        if _ends_with(line[i - 1], CLAUSE_END):
            return i
    return max(
        range(first, len(line)), key=lambda i: (line[i].start - line[i - 1].end, i)
    )


def _ends_with(word: TimedWord, marks: tuple[str, ...]) -> bool:
    """Check the last punctuation mark of a word, ignoring closing quotes"""
    return word.word.strip().rstrip(CLOSING_MARKS).endswith(marks)


def _display_width(text: str) -> int:
    """Count columns, where a CJK character takes two"""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def _to_segment(
    line: list[TimedWord], config: SubtitleConfig
) -> Optional[TranscriptSegment]:
    """Join words into a segment, or return None if there is no text or duration"""
    text = "".join(w.word for w in line).strip()
    start = line[0].start
    # A single word can be longer than the limit when its timing is wrong.
    end = min(line[-1].end, start + config.max_duration_s)
    if not text or end <= start:
        return None
    return TranscriptSegment(start=start, end=end, text=text)
