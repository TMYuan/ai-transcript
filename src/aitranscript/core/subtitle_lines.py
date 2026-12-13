"""Group timed words into subtitle lines, and break lines into rows"""

import math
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

# Marks that belong to the character before them and can't start a row.
NO_ROW_START = CLAUSE_END + tuple(CLOSING_MARKS) + tuple("》〉】—～%％")

# How many columns a row end can move away from the balanced position to reach a
# punctuation mark. Elsewhere it can split a Chinese word, which has no spaces.
PUNCTUATION_RANGE = 12
# The same for 的, which usually ends a word but not a phrase.
PARTICLE_RANGE = 6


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


def break_into_rows(text: str, max_width: int) -> str:
    """Break a subtitle line into as few rows as possible, of similar width

    Rows end after punctuation if possible, and never inside a Latin word.

    Args:
        text: One subtitle line
        max_width: Maximum columns of one row, where a CJK character takes two

    Returns:
        The text with line breaks. A Latin word wider than a row is not broken.
    """
    width = _display_width(text)
    if width <= max_width:
        return text

    rows = math.ceil(width / max_width)
    row_width = width / rows
    best = None
    for i in range(1, len(text)):
        row = text[:i].rstrip()
        if _display_width(row) > max_width:
            break
        if not _can_break(text, i):
            continue
        distance = abs(_display_width(row) - row_width)
        if row.endswith("的"):
            distance += PUNCTUATION_RANGE - PARTICLE_RANGE
        elif not row.endswith(CLAUSE_END):
            distance += PUNCTUATION_RANGE
        needs_extra_row = _display_width(text[i:].lstrip()) > (rows - 1) * max_width
        candidate = (needs_extra_row, distance, i)
        if best is None or candidate < best:
            best = candidate

    if best is None:
        return text
    split = best[-1]
    rest = break_into_rows(text[split:].lstrip(), max_width)
    return f"{text[:split].rstrip()}\n{rest}"


def _can_break(text: str, i: int) -> bool:
    """Check whether a new row can start at index i"""
    if text[i].isspace() or text[i] in NO_ROW_START or text[i - 1] in "「『（《〈【":
        return False
    return not (text[i - 1].isascii() and text[i].isascii()) or text[i - 1].isspace()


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
