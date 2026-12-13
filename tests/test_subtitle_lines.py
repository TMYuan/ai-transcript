"""Tests for grouping timed words into subtitle lines"""

from dataclasses import dataclass

import pytest

from aitranscript.core.subtitle_lines import break_into_rows, build_subtitle_lines
from aitranscript.models.config import SubtitleConfig


@dataclass
class Word:
    """Stand-in for a faster-whisper word"""

    start: float
    end: float
    word: str


def spoken(text: str, start: float = 0.0, step: float = 0.5) -> list[Word]:
    """Create words that follow each other without pauses"""
    return [
        Word(start + i * step, start + (i + 1) * step, f" {word}")
        for i, word in enumerate(text.split())
    ]


def texts(words: list[Word], **limits) -> list[str]:
    """Build lines and return only their text"""
    return [line.text for line in build_subtitle_lines(words, SubtitleConfig(**limits))]


def test_no_words_gives_no_lines():
    assert texts([]) == []


def test_line_uses_first_and_last_word_times():
    (line,) = build_subtitle_lines(spoken("one two three", 2.0), SubtitleConfig())
    assert (line.start, line.end, line.text) == (2.0, 3.5, "one two three")


def test_sentence_end_starts_new_line():
    assert texts(spoken("I am here now. Where are you?")) == [
        "I am here now.",
        "Where are you?",
    ]


def test_sentence_end_before_closing_quote_starts_new_line():
    assert texts(spoken('He said "come here." Then he left.')) == [
        'He said "come here."',
        "Then he left.",
    ]


def test_short_abbreviation_stays_with_next_word():
    assert texts(spoken("Mr. Cooper is here")) == ["Mr. Cooper is here"]


def test_short_pause_keeps_line_together():
    words = spoken("the bigger pictures in") + spoken("the books", start=2.5)
    assert texts(words) == ["the bigger pictures in the books"]


def test_long_pause_starts_new_line():
    words = spoken("wait for me") + spoken("please", start=5.0)
    assert texts(words) == ["wait for me", "please"]


def test_long_line_splits_after_clause():
    words = spoken("when you go home tonight, call me and tell me what happened")
    assert texts(words, max_duration_s=5.0) == [
        "when you go home tonight,",
        "call me and tell me what happened",
    ]


def test_long_line_without_clause_splits_at_longest_pause():
    words = spoken("one two three four") + spoken("five six seven", start=2.3)
    assert texts(words, max_duration_s=3.0) == ["one two three four", "five six seven"]


def test_all_lines_stay_within_limits():
    config = SubtitleConfig(max_duration_s=4.0, max_width=30)
    lines = build_subtitle_lines(spoken("word " * 100), config)
    assert " ".join(line.text for line in lines).split() == ["word"] * 100
    assert all(line.duration <= 4.0 and len(line.text) <= 30 for line in lines)


def test_cjk_characters_count_as_two_columns():
    words = [Word(i * 0.1, (i + 1) * 0.1, "字") for i in range(30)]
    assert [len(t) for t in texts(words, max_width=40)] == [20, 10]


def test_words_without_duration_are_dropped():
    assert texts([Word(1.0, 1.0, " oh")]) == []


def test_single_long_word_is_cut_to_the_limit():
    (line,) = build_subtitle_lines([Word(1.0, 20.0, " oh")], SubtitleConfig())
    assert (line.start, line.end) == (1.0, 7.0)


@pytest.mark.parametrize(
    ("text", "rows"),
    [
        ("不用分行。", ["不用分行。"]),
        # After punctuation, even if the rows are not exactly balanced
        (
            "以前，在我們村子附近的中山那裡，有一座非常小的城堡。",
            ["以前，在我們村子附近的中山那裡，", "有一座非常小的城堡。"],
        ),
        # After 的 instead of inside the name 莫黑
        (
            "我小時候從村裡一位叫莫黑的阿公那裡聽來的故事。",
            ["我小時候從村裡一位叫莫黑的", "阿公那裡聽來的故事。"],
        ),
        # Two rows, although three would all end after punctuation
        (
            "飛十個鐘頭，再花六個鐘頭抵達，這樣反而還算好，至少能有一段時間好好睡個長覺。",
            [
                "飛十個鐘頭，再花六個鐘頭抵達，這樣反而",
                "還算好，至少能有一段時間好好睡個長覺。",
            ],
        ),
        # Between Latin words, not inside them
        ("one two three four five", ["one two three", "four five"]),
        # A Latin word that is too long stays whole
        ("a" * 50, ["a" * 50]),
    ],
)
def test_break_into_rows(text, rows):
    max_width = 14 if text.startswith("one") else 42
    assert break_into_rows(text, max_width).split("\n") == rows


def test_rows_stay_within_the_limit():
    rows = break_into_rows("字" * 100, 42).split("\n")
    assert "".join(rows) == "字" * 100
    assert all(len(row) <= 21 for row in rows)


def test_row_does_not_start_with_a_closing_mark():
    rows = break_into_rows("字" * 12 + "」" + "字" * 11, 24).split("\n")
    assert not any(row.startswith("」") for row in rows)
