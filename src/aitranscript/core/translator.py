"""Translate subtitle lines to Traditional Chinese with a language model"""

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from typing import Callable, Optional

import httpx
from opencc import OpenCC

from aitranscript.core.llama_server import LlamaServer, LlamaServerError
from aitranscript.core.subtitle_lines import break_into_rows
from aitranscript.models.config import TranslationConfig
from aitranscript.models.segment import TranscriptSegment
from aitranscript.utils.logger import get_logger

logger = get_logger(__name__)

# Whisper's code for Mandarin. It writes most of it in Simplified characters.
CHINESE = "zh"

# The reply repeats each source line before its translation. Without that, after a
# line like "kill." the model often gives the next lines the text of the line after
# them. Repeating only the start of the line is not enough (see NOTES.md).
SYSTEM_PROMPT = (
    "你是專業的字幕翻譯。請將字幕逐行翻譯成繁體中文（台灣用語），"
    "保留原意、語氣與風格。\n\n"
    "使用者訊息是 JSON 物件：「history」是前面已翻譯的字幕，只供參考，"
    "用來保持人名、代名詞與用語一致，不要重新翻譯；"
    "「lines」是現在要翻譯的字幕，以行號為鍵；"
    "「following」是後面的字幕，只供參考，不要翻譯。\n"
    "一句話常常跨越多行：仍要逐行翻譯，不要把字移到別行。\n"
    "只輸出一個 JSON 物件，"
    "將每個行號對應到該行的原文（source）與譯文（translation）。"
)

# The characters a translation can have: ASCII without " and \, common symbols,
# Chinese punctuation, Chinese characters and full-width forms. The model
# sometimes inserts a word of another language, such as Korean, and llama-server
# makes that impossible when the JSON schema has this pattern. The code points are
# escaped because some Chinese characters have a second code point that looks the
# same.
TRANSLATION_PATTERN = "^[ !#-\\[\\]-~£¥°·×‐-‧‰-⁞₠-₿℀-⯿　-〿㐀-鿿！-～]+$"

# Stops a reply that never ends. A subtitle line and its translation need about 20 to
# 80 tokens.
MAX_TOKENS_PER_LINE = 300

# A local model needs about 10 s per request, a slow one several minutes.
REQUEST_TIMEOUT_S = 600

ProgressCallback = Callable[[int, int], None]

_to_taiwan = OpenCC("s2tw")


class TranslationError(Exception):
    """Raised when subtitles can't be translated"""


def to_traditional(text: str) -> str:
    """Convert Simplified characters to the Traditional ones used in Taiwan

    Only for text that has_simplified() finds. In Traditional text, OpenCC replaces
    correct characters that are also Simplified ones: 只要 can become 隻要.
    """
    # OpenCC writes the formal 臺, but everyday text in Taiwan uses 台.
    return _to_taiwan.convert(text).replace("臺", "台")


def has_simplified(text: str) -> bool:
    """Check for characters that are used only in Simplified Chinese"""
    return any(
        char != _to_taiwan.convert(char) and not _is_in_big5(char) for char in set(text)
    )


def _is_in_big5(char: str) -> bool:
    """Check whether a character is in the character set for Traditional Chinese"""
    try:
        char.encode("big5")
    except UnicodeEncodeError:
        return False
    return True


class Translator:
    """Translate subtitle lines to Traditional Chinese

    Sends the lines in groups, with the lines around them as context, to an
    OpenAI-compatible service. Without a service URL in the configuration, it runs
    llama-server during the translation.

    Example:
        >>> translator = Translator()
        >>> translator.translate([TranscriptSegment(0.0, 2.5, "Hello.")])
        [TranscriptSegment(start=0.0, end=2.5, text='你好。')]
    """

    def __init__(self, config: Optional[TranslationConfig] = None):
        """Check the settings, without loading a model

        Raises:
            TranslationError: If llama-server or its model is missing
        """
        self.config = config or TranslationConfig()
        self._server = None
        if not self.config.api_url:
            try:
                self._server = LlamaServer(
                    self.config.server_path, self.config.model_path
                )
            except LlamaServerError as e:
                raise TranslationError(str(e)) from e

    def translate(
        self,
        segments: list[TranscriptSegment],
        language: Optional[str] = None,
        on_progress: Optional[ProgressCallback] = None,
    ) -> list[TranscriptSegment]:
        """Translate subtitle lines

        Args:
            segments: Subtitle lines in time order
            language: Spoken language code, if known. Chinese is not translated,
                only converted to Traditional characters
            on_progress: Called with the number of finished lines and all lines

        Returns:
            The same number of lines with the same times. A line that could not be
            translated keeps its original text.

        Raises:
            TranslationError: If the service can't be used
        """
        lines = [segment.text for segment in segments]
        if language == CHINESE:
            if has_simplified("".join(lines)):
                lines = [to_traditional(line) for line in lines]
        elif lines:
            lines = self._translate_lines(lines, on_progress or (lambda *_: None))

        return [
            replace(segment, text=break_into_rows(line, self.config.max_row_width))
            for segment, line in zip(segments, lines)
        ]

    def _translate_lines(
        self, lines: list[str], on_progress: ProgressCallback
    ) -> list[str]:
        """Translate all lines, group by group"""
        translated: list[Optional[str]] = []
        try:
            with self._connect() as client:
                on_progress(0, len(lines))
                while len(translated) < len(lines):
                    end = len(translated) + self.config.lines_per_request
                    self._translate_group(
                        client, lines, min(end, len(lines)), translated
                    )
                    if not any(translated):
                        raise TranslationError(
                            "The model did not return a usable translation. The "
                            "service must support JSON schemas in 'response_format'."
                        )
                    on_progress(len(translated), len(lines))
        except httpx.HTTPStatusError as e:
            raise TranslationError(
                f"The translation service answered with status "
                f"{e.response.status_code}: {e.response.text[:500]}"
            ) from e
        except httpx.HTTPError as e:
            raise TranslationError(
                f"No answer from the translation service: {e}"
            ) from e
        except LlamaServerError as e:
            raise TranslationError(str(e)) from e

        failed = [i for i, text in enumerate(translated, start=1) if text is None]
        if failed:
            logger.warning(f"Lines left in the original language: {failed}")
        return [text or line for text, line in zip(translated, lines)]

    @contextmanager
    def _connect(self) -> Iterator[httpx.Client]:
        """Open a connection to the service, and run llama-server if needed"""
        if self._server:
            with (
                self._server as url,
                httpx.Client(base_url=url, timeout=REQUEST_TIMEOUT_S) as client,
            ):
                yield client
            return

        key = self.config.api_key
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        with httpx.Client(
            base_url=self.config.api_url, headers=headers, timeout=REQUEST_TIMEOUT_S
        ) as client:
            yield client

    def _translate_group(
        self,
        client: httpx.Client,
        lines: list[str],
        end: int,
        translated: list[Optional[str]],
    ) -> None:
        """Translate the next lines up to index end and append them to translated

        After an unusable reply, each half of the group is tried alone. The same
        request is not repeated, because at temperature 0 the reply would be the
        same. A single line that fails is appended as None.
        """
        start = len(translated)
        texts = self._request(client, lines, start, end, translated)
        if texts is not None:
            translated.extend(texts)
        elif end - start == 1:
            translated.append(None)
        else:
            self._translate_group(client, lines, (start + end) // 2, translated)
            self._translate_group(client, lines, end, translated)

    def _request(
        self,
        client: httpx.Client,
        lines: list[str],
        start: int,
        end: int,
        translated: list[Optional[str]],
    ) -> Optional[list[str]]:
        """Ask for the translation of lines[start:end]

        Returns:
            One text per line, or None if the reply is not usable
        """
        first = max(0, start - self.config.lines_before)
        numbers = [str(i + 1) for i in range(start, end)]
        content = {
            "history": [
                {"source": source, "translation": text}
                for source, text in zip(lines[first:start], translated[first:start])
                if text
            ],
            "lines": dict(zip(numbers, lines[start:end])),
            "following": lines[end : end + self.config.lines_after],
        }
        body = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(content, ensure_ascii=False)},
            ],
            "temperature": self.config.temperature,
            "max_tokens": MAX_TOKENS_PER_LINE * len(numbers),
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "translations",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            number: _reply_schema(line)
                            for number, line in content["lines"].items()
                        },
                        "required": numbers,
                        "additionalProperties": False,
                    },
                },
            },
        }
        if self.config.api_model:
            body["model"] = self.config.api_model

        response = client.post("chat/completions", json=body)
        response.raise_for_status()
        try:
            reply = response.json()["choices"][0]["message"]["content"]
        except (ValueError, LookupError, TypeError) as e:
            raise TranslationError(
                f"Unexpected answer from the translation service: {response.text[:500]}"
            ) from e
        return _read_reply(reply, numbers)


def _reply_schema(line: str) -> dict:
    """Return the JSON schema for the translation of one line"""
    return {
        "type": "object",
        "properties": {
            "source": {"const": line},
            "translation": {"type": "string", "pattern": TRANSLATION_PATTERN},
        },
        "required": ["source", "translation"],
        "additionalProperties": False,
    }


def _read_reply(reply: Optional[str], numbers: list[str]) -> Optional[list[str]]:
    """Return the translation of each line number, or None if one is not usable"""
    try:
        translations = json.loads(reply or "")
        texts = [translations[number]["translation"].strip() for number in numbers]
    except (ValueError, LookupError, TypeError, AttributeError):
        return None
    if not all(re.match(TRANSLATION_PATTERN, text) for text in texts):
        return None
    # The model sometimes writes Simplified characters. They are replaced here, before
    # the text becomes context for the next lines, or the model continues with them.
    return [to_traditional(text) if has_simplified(text) else text for text in texts]
