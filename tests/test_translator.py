"""Tests for the translation to Traditional Chinese"""

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from aitranscript.core.translator import (
    TRANSLATION_PATTERN,
    TranslationError,
    Translator,
)
from aitranscript.models.config import TranslationConfig
from aitranscript.models.segment import TranscriptSegment


class FakeService:
    """OpenAI-compatible service with replies chosen by the test

    Attributes:
        translate: Function from a line's text to its translation
        fails: Function from the texts of a request to whether the reply is invalid
        status: HTTP status of all answers
        requests: Request bodies in the order they arrived
        headers: Headers of the last request
    """

    def __init__(self):
        self.translate = lambda text: f"譯：{text}"
        self.fails = lambda texts: False
        self.status = 200
        self.requests = []
        self.headers = {}
        service = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 (name set by http.server)
                length = int(self.headers["Content-Length"])
                service.headers = dict(self.headers)
                answer = service.answer(json.loads(self.rfile.read(length)))
                self.send_response(service.status)
                self.send_header("Content-Length", str(len(answer)))
                self.end_headers()
                self.wfile.write(answer)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def answer(self, body):
        self.requests.append(body)
        lines = self.content(-1)["lines"]
        reply = json.dumps(
            {
                n: {"source": text, "translation": self.translate(text)}
                for n, text in lines.items()
            }
        )
        if self.fails(list(lines.values())):
            reply = reply[:-2]
        return json.dumps({"choices": [{"message": {"content": reply}}]}).encode()

    def content(self, index):
        """Return the subtitle lines and context of one request"""
        return json.loads(self.requests[index]["messages"][-1]["content"])


@pytest.fixture
def service():
    service = FakeService()
    yield service
    service.server.shutdown()
    service.server.server_close()


def make_segments(count):
    return [
        TranscriptSegment(start=i, end=i + 0.5, text=f"line {i + 1}")
        for i in range(count)
    ]


def test_keeps_number_of_lines_and_times(service):
    """Should change only the text"""
    segments = make_segments(25)
    progress = []

    result = Translator(TranslationConfig(api_url=service.url)).translate(
        segments, "en", lambda *numbers: progress.append(numbers)
    )

    assert [(s.start, s.end) for s in result] == [(s.start, s.end) for s in segments]
    assert [s.text for s in result] == [f"譯：line {i + 1}" for i in range(25)]
    assert progress == [(0, 25), (10, 25), (20, 25), (25, 25)]


def test_sends_context(service):
    """Should send translated lines before the group and source lines after it"""
    config = TranslationConfig(
        api_url=service.url, lines_per_request=2, lines_before=3, lines_after=1
    )
    Translator(config).translate(make_segments(7))

    assert service.content(0)["history"] == []
    assert service.content(2) == {
        "history": [
            {"source": "line 2", "translation": "譯：line 2"},
            {"source": "line 3", "translation": "譯：line 3"},
            {"source": "line 4", "translation": "譯：line 4"},
        ],
        "lines": {"5": "line 5", "6": "line 6"},
        "following": ["line 7"],
    }


def test_reply_must_repeat_the_source(service):
    """Should make the model write each source line before its translation

    This keeps the translations on their own lines.
    """
    Translator(TranslationConfig(api_url=service.url)).translate(make_segments(2))

    schema = service.requests[0]["response_format"]["json_schema"]["schema"]
    assert schema["required"] == ["1", "2"]
    line = schema["properties"]["2"]
    assert list(line["properties"]) == ["source", "translation"]
    assert line["properties"]["source"] == {"const": "line 2"}


def test_sends_model_and_key(service):
    """Should send the model name and key only if they are set"""
    segments = make_segments(1)
    Translator(TranslationConfig(api_url=service.url)).translate(segments)
    assert "model" not in service.requests[0]
    assert "Authorization" not in service.headers

    config = TranslationConfig(api_url=service.url, api_model="m", api_key="secret")
    Translator(config).translate(segments)
    assert service.requests[1]["model"] == "m"
    assert service.headers["Authorization"] == "Bearer secret"
    assert "secret" not in repr(config)


def test_halves_group_after_invalid_reply(service):
    """Should still translate all lines if only large groups fail"""
    service.fails = lambda texts: len(texts) > 3
    result = Translator(TranslationConfig(api_url=service.url)).translate(
        make_segments(10)
    )

    assert [s.text for s in result] == [f"譯：line {i + 1}" for i in range(10)]


@pytest.mark.parametrize("bad_text", ["", "  ", "有些 곳곳 白色", "とにかく先拍"])
def test_line_without_translation_keeps_original(service, bad_text):
    """Should keep the text of a line whose translation is empty or not Chinese"""
    service.translate = lambda text: bad_text if text == "line 4" else "好"
    result = Translator(TranslationConfig(api_url=service.url)).translate(
        make_segments(6)
    )

    assert [s.text for s in result] == ["好", "好", "好", "line 4", "好", "好"]
    # The failed line is not shown to the model as an example of a translation.
    assert "line 4" not in [pair["source"] for pair in service.content(-1)["history"]]


def test_service_without_usable_replies(service):
    """Should stop after the first group instead of trying the whole file"""
    service.fails = lambda texts: True
    with pytest.raises(TranslationError, match="usable translation"):
        Translator(TranslationConfig(api_url=service.url)).translate(make_segments(100))
    assert len(service.requests) < 20


def test_service_errors(service):
    """Should report the status, or that nothing answers"""
    service.status = 401
    translator = Translator(TranslationConfig(api_url=service.url))
    with pytest.raises(TranslationError, match="status 401"):
        translator.translate(make_segments(1))

    translator = Translator(TranslationConfig(api_url="http://127.0.0.1:9/v1"))
    with pytest.raises(TranslationError, match="No answer"):
        translator.translate(make_segments(1))


def test_unexpected_answer(service, monkeypatch):
    """Should show an answer that is not in the OpenAI format"""
    monkeypatch.setattr(service, "answer", lambda body: b'{"error": "no credits"}')
    with pytest.raises(TranslationError, match="no credits"):
        Translator(TranslationConfig(api_url=service.url)).translate(make_segments(1))


# Correct Traditional text that OpenCC would change to 隻要, 不準 and 傢夥.
TRADITIONAL = "我個人是只要一上車，就不准那傢伙說話。"


def test_chinese_is_only_converted(service):
    """Should convert Simplified characters without asking the model"""
    translator = Translator(TranslationConfig(api_url=service.url))

    simplified = ["我还是在台湾", "在村里"]
    segments = [TranscriptSegment(0.0, 1.0, text) for text in simplified]
    result = translator.translate(segments, "zh")
    assert [s.text for s in result] == ["我還是在台灣", "在村裡"]

    segments = [TranscriptSegment(0.0, 1.0, TRADITIONAL)]
    assert translator.translate(segments, "zh") == segments
    assert service.requests == []


def test_simplified_characters_in_translation(service):
    """Should replace Simplified characters before they become context"""
    service.translate = lambda text: (
        "我还是在这里。" if text == "line 1" else TRADITIONAL
    )
    config = TranslationConfig(api_url=service.url, lines_per_request=1)
    result = Translator(config).translate(make_segments(2))

    assert [s.text for s in result] == ["我還是在這裡。", TRADITIONAL]
    assert service.content(1)["history"][0]["translation"] == "我還是在這裡。"


def test_long_translation_is_broken_into_rows(service):
    """Should keep rows within 21 Chinese characters"""
    service.translate = (
        lambda text: "面對這些變化時要先退一步，再看看更宏大的局勢如何。"
    )
    result = Translator(TranslationConfig(api_url=service.url)).translate(
        make_segments(1)
    )
    assert result[0].text == "面對這些變化時要先退一步，\n再看看更宏大的局勢如何。"


def test_runs_llama_server(local_translation_config):
    """Should translate with llama-server if no service URL is set"""
    result = Translator(local_translation_config).translate(make_segments(2))
    assert [s.text for s in result] == ["譯文1", "譯文2"]


def test_llama_server_errors(local_translation_config, tmp_path):
    """Should report a failed start, and missing files before the translation"""
    local_translation_config.model_path.write_text("broken")
    with pytest.raises(TranslationError, match="stopped while loading"):
        Translator(local_translation_config).translate(make_segments(1))

    local_translation_config.model_path = tmp_path / "missing.gguf"
    with pytest.raises(TranslationError, match="missing.gguf"):
        Translator(local_translation_config)


def test_no_lines(service):
    """Should not send a request for a file without speech"""
    assert Translator(TranslationConfig(api_url=service.url)).translate([]) == []
    assert service.requests == []


def test_pattern():
    """Should allow Chinese text and reject letters of other languages"""
    for text in ["「你好！」他說——", "20% 的人用 LibriVox…", "♪ 音樂 ♪", "１·２～３"]:
        assert re.match(TRANSLATION_PATTERN, text), text
    for text in ["곳곳", "とにかく", "カナ", "hãy", "привет", 'a "b"', "a\\b", "a\nb"]:
        assert not re.match(TRANSLATION_PATTERN, text), text
