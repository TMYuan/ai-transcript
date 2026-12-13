# Notes

Newest first. Code facts are in the code and README; this file holds results, decisions and the next step.

## Next task: translate subtitles to Traditional Chinese (handoff, 2026-12-13)

**Goal (the user's request):** get Chinese subtitles for a video in any language and have PotPlayer load
them automatically. Transcription is done; translation is not started.

### Decisions

- No second speech model (no Qwen3-ASR, Cohere or similar). Whisper `turbo` stays.
- Local first: `llama-server` on the GTX 1080. An online service with the same API can still be set by URL.
- The user mostly watches English, Japanese and Korean videos: test the translation with all three.
- Proposed to the user, not objected to, but not confirmed either: saving `movie.zh-TW.srt` next to the video.
  Today the output goes to the current folder.
- Traditional Chinese is inferred from the user's setup (Taiwan), not stated for this task.

### Facts to design around

- **GPU memory (GTX 1080, 8 GB):** transcription uses about 2.9 GB with `--batch-size 4`, and `ModelManager`
  keeps the model loaded until the process ends. The translation models below need 6–7.5 GB. Both don't fit
  together: transcribe, free the Whisper model, then load the translation model. If `llama-server` is already
  running, transcription fails with the "Not enough GPU memory" error.
- **Chinese audio** needs no translation, only Simplified → Traditional: Whisper wrote Simplified for a
  Mandarin recording.
- `~/.local/src/llama.cpp/build/bin/llama-server` is built for this GPU (CUDA 12.6; CUDA 13 doesn't support it).
- Models (none tested for Traditional Chinese yet):
  - `IndexTeam/Index-Translate-9B-GGUF` Q4_K_M, 5.8 GB, not downloaded. Best of the small models in Subtitle
    Edit's test (about 24 lines of English dialogue), so it is the first one to try. There is also a 2B.
  - `tencent/Hy-MT3-7B-GGUF`, not downloaded. Only the 30B version was in that test.
  - Qwen4-35B-A3B, already in `~/models/`, about 16 tokens/s. Start command: `~/playground/home-lab/AGENTS.md`.
- Turn thinking off for models that think (`"chat_template_kwargs": {"enable_thinking": false}`), or a reply
  can be empty or take minutes.

### Suggested design

- A `TranslationConfig` in `models/config.py` and a `core/translator.py` that turns `TranscriptSegment`s into
  new ones with the same times. The pipeline calls it between transcription and `SubtitleGenerator`.
- Talk to an OpenAI-compatible `/v1/chat/completions` URL. That covers the local server and online services.
- Translate in groups with context, not line by line, because lines are often parts of a sentence. Subtitle
  Edit's defaults are a good start: 10 lines per request, 12 translated lines before and 3 source lines after
  as context, temperature 0.2. If the reply has the wrong number of lines, retry, then halve the group.
  Source: `docs/features/auto-translate-advanced.md` in the SubtitleEdit/subtitleedit repo.
- Limits from the user's `ref.md`: at most 20–22 Chinese characters per row, names translated consistently.
- Keep the original-language file too, so a bad translation can be redone without transcribing again.

### Done when

- One command turns `test.mp4` into a Traditional Chinese file with the same number of lines and the same times.
- A few minutes of real English, Japanese and Korean video were checked for quality, and the full time was measured.
- The user has opened the result in PotPlayer. That it loads `movie.zh-TW.srt` for `movie.mp4` by itself is
  expected but was not tested.

### Test material

- `test.mp4`: 70 s of English speech, only on this PC (ignored by git).
- Film, 96 min, English: <https://archive.org/download/Night.Of.The.Living.Dead_1080p/NightOfTheLivingDead_DVD5_512kb.mp4>
- Japanese, 5 min: <https://archive.org/download/gongitsune_um_librivox/gongitsune_01_niimi.mp3>
- Korean: not found yet, and Korean transcription is not tested yet either.
- Mandarin, 5 min: <https://archive.org/download/art_of_war_chinese_1506_librivox/artofwar_06_sun.mp3>

## 2026-12-13: speed rewrite (f681e6b)

96-minute film on the GTX 1080, full command: **about 115 s**. The old version needed about 86 min (estimated from
31 sampled lines), because it processed the whole audio again for every line.

Where the time goes (107 s run): GPU encoder 56, rest of the transcription 17, speech detection 16, decoding 8,
model loading 4, word times 3. The encoder is the limit, so more code changes would gain little.

Accuracy on a 21-min audiobook against the book's text (3,309 words):

| Mode (`turbo`) | Time | Word errors | Missing words |
|---|---|---|---|
| **Batched, clips cut at pauses (used)** | 41 s | 5.5% | 36 |
| Batched, with Whisper timestamps | 53 s | 5.6% | 37 |
| One by one | 82 s | 6.3% | 29 |

Findings:

- Cutting the silence out between speech ranges (the default of faster-whisper's batched mode) put 19 words of the
  film seconds away from their sentence and lost real dialogue. Clips that keep the silence fix both.
- Clips must be cut at pauses. Fixed 30 s cuts lost about a third of the words of continuous speech.
- `--batch-size` 8 is only 5% faster than 4 but uses 4.9 GB instead of 2.9 GB. 16 ran out of memory.
- `float32` was not faster than `int8` and once took 365 s instead of 8 s (batch 8).
- Speech models for one language: Whisper `turbo` has 4.8% character errors on Japanese, better than Kotoba-Whisper
  (6.9%) and Parakeet Japanese (5.9%) (dev.classmethod.jp/articles/japanese-asr-l40s-fleurs-benchmark). Qwen3-ASR is
  clearly better for Chinese (arXiv 2601.21337), but the user decided against a second model.

Known limits:

- Audiobook recordings often come out without capitals and punctuation (48 of 49 clips; film: 1 of 108). Lines then
  break only at pauses and length limits.
- In Japanese and Chinese, a single character can end up on the wrong side of a pause.
