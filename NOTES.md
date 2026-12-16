# Notes

Newest first. Code facts are in the code and README; this file holds results, decisions and the next step.

## 2026-12-16: many videos in one command

`transcribe FOLDER [--translate]` processes the video and audio files of a folder (item 1 below). Decided with the
user:

- An existing `NAME.srt` without `NAME.zh-TW.srt` is translated, not transcribed again. It can be from a run that
  stopped during the translation, or it came with the video; both are good sources, and it is never replaced.
  Only SRT: with `--format vtt`, such a file fails, because there is no VTT reader.
- Audio files are included. The folder is searched only for the extensions in `MEDIA_EXTENSIONS`.
- Each file is transcribed and translated before the next one starts, so the first film is ready after about 19 min.
  The models are loaded again for every file, which costs seconds per file. Not worth changing.

Tested with `test.mp4` (70 s) on the GPU: transcribe and translate 42 s, translate the existing `NAME.srt` 28 s.
Ctrl+C during the translation stops the run and `llama-server`.

## 2026-12-14: feature ideas

Suggested to the user, who wants to keep the list for later. Best first. Ask before starting one. Item 1 is done
(2026-12-16, see above).

1. **Many videos in one command:** done on 2026-12-16.
2. **Name list:** a text file with lines such as `Barbara = 芭芭拉`, used as hint words for Whisper (faster-whisper has
   `hotwords` and `initial_prompt`) and in the translation prompt. For names that are recognized wrongly or translated in
   different ways. Not tested how much it helps.

   **Next step** (the user wants it next time, explained on 2026-12-16; ask before starting):
   - Format: `Barbara = 芭芭拉`; a line without `=` is only a hint for Whisper. Use the left side as `hotwords` for
     Whisper and the pairs as a fixed list in the translation prompt, sent with every request.
   - Checked in faster-whisper 1.2.1: in the batched mode, `hotwords` and `initial_prompt` are put before every clip,
     so the hints apply to the whole film.
   - Risk: Whisper may write a listed name where the audio is unclear or quiet. Not known whether Index-Translate
     follows such a list.
   - Test first: the 96-minute film with and without a list of its 6 to 8 main names (about 40 min of GPU time).
     Count misheard names, inconsistent Chinese names, and names that appear where nobody says them. If the hints add
     more errors than they fix, keep only the translation part.
   - Not decided: `names.txt` in the video's folder, used automatically (suggested, fits the folder command: one list
     per series), or a `--names FILE` option. It does not fix other misheard words such as "masks" for "murder".
3. **Subtitles inside the video:** take a text subtitle from an MKV file and only translate it. No transcription errors,
   and about 2 min less per film. Not possible for subtitles stored as pictures (common on DVD and Blu-ray).
4. **Both languages in one file:** original and Chinese on screen together. More text on the screen.
5. **Continue after an interruption:** the translation is written only at the end, so a crash loses all of it. The
   original subtitles are saved before.

Also possible, not needed now: `--output-dir` for both files. PotPlayer can search another folder: Preferences (F5) >
Subtitles > Fade/3D/Location > Custom Subtitle Storage Locations. Forum users say that it needs a full path to load only
matching names. Not tested, also not whether `movie.zh-TW.srt` matches `movie.mp4` there.

Deferred before: speaker detection (next section) and a faster translation ("Possible next step: speed").

## 2026-12-14: speaker detection tested, deferred

The user deferred this and the translation speedup (see "Possible next step: speed" below). Nothing is in the code.

Tested: `sherpa-onnx` 2.0.4 on the CPU (6 threads) with `sherpa-onnx-pyannote-segmentation-3-0` and the voice model
`wespeaker_en_voxceleb_resnet34_LM`, on two 10-minute parts of the test film. The labels were compared with the dialogue
by reading, not by listening.

| Threshold | Speakers found, 0:00 to 10:00 | Speakers found, 47:00 to 57:00 |
|---|---|---|
| 0.5 | 24 | 35 |
| 0.7 | 12 | 16 |
| 0.85 | 6 (really 3: Johnny, Barbara, radio) | 7 |

- Changes of speaker are mostly found, with some misses and false changes.
- Labels for one person are not reliable: at 0.85, Johnny, Barbara and Ben each got two, for example when Johnny changes
  his voice. A second voice model (`3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced`) also found too many speakers
  (21 in the first part at 0.5; other thresholds were not tested).
- 14 of 186 lines were marked as having two speakers at 0.85 (each for at least 0.4 s). Some of these marks are wrong.
- Time: 67 s and 124 s for 10 minutes of audio, so at most about 11 to 20 min for a 96-minute film (estimated). Probably
  too high: a transcription ran on the same PC at that time. Measure again before deciding because of the time.
- `pyannote.audio` 4.2 needs `torch>=2.8` and Python 3.11, but this project has `torch<=2.7.1`. Its models also need a
  Hugging Face account. In a study of ten films, its best free model gave 27.6% of the dialogue time to the wrong speaker
  (arXiv 2609.30121, table 5).

If this is continued: for films, only separate two speakers within a line (`- What?` / `- To be right, ...`), as an
option that is off by default, and reduce the time first. Labels such as "Speaker 1" make sense only for recordings with
few speakers (interviews, meetings), which were not tested.

## 2026-12-14: translation to Traditional Chinese

`transcribe --translate` writes `movie.zh-TW.srt` next to the video; `translate movie.srt` repeats only the
translation. Model: `IndexTeam/Index-Translate-9B-GGUF` Q4_K_M in `~/models/`, run by `llama-server`.

96-minute film (789 lines) on the GTX 1080, full command: **19 min**, of which the transcription takes 2. That is about
1.3 s per line; nearly all of it is the model writing text (28 tokens/s).

The user confirmed that PotPlayer loads the subtitles. With both files next to the video, it shows `movie.srt` (original
language) first. The user switches to the Chinese file by hand and does not want other file names.

The warning `GPU device discovery failed ... /sys/class/drm/card0/device/vendor` is harmless. `import onnxruntime`
prints it because the display device in WSL is virtual and has no `vendor` file. Only the speech detection uses
onnxruntime, always on the CPU; Whisper uses the GPU through CTranslate2.

### The reply must repeat each source line

Asked only for translations, the model sometimes moves text to the wrong line after a short fragment such as "kill.":
the next 5 to 10 lines then show the text of the line after them. The number of lines and the times are still
correct, so only a comparison of the text finds this. Shifted lines in 535 lines of the film, counted with a
multilingual sentence-similarity model (`paraphrase-multilingual-MiniLM-L12-v2`), checked by reading:

| Request format | Shifted | Reply tokens |
|---|---|---|
| Translation only | 26 | about 9,000 (estimated) |
| Same, without the following lines as context | 24 | 9,018 |
| Same, 5 lines per request instead of 10 | 13 | 9,122 |
| Reply repeats the first 12 columns of the source | 6 | not recorded |
| Reply repeats the first 24 columns | 7 | 15,956 |
| **Reply repeats the whole source line (used)** | **1** | 18,469 |

With only the start repeated, some translations were cut off in the middle. The final version has 3 flagged lines in
all 789, and none of them is really shifted.

### Other findings

- The model sometimes writes a word of another language (Korean, Japanese, Vietnamese). The `pattern` in the JSON
  schema makes that impossible, because `llama-server` applies it while the model writes.
- It also writes Simplified characters in 1 to 3% of the lines. OpenCC replaces them, but only in lines that have a
  character outside Big5. On correct Traditional text, OpenCC (`s2tw`) causes errors: 只要 → 隻要, 不准 → 不準,
  傢伙 → 傢夥. `s2twp` is worse: it also replaces words (類型 → 型別).
- If a model does not fit on the GPU, the Windows driver moves a part to normal memory without an error: with two
  servers at the same time, a 65-line file was not finished after 4.5 minutes instead of about 1.5. `torch.cuda.mem_get_info()` does not see the memory of
  other programs in WSL, so the check before the start asks `nvidia-smi`.
- Temperature 0 is what the model card recommends. 0.2 was not better.

### Quality and known limits

- English, Japanese and Korean were read line by line in parts: natural Taiwan Chinese, and names are mostly
  consistent. Exceptions: Barbara is 芭芭拉 but once 巴芭拉, and Ben is 本 twice (reads badly: 本在樓上…) and once Ben.
- Most remaining errors come from the transcription: "masks" instead of "murder" became 面具襲擊. Korean
  transcription works, but this vlog with background noise has many wrong words.
- A sentence over two lines can repeat a few words, because each line is translated completely.
- Not tested: an online service (`--api-url` was tested only with a local `llama-server`), Cantonese, and other models
  such as `tencent/Hy-MT3-7B-GGUF`.

### Possible next step: speed

Two requests at the same time (`--parallel 2`, 6.4 GB) ran at nearly the full speed each. Translating the two halves
of a film in parallel could save about 40% of the time (a 96-minute film: 12 instead of 19 min, estimated), but names
could differ between the halves. Deferred by the user on 2026-12-14. Speaker detection would change the lines, so do
that first if both are wanted.

### Test material

- `test.mp4`: 70 s of English speech, only on this PC (ignored by git).
- Film, 96 min, English: <https://archive.org/download/Night.Of.The.Living.Dead_1080p/NightOfTheLivingDead_DVD5_512kb.mp4>
- Japanese, 5 min: <https://archive.org/download/gongitsune_um_librivox/gongitsune_01_niimi.mp3>
- Korean, vlog, minutes 5 to 10 were used: <https://archive.org/download/youtube-NRaYgvXiQBg/NRaYgvXiQBg.mp4>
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
