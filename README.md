# AI Transcript

> AI-powered video transcription with Whisper and VAD for accurate subtitle generation

Generate high-quality subtitles from video or audio files using OpenAI's Whisper model with intelligent voice activity detection (VAD) for optimal accuracy.

## Features

- **🎯 High Accuracy**: Combines Silero VAD + Faster-Whisper for precise speech detection and transcription
- **💬 Readable Lines**: Subtitles end at sentences or pauses, not in the middle of a phrase
- **⚡ GPU Accelerated**: A 96-minute film takes about 2 minutes on a GTX 1080, with about 3 GB of GPU memory
- **📝 Multiple Formats**: Export to SRT or VTT subtitle formats
- **🎬 Video & Audio**: Supports MP4, AVI, MKV, MOV, WAV, MP3, FLAC, and more
- **🛠️ Flexible Models**: Choose from tiny to large Whisper models, or turbo (default) for the best balance
- **🌍 Multi-language**: Detects the spoken language, with support for 99+ languages
- **🈶 Traditional Chinese**: Translates the subtitles on your own GPU, or with an OpenAI-compatible service
- **💻 Clean CLI**: Professional command-line interface with progress indicators

## Installation

### Prerequisites

- Python 3.9 or higher
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- CUDA-capable GPU (optional, for acceleration)
- For translation: [llama.cpp](https://github.com/ggml-org/llama.cpp) and a translation model, see [Translation](#translation)

### Install with uv (Recommended)

```bash
# Clone repository
git clone https://github.com/TMYuan/ai-transcript.git
cd ai-transcript

# Install dependencies
uv sync
```

### Install with pip

```bash
git clone https://github.com/TMYuan/ai-transcript.git
cd ai-transcript
pip install -e .
```

## Quick Start

```bash
# Basic usage (detects the spoken language, writes video.srt next to the video)
uv run aitranscript transcribe video.mp4

# Specify model size and device
uv run aitranscript transcribe video.mp4 --model large --device cuda

# Generate VTT format with custom output
uv run aitranscript transcribe audio.wav --format vtt -o subtitles.vtt

# Set the spoken language when detection is wrong
uv run aitranscript transcribe video.mp4 --language zh

# Also translate to Traditional Chinese, into video.zh-TW.srt next to the video
uv run aitranscript transcribe video.mp4 --translate

# All videos in a folder, skipping the ones that are finished
uv run aitranscript transcribe /mnt/d/films --translate
```

## CLI Usage

### Transcribe Command

```bash
uv run aitranscript transcribe [OPTIONS] INPUT
```

`INPUT` is a video or audio file, or a folder of them (see [A folder of videos](#a-folder-of-videos)).

**Options:**

| Option | Description | Default |
|--------|-------------|---------|
| `-o, --output PATH` | Output subtitle file path; an existing file is replaced. Not for a folder | `NAME.srt` next to the video; stops if it already exists |
| `--model MODEL` | Whisper model size: tiny, base, small, medium, large, turbo | turbo |
| `--device DEVICE` | Compute device: cuda, cpu | cuda |
| `--format FORMAT` | Subtitle format: srt, vtt | srt |
| `--language CODE` | Spoken language code (en, zh, es, fr, etc.) | Detected |
| `--batch-size N` | Audio chunks processed at once; use less if GPU memory runs out | 4 |
| `--translate` | Also translate to Traditional Chinese, see [Translation](#translation) | - |
| `-q, --quiet` | Minimal output (no progress bars) | - |
| `-v, --verbose` | Detailed logging for debugging | - |

**Examples:**

```bash
# Fast transcription with tiny model on CPU
uv run aitranscript transcribe video.mp4 --model tiny --device cpu

# High accuracy with large model on GPU
uv run aitranscript transcribe video.mp4 --model large --device cuda

# Quiet mode for scripting
uv run aitranscript transcribe video.mp4 --quiet -o output.srt

# Verbose output for debugging
uv run aitranscript transcribe video.mp4 --verbose
```

### A folder of videos

```bash
uv run aitranscript transcribe /mnt/d/films --translate
```

This processes the video and audio files in the folder one after another, in name order; subfolders are not searched.
The subtitles are written next to each file, as for a single file. A file is skipped if it is finished: it has
`NAME.zh-TW.srt` with `--translate`, or `NAME.srt` without it. With `--translate`, an existing `NAME.srt` is
translated without transcribing again, for example after a run that stopped during the translation. It is never
replaced. A file that fails doesn't stop the others.

At the end, a table shows what happened to each file. The exit code is 1 if a file failed. Ctrl+C stops the whole run.

### Translation

```bash
# Transcribe and translate
uv run aitranscript transcribe /mnt/d/films/movie.mp4 --translate

# Translate an SRT file, for example to try another model without transcribing again
uv run aitranscript translate movie.srt
```

`transcribe --translate` writes two files next to the video, where video players look for subtitles: the original
subtitles as `movie.srt` (or the path in `-o`) and the translation as `movie.zh-TW.srt`. An existing
`movie.zh-TW.srt` is replaced. Chinese speech is not translated, only converted to Traditional characters.

The translation runs on the GPU with `llama-server`, which is started after the transcription and stopped when the
translation is finished. The default model is [Index-Translate-9B](https://huggingface.co/IndexTeam/Index-Translate-9B-GGUF)
(`Q4_K_M`), which needs 5.8 GB of free GPU memory. On a GTX 1080, a 96-minute film takes about 17 minutes to
translate, or 19 minutes with the transcription.

| Option | Description | Default |
|--------|-------------|---------|
| `--translation-model FILE` | GGUF file; also `AITRANSCRIPT_TRANSLATION_MODEL` | `~/models/Index-Translate-9B-GGUF/Index-Translate-9B.Q4_K_M.gguf` |
| `--llama-server FILE` | llama-server program; also `AITRANSCRIPT_LLAMA_SERVER` | `~/.local/src/llama.cpp/build/bin/llama-server` |
| `--api-url URL` | Use a running OpenAI-compatible service, for example `http://127.0.0.1:8080/v1`. It must support JSON schemas. **The subtitles are sent to it** | - |
| `--api-model NAME` | Model name for that service | - |

The key for `--api-url` is read from the environment variable `AITRANSCRIPT_API_KEY`.

### Help

```bash
# Show help
uv run aitranscript --help

# Show transcribe command help
uv run aitranscript transcribe --help

# Show version
uv run aitranscript --version
```

## Supported Formats

**Video:** MP4, M4V, AVI, MKV, MOV, FLV, WMV, WebM, MPG, MPEG, TS
**Audio:** WAV, MP3, FLAC, AAC, OGG, Opus, M4A

Other formats work too if FFmpeg's libraries can read them (they are included), but only as a single file: a folder
is searched only for the formats above.

## Project Structure

```
ai-transcript/
├── src/aitranscript/
│   ├── cli/
│   │   └── main.py              # Click-based CLI interface
│   ├── core/
│   │   ├── transcriber.py       # Speech detection and batched Whisper transcription
│   │   ├── subtitle_lines.py    # Timed words → subtitle lines, lines → rows
│   │   ├── translator.py        # Translation to Traditional Chinese
│   │   ├── llama_server.py      # Runs llama-server during the translation
│   │   ├── subtitle_reader.py   # Reads SRT files
│   │   └── subtitle_generator.py # SRT/VTT generation
│   ├── models/
│   │   ├── config.py            # Configuration dataclasses
│   │   └── segment.py           # Transcript segments
│   ├── pipeline/
│   │   └── transcription_pipeline.py # End-to-end orchestration
│   └── utils/
│       ├── validators.py        # Input/output validation
│       └── logger.py            # Centralized logging
├── tests/                       # Test suite
├── pyproject.toml               # Project configuration
└── README.md                    # This file
```

## License

MIT License - see LICENSE file for details.

## Acknowledgments

- [OpenAI Whisper](https://github.com/openai/whisper) - Speech recognition model
- [Faster-Whisper](https://github.com/guillaumekln/faster-whisper) - Optimized Whisper implementation
- [Index-Translate](https://github.com/bilibili/Index-Translate) - Translation model
- [llama.cpp](https://github.com/ggml-org/llama.cpp) - Runs the translation model
- [OpenCC](https://github.com/BYVoid/OpenCC) - Simplified to Traditional Chinese conversion
- [Silero VAD](https://github.com/snakers4/silero-vad) - Voice activity detection
- [Click](https://click.palletsprojects.com/) - CLI framework
- [Rich](https://rich.readthedocs.io/) - Terminal formatting

## Support

- **Issues**: [GitHub Issues](https://github.com/TMYuan/ai-transcript/issues)
- **Discussions**: [GitHub Discussions](https://github.com/TMYuan/ai-transcript/discussions)
