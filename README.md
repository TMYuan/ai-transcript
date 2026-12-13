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
- **💻 Clean CLI**: Professional command-line interface with progress indicators

## Installation

### Prerequisites

- Python 3.9 or higher
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- CUDA-capable GPU (optional, for acceleration)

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
# Basic usage (detects GPU and spoken language)
uv run aitranscript transcribe video.mp4

# Specify model size and device
uv run aitranscript transcribe video.mp4 --model large --device cuda

# Generate VTT format with custom output
uv run aitranscript transcribe audio.wav --format vtt -o subtitles.vtt

# Set the spoken language when detection is wrong
uv run aitranscript transcribe video.mp4 --language zh
```

## CLI Usage

### Transcribe Command

```bash
uv run aitranscript transcribe [OPTIONS] INPUT_FILE
```

**Options:**

| Option | Description | Default |
|--------|-------------|---------|
| `-o, --output PATH` | Output subtitle file path | Auto-generated |
| `--model MODEL` | Whisper model size: tiny, base, small, medium, large, turbo | turbo |
| `--device DEVICE` | Compute device: cuda, cpu | cuda |
| `--format FORMAT` | Subtitle format: srt, vtt | srt |
| `--language CODE` | Spoken language code (en, zh, es, fr, etc.) | Detected |
| `--batch-size N` | Audio chunks processed at once; use less if GPU memory runs out | 4 |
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

**Video:** MP4, AVI, MKV, MOV, FLV, WMV, WebM
**Audio:** WAV, MP3, FLAC, AAC, OGG, M4A

Other formats work too if FFmpeg's libraries can read them (they are included).

## Project Structure

```
ai-transcript/
├── src/aitranscript/
│   ├── cli/
│   │   └── main.py              # Click-based CLI interface
│   ├── core/
│   │   ├── transcriber.py       # Speech detection and batched Whisper transcription
│   │   ├── subtitle_lines.py    # Timed words → subtitle lines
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
- [Silero VAD](https://github.com/snakers4/silero-vad) - Voice activity detection
- [Click](https://click.palletsprojects.com/) - CLI framework
- [Rich](https://rich.readthedocs.io/) - Terminal formatting

## Support

- **Issues**: [GitHub Issues](https://github.com/TMYuan/ai-transcript/issues)
- **Discussions**: [GitHub Discussions](https://github.com/TMYuan/ai-transcript/discussions)
