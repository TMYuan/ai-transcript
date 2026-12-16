# ai-transcript

Command-line tool that makes subtitles (SRT or VTT) from video and audio with faster-whisper. It is for the
user's own videos, played in PotPlayer on Windows; it runs in WSL on a GTX 1080.

**Status:** active. Transcription and translation to Traditional Chinese work, also for all videos of a folder, and
PotPlayer loads the subtitles. Next: the name list (NOTES.md, feature ideas, item 2).
See the top of [NOTES.md](NOTES.md).

## Commands

```bash
uv sync --extra dev                              # setup
uv run aitranscript transcribe video.mp4         # writes video.srt next to the video
uv run aitranscript transcribe video.mp4 --translate   # also writes video.zh-TW.srt there
uv run aitranscript transcribe FOLDER --translate      # every video in FOLDER, skips finished ones
uv run aitranscript translate video.srt          # translate again without transcribing
uv run --extra dev ruff format . && uv run --extra dev ruff check --fix . && uv run --extra dev pytest   # verify, ~50 s
```

The tests run real Whisper models (`tiny`, `base`, `turbo`): the first run downloads them, and the GPU needs
about 3 GB free. The translation tests use a fake server, not the real model: after changing the prompt, the reply
format or `llama_server.py`, also run `--translate` on real videos and compare the lines (NOTES.md says why).

Before running the tests or measuring time, check that the user is not processing a video:
`pgrep -af 'aitranscript|llama-server'`. Both use the same GPU and CPU, so the video takes longer and the measured
times are wrong. If one is running, wait or ask, and never stop it.

## Key files

- `src/aitranscript/core/transcriber.py`: decoding, speech detection, batched Whisper, word times
- `src/aitranscript/core/subtitle_lines.py`: groups words into subtitle lines
- `src/aitranscript/core/translator.py`: prompt, groups of lines with context, checks of the reply
- `src/aitranscript/core/llama_server.py`: starts and stops `llama-server` for the translation
- `src/aitranscript/pipeline/transcription_pipeline.py`: the steps for one file or many
- `src/aitranscript/models/config.py`: all settings and defaults
- `NOTES.md`: measurements, decisions, known limits. Read it before changing speed, batching, clip cutting or the
  translation prompt.

## Commits

Commits: push. After the verify command passes and the work is committed (global Commits rule), push to
`origin master` without asking. The repo is public, so check the new commits first (`git diff origin/master..HEAD`):
no secret-looking files or keys, no personal paths such as `/home/...` or `/mnt/c/Users/...`, and no videos or other
large files. If something looks wrong, ask instead. Never force-push, amend or rebase.

<!-- ruff-claude-hook-start -->

# Ruff Hook - Instructions for Coding Agents

## Automatic Code Quality Workflow

This project has an automated ruff workflow that runs **after you edit or create any Python file**.

**Which agents get the hook:** it is a Claude Code `PostToolUse` hook (`.claude/settings.json`
runs `ruff-claude-hook`). Other agents (Codex, etc.) don't get it: after editing a Python file,
run `uv run ruff check --fix <file> && uv run ruff format <file> && uv run ruff check <file>`
yourself and apply the same rules below to its output.

### How It Works

When you edit or create a Python file, a PostToolUse hook automatically executes:

1. **ruff check --fix** - Automatically fixes linting errors where possible
2. **ruff format** - Formats code to PEP 8 standard
3. **ruff check** - Validates no errors remain

### Your Responsibilities

**If you see this message:**
```
❌ Ruff errors in <file>:
```

**Then you MUST:**

1. **Read the error output** displayed by the hook
2. **Read the file** to understand the context
3. **Fix each error** immediately in the file
4. **Verify the fix** by checking if the errors are resolved
5. **NEVER report completion** while ruff errors exist

### Example Workflow

**User request:** "Add logging to api.py"

**Step 1:** You edit api.py to add logging
```
[Hook runs automatically]
✅ Ruff checks passed: api.py
```

**Step 2:** Report to user:
"Added logging to api.py. All code quality checks passed."

---

**If there are errors:**

**Step 1:** You edit api.py
```
[Hook runs automatically]
❌ Ruff errors in api.py:

api.py:23:5: F841 Local variable 'level' is assigned to but never used
api.py:45:1: F821 Undefined name 'logger'

⚠️  Claude: You MUST fix these errors before continuing
```

**Step 2:** Read the file and fix errors
- Use Read tool to view api.py
- Fix F841: Remove or use the unused `level` variable
- Fix F821: Import or define `logger`

**Step 3:** Edit the file again with fixes
```
[Hook runs automatically]
✅ Ruff checks passed: api.py
```

**Step 4:** Report to user:
"Added logging to api.py. Fixed linting errors (unused variable, missing import). All quality checks passed."

### What NOT to Do

❌ **WRONG:**
```
User: "Add logging to api.py"
You: [Edit file]
[Hook shows errors]
You: "Done! Added logging to api.py."  ← WRONG! Errors not fixed!
```

❌ **WRONG:**
```
User: "Add logging to api.py"
You: [Edit file]
[Hook shows errors]
You: "I'll fix the errors"  ← WRONG! Just saying, not doing!
```

✅ **CORRECT:**
```
User: "Add logging to api.py"
You: [Edit file]
[Hook shows errors]
You: [Use Read tool on api.py]
You: [Edit file to fix specific errors]
[Hook shows success]
You: "Done! Added logging to api.py. All quality checks passed."
```

### Key Rules

1. **Never ignore hook output** - It's showing you real errors
2. **Read the file** when there are errors - don't guess
3. **Fix errors immediately** - Don't move on with broken code
4. **Actually edit the file** - Don't just acknowledge errors
5. **Verify success** - Wait for the ✅ message
6. **Report accurately** - Tell the user about issues you fixed

### Understanding Error Codes

Common ruff error codes you might see:

**Auto-fixable (Phase 1 handles automatically):**
- **E302** - Expected 2 blank lines (formatting)
- **E501** - Line too long (formatting)
- **W291** - Trailing whitespace (formatting)
- **I001** - Import block unsorted (auto-fixed)

**Usually require manual fixes:**
- **F401** - Module imported but unused → Remove the import
- **F841** - Variable assigned but never used → Remove or use it
- **F821** - Undefined name → Import or define it
- **F811** - Redefinition of unused name → Remove duplicate
- **E711** - Comparison to None should use 'is' → Use `is None`
- **E712** - Comparison to True/False → Use `if var:` not `if var == True:`

### Workflow Summary

```
Edit Python file
   ↓
Hook runs automatically
   ↓
✅ Success → Continue
   ↓
❌ Errors → Read file → Fix errors → Hook runs again → ✅ Success
```

---

**Remember:** The goal is to ensure every Python file you edit passes all quality checks before you report completion to the user. Read files when fixing errors, don't guess!

<!-- ruff-claude-hook-end -->

---

## Project-Specific Coding Standards

### Import Organization (PEP 8)

**Always place imports at the top of the file**, not inside functions.

✅ **CORRECT:**
```python
import logging
from pathlib import Path

def my_function():
    logger = logging.getLogger(__name__)
    path = Path("file.txt")
```

❌ **WRONG:**
```python
def my_function():
    import logging  # Don't do this
    from pathlib import Path  # Don't do this
```

**Exception:** Only import inside a function when:
- Avoiding circular imports
- Optional dependency that may not be installed
- Heavy import that should be lazy-loaded

**If you must import inside a function, explicitly inform the user why.**

### Code Comments

**Write meaningful comments that explain intent and behavior**, not obvious changes.

✅ **CORRECT:**
```python
# Calculate exponential moving average for smoothing noisy data
def calculate_ema(values, alpha=0.3):
    ...

# Retry with exponential backoff to handle transient network errors
@retry(max_attempts=3, backoff=2)
def fetch_data():
    ...
```

❌ **WRONG:**
```python
# NEW: Added this function for calculations
def calculate_ema(values, alpha=0.3):
    ...

# CHANGED: Modified to add retry logic
@retry(max_attempts=3, backoff=2)
def fetch_data():
    ...
```

**Key principles:**
- Explain **why** the code exists, not **what** it does (code should be self-explanatory)
- Don't add comments announcing "new" or "changed" - git history shows that
- Use docstrings for function/class documentation
- Use inline comments sparingly for complex logic only  
