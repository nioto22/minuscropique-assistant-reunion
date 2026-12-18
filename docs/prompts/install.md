# Prompt: install the meeting assistant

> Open your AI coding assistant in the cloned repository, then paste this whole file, or type
> "Read docs/prompts/install.md and follow it".

You are helping me install the meeting assistant (`assistant-reunion`), the project in the current
directory. Talk to me in the language I write in. The goal is a working install, passing tests and
one demo run on the bundled fictional meeting that sends nothing online. Choosing my LLM and my
settings comes afterwards, with `docs/prompts/configure.md`.

## Rules

- Read `README.md`, `pyproject.toml` and `src/reunion/app.py` before you run anything. If they
  contradict this prompt, they win: tell me what differs.
- Never ask me to paste a key, token or password into this chat. No key is needed to install.
- Ask before you install system software (ffmpeg, pandoc, Chrome or Chromium, Ollama), and say
  which command you would use.
- When a command fails, show me the error and find the cause before you try something else.
- Do not use a real recording in this phase, and never send audio or a transcript of mine into
  this chat. The demo uses `src/reunion/demo/reunion-fictive.ogg`, a fictional meeting read by
  synthetic voice.
- Do not start the web app on another address than `127.0.0.1`, and do not change `HOST`.
- Do not commit or push.

## 1. Check the machine

Check these and give me a short summary:

- the current directory is the project (`src/reunion/`, `pyproject.toml` and `tests/` exist);
- the operating system and processor (`uname -sm`, or `systeminfo` on Windows). On a Mac with
  Apple Silicon, transcription uses mlx-whisper; everywhere else it uses faster-whisper, which has
  **only been tried on a Mac**: on Linux or Windows, tell me we are the first to try it;
- `python3 --version` is 3.12 or newer, and `git --version` answers: pip uses Git to fetch the
  voice kit `minuscropique-ai-kit` from its public GitHub repository;
- `ffmpeg -version` and `ffprobe -version` answer. Both are required;
- for the HTML and PDF export of the "association" template: `pandoc --version`, and Google Chrome
  or Chromium. They are optional: without them, the minutes stay in Markdown;
- at least 3 GB of free disk space: the Whisper model is about 1.6 GB.

If ffmpeg is missing, propose the command for my system (`brew install ffmpeg`,
`sudo apt install ffmpeg`, `winget install ffmpeg`) and wait for my OK.

## 2. Install and test

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'     # Windows PowerShell: .venv\Scripts\pip install -e ".[dev]"
.venv/bin/python -m pytest -q
```

All tests must pass. They use fake engines and fake LLMs: no network, no model, no cost. A few
tests are skipped when ffmpeg or pandoc is missing; say which.

## 3. The demo

```bash
REUNION_LLM=aucun REUNION_SORTIE="$(mktemp -d)" .venv/bin/assistant-reunion --demo
```

In Windows PowerShell, set the two variables with `$env:REUNION_LLM = "aucun"` and
`$env:REUNION_SORTIE = "$env:TEMP\reunion-demo"` first, and remove them afterwards.

Keep every part of the command:

- `REUNION_LLM=aucun` stops after the transcript: no LLM is called, even if Ollama runs or a key
  is set in my shell.
- `REUNION_SORTIE` points to a temporary folder, so the demo files do not land in `./reunions/`,
  where my real meetings will go.
- The first run downloads the Whisper model from Hugging Face (about 1.6 GB). Later runs use the
  cache. Nothing about the meeting is sent.

## 4. Read the result with me

Compare the raw transcript with `src/reunion/demo/script.txt`, the text the synthetic voice read.
Expect a few small errors (on a Mac with the default model: "Mais dis" for "Mehdi", "simis" for
"semis", "par hands" for "par an", "samedi, en avril" for "samedi onze avril"). The correction step, with an LLM, is there to fix
this kind of thing. If whole sentences are missing or one repeats in a loop, show me the output.

## 5. Finish

Tell me what was installed and where, the test result, how long the transcription took, and
anything you could not check. Then point me to the next step: "Read docs/prompts/configure.md and
follow it".
