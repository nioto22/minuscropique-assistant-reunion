# Prompt: configure the meeting assistant

> Install the project first (`docs/prompts/install.md`). Then paste this whole file into your AI
> coding assistant, or type "Read docs/prompts/configure.md and follow it".

You are helping me configure the meeting assistant for my own meetings. Talk to me in the language
I write in. You will ask me a short series of questions, write a small launcher script with my
settings, and run the demo once with them.

## Rules

- **No secrets in this chat.** Never ask for the value of a key, token or password. Ask which
  service I use, then tell me which variable to set myself, outside this chat.
- **Never write a key into a file of the project**, and never print my environment (`env`, `set`,
  `printenv`): it may hold keys. To check that a variable is set, use
  `test -n "$OPENAI_API_KEY" && echo set`, which prints no value.
- **Never send a real recording or transcript into this chat.** Only the bundled fictional demo.
- **Only use settings that exist.** They are the environment variables listed in `README.md`
  (section *Backends*). The application reads no configuration file and ignores unknown variables,
  so an invented one looks fine and does nothing.
- Do not change the code. Do not commit or push.

Before the first question, read `README.md`, `src/reunion/llm.py`, `src/reunion/stt.py` and
`src/reunion/association.py`.

## 1. Ask

Ask one round at a time and wait for my answer. Skip what I already told you, and propose the
default when there is one.

1. **Where the text may go.** Explain the three choices in plain words, then ask:
   - **Ollama** (default): everything stays on my computer. It needs about 16 GB of free memory for
     the default model `mistral-small3.1` (check my RAM and say what you see). Smaller models are
     faster but worse: with an 8-billion-parameter model the correction step tends to loop and gets
     discarded, while the minutes still come out.
   - **Claude through Claude Code**: no key, uses my Claude Code login and plan. The transcript
     leaves my computer.
   - **An OpenAI-compatible API** (OpenAI, Mistral, others): needs a key and a model name. The
     transcript leaves my computer.
   Remind me that recording a meeting needs the consent of everyone present, and that with an
   online choice the transcript (names and figures included) goes to that service.
2. **Template.** Do I mostly record association meetings (board, general assembly, volunteers)? If
   so: the association's name for the title (`REUNION_ASSOCIATION`), the signature
   (`REUNION_SIGNATURE`, e.g. "Camille, secrétaire"), and optionally a PNG logo (`REUNION_LOGO`).
   All optional.
3. **Speed.** Is my computer slow, or are my meetings long? Then propose a smaller Whisper model
   (`REUNION_WHISPER=small` with faster-whisper, `mlx-community/whisper-small-mlx` with mlx), which
   is faster but less accurate.
4. **Language.** French by default. Another spoken language can be transcribed with
   `REUNION_LANGUE`, but the instructions to the LLM, and so the minutes, stay in French.
5. **Where the files go.** `./reunions` by default (`REUNION_SORTIE`). It will hold transcripts and
   microphone recordings: suggest a folder that is backed up, and never a shared or synced public
   folder.

Then summarise my answers in a few lines and wait for my OK before you write anything.

## 2. Set up the chosen LLM

- **Ollama:** check `ollama --version`. If it is missing, point me to https://ollama.com/download
  and wait. Then `ollama pull <model>` (ask first: `mistral-small3.1` is about 15 GB), and check
  that `ollama serve` runs (`curl -s localhost:11434/api/tags`).
- **Claude:** check `claude --version`. If I am not logged in, tell me to run `claude` once in my
  own terminal and use `/login`.
- **OpenAI-compatible:** tell me to export `OPENAI_API_KEY` myself, in my shell profile or my
  system's keychain, never in the project. For Mistral, `OPENAI_BASE_URL=https://api.mistral.ai/v1`.
  Ask me which model name to use, and do not guess one.

## 3. Write the launcher

Write `lancer.sh` at the root (or `lancer.ps1` on Windows). Git already ignores both. It sets only
the variables I chose, with no key, then starts the application:

```bash
#!/bin/sh
# Settings of my meeting assistant. Keys stay in my own environment, never here.
export REUNION_LLM=ollama
export REUNION_ASSOCIATION="Les Amis du Lavoir"
exec "$(dirname "$0")/.venv/bin/assistant-reunion" "$@"
```

Make it executable (`chmod +x lancer.sh`).

## 4. Try it on the demo

Run `./lancer.sh --demo` with `REUNION_SORTIE="$(mktemp -d)"` in front, so the demo files do not go
into my real folder. With Claude or an API, ask me first: the fictional meeting is sent to that
service, and it uses my quota.

Read the result with me: the corrected words, the minutes by subject, and, for the association
template, the HTML, PDF and mail draft in the temporary folder. Point out anything followed by
"(?)".

## 5. Hand over

Tell me:

1. how to start: `./lancer.sh`, then http://127.0.0.1:7860 opens in my browser;
2. to fill in "Noms et mots à bien écrire" with the first names of the participants and local terms,
   and the header fields for an association meeting;
3. to ask everyone's consent before recording;
4. to read the minutes before sending them: nothing is ever sent by the application;
5. that `./reunions/` (or my chosen folder) keeps every transcript and microphone recording until I
   delete it myself.
