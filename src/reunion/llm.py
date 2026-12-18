"""LLM backends. Each one is `(messages, max_tokens, *, temperature, top_p, json_mode) -> str`;
none falls back to another. `json_mode` asks the backend for a JSON object when it supports it.

"aucun" is a valid choice: the app then delivers the transcripts without minutes.
"""

import http.client
import json
import os
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request

from reunion.errors import CutAnswerError, ReunionError

DEFAULT_LLM = "ollama"  # local and free: nothing leaves the computer
NO_LLM = "aucun"
DEFAULT_MODELS = {
    "ollama": "mistral-small3.1",  # 24B, good French; needs about 16 GB of free memory
    "openai": None,  # model names change too often to pick one: REUNION_MODELE is required
    "claude": "opus",
}
ONLINE = {"openai": "une API compatible OpenAI", "claude": "Claude (Anthropic), via Claude Code"}
OLLAMA_URL = "http://localhost:11434/api/chat"
OPENAI_DEFAULT_URL = "https://api.openai.com/v1"
TIMEOUT_S = 900  # a 24B model on a laptop reading an hour of transcript takes minutes
# ponytail: the correction goes in parts, the minutes in one call. Past this context the
# transcript is refused, not cut; summarise in parts (map-reduce) if longer meetings need it.
OLLAMA_MAX_CTX = 32768
CHARS_PER_TOKEN = 3  # cautious for French; Ollama silently drops the start of an overlong prompt


def _model(backend: str) -> str:
    model = os.environ.get("REUNION_MODELE") or DEFAULT_MODELS[backend]
    if not model:
        raise ReunionError(f"{backend} : indiquer le modèle dans REUNION_MODELE.")
    return model


def _require(name: str, backend: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise ReunionError(f"{backend} : la variable d'environnement {name} est absente.")
    return value


def _post_json(url: str, payload: dict, backend: str, headers: dict | None = None,
               hints: dict | None = None) -> dict:
    """POST JSON, read JSON. `hints` adds advice by HTTP status, or for key "unreachable"."""
    hints = hints or {}
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        # Status only: the body may echo the transcript.
        message = f"{backend} a répondu HTTP {error.code}. {hints.get(error.code, '')}"
    except urllib.error.URLError as error:
        message = f"{backend} injoignable ({type(error).__name__}). {hints.get('unreachable', '')}"
    except (OSError, ValueError, http.client.HTTPException) as error:  # dropped, timeout, cut or non-JSON body
        message = f"{backend} : échange interrompu ({type(error).__name__})."
    raise ReunionError(message.strip())


def _answer_text(read, backend: str) -> str:
    """`read()` returns (text, stop reason) from a backend's answer."""
    try:
        text, reason = read()
    except (KeyError, IndexError, TypeError):
        raise ReunionError(f"{backend} : réponse inattendue.") from None
    # OpenAI says length, Mistral model_length when the context is full, Claude max_tokens.
    if reason in ("length", "model_length", "max_tokens"):
        raise CutAnswerError(f"{backend} : réponse coupée par la limite de longueur.")
    if not isinstance(text, str):
        raise ReunionError(f"{backend} : réponse inattendue.")
    return text


def ollama_context(messages: list[dict], max_tokens: int) -> int:
    """Context window for the whole prompt plus the answer, or an error past the cap."""
    prompt_chars = sum(len(m["content"]) for m in messages)
    needed = prompt_chars // CHARS_PER_TOKEN + max_tokens + 512
    if needed > OLLAMA_MAX_CTX:
        raise ReunionError(
            "Transcription trop longue pour le modèle local (environ "
            f"{needed} tokens, limite {OLLAMA_MAX_CTX})."
        )
    # Rounded up: Ollama reloads the model each time the size changes, and parts differ slightly.
    return min(OLLAMA_MAX_CTX, -(-needed // 8192) * 8192)


def ollama_hint() -> str:
    if not shutil.which("ollama"):
        return "Ollama n'est pas installé : voir https://ollama.com/download, puis ollama serve."
    return "Ollama est installé mais ne répond pas : lancer ollama serve."


def ollama(messages: list[dict], max_tokens: int, *, temperature: float, top_p: float,
           json_mode: bool = False) -> str:
    model = _model("ollama")
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"num_predict": max_tokens, "num_ctx": ollama_context(messages, max_tokens),
                    "temperature": temperature, "top_p": top_p},
    }
    if json_mode:
        payload["format"] = "json"
    answer = _post_json(
        OLLAMA_URL,
        payload,
        "Ollama",
        hints={"unreachable": ollama_hint(), 404: f"Modèle absent : ollama pull {model}"},
    )
    return _answer_text(lambda: (answer["message"]["content"], answer.get("done_reason")), "Ollama")


def openai(messages: list[dict], max_tokens: int, *, temperature: float, top_p: float,
           json_mode: bool = False) -> str:
    """Any OpenAI-compatible chat API: OpenAI itself, or Mistral and others via OPENAI_BASE_URL."""
    key = _require("OPENAI_API_KEY", "API OpenAI")
    payload = {"model": _model("openai"), "messages": messages, "max_tokens": max_tokens,
               "temperature": temperature, "top_p": top_p}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    url = (os.environ.get("OPENAI_BASE_URL") or OPENAI_DEFAULT_URL).rstrip("/") + "/chat/completions"
    answer = _post_json(url, payload, "API OpenAI", {"Authorization": f"Bearer {key}"},
                        hints={401: "Clé refusée (OPENAI_API_KEY).", 404: "Modèle ou adresse inconnus."})
    return _answer_text(lambda: _choice(answer), "API OpenAI")


def claude(messages: list[dict], max_tokens: int, *, temperature: float, top_p: float,
           json_mode: bool = False) -> str:
    """Claude through the Claude Code CLI and its login: no API key. The CLI takes neither the
    sampling settings nor an answer limit, so those arguments are ignored."""
    if not shutil.which("claude"):
        raise ReunionError("Claude Code n'est pas installé (commande claude introuvable).")
    system = "\n".join(m["content"] for m in messages if m["role"] == "system")
    user = "\n".join(m["content"] for m in messages if m["role"] != "system")
    # No tools, hooks, plugins, project files or saved session: only this prompt. The transcript
    # goes through stdin, never in the arguments, which any process can list.
    command = ["claude", "-p", "--safe-mode", "--tools", "", "--strict-mcp-config",
               "--no-session-persistence", "--output-format", "json",
               "--model", _model("claude"), "--system-prompt", system]
    try:
        with tempfile.TemporaryDirectory() as empty:
            run = subprocess.run(command, input=user, capture_output=True, text=True,
                                 timeout=TIMEOUT_S, cwd=empty)
        answer = json.loads(run.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise ReunionError(f"Claude Code a échoué ({type(error).__name__}).") from None
    if run.returncode or not isinstance(answer, dict) or answer.get("is_error"):
        # Never the result text: it may echo the transcript.
        raise ReunionError("Claude Code a renvoyé une erreur : vérifier la connexion avec claude, puis /login.")
    return _answer_text(lambda: (answer["result"], answer.get("stop_reason")), "Claude Code")


def _choice(answer: dict) -> tuple:
    """Text and stop reason of an OpenAI-shaped chat answer."""
    choice = answer["choices"][0]
    return choice["message"]["content"], choice.get("finish_reason")


BACKENDS = {"ollama": ollama, "openai": openai, "claude": claude}


def llm_name(choice: str | None = None) -> str:
    """The chosen backend's name: `choice`, else REUNION_LLM, else the local default."""
    name = choice or os.environ.get("REUNION_LLM") or DEFAULT_LLM
    if name != NO_LLM and name not in BACKENDS:
        raise ReunionError(
            f"Backend LLM inconnu : {name} (choix : {', '.join([*BACKENDS, NO_LLM])})."
        )
    return name


def get_llm(choice=None):
    """A backend by name, a callable as is; None when the choice is "aucun"."""
    if callable(choice):
        return choice
    name = llm_name(choice)
    return None if name == NO_LLM else BACKENDS[name]


def describe(choice: str | None = None) -> str:
    """One French line for the UI: which backend, where the text goes, what is missing."""
    name = llm_name(choice)
    if name == NO_LLM:
        return "LLM désactivé (REUNION_LLM=aucun) : transcription seule."
    model = os.environ.get("REUNION_MODELE") or DEFAULT_MODELS[name] or "modèle à indiquer dans REUNION_MODELE"
    if name in ONLINE:
        return (f"Correction et compte rendu par {ONLINE[name]} ({model}) : "
                "**la transcription est envoyée hors de cet ordinateur.**")
    status = "" if shutil.which("ollama") else f" **{ollama_hint()}** Sans lui, transcription seule."
    return f"Correction et compte rendu par Ollama, sur cet ordinateur ({model}).{status}"
