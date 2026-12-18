"""Speech-to-text backends. Each one is `(audio_path) -> transcript`; none falls back to another.

Two local Whisper engines: mlx-whisper on Apple Silicon, through the voice kit
minuscropique-ai-kit, and faster-whisper elsewhere. The audio never leaves the computer.
"""

import functools
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

from minuscropique_ai_kit.voice import stt as kit
from minuscropique_ai_kit.voice.stt.audio import probe_duration

from reunion.errors import ReunionError

APPLE_SILICON = sys.platform == "darwin" and platform.machine() == "arm64"
DEFAULT_STT = "mlx" if APPLE_SILICON else "faster-whisper"
DEFAULT_MODELS = {
    "mlx": "mlx-community/whisper-large-v3-turbo",  # ~1.5 GB, downloaded once from Hugging Face
    "faster-whisper": "large-v3-turbo",
}
DEFAULT_LANGUAGE = "fr"
SAMPLE_RATE = 16000
MAX_AUDIO_S = 2 * 3600  # shorter recordings are never split
# Pauses a room recording has many of; at -45 dB a real meeting had none.
SILENCE = "silencedetect=noise=-30dB:d=0.7"

# faster-whisper: Whisper's standard retry, a window whose text loops or is unsure is decoded
# again, hotter. (The kit decodes mlx at a fixed 0.0 and filters after.)
TEMPERATURES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
# faster-whisper: Whisper's own thresholds, applied after decoding (the kit does the same for mlx).
NO_SPEECH = 0.6
LOW_LOGPROB = -1.0
MIN_LOGPROB = -1.5
MAX_COMPRESSION = 2.4


def _model(backend: str) -> str:
    return os.environ.get("REUNION_WHISPER") or DEFAULT_MODELS[backend]


def _language() -> str:
    return os.environ.get("REUNION_LANGUE") or DEFAULT_LANGUAGE


def _require_ffmpeg() -> None:
    if not shutil.which("ffmpeg"):
        raise ReunionError("ffmpeg est introuvable : l'installer (voir le README) puis relancer.")


def keep_segment(text: str, no_speech_prob, avg_logprob, compression_ratio) -> bool:
    """False for what Whisper writes on silence or in a loop. Missing scores never drop."""
    if not re.search(r"\w", text):  # empty, or only "..." on a long pause
        return False
    silent = no_speech_prob is not None and no_speech_prob > NO_SPEECH
    if silent and avg_logprob is not None and avg_logprob < LOW_LOGPROB:
        return False
    if compression_ratio is not None and compression_ratio > MAX_COMPRESSION:
        return False
    return avg_logprob is None or avg_logprob >= MIN_LOGPROB


def cut_points(duration: float, silences: list[tuple[float, float]], max_s: float) -> list[float]:
    """Where to cut, in seconds: the middle of the longest (start, end) silence in the second
    half of each `max_s` window, else of the next silence after it. Never inside speech."""
    cuts, start = [], 0.0
    while duration - start > max_s:
        window = [s for s in silences if start + max_s / 2 <= sum(s) / 2 <= start + max_s]
        later = [s for s in silences if sum(s) / 2 > start + max_s]
        candidates = window or later[:1]
        if not candidates:
            break
        start = sum(max(candidates, key=lambda s: s[1] - s[0])) / 2
        cuts.append(start)
    return cuts


def _ffmpeg(*args: str) -> str:
    """Run ffmpeg and return its log."""
    try:
        return subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", *args],
                              capture_output=True, text=True, errors="replace", check=True).stderr
    except (OSError, subprocess.CalledProcessError) as error:
        raise ReunionError(f"ffmpeg n'a pas pu découper l'audio ({type(error).__name__}).") from None


def split_audio(audio: Path, folder: Path, max_s: float = MAX_AUDIO_S) -> list[Path]:
    """`audio` itself up to `max_s` (or if it has no silence to cut on), else its parts,
    written in `folder`."""
    duration = probe_duration(audio)
    if duration is None or duration <= max_s:
        return [audio]
    _require_ffmpeg()
    log = _ffmpeg("-i", str(audio), "-vn", "-af", SILENCE, "-f", "null", "-")
    silences = [(float(end) - float(length), float(end)) for end, length in
                re.findall(r"silence_end: ([\d.]+) \| silence_duration: ([\d.]+)", log)]
    cuts = cut_points(duration, silences, max_s)
    if not cuts:
        return [audio]
    parts = []
    for start, end in zip([0.0, *cuts], [*cuts, duration]):
        part = folder / f"partie-{len(parts) + 1}.wav"
        _ffmpeg("-loglevel", "error", "-ss", str(start), "-to", str(end), "-i", str(audio),
                "-ac", "1", "-ar", str(SAMPLE_RATE), str(part))
        parts.append(part)
    return parts


def mlx(audio: Path) -> str:
    """mlx-whisper through the voice kit, Apple Silicon only; ffmpeg decodes any audio format."""
    _require_ffmpeg()
    model = _model("mlx")
    # The kit's decoding is fixed (temperature 0.0, no conditioning on previous text) and its
    # hallucination filter marks segments; dropped ones are left out. Downloads on first use.
    config = kit.Config(model=model, language=_language(), allow_download=True)
    try:
        transcript = kit.transcribe(audio, config)
    except kit.TranscriptionError as error:
        raise ReunionError(f"Whisper (mlx) a échoué. Mac Apple Silicon (sinon REUNION_STT=faster-whisper) ? "
                           f"Modèle {model} téléchargeable ou en cache ? Détail : {error}") from None
    # One line per segment; a long pause leaves a lone "..." that the kit keeps.
    return "\n".join(s.text for s in transcript.kept_segments if re.search(r"\w", s.text))


@functools.cache
def _faster_model(name: str):
    """Loaded once per model: reloading it for each part of a long meeting would dominate the run."""
    from faster_whisper import WhisperModel

    return WhisperModel(name, device="auto", compute_type="default")


def faster_whisper(audio: Path) -> str:
    """faster-whisper (CTranslate2) on the CPU, or an NVIDIA GPU when one is set up."""
    _require_ffmpeg()
    try:
        import faster_whisper as _  # noqa: F401  checked here for a clear message
        import numpy as np
    except ImportError:
        raise ReunionError("faster-whisper est absent : pip install faster-whisper dans le venv du projet.") from None
    model = _model("faster-whisper")
    try:
        # Decoded by ffmpeg, not by faster-whisper's PyAV: faster-whisper 1.2.1 fails on PyAV 19.
        pcm = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(audio), "-f", "s16le",
                              "-ac", "1", "-ar", str(SAMPLE_RATE), "-"], capture_output=True, check=True).stdout
        samples = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
        # The built-in voice detection skips silences, where Whisper invents text.
        segments, _ = _faster_model(model).transcribe(
            samples, language=_language(), task="transcribe", temperature=TEMPERATURES,
            condition_on_previous_text=False, vad_filter=True)
        lines = [s.text.strip() for s in segments  # a generator: decoding happens here
                 if keep_segment(s.text, s.no_speech_prob, s.avg_logprob, s.compression_ratio)]
    except Exception as error:  # download, decoding and CTranslate2 errors come in many types
        raise ReunionError(f"Whisper (faster-whisper) a échoué ({type(error).__name__}). Fichier audio lisible ? "
                           f"Modèle {model} téléchargeable (première fois) ou déjà en cache ?") from None
    return "\n".join(lines)


BACKENDS = {"mlx": mlx, "faster-whisper": faster_whisper}


def get_stt(choice=None):
    """A backend by name, a callable as is, or REUNION_STT, else this machine's default."""
    if callable(choice):
        return choice
    name = choice or os.environ.get("REUNION_STT") or DEFAULT_STT
    if name not in BACKENDS:
        raise ReunionError(f"Backend de transcription inconnu : {name} (choix : {', '.join(BACKENDS)}).")
    return BACKENDS[name]
