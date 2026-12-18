"""Rebuild the demo recording from src/reunion/demo/script.txt with Piper (not a dependency).

A fictional meeting, read by one synthetic voice, fr_FR-siwis-medium (SIWIS data, CC BY 4.0),
made into five people by pitch and pace. Older French voices (mls, gilles) lose their nasal
vowels in recent Piper and come out garbled. Piper runs apart:

    python -m venv /tmp/piper && /tmp/piper/bin/pip install piper-tts
    # fr_FR-siwis-medium.onnx and .onnx.json from huggingface.co/rhasspy/piper-voices (fr/fr_FR/siwis/medium)
    python scripts/demo_audio.py /tmp/piper/bin/python fr_FR-siwis-medium.onnx
"""

import subprocess
import sys
import tempfile
from pathlib import Path

DEMO = Path(__file__).resolve().parent.parent / "src" / "reunion" / "demo"
# Five people from one voice: (pitch factor, Piper length scale: above 1 speaks slower).
VOICES = {"Claire": (1.0, 1.0), "Sophie": (1.16, 0.95), "Nadia": (1.08, 1.05),
          "Mehdi": (0.78, 1.0), "Jean-Paul": (0.88, 1.1)}


def main(piper_python: str, model: str) -> None:
    lines = [line.split(" : ", 1) for line in (DEMO / "script.txt").read_text("utf-8").splitlines() if line]
    with tempfile.TemporaryDirectory() as folder:
        parts = []
        for number, (who, text) in enumerate(lines):
            pitch, pace = VOICES[who]
            raw, wav = Path(folder) / f"{number:02}-raw.wav", Path(folder) / f"{number:02}.wav"
            subprocess.run([piper_python, "-m", "piper", "-m", model, "--length-scale", str(pace), "-f", str(raw)],
                           input=text, text=True, check=True)
            # Same speed, other pitch.
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-af",
                            f"asetrate=22050*{pitch},aresample=22050,atempo=1/{pitch}", str(wav)], check=True)
            parts.append(wav)
        # 0.6 s of silence between speakers, then one mono 16 kHz Opus file.
        inputs = [arg for wav in parts for arg in ("-i", str(wav))]
        pauses = "".join(f"[{i}:a]apad=pad_dur=0.6[a{i}];" for i in range(len(parts)))
        joined = "".join(f"[a{i}]" for i in range(len(parts)))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex",
                        f"{pauses}{joined}concat=n={len(parts)}:v=0:a=1", "-ac", "1", "-ar", "16000",
                        "-c:a", "libopus", "-b:a", "24k", str(DEMO / "reunion-fictive.ogg")], check=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
