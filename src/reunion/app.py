"""Gradio app on 127.0.0.1: audio -> raw transcript -> cleaned -> corrected (LLM) -> minutes (LLM).

`assistant-reunion --demo` runs the same steps in the terminal on a fictional meeting.
"""

import os
import sys
from datetime import date
from pathlib import Path

from reunion import (CORRECTION_PROMPT, Correction, ReunionError, association, clean_transcript,
                     correct_transcript, export, llm, new_meeting_dir, transcribe, write_minutes)

HOST = "127.0.0.1"  # never 0.0.0.0, never share=True: meetings stay on this computer
CALL, ASSOCIATION = "Réunion ou appel", "Association"
DEMO = Path(__file__).parent / "demo"
# A fictional meeting read by a synthetic voice (demo/script.txt): what the hand-typed fields would hold.
DEMO_FIELDS = (date(2026, 3, 14), "Claire, Mehdi, Sophie, Jean-Paul, Nadia", "Luc",
               "samedi 11 avril à 10 h", "Claire, Mehdi, Sophie, Jean-Paul, Nadia, fête des semis")


def output_root() -> Path:
    return Path(os.environ.get("REUNION_SORTIE", "reunions")).resolve()


def process(audio, template=CALL, day=None, present="", excused="", next_meeting="", vocabulary=""):
    """Gradio generator: yields (status, raw, cleaned, corrected, changes, minutes, files)."""
    raw = cleaned = corrected = changes = ""

    def view(status, minutes="", files=()):
        # A file that could not be saved is None.
        return status, raw, cleaned, corrected, changes, minutes, [str(f) for f in files if f] or None

    if not audio:
        yield view("Choisir un fichier audio ou enregistrer d'abord.")
        return
    if template == ASSOCIATION and not day:
        # Never today by default: the date names the files and completes the dates spoken.
        yield view("Indiquer d'abord la date de la réunion, sous la forme AAAA-MM-JJ.")
        return
    yield view("Transcription en cours (Whisper, sur cet ordinateur)…")
    try:
        raw = transcribe(audio)
    except ReunionError as error:
        yield view(f"**Erreur :** {error}")
        return
    cleaned = clean_transcript(raw)
    folder = None
    saved = ""
    failed = []

    def save(name, text):
        nonlocal folder, saved
        try:
            folder = folder or new_meeting_dir(output_root())
            (folder / name).write_text(text.rstrip("\n") + "\n", encoding="utf-8")
            path = folder / name
        except OSError as error:  # disk full, folder removed: still show what took minutes to compute
            failed.append(f"{name} ({type(error).__name__})")
            path = None
        # A failure stays in the status even if a later file saves fine.
        saved = (f"**Non enregistré : {', '.join(failed)} ; copier le texte affiché.** " if failed else "")
        saved += f"Fichiers dans `{folder}`." if folder else ""
        return path

    save("transcription-brute.txt", raw)
    save("transcription-nettoyee.txt", cleaned)
    backend = llm.llm_name()
    if backend == llm.NO_LLM:
        yield view(f"Transcription faite, sans LLM (REUNION_LLM=aucun). {saved}")
        return
    yield view(f"Transcription faite. Correction en cours (étape 1/2)… {saved}")
    try:
        correction = correct_transcript(
            cleaned, llm=backend, prompt=association.CORRECTION_PROMPT if template == ASSOCIATION else CORRECTION_PROMPT,
            vocabulary=vocabulary)
    except ReunionError as error:
        # The minutes may still succeed, from the cleaned transcript.
        correction = Correction(
            cleaned, [], f"Correction impossible : {error} Compte rendu fait sur la transcription nettoyée.", False)
    if correction.applied:
        corrected = correction.text
        changes = "\n".join(correction.changes) or "Aucune correction."
        save("transcription-corrigee.txt", corrected)
        save("corrections.txt", changes)
    else:
        changes = "Pas de correction appliquée."
    warning = f"**{correction.warning}** " if correction.warning else ""
    yield view(f"{warning}Compte rendu en cours (étape 2/2)… {saved}")
    try:
        if template == ASSOCIATION:
            meeting = association.Meeting(day, present, excused, next_meeting)
            body = association.write_body(correction.text, day, llm=backend)
            minutes, name = association.render(body, meeting), f"CR du {day:%d-%m-%Y}"
            if not association.SECTION.search(body):  # in the status, not in a document meant for members
                warning += "**Le modèle n'a pas rendu de sections par sujet : texte à remettre en forme.** "
        else:
            minutes, name = write_minutes(correction.text, llm=backend), "compte-rendu"
    except ReunionError as error:
        yield view(f"{warning}**Compte rendu impossible :** {error} Les transcriptions restent disponibles. {saved}")
        return
    markdown = save(f"{name}.md", minutes)
    files = [markdown]
    if template != ASSOCIATION:
        yield view(f"{warning}Terminé. {saved}", minutes, files)
        return
    yield view(f"{warning}Compte rendu écrit. Mise en page… {saved}", minutes, files)
    try:
        if markdown:
            page = export.to_html(markdown)
            files.append(page)
            files.append(export.to_pdf(page))
    except (ReunionError, OSError) as error:
        warning += f"**Export incomplet :** {error} "
    yield view(f"{warning}Compte rendu mis en page. Brouillon du mail… {saved}", minutes, files)
    try:
        files.append(save(f"Mail envoi {name}.txt", association.write_mail(body, meeting, llm=backend)))
    except ReunionError as error:
        warning += f"**Pas de brouillon de mail :** {error} "
    yield view(f"{warning}Terminé. **À relire avant tout envoi ; rien n'est envoyé d'ici.** {saved}", minutes, files)


def build():
    import gradio as gr

    with gr.Blocks(title="Assistant de réunion", analytics_enabled=False) as demo:
        gr.Markdown(
            "# Assistant de réunion\n"
            "Transcription Whisper sur cet ordinateur, correction des mots mal reconnus, puis compte rendu. "
            "**Enregistrer un appel ou une réunion demande l'accord de toutes les personnes "
            "présentes.**"
        )
        audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Audio de la réunion")
        template = gr.Radio([CALL, ASSOCIATION], value=CALL, label="Gabarit du compte rendu")
        where = gr.Markdown(llm.describe())  # says if the text leaves this computer
        vocabulary = gr.Textbox(label="Noms et mots à bien écrire (facultatif, transmis au LLM pour la correction)",
                                placeholder="Prénoms des participants, lieux, sigles de l'association…")
        with gr.Group(visible=False) as header:
            day = gr.DateTime(label="Date de la réunion (AAAA-MM-JJ)", include_time=False, type="datetime")
            present = gr.Textbox(label="Présents (séparés par des virgules ou un par ligne)", lines=3)
            excused = gr.Textbox(label="Excusés", lines=2)
            next_meeting = gr.Textbox(label="Prochaine réunion", placeholder="jeudi 4 juin à 18 h 30")
        template.change(lambda choice: gr.Group(visible=choice == ASSOCIATION), template, header)
        go = gr.Button("Transcrire et rédiger le compte rendu", variant="primary")
        status = gr.Markdown()
        with gr.Row():
            raw = gr.Textbox(label="Transcription brute", lines=10, buttons=["copy"])
            cleaned = gr.Textbox(label="Transcription nettoyée (règles)", lines=10, buttons=["copy"])
        with gr.Row():
            corrected = gr.Textbox(label="Transcription corrigée (LLM)", lines=10, buttons=["copy"])
            changes = gr.Textbox(label="Mots changés par la correction (avant → après)", lines=10)
        minutes = gr.Markdown(label="Compte rendu")
        files = gr.File(label="Fichiers à télécharger", file_count="multiple", interactive=False)
        go.click(process, inputs=[audio, template, day, present, excused, next_meeting, vocabulary],
                 outputs=[status, raw, cleaned, corrected, changes, minutes, files])
    return demo


def run_demo() -> int:
    """The whole chain on the bundled fictional meeting, printed in the terminal."""
    status = ""
    for status, raw, cleaned, corrected, changes, minutes, files in process(
            str(DEMO / "reunion-fictive.ogg"), ASSOCIATION, *DEMO_FIELDS):
        print(status.replace("**", ""), flush=True)
    for title, text in (("Transcription brute", raw), ("Transcription corrigée", corrected),
                        ("Mots changés", changes), ("Compte rendu", minutes)):
        if text:
            print(f"\n===== {title} =====\n{text}")
    return 1 if "Erreur" in status else 0


def main() -> int:
    root = output_root()
    root.mkdir(parents=True, exist_ok=True)
    # Read by gradio at import: uploads and mic recordings land in the git-ignored folder,
    # and no telemetry or version check leaves this computer.
    os.environ["GRADIO_TEMP_DIR"] = str(root / ".gradio")
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    try:
        llm.llm_name()  # a typo in REUNION_LLM stops here, not after a long transcription
    except ReunionError as error:
        print(f"Erreur : {error}", file=sys.stderr)
        return 1
    if sys.argv[1:] == ["--demo"]:
        return run_demo()
    build().launch(server_name=HOST, share=False, inbrowser=True, allowed_paths=[str(root)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
