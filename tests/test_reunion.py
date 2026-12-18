"""Tests for the parts that need no network: cleaning, prompt, minutes parsing, config, backends."""

import io
import json
import shutil
import subprocess
import sys
from datetime import date, datetime
from types import SimpleNamespace

import pytest

import reunion
from reunion.errors import CutAnswerError
from reunion import (ReunionError, association, clean_transcript, correct_transcript, export, llm,
                     new_meeting_dir, parse_correction, parse_minutes, prompt_messages,
                     render_markdown, split_transcript, stt, transcribe, write_minutes)

WHEN = datetime(2026, 12, 10, 14, 30)
OPTS = {"temperature": 0.2, "top_p": 0.6}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("REUNION_LLM", "REUNION_STT", "REUNION_MODELE", "REUNION_SORTIE", "REUNION_WHISPER",
                 "REUNION_LANGUE", "REUNION_LOGO", "REUNION_ASSOCIATION", "REUNION_SIGNATURE", "REUNION_CHROME",
                 "OPENAI_API_KEY", "OPENAI_BASE_URL", "LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2",
                 "LANGSMITH_API_KEY"):
        monkeypatch.delenv(name, raising=False)


# Transcript cleaning


def test_clean_drops_fillers_and_stutters():
    raw = "euh bonjour à tous, euh, on on va parler du du devis.\nheu  voilà ."
    assert clean_transcript(raw) == "Bonjour à tous, on va parler du devis.\nVoilà."


def test_clean_keeps_grammatical_doubles_and_numbers():
    assert clean_transcript("Nous nous sommes vus le 11 11.") == "Nous nous sommes vus le 11 11."


def test_clean_drops_looped_and_hallucinated_lines():
    raw = "On livre lundi.\non livre lundi.\n\nSous-titrage ST' 501\nMerci."
    assert clean_transcript(raw) == "On livre lundi.\nMerci."


# Prompt


def test_minutes_prompt_carries_transcript_and_rules():
    system, user = prompt_messages(reunion.MINUTES_PROMPT, "  Marie envoie le devis vendredi. ")
    assert system["role"] == "system" and user["role"] == "user"
    assert "<<<\nMarie envoie le devis vendredi.\n>>>" in user["content"]
    for rule in ("n'invente rien", "non précisé", "ne la convertis jamais", "modèle vide",
                 '{"resume": "trois à six phrases", "points_cles"', '"notes"'):
        assert rule in system["content"]  # the JSON example survives templating, braces included


def test_correction_prompt_keeps_numbers_and_lists_changes():
    system, user = prompt_messages(reunion.CORRECTION_PROMPT, "on se voit au cas")
    for rule in ("première apparition", "une seule graphie", "tels qu'ils ont été dits", "retirer les accents",
                 "=== CORRECTIONS ==="):
        assert rule in system["content"]
    assert user["content"].endswith("<<<\non se voit au cas\n>>>")


def test_vocabulary_reaches_the_correction_rules_only_when_given():
    assert reunion.with_vocabulary(reunion.CORRECTION_PROMPT, " \n, ") is reunion.CORRECTION_PROMPT
    for prompt in (reunion.CORRECTION_PROMPT, association.CORRECTION_PROMPT):
        system, user = prompt_messages(reunion.with_vocabulary(prompt, "Mehdi,  Jean-Paul\nfête des semis"), "x")
        assert "Graphies à respecter (noms des participants, lieux, termes propres à la réunion) : " \
               "Mehdi, Jean-Paul, fête des semis ;" in system["content"]
        assert "=== CORRECTIONS ===" in system["content"] and user["content"].endswith("<<<\nx\n>>>")


def test_correct_transcript_passes_the_vocabulary():
    seen = []

    def fake(messages, max_tokens, **options):
        seen.append(messages[0]["content"])
        return part_of(messages) + NO_CHANGE

    correct_transcript("Bonjour Medi.", llm=fake, vocabulary="Mehdi")
    assert ": Mehdi ;" in seen[0]


def test_transcript_braces_pass_through_templates():
    user = prompt_messages(reunion.MINUTES_PROMPT, 'Le JSON {"a": 1} et {transcript}')[1]
    assert 'Le JSON {"a": 1} et {transcript}' in user["content"]


def test_empty_transcript_is_refused():
    with pytest.raises(ReunionError, match="vide"):
        prompt_messages(reunion.MINUTES_PROMPT, " \n ")


# Minutes parsing and rendering

ANSWER = {
    "resume": "Point  sur le site client.",
    "points_cles": ["Projet du site client"],
    "notes": ["Le client attend une démo"],
    "decisions": ["Livrer la V1 le 15 janvier", ""],
    "actions": [{"tache": "Préparer la maquette", "responsable": "Marie", "echeance": "vendredi"},
                {"tache": "Choisir l'hébergeur | OVH ?", "responsable": "", "echeance": None},
                {"responsable": "Paul"}, "Relancer le client"],
    "questions": ["Qui gère l'hébergement ?"],
}


def test_parse_normalises_answer():
    minutes = parse_minutes(json.dumps(ANSWER))
    assert minutes["resume"] == "Point sur le site client."
    assert minutes["decisions"] == ["Livrer la V1 le 15 janvier"]
    assert minutes["actions"] == [
        {"tache": "Préparer la maquette", "responsable": "Marie", "echeance": "vendredi"},
        {"tache": "Choisir l'hébergeur | OVH ?", "responsable": "non précisé", "echeance": "non précisé"},
        {"tache": "Relancer le client", "responsable": "non précisé", "echeance": "non précisé"},
    ]
    assert minutes["questions"] == ["Qui gère l'hébergement ?"]
    assert minutes["points_cles"] == ["Projet du site client"] and minutes["notes"] == ["Le client attend une démo"]


def test_parse_tolerates_fences_prose_and_missing_keys():
    text = 'Voici le compte rendu :\n```json\n{"resume": "Court.", "decisions": "pas une liste"}\n```'
    assert parse_minutes(text) == {"resume": "Court.", "points_cles": [], "decisions": [], "actions": [],
                                   "questions": [], "notes": []}


@pytest.mark.parametrize("text", ["", "pas de JSON", "{cassé", "[1, 2]", '{"a": 1'])
def test_parse_rejects_non_json(text):
    with pytest.raises(ReunionError, match="format attendu"):
        parse_minutes(text)


def test_render_markdown_sections_and_table():
    md = render_markdown(parse_minutes(json.dumps(ANSWER)), WHEN)
    assert md.startswith("# Compte rendu du 10/12/2026 à 14:30")
    for heading in ("## Résumé", "## Points clés", "## Décisions", "## Actions", "## Questions ouvertes",
                    "## Notes"):
        assert heading in md
    assert "| Préparer la maquette | Marie | vendredi |" in md
    assert "Choisir l'hébergeur \\| OVH ?" in md  # a pipe must not break the table


def test_render_empty_sections():
    md = render_markdown({k: [] for k in reunion.LISTS} | {"resume": ""}, WHEN)
    assert "| Action |" not in md and md.count("_Aucune._") == 4 and md.count("_Aucun._") == 2


def test_write_minutes_with_fake_llm():
    seen = {}

    def fake(messages, max_tokens, **options):
        seen["user"] = messages[1]["content"]
        seen["options"] = options
        return json.dumps(ANSWER)

    md = write_minutes("Marie prépare la maquette pour vendredi.", llm=fake, when=WHEN)
    assert "Marie prépare la maquette" in seen["user"]
    assert "| Préparer la maquette | Marie | vendredi |" in md
    assert seen["options"] == {"temperature": 0.5, "top_p": 1.0, "json_mode": True}


def test_unparsable_answer_is_kept_not_lost():
    md = write_minutes("x", llm=lambda m, t, **o: "Résumé libre sans JSON.", when=WHEN)
    assert "format attendu" in md and "Résumé libre sans JSON." in md


def test_no_llm_choice_raises_in_write_minutes(monkeypatch):
    monkeypatch.setenv("REUNION_LLM", "aucun")
    with pytest.raises(ReunionError, match="aucun"):
        write_minutes("x")


# Backend selection and config


def test_defaults_are_local():
    assert llm.get_llm() is llm.ollama
    assert stt.get_stt() is (stt.mlx if stt.APPLE_SILICON else stt.faster_whisper)


def test_whisper_model_follows_the_engine(monkeypatch):
    monkeypatch.setenv("REUNION_STT", "faster-whisper")
    assert stt.get_stt() is stt.faster_whisper
    assert stt._model("faster-whisper") == "large-v3-turbo"
    assert stt._model("mlx") == "mlx-community/whisper-large-v3-turbo"
    monkeypatch.setenv("REUNION_WHISPER", "small")
    assert stt._model("faster-whisper") == "small"


def test_env_selects_backends(monkeypatch):
    monkeypatch.setenv("REUNION_LLM", "openai")
    assert llm.get_llm() is llm.openai
    monkeypatch.setenv("REUNION_LLM", "aucun")
    assert llm.get_llm() is None


def test_explicit_choice_beats_env(monkeypatch):
    monkeypatch.setenv("REUNION_LLM", "openai")
    assert llm.get_llm("claude") is llm.claude


def test_unknown_backend_is_an_error():
    with pytest.raises(ReunionError, match="inconnu"):
        llm.get_llm("gemini")
    with pytest.raises(ReunionError, match="inconnu"):
        stt.get_stt("google")


def test_model_override(monkeypatch):
    assert llm._model("ollama") == "mistral-small3.1"
    with pytest.raises(ReunionError, match="REUNION_MODELE"):
        llm._model("openai")  # no default: model names change too often
    monkeypatch.setenv("REUNION_MODELE", "llama3.2")
    assert llm._model("ollama") == "llama3.2"


def test_describe_flags_online_backends(monkeypatch):
    monkeypatch.setenv("REUNION_LLM", "openai")
    assert "envoyée hors de cet ordinateur" in llm.describe() and "REUNION_MODELE" in llm.describe()
    monkeypatch.setenv("REUNION_LLM", "ollama")
    monkeypatch.setattr(llm.shutil, "which", lambda name: None)
    assert "pas installé" in llm.describe() and "transcription seule" in llm.describe()


def test_meeting_dir_under_env_output(monkeypatch, tmp_path):
    monkeypatch.setenv("REUNION_SORTIE", str(tmp_path / "sortie"))
    first, second = new_meeting_dir(), new_meeting_dir()
    assert first.parent == tmp_path / "sortie" and first.is_dir() and first != second


# STT, without loading Whisper


def test_transcribe_with_fake_stt(tmp_path):
    audio = tmp_path / "a.m4a"
    audio.write_bytes(b"x")
    assert transcribe(audio, stt=lambda path: "Bonjour.") == "Bonjour."


def test_transcribe_refuses_missing_file_and_silence(tmp_path):
    with pytest.raises(ReunionError, match="introuvable"):
        transcribe(tmp_path / "absent.wav", stt=lambda p: "x")
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"x")
    with pytest.raises(ReunionError, match="Aucune parole"):
        transcribe(audio, stt=lambda p: "  \n")


SEGMENTS = [  # (text, no_speech_prob, avg_logprob, compression_ratio)
    (" Bonjour à tous.", 0.01, -0.2, 1.3),
    ("Sous-titres réalisés par la communauté.", 0.9, -1.2, 1.1),  # invented on silence
    (" oui oui oui oui oui oui oui oui oui oui", 0.1, -0.3, 3.1),  # a decoding loop
    (" On commence.", None, None, None),  # no scores: kept
    ("   ", 0.0, -0.1, 1.0),
    (" ...", 0.0, -0.3, 0.3),  # what large-v3-turbo writes on a long pause
]


def test_segment_filter_drops_silence_loops_and_low_confidence():
    assert [stt.keep_segment(*s) for s in SEGMENTS] == [True, False, False, True, False, False]
    assert stt.keep_segment("Peut-être.", 0.9, -0.5, 1.0)  # likely silence but confident: kept
    assert not stt.keep_segment("Mmh.", 0.1, -1.8, 1.0)


@pytest.fixture
def ffmpeg_found(monkeypatch):
    monkeypatch.setattr(stt.shutil, "which", lambda name: "/usr/bin/ffmpeg")


def test_mlx_goes_through_the_kit(monkeypatch, ffmpeg_found, tmp_path):
    kit, seen = stt.kit, {}

    def fake(audio, config):
        seen["config"] = config
        return kit.Transcript(provider="mlx", model=config.model, language="fr", text="", segments=[
            kit.Segment(0, 0, 1000, "Bonjour."),
            kit.Segment(1, 1000, 2000, "Sous-titrage ST' 501", dropped=True, drop_reason="signature"),
            kit.Segment(2, 2000, 3000, "..."),  # kept by the kit on a long pause, dropped here
            kit.Segment(3, 3000, 4000, "On commence."),
        ])

    monkeypatch.setattr(kit, "transcribe", fake)
    assert stt.mlx(tmp_path / "a.wav") == "Bonjour.\nOn commence."  # one line per kept segment
    assert seen["config"].model == "mlx-community/whisper-large-v3-turbo"
    assert seen["config"].language == "fr" and seen["config"].allow_download


def test_faster_whisper_filters_and_loads_the_model_once(monkeypatch, ffmpeg_found, tmp_path):
    loaded, seen = [], {}
    monkeypatch.setattr(stt.subprocess, "run", lambda *a, **o: SimpleNamespace(stdout=b"\0\0" * 160))

    class Model:
        def __init__(self, name, **options):
            loaded.append(name)

        def transcribe(self, samples, **options):
            seen.update(options, samples=len(samples))
            fields = ("text", "no_speech_prob", "avg_logprob", "compression_ratio")
            return (SimpleNamespace(**dict(zip(fields, s))) for s in SEGMENTS), None

    stt._faster_model.cache_clear()
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=Model))
    assert stt.faster_whisper(tmp_path / "a.wav") == "Bonjour à tous.\nOn commence."
    stt.faster_whisper(tmp_path / "b.wav")
    stt._faster_model.cache_clear()
    assert loaded == ["large-v3-turbo"] and seen["vad_filter"] and seen["temperature"] == stt.TEMPERATURES
    assert seen["samples"] == 160


def test_engine_errors_and_missing_engine_are_explained(monkeypatch, ffmpeg_found, tmp_path):
    def broken(audio, config):
        raise stt.kit.TranscriptionError("no usable transcription provider")

    monkeypatch.setattr(stt.kit, "transcribe", broken)
    with pytest.raises(ReunionError, match="Whisper \\(mlx\\) a échoué.*no usable"):
        stt.mlx(tmp_path / "a.wav")
    monkeypatch.setitem(sys.modules, "faster_whisper", None)  # import fails
    with pytest.raises(ReunionError, match="pip install faster-whisper"):
        stt.faster_whisper(tmp_path / "a.wav")
    monkeypatch.setattr(stt, "_faster_model", lambda name: (_ for _ in ()).throw(RuntimeError("Propos privés")))
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace())
    monkeypatch.setattr(stt.subprocess, "run", lambda *a, **o: SimpleNamespace(stdout=b"\0\0"))
    with pytest.raises(ReunionError, match="faster-whisper\\) a échoué \\(RuntimeError\\)") as caught:
        stt.faster_whisper(tmp_path / "a.wav")
    assert "Propos privés" not in str(caught.value)


def test_missing_ffmpeg_is_explained(monkeypatch, tmp_path):
    monkeypatch.setattr(stt.shutil, "which", lambda name: None)
    with pytest.raises(ReunionError, match="ffmpeg est introuvable"):
        stt.mlx(tmp_path / "a.wav")


# No silent fallback to a cloud service


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network call")
    monkeypatch.setattr(llm.urllib.request, "urlopen", refuse)


def test_cloud_backend_without_key_fails_before_network(no_network, monkeypatch):
    with pytest.raises(ReunionError, match="OPENAI_API_KEY"):
        llm.openai([], 100, **OPTS)
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    with pytest.raises(ReunionError, match="REUNION_MODELE"):
        llm.openai([], 100, **OPTS)


def test_openai_compatible_backend_takes_a_base_url(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("REUNION_MODELE", "mistral-small-latest")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.mistral.ai/v1/")
    sent = []

    def urlopen(request, timeout):
        sent.append((request.full_url, request.get_header("Authorization"), json.loads(request.data)))
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]}).encode())

    monkeypatch.setattr(llm.urllib.request, "urlopen", urlopen)
    assert llm.openai([{"role": "user", "content": "x"}], 100, **OPTS, json_mode=True) == "{}"
    [(url, auth, payload)] = sent
    assert url == "https://api.mistral.ai/v1/chat/completions" and auth == "Bearer k"
    assert payload["model"] == "mistral-small-latest" and payload["response_format"] == {"type": "json_object"}


@pytest.mark.parametrize("installed, hint", [(None, "ollama.com/download"), ("/usr/bin/ollama", "ollama serve")])
def test_ollama_down_does_not_fall_back(monkeypatch, installed, hint):
    monkeypatch.setenv("OPENAI_API_KEY", "present-but-must-not-be-used")
    monkeypatch.setattr(llm.shutil, "which", lambda name: installed)
    called = []

    def down(request, timeout):
        called.append(request.full_url)
        raise llm.urllib.error.URLError("refused")

    monkeypatch.setattr(llm.urllib.request, "urlopen", down)
    with pytest.raises(ReunionError, match=hint):
        write_minutes("Marie envoie le devis.")
    assert called == [llm.OLLAMA_URL]


def test_missing_ollama_model_gets_the_pull_hint(monkeypatch):
    def not_found(request, timeout):
        raise llm.urllib.error.HTTPError(request.full_url, 404, "", {}, None)

    monkeypatch.setattr(llm.urllib.request, "urlopen", not_found)
    with pytest.raises(ReunionError, match="ollama pull mistral-small3.1"):
        llm.ollama([{"role": "user", "content": "x"}], 100, **OPTS)


# Backend answers (fake HTTP, no network)


def fake_urlopen(monkeypatch, answer: dict, sent: list | None = None):
    def urlopen(request, timeout):
        if sent is not None:
            sent.append(json.loads(request.data))
        return io.BytesIO(json.dumps(answer).encode())

    monkeypatch.setattr(llm.urllib.request, "urlopen", urlopen)


def test_ollama_asks_json_and_sizes_context_from_transcript(monkeypatch):
    sent = []
    fake_urlopen(monkeypatch, {"message": {"content": "{}"}, "done_reason": "stop"}, sent)
    short = [{"role": "user", "content": "x" * 300}]
    long = [{"role": "user", "content": "x" * 30000}]
    assert llm.ollama(short, 1000, **OPTS, json_mode=True) == "{}"
    llm.ollama(long, 1000, **OPTS)
    assert sent[0]["format"] == "json" and "format" not in sent[1]
    assert sent[0]["options"]["top_p"] == 0.6
    assert sent[0]["options"]["num_ctx"] > 1000 + 100
    assert sent[1]["options"]["num_ctx"] >= 30000 // llm.CHARS_PER_TOKEN + 1000


def test_too_long_for_local_context_is_refused_not_cut(no_network):
    huge = [{"role": "user", "content": "x" * (llm.OLLAMA_MAX_CTX * llm.CHARS_PER_TOKEN)}]
    with pytest.raises(ReunionError, match="trop longue"):
        llm.ollama(huge, 1000, **OPTS)


def test_cut_answer_is_refused(monkeypatch):
    fake_urlopen(monkeypatch, {"message": {"content": '{"resume": "Il'}, "done_reason": "length"})
    with pytest.raises(ReunionError, match="coupée"):
        llm.ollama([{"role": "user", "content": "x"}], 100, **OPTS)
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("REUNION_MODELE", "m")
    fake_urlopen(monkeypatch, {"choices": [{"message": {"content": "{"}, "finish_reason": "length"}]})
    with pytest.raises(ReunionError, match="coupée"):
        llm.openai([], 100, **OPTS)


@pytest.mark.parametrize("answer", [{}, {"choices": []}, {"choices": [{"message": {"content": None}}]}])
def test_unexpected_answer_is_a_reunion_error(monkeypatch, answer):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("REUNION_MODELE", "m")
    fake_urlopen(monkeypatch, answer)
    with pytest.raises(ReunionError, match="inattendue"):
        llm.openai([], 100, **OPTS)


# Review findings: cleaning must not change meaning, parsing must not lose content


@pytest.mark.parametrize("line", [
    "On ajoute les sous-titres et on livre vendredi.",
    "J'ai appelé Marie, Marie m'a dit qu'elle envoie le devis.",
    "C'est ça, ça marche.",
    "Envoie-le le plus vite possible.",
])
def test_clean_keeps_real_speech(line):
    assert clean_transcript(line) == line


def test_clean_keeps_sentence_end_after_filler():
    assert clean_transcript("On livre lundi euh.") == "On livre lundi."


def test_parse_ignores_actions_that_are_not_a_list():
    assert parse_minutes('{"resume": "R.", "actions": "Aucune"}')["actions"] == []


def test_parse_keeps_items_in_object_shape():
    text = json.dumps({"decisions": [{"decision": "Livrer le 15"}],
                       "actions": [{"action": "Envoyer le devis", "responsable": "Paul"}]})
    minutes = parse_minutes(text)
    assert minutes["decisions"] == ["Livrer le 15"]
    assert minutes["actions"] == [{"tache": "Envoyer le devis", "responsable": "Paul", "echeance": "non précisé"}]


def test_parse_refuses_items_it_cannot_read():
    with pytest.raises(ReunionError, match="format attendu"):
        parse_minutes('{"questions": [["imbriqué"]]}')


def test_mistral_model_length_is_a_cut_answer(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("REUNION_MODELE", "m")
    fake_urlopen(monkeypatch, {"choices": [{"message": {"content": "{"}, "finish_reason": "model_length"}]})
    with pytest.raises(ReunionError, match="coupée"):
        llm.openai([], 100, **OPTS)


def test_connection_cut_mid_answer_is_a_reunion_error(monkeypatch):
    def cut(request, timeout):
        raise llm.http.client.IncompleteRead(b"{")

    monkeypatch.setattr(llm.urllib.request, "urlopen", cut)
    with pytest.raises(ReunionError, match="interrompu"):
        llm.ollama([{"role": "user", "content": "x"}], 100, **OPTS)


# Step 1: correction


def test_correction_parses_text_and_changes():
    answer = ("<<<\nOn code en Kotlin Multiplatform, livraison le 15.\n>>>\n=== CORRECTIONS ===\n"
              "- kotline → Kotlin\n- quinze → 15\n")
    result = parse_correction(answer, "On code en kotline multiplatforme, livraison le quinze.")
    assert result == ("On code en Kotlin Multiplatform, livraison le 15.",
                      ["kotline → Kotlin", "quinze → 15"], None, True)


def test_correction_with_no_change():
    result = parse_correction("Bonjour à tous.\n=== CORRECTIONS ===\nAucune.", "Bonjour à tous.")
    assert result == ("Bonjour à tous.", [], None, True)


@pytest.mark.parametrize("answer", ["Bonjour à tous.", "Bonjour à tous.\nCORRECTIONS :\nkotline → Kotlin"])
def test_correction_without_marker_is_rejected(answer):
    result = parse_correction(answer, "bonjour a tous.")
    assert result == ("bonjour a tous.", [], result.warning, False) and "format" in result.warning


def test_correction_preamble_and_echo_are_dropped():
    answer = "Voici la transcription corrigée :\nTranscription :\n<<<\nBonjour à tous.\n>>>\n=== CORRECTIONS ===\naucune"
    assert parse_correction(answer, "bonjour a tous.").text == "Bonjour à tous."


def test_numbers_to_digits_are_not_a_shortening():
    transcript = "deux mille cinq cents euros, quatorze, quinze, trois cents"
    answer = ("2 500 €, 14, 15, 300\n=== CORRECTIONS ===\ndeux mille cinq cents euros → 2 500 €\n"
              "quatorze → 14\nquinze → 15\ntrois cents → 300")
    result = parse_correction(answer, transcript)
    assert result.applied and result.text == "2 500 €, 14, 15, 300"


def test_padded_correction_is_rejected():
    result = parse_correction("Bonjour. " * 10 + "\n=== CORRECTIONS ===\naucune", "Bonjour.")
    assert not result.applied and "allongé" in result.warning


def test_shortened_correction_is_rejected():
    transcript = "Marie prépare la maquette pour vendredi. Paul envoie le devis lundi."
    result = parse_correction("Marie prépare la maquette.\n=== CORRECTIONS ===\naucune", transcript)
    assert result.text == transcript and not result.applied and "raccourci" in result.warning


def test_correction_uses_course_sampling_without_json_mode():
    seen = {}

    def fake(messages, max_tokens, **options):
        seen.update(options, max_tokens=max_tokens, system=messages[0]["content"])
        return "Bonjour à tous.\n=== CORRECTIONS ===\naucune"

    long = "mot " * 3000
    correct_transcript(long, llm=fake)
    assert seen["temperature"] == 0.2 and seen["top_p"] == 0.6 and "json_mode" not in seen
    assert seen["max_tokens"] > len(long) / llm.CHARS_PER_TOKEN  # room to repeat the whole transcript
    assert "=== CORRECTIONS ===" in seen["system"]


def test_correction_needs_an_llm(monkeypatch):
    monkeypatch.setenv("REUNION_LLM", "aucun")
    with pytest.raises(ReunionError, match="aucun"):
        correct_transcript("x")


# Correction in parts

NO_CHANGE = "\n=== CORRECTIONS ===\naucune"


def part_of(messages) -> str:
    return messages[1]["content"].split("<<<\n", 1)[1].rsplit("\n>>>", 1)[0]


def test_split_cuts_after_sentences_and_loses_nothing():
    text = "\n".join(f"Phrase numéro {i}, qui continue\nsur une autre ligne." for i in range(200))
    parts = split_transcript(text, 1000)
    assert len(parts) > 1 and all(len(p) <= 1000 and p.endswith(".") for p in parts)
    assert "\n".join(parts) == text
    assert split_transcript("Court.") == ["Court."]


def test_split_without_punctuation_falls_back_to_words():
    parts = split_transcript("mot " * 500, 100)
    assert all(len(p) <= 100 and set(p.split()) == {"mot"} for p in parts)
    assert sum(len(p.split()) for p in parts) == 500
    assert split_transcript("x" * 250, 100) == ["x" * 100, "x" * 100, "x" * 50]


def test_each_part_of_a_long_meeting_fits_the_local_context():
    """A meeting of more than an hour (~51k characters) does not fit one local call."""
    seen = []

    def fake(messages, max_tokens, **options):
        seen.append(llm.ollama_context(messages, max_tokens))  # raises past the local limit
        return part_of(messages) + "\n=== CORRECTIONS ===\nkotline → Kotlin"

    text = "On parle du jardin.\n" * 3800
    for prompt in (reunion.CORRECTION_PROMPT, association.CORRECTION_PROMPT):
        seen.clear()
        result = correct_transcript(text, llm=fake, prompt=prompt)
        assert len(seen) == 4 and result.text == text.strip()
        assert result.applied and result.warning is None and len(result.changes) == 4


def test_a_failed_part_keeps_its_text_and_the_others_stay_corrected():
    calls = []

    def fake(messages, max_tokens, **options):
        calls.append(1)
        if len(calls) == 1:
            return "Trop court." + NO_CHANGE  # rejected by the length guard
        if len(calls) == 2:
            raise CutAnswerError("réponse coupée.")
        return part_of(messages).replace("jardain", "jardin") + "\n=== CORRECTIONS ===\njardain → jardin"

    text = "On parle du jardain.\n" * 2400
    result = correct_transcript(text, llm=fake)
    first, second, third = split_transcript(text)
    assert result.text == "\n".join([first, second, third.replace("jardain", "jardin")])
    assert result.applied and result.changes == ["jardain → jardin"]
    assert "Partie 1/3 : Correction écartée" in result.warning and "Partie 2/3" in result.warning
    assert "Partie 3/3" not in result.warning


def test_correction_raises_when_every_part_fails():
    def cut(messages, max_tokens, **options):
        raise CutAnswerError("réponse coupée")

    with pytest.raises(ReunionError, match="coupée"):
        correct_transcript("On parle.\n" * 5000, llm=cut)


@pytest.mark.parametrize("fails_at, asked", [(1, 1), (2, 2)])
def test_a_backend_that_is_down_is_not_asked_again(fails_at, asked):
    calls = []

    def flaky(messages, max_tokens, **options):
        calls.append(1)
        if len(calls) == fails_at:
            raise ReunionError("Ollama injoignable")
        return part_of(messages) + NO_CHANGE

    text = "On parle.\n" * 5000
    if fails_at == 1:
        with pytest.raises(ReunionError, match="injoignable"):
            correct_transcript(text, llm=flaky)
    else:
        result = correct_transcript(text, llm=flaky)
        assert result.text == text.strip() and result.applied and "Partie 3/3" in result.warning
    assert len(calls) == asked


# Audio split, past 2 h only


def test_cuts_fall_on_the_longest_silence_of_the_second_half():
    silences = [(10, 19), (60, 61), (80, 84), (95, 96), (150, 152)]
    assert stt.cut_points(100, silences, 100) == []  # at the limit: untouched
    assert stt.cut_points(170, silences, 100) == [82]
    assert stt.cut_points(250, silences, 100) == [82, 151]


def test_no_silence_in_reach_means_a_later_cut_or_none():
    assert stt.cut_points(300, [(150, 152)], 100) == [151]  # late, but never inside speech
    assert stt.cut_points(300, [], 100) == []


def test_short_audio_is_never_split(monkeypatch, tmp_path):
    monkeypatch.setattr(stt, "probe_duration", lambda audio: 79 * 60)
    monkeypatch.setattr(stt, "_ffmpeg", lambda *a: pytest.fail("ffmpeg called"))
    assert stt.split_audio(tmp_path / "a.mp3", tmp_path) == [tmp_path / "a.mp3"]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_real_split_on_a_synthetic_recording(tmp_path):
    audio = tmp_path / "a.wav"  # 10 s of tone, silent from 6 to 7.5 s
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=10",
                    "-af", "volume=0:enable='between(t,6,7.5)'", str(audio)], check=True)
    parts = stt.split_audio(audio, tmp_path, max_s=8)
    lengths = [stt.probe_duration(part) for part in parts]
    assert lengths == pytest.approx([6.75, 3.25], abs=0.1)


def test_parts_are_transcribed_in_order_and_joined(monkeypatch, tmp_path):
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"x")
    monkeypatch.setattr(reunion, "split_audio", lambda a, folder: [folder / "1.wav", folder / "2.wav", folder / "3.wav"])
    said = {"1.wav": "Bonjour.", "2.wav": "", "3.wav": "Merci."}
    assert transcribe(audio, stt=lambda path: said[path.name]) == "Bonjour.\nMerci."


# Claude Code backend


def test_claude_runs_isolated_and_keeps_the_transcript_out_of_the_arguments(monkeypatch):
    seen = {}

    def run(command, **options):
        seen.update(options, command=command)
        return SimpleNamespace(returncode=0, stdout=json.dumps({"result": "### Jardin", "stop_reason": "end_turn"}))

    monkeypatch.setattr(llm.shutil, "which", lambda name: "/bin/claude")
    monkeypatch.setattr(llm.subprocess, "run", run)
    messages = [{"role": "system", "content": "Consignes"}, {"role": "user", "content": "Propos privés"}]
    assert llm.claude(messages, 100, **OPTS) == "### Jardin"
    assert seen["input"] == "Propos privés" and "Propos privés" not in seen["command"]
    for flag in ("--safe-mode", "--no-session-persistence", "--strict-mcp-config"):
        assert flag in seen["command"]
    assert seen["command"][seen["command"].index("--tools") + 1] == ""


@pytest.mark.parametrize("code, stdout, message", [
    (0, '{"result": "### A", "stop_reason": "max_tokens"}', "coupée"),
    (1, '{"result": "Propos privés", "is_error": true}', "erreur"),
    (1, "pas du JSON : Propos privés", "échoué"),
])
def test_claude_failures_never_echo_the_answer(monkeypatch, code, stdout, message):
    monkeypatch.setattr(llm.shutil, "which", lambda name: "/bin/claude")
    monkeypatch.setattr(llm.subprocess, "run", lambda *a, **o: SimpleNamespace(returncode=code, stdout=stdout))
    with pytest.raises(ReunionError, match=message) as caught:
        llm.claude([], 100, **OPTS)
    assert "Propos privés" not in str(caught.value)


def test_claude_is_flagged_as_online(monkeypatch):
    monkeypatch.setenv("REUNION_LLM", "claude")
    assert llm.get_llm() is llm.claude and "envoyée hors de cet ordinateur" in llm.describe()


# "Association" template (invented names)

MEETING = association.Meeting(date(2026, 3, 1), "Alice, Zoé D.\nBruno,\n", "", "jeudi 4 juin 2026 à 18h")
BODY = ("## Points abordés\n\n### Vide-grenier\n\nL'ouverture est discutée.\n\n**Décision :** ouverture à 9h.\n\n"
        "## Décisions\n\n- Ouverture à 9h.\n\n## Actions\n\nAucune action.\n\n## Questions diverses\n\nAucune.")


def test_association_header_counts_people_and_flags_what_is_missing(monkeypatch):
    md = association.render(BODY, MEETING)
    assert md.startswith("# Compte rendu de la réunion du 1er mars 2026\n\n## Présences\n")
    assert "- Présents (3) : Alice, Zoé D., Bruno\n- Excusés : [à compléter]" in md
    assert md.index("## Présences") < md.index("### Vide-grenier") < md.index("## Prochaine réunion")
    assert md.endswith("## Prochaine réunion\n\njeudi 4 juin 2026 à 18h\n")
    assert association.render(BODY, MEETING._replace(next_meeting=" ")).endswith("## Prochaine réunion\n\n[à compléter]\n")
    monkeypatch.setenv("REUNION_ASSOCIATION", "Les Amis du Lavoir")
    monkeypatch.setenv("REUNION_SIGNATURE", "Camille, secrétaire")
    md = association.render(BODY, MEETING)
    assert md.startswith("# Les Amis du Lavoir — Compte rendu de la réunion du 1er mars 2026\n")
    assert md.endswith("18h\n\nCamille, secrétaire\n")


def test_association_body_sends_the_date_but_not_the_people():
    seen = {}

    def fake(messages, max_tokens, **options):
        seen.update(options, sent=json.dumps(messages, ensure_ascii=False), max_tokens=max_tokens)
        return f"```markdown\n{BODY}\n```"

    assert association.write_body("On ouvre à neuf heures.", MEETING.day, llm=fake) == BODY
    assert "1er mars 2026" in seen["sent"] and "Alice" not in seen["sent"] and "Bruno" not in seen["sent"]
    assert seen["max_tokens"] == 8000 and "json_mode" not in seen
    assert "rien n'indique qui parle" in seen["sent"] and "la désigne par son nom" in seen["sent"]  # many speakers
    assert association.SECTION.search(BODY) and not association.SECTION.search("Texte libre.\n### Sujet")


def test_association_body_drops_a_fence_and_its_preamble_but_keeps_an_inner_snippet():
    answer = f"Voici le compte rendu :\n```markdown\n{BODY}\n```\n"
    assert association.write_body("x", MEETING.day, llm=lambda m, t, **o: answer) == BODY
    inner = BODY + "\n\n```\ncode\n```"
    assert association.write_body("x", MEETING.day, llm=lambda m, t, **o: inner) == inner


def test_mail_draft_is_text_with_subject_next_meeting_and_signature(monkeypatch):
    seen = {}

    def fake(messages, max_tokens, **options):
        seen["sent"] = json.dumps(messages, ensure_ascii=False)
        return "**Le vide-grenier** ouvre à 9h."

    mail = association.write_mail(BODY, MEETING, llm=fake)
    assert mail.startswith("Objet : Compte rendu de la réunion du 1er mars 2026\n\nBonjour")
    assert "Le vide-grenier ouvre à 9h." in mail and "Prochaine réunion : jeudi 4 juin 2026 à 18h" in mail
    assert mail.endswith("Bien cordialement,\n") and "Alice" not in seen["sent"]
    monkeypatch.setenv("REUNION_SIGNATURE", "Camille")
    assert association.write_mail(BODY, MEETING, llm=lambda m, t, **o: "x").endswith("cordialement,\n\nCamille\n")


# Export


@pytest.mark.skipif(not shutil.which("pandoc"), reason="needs pandoc")
def test_html_has_the_layout_and_blocks_remote_content(tmp_path, monkeypatch):
    logo = tmp_path / "logo.png"
    logo.write_bytes(b"png")
    monkeypatch.setenv("REUNION_LOGO", str(logo))
    md = tmp_path / "CR du 01-03-2026.md"
    md.write_text(association.render(BODY + "\n\n| Jour | Heure |\n|---|---|\n| Samedi | 9h |", MEETING), encoding="utf-8")
    page = export.to_html(md).read_text(encoding="utf-8")
    assert "<td>Samedi</td>" in page and "data:image/png;base64," in page
    assert "default-src 'none'" in page  # model output must not run scripts or fetch anything


@pytest.mark.skipif(not shutil.which("pandoc"), reason="needs pandoc")
def test_html_survives_sloppy_markdown_and_raw_html(tmp_path):
    md = tmp_path / "a.md"
    md.write_text("Ouverture à 9h.\n---\nHoraires :\n| J | H |\n|---|---|\n| S | 9h |\n\n"
                  '<meta http-equiv="refresh" content="0;url=https://example.org">', encoding="utf-8")
    body = export.to_html(md).read_text(encoding="utf-8").split("<body>")[1]
    assert "<p>Ouverture à 9h.</p>" in body and "<hr" in body and "<td>9h</td>" in body
    assert "<meta" not in body


def test_chrome_is_found_by_name_or_setting(tmp_path, monkeypatch):
    monkeypatch.setattr(export.shutil, "which", lambda name: "/usr/bin/chromium" if name == "chromium" else None)
    assert export.chrome() == "/usr/bin/chromium"
    browser = tmp_path / "chrome"
    browser.write_text("")
    monkeypatch.setenv("REUNION_CHROME", str(browser))
    assert export.chrome() == str(browser)


def test_missing_chrome_is_explained_and_drops_the_old_pdf(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "CHROMES", ())
    (tmp_path / "a.html").write_text("x")
    (tmp_path / "a.pdf").write_text("old")
    with pytest.raises(ReunionError, match="Chrome ou Chromium est introuvable"):
        export.to_pdf(tmp_path / "a.html")
    assert not (tmp_path / "a.pdf").exists()


# Privacy: LangChain must never trace to LangSmith


def test_chains_never_trace_to_langsmith(monkeypatch):
    import socket

    from langchain_core.tracers.langchain import wait_for_all_tracers

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "dummy")
    attempts = []

    def guard(self, address):
        attempts.append(address)
        raise OSError("network refused in tests")

    monkeypatch.setattr(socket.socket, "connect", guard)
    correct_transcript("Bonjour.", llm=lambda m, t, **o: "Bonjour.\n=== CORRECTIONS ===\naucune")
    write_minutes("Bonjour.", llm=lambda m, t, **o: json.dumps(ANSWER))
    wait_for_all_tracers()
    assert attempts == []


# App handler, with fake steps (no Whisper, no LLM)


@pytest.fixture
def fake_app(monkeypatch, tmp_path):
    from reunion import app

    monkeypatch.setenv("REUNION_SORTIE", str(tmp_path))
    monkeypatch.setattr(app, "transcribe", lambda audio: "Paul envoie le devis lundi.")
    monkeypatch.setattr(app, "write_minutes", lambda text, llm: f"# CR\n\n{text}\n")
    return app


def test_failed_correction_still_gives_minutes(fake_app, tmp_path, monkeypatch):
    def too_long(text, llm, prompt, vocabulary):
        raise ReunionError("Transcription trop longue")

    monkeypatch.setattr(fake_app, "correct_transcript", too_long)
    status, raw, cleaned, corrected, changes, minutes, download = list(fake_app.process("a.wav"))[-1]
    assert "Correction impossible" in status and "Terminé" in status
    assert minutes == "# CR\n\nPaul envoie le devis lundi.\n" and corrected == ""
    folder = next(tmp_path.iterdir())
    assert sorted(p.name for p in folder.iterdir()) == [
        "compte-rendu.md", "transcription-brute.txt", "transcription-nettoyee.txt"]


def test_a_save_failure_stays_in_the_status(fake_app, monkeypatch):
    from pathlib import Path

    real = Path.write_text

    def flaky(self, text, **kwargs):
        if self.name == "transcription-brute.txt":
            raise OSError("disk full")
        return real(self, text, **kwargs)

    monkeypatch.setattr(Path, "write_text", flaky)
    monkeypatch.setattr(fake_app, "correct_transcript",
                        lambda text, llm, prompt, vocabulary: reunion.Correction(text, [], None, True))
    status = list(fake_app.process("a.wav"))[-1][0]
    assert "Non enregistré : transcription-brute.txt" in status and "Terminé" in status


def test_association_run_writes_the_four_files(fake_app, tmp_path, monkeypatch):
    prompts, backends = [], []

    def correct(text, llm, prompt, vocabulary):
        prompts.append(prompt)
        backends.append(llm)
        return reunion.Correction(text, [], None, True)

    monkeypatch.setattr(fake_app, "correct_transcript", correct)
    monkeypatch.setattr(association, "write_body", lambda text, day, llm: backends.append(llm) or BODY)
    monkeypatch.setattr(association, "write_mail", lambda body, meeting, llm: backends.append(llm) or "Objet : CR\n")
    monkeypatch.setattr(export, "to_html", lambda md: md.with_suffix(".html"))
    monkeypatch.setattr(export, "to_pdf", lambda page: page.with_suffix(".pdf"))
    status, *_, minutes, files = list(fake_app.process(
        "a.wav", fake_app.ASSOCIATION, datetime(2026, 3, 1), "Alice", "", ""))[-1]
    assert prompts == [association.CORRECTION_PROMPT] and backends == ["ollama"] * 3
    assert "À relire" in status and "sections" not in status and "- Présents (1) : Alice" in minutes
    assert [f.rsplit("/", 1)[1] for f in files] == [
        "CR du 01-03-2026.md", "CR du 01-03-2026.html", "CR du 01-03-2026.pdf", "Mail envoi CR du 01-03-2026.txt"]


def test_demo_runs_the_association_template_on_the_bundled_meeting(fake_app, monkeypatch, capsys):
    seen = {}
    monkeypatch.setenv("REUNION_LLM", "aucun")
    monkeypatch.setattr(fake_app, "transcribe", lambda audio: seen.setdefault("audio", audio) and "Bonjour.")
    assert fake_app.run_demo() == 0
    assert seen["audio"].endswith("reunion-fictive.ogg") and fake_app.Path(seen["audio"]).is_file()
    out = capsys.readouterr().out
    assert "sans LLM" in out and "===== Transcription brute =====\nBonjour." in out


def test_demo_sample_is_fictional_and_kept_by_git():
    script = (fake_app_module().DEMO / "script.txt").read_text(encoding="utf-8")
    assert {line.split(" : ")[0] for line in script.splitlines()} == {"Claire", "Mehdi", "Sophie", "Jean-Paul", "Nadia"}
    if shutil.which("git"):
        ignored = subprocess.run(["git", "check-ignore", "-q", str(fake_app_module().DEMO / "reunion-fictive.ogg")],
                                 capture_output=True)
        assert ignored.returncode != 0  # 0 would mean git ignores the sample


def fake_app_module():
    from reunion import app
    return app


def test_failed_export_still_delivers_the_markdown(fake_app, monkeypatch):
    def broken(md):
        raise ReunionError("pandoc est introuvable")

    monkeypatch.setattr(fake_app, "correct_transcript", lambda t, llm, prompt, vocabulary: reunion.Correction(t, [], None, True))
    monkeypatch.setattr(association, "write_body", lambda text, day, llm: BODY)
    monkeypatch.setattr(association, "write_mail", lambda body, meeting, llm: "Objet : CR\n")
    monkeypatch.setattr(export, "to_html", broken)
    status, *_, files = list(fake_app.process("a.wav", fake_app.ASSOCIATION, datetime(2026, 3, 1)))[-1]
    assert "Export incomplet" in status and "Terminé" in status and len(files) == 2


def test_association_needs_its_date_before_transcribing(fake_app, monkeypatch):
    monkeypatch.setattr(fake_app, "transcribe", lambda audio: pytest.fail("transcribed"))
    [(status, *_)] = fake_app.process("a.wav", fake_app.ASSOCIATION)
    assert "date de la réunion" in status


def test_body_without_sections_is_kept_and_flagged_in_the_status_only(fake_app, monkeypatch):
    monkeypatch.setattr(fake_app, "correct_transcript", lambda t, llm, prompt, vocabulary: reunion.Correction(t, [], None, True))
    monkeypatch.setattr(association, "write_body", lambda text, day, llm: "Un résumé d'un bloc.")
    monkeypatch.setattr(association, "write_mail", lambda body, meeting, llm: "Objet : CR\n")
    monkeypatch.setattr(export, "to_html", lambda md: md.with_suffix(".html"))
    monkeypatch.setattr(export, "to_pdf", lambda page: page.with_suffix(".pdf"))
    status, *_, minutes, _ = list(fake_app.process("a.wav", fake_app.ASSOCIATION, datetime(2026, 3, 1)))[-1]
    assert "pas rendu de sections" in status and "Un résumé d'un bloc." in minutes and "pas rendu" not in minutes
