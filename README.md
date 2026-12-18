# Assistant de réunion

**Conçu pour les réunions d'associations avec de nombreux intervenants** : bureau, conseil
d'administration, assemblée générale, réunion de bénévoles. Il sert aussi pour une réunion ou un
appel ordinaires.

Un enregistrement devient une transcription, corrigée, puis un compte rendu en français, rédigé
**par sujet** et non par intervenant. Le gabarit « association » ajoute un en-tête (présents,
excusés, prochaine réunion), l'export HTML et PDF, et un brouillon du mail d'envoi. Par défaut,
**tout tourne sur votre ordinateur** : Whisper pour la transcription, Ollama pour la rédaction.

*English summary at the end.*

Page de présentation : [`docs/index.html`](docs/index.html).

## Ce qu'il fait

1. **Transcription** sur votre ordinateur, par Whisper : mlx-whisper sur un Mac Apple Silicon (par
   le kit vocal [minuscropique-ai-kit](https://github.com/nioto22/minuscropique-voice-kit)),
   faster-whisper ailleurs. Les segments que Whisper invente sur un silence ou répète en boucle
   sont écartés. Un enregistrement de plus de 2 h est découpé sur un silence.
2. **Nettoyage**, sans LLM : « euh », mots bégayés, lignes répétées, « Sous-titrage… ».
3. **Correction** par un LLM : mots mal reconnus, une seule graphie par nom propre, ponctuation.
   Le champ « Noms et mots à bien écrire » (prénoms des participants, lieux, sigles) lui donne la
   bonne graphie. Le modèle rend la liste des mots changés (« avant → après »). Une correction qui
   raccourcit ou allonge nettement le texte est écartée, et le texte nettoyé est gardé.
4. **Compte rendu** par le LLM :
   - gabarit « Réunion ou appel » : résumé, points clés, décisions, tableau des actions
     (responsable et échéance « non précisé » s'ils ne sont pas dits), questions ouvertes ;
   - gabarit « Association » : présences, points abordés (un sous-titre par sujet, avec décision et
     vote s'ils ont eu lieu), décisions, tableau des actions, questions diverses, prochaine
     réunion ; puis HTML, PDF et brouillon du mail.

Exemple produit par la démo : [`docs/exemple/`](docs/exemple/).

### Pourquoi « de nombreux intervenants »

Whisper ne dit pas qui parle. Avec quinze personnes autour d'une table, un micro au milieu et des
voix qui se coupent, la reconnaissance des voix se trompe souvent. L'outil est donc construit pour
**ne pas en avoir besoin** :

- le compte rendu suit les **sujets**, et regroupe ce qui a été dit d'un sujet à plusieurs moments ;
- une parole, un avis ou une tâche n'est attribué à une personne **que si son nom est prononcé** ;
  sinon : « il est proposé », « un membre propose » ;
- les **présents et excusés** sont saisis à la main, comptés, et ne sont **pas** envoyés au LLM ;
- les **noms à bien écrire** corrigent les prénoms que Whisper écorche ;
- un vote n'est rapporté, avec ses voix, que s'il est dit ; un quorum n'est jamais déduit ;
- un nom, un mot ou un chiffre douteux est suivi de « (?) ».

## Installer

Il faut Python 3.12 ou plus récent, Git (pip s'en sert pour installer le kit vocal) et **ffmpeg**. Pour l'export HTML et PDF du gabarit
« association » : **pandoc** et **Google Chrome ou Chromium**. Pour le compte rendu : **Ollama**
(local), **Claude Code**, ou une clé d'API compatible OpenAI (voir *Backends*).

### Avec un assistant de code

Ouvrir Claude Code (ou un assistant semblable) dans le dossier cloné, puis :

1. `Lis docs/prompts/install.md et suis-le.` : vérifie la machine, installe, lance les tests et la
   démo, sans rien envoyer en ligne ;
2. `Lis docs/prompts/configure.md et suis-le.` : choisit avec vous le LLM et les réglages, puis
   écrit un petit lanceur, sans jamais vous demander de clé dans la discussion.

### À la main

```sh
git clone https://github.com/nioto22/minuscropique-assistant-reunion.git assistant-reunion && cd assistant-reunion
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'   # Windows : .venv\Scripts\pip install -e ".[dev]"
.venv/bin/pytest -q                  # sans réseau, sans modèle
REUNION_LLM=aucun .venv/bin/assistant-reunion --demo
.venv/bin/assistant-reunion          # ouvre http://127.0.0.1:7860
```

ffmpeg : `brew install ffmpeg` (macOS), `sudo apt install ffmpeg` (Debian, Ubuntu),
`winget install ffmpeg` (Windows). Le modèle Whisper (`large-v3-turbo`, environ 1,6 Go) se
télécharge depuis Hugging Face au premier usage.

## Démo

`assistant-reunion --demo` fait tout le parcours, dans le terminal, sur une **réunion fictive**
de 75 secondes : cinq personnes d'une association de jardin partagé, lues par une voix de
synthèse (`src/reunion/demo/`). Avec `REUNION_LLM=aucun`, elle s'arrête à la transcription et ne
demande aucun LLM. Sans cette variable, elle utilise le LLM configuré, comme l'application.

## Backends

Choisis par variable d'environnement. **Aucun repli automatique** : si le backend choisi ne répond
pas, l'application le dit et s'arrête à la transcription. Elle ne bascule jamais vers un service
en ligne parce qu'une clé traîne dans l'environnement.

| Rôle | Backend | Où ça tourne | Ce qu'il faut |
|---|---|---|---|
| Transcription | **`mlx`** (défaut sur Mac Apple Silicon) | Votre ordinateur, par le kit vocal | Installé avec le projet |
| Transcription | **`faster-whisper`** (défaut ailleurs) | Votre ordinateur (processeur, ou carte NVIDIA configurée) | Installé avec le projet ; sur Mac : `pip install -e '.[faster-whisper]'` |
| Correction et compte rendu | **`ollama`** (défaut) | Votre ordinateur | [Ollama](https://ollama.com/download), `ollama serve`, `ollama pull mistral-small3.1` (24B : prévoir 16 Go de mémoire libre) |
| Correction et compte rendu | `claude` | Claude (Anthropic), en ligne, par la commande `claude` de Claude Code | Claude Code installé et connecté ; aucune clé |
| Correction et compte rendu | `openai` | Toute API compatible OpenAI, en ligne (OpenAI, Mistral…) | `OPENAI_API_KEY`, `REUNION_MODELE`, et `OPENAI_BASE_URL` hors OpenAI (Mistral : `https://api.mistral.ai/v1`) |
| — | `aucun` | — | Transcription seule |

Variables :

- `REUNION_STT` : `mlx` ou `faster-whisper` ;
- `REUNION_WHISPER` : modèle Whisper, au format du moteur choisi : défaut
  `mlx-community/whisper-large-v3-turbo` (mlx) ou `large-v3-turbo` (faster-whisper) ; `small`
  (faster-whisper) ou `mlx-community/whisper-small-mlx` vont plus vite, moins juste ;
- `REUNION_LANGUE` : langue parlée, défaut `fr` (les consignes du LLM et le compte rendu restent en
  français) ;
- `REUNION_LLM` : `ollama`, `claude`, `openai` ou `aucun` ;
- `REUNION_MODELE` : modèle du backend LLM (obligatoire avec `openai`) ;
- `REUNION_SORTIE` : dossier des fichiers, défaut `./reunions` ;
- `REUNION_ASSOCIATION` : nom de l'association, en titre du compte rendu ;
- `REUNION_SIGNATURE` : signature du compte rendu et du mail (« Camille, secrétaire ») ;
- `REUNION_LOGO` : logo PNG en filigrane du HTML et du PDF ;
- `REUNION_CHROME` : chemin de Chrome ou Chromium, s'il n'est pas trouvé ;
- `GRADIO_SERVER_PORT` : port, défaut 7860.

Les clés ne sont lues que dans l'environnement : pas de fichier `.env`, rien dans le dépôt,
jamais affichées.

**Limite du modèle local** : chaque appel doit tenir dans 32 768 tokens de contexte ;
l'application refuse au lieu de couper le début sans le dire. La correction se fait par parties
d'environ 30 minutes, donc elle passe quelle que soit la durée. Le compte rendu part de toute la
transcription en un appel : jusqu'à environ 2 h avec le gabarit « Réunion ou appel », 1 h 30 avec
le gabarit « association » (estimations). Au-delà, passer par un backend en ligne.

## Confidentialité et consentement

- **Enregistrer une réunion demande l'accord de toutes les personnes présentes**, donné avant
  l'enregistrement. Le dire en début de réunion, et ne pas enregistrer si quelqu'un refuse.
- **Whisper + Ollama (défaut) : rien ne quitte votre ordinateur**, ni l'audio, ni la
  transcription, ni le compte rendu. Le seul accès réseau est le téléchargement des modèles.
- **`claude` et `openai` reçoivent la transcription complète** (pour la correction, puis pour le
  compte rendu), donc tout ce qui a été dit, noms et chiffres compris, ainsi que les « noms et mots
  à bien écrire ». Le gabarit « association » leur envoie aussi le compte rendu, pour le brouillon
  du mail. L'audio, lui, ne quitte jamais l'ordinateur. La page indique sous le choix du gabarit si
  le texte sort de l'ordinateur.
- L'application écoute sur `127.0.0.1` seulement : ni le réseau local, ni un lien public. La
  télémétrie de Gradio est coupée, et LangChain n'envoie aucune trace à LangSmith (vérifié par un
  test).
- Tout est écrit dans `./reunions/` (ignoré par git) : un dossier par réunion avec les
  transcriptions et le compte rendu, et dans `./reunions/.gradio/` les fichiers déposés et **les
  enregistrements faits au micro**. Rien n'est supprimé automatiquement.
- Les messages d'erreur ne recopient jamais la réponse d'un service : elle pourrait contenir la
  transcription.
- Le compte rendu est rédigé par un modèle : **à relire avant de l'envoyer**. Rien n'est jamais
  envoyé par l'application.

## Limites et ce qui n'a pas été essayé

- **Pas d'identification des voix** (voir plus haut). Les responsables viennent des noms prononcés.
- **faster-whisper : non testé hors Mac.** Il a été essayé sur un Mac (processeur), pas sous
  Linux ni Windows, ni avec une carte NVIDIA.
- **Linux et Windows** : rien n'y a été lancé. L'export PDF y cherche `google-chrome`,
  `chromium` ou Chrome à son emplacement Windows habituel ; sinon, `REUNION_CHROME`.
- Rien de plus long que la démo (75 s) ni aucune vraie réunion n'est passé par cette version :
  le découpage au-delà de 2 h et la correction en plusieurs parties ne sont vérifiés que par les
  tests.
- Le compte rendu a été essayé sur la démo avec Claude (`claude`) et avec un petit modèle local de
  8 milliards de paramètres. Avec ce dernier, le compte rendu sort, mais la correction part en
  boucle et elle est écartée : préférer un modèle plus gros, comme `mistral-small3.1`.
- Les montants qui n'ont pas été dits en réunion n'apparaissent pas : à ajouter à la main.

## Après relecture

Corriger le `.md` à la main, puis refaire le HTML et le PDF :

```sh
.venv/bin/python -m reunion.export "reunions/…/CR du 14-03-2026.md"
```

## Depuis Python

```python
from reunion import transcribe, clean_transcript, correct_transcript, write_minutes

brute = transcribe("reunion.m4a")
propre = clean_transcript(brute)
correction = correct_transcript(propre, vocabulary="Claire, Mehdi")   # .text, .changes, .warning
compte_rendu = write_minutes(correction.text)                         # Markdown
```

`llm` (pour `correct_transcript` et `write_minutes`) accepte un nom de backend ou une fonction
`(messages, max_tokens, *, temperature, top_p, json_mode=False) -> str` ; `stt` (pour
`transcribe`) une fonction `(chemin_audio) -> str`. Les erreurs sont des `ReunionError`, avec un
message en français.

## Origine et crédits

La structure en deux étapes (correction, puis compte rendu, en chaînes LangChain) vient du cours
d'IBM « Build an AI Meeting Assistant » ; le code du cours n'est pas repris ici. La transcription
mlx passe par le kit vocal [minuscropique-ai-kit](https://github.com/nioto22/minuscropique-voice-kit)
(MIT). Voix de la démo :
voir [`src/reunion/demo/CREDITS.md`](src/reunion/demo/CREDITS.md).

## Licence

MIT (voir [`LICENSE`](LICENSE)), sauf l'extrait audio de démonstration, sous CC BY 4.0 : voix
Piper `fr_FR-siwis-medium`, entraînée sur la SIWIS French Speech Synthesis Database (CC BY 4.0),
détails dans [`src/reunion/demo/CREDITS.md`](src/reunion/demo/CREDITS.md).

---

## English summary

**Meeting assistant, designed for association meetings with many speakers.** It turns a
recording into a transcript, corrects it with an LLM, and writes French minutes organised **by
subject, not by speaker**. Whisper does not say who speaks, and with many people around one
microphone speaker recognition is unreliable. So the minutes never attribute words or tasks to
anyone whose name was not spoken, attendees are typed by hand, and a "names to spell right" field
fixes the names Whisper mangles. The "association" template adds a header (present, excused, next
meeting), HTML and PDF export and a draft covering e-mail.

Everything runs locally by default: Whisper (mlx-whisper on Apple Silicon, through the
minuscropique-ai-kit voice kit, faster-whisper elsewhere) and Ollama. Claude (through the Claude Code CLI) and any OpenAI-compatible API are
optional, and the page says when the transcript leaves the computer. There is no automatic
fallback to an online service.

Install: Python 3.12+, ffmpeg, then `pip install -e '.[dev]'`, `pytest -q` (offline) and
`REUNION_LLM=aucun assistant-reunion --demo`, which transcribes a bundled fictional meeting read by
a synthetic voice. With an AI coding assistant, follow `docs/prompts/install.md`, then
`docs/prompts/configure.md`. faster-whisper has only been tried on a Mac CPU: **untested on Linux
and Windows**. Prompts and minutes are in French. MIT licence; the demo audio is CC BY 4.0 (Piper voice
fr_FR-siwis-medium, trained on the SIWIS French Speech Synthesis Database).
