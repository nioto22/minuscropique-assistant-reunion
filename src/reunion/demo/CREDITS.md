# Extrait de démonstration

`reunion-fictive.ogg` est une réunion **fictive** (texte : `script.txt`), lue par une voix de
synthèse [Piper](https://github.com/OHF-Voice/piper1-gpl) 1.8 ; aucune personne réelle n'y parle.
Les cinq personnages sont une seule voix, dont la hauteur (avec ffmpeg) et le débit varient.
`scripts/demo_audio.py` refabrique l'extrait.

Voix `fr_FR-siwis-medium`, téléchargée depuis
[rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices), entraînée sur la
[SIWIS French Speech Synthesis Database](https://datashare.is.ed.ac.uk/handle/10283/2353)
(licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

L'extrait audio est diffusé sous **CC BY 4.0**, avec cette attribution ; le reste du dépôt est sous
licence MIT.
