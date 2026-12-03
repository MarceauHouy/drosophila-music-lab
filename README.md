# Drosophila Music Lab

Ce projet fait écouter des sons au **cerveau entier de la drosophile**, puis montre et décrit ce qui s'y passe.

- **Le cerveau :** le connectome FlyWire v783, soit 138 639 neurones et 15,1 millions de connexions.
- **Le modèle de neurones :** celui de Shiu et al. (Nature 2024).
- **L'oreille :** une oreille artificielle pleine bande (20 Hz–20 kHz). **Le cerveau est réel, l'oreille est inventée** : voir `docs/ASSESSMENT.md` §3.2b.

## Installation

Prérequis : un GPU NVIDIA (CUDA), [uv](https://docs.astral.sh/uv/), git et ffmpeg.

```bash
uv sync                                   # Python 3.12, PyTorch CUDA, Brian2…
mkdir -p data/raw && cd data/raw
git clone https://github.com/philshiu/Drosophila_brain_model.git shiu          # testé au commit 91bdd1e
git clone https://github.com/flyconnectome/flywire_annotations.git annotations  # testé au commit a83b277
cd ../..
```

La banque de sons (synthétiques + domaine public, Wikimedia Commons) se crée au premier `run.py bank:…`.

## Utilisation

```bash
uv run python run.py bank:synthetic                # sinusoïdes, bruits, clics, chant de cour de la mouche
uv run python run.py bank:music                    # 11 enregistrements du domaine public
uv run python run.py ~/Musique/MonAlbum/ --rank    # importer un dossier de FLAC et classer les pistes
uv run python run.py morceau.flac --trials 5       # 5 essais (graines aléatoires différentes)
uv run python run.py --serve                       # puis ouvrir http://localhost:8765/viewer/
```

Options utiles : `--seconds 20` (durée de l'extrait), `--start 0.5` (position de l'extrait dans le morceau), `--no-normalize` (garder le volume d'origine ; par défaut tout est ramené à -20 dBFS RMS pour que le volume ne biaise pas la comparaison), `--batch 8` (nombre de simulations lancées ensemble sur le GPU).

Chaque expérience est enregistrée dans `runs/<date>_<nom>/`, avec :
- `manifest.json` : empreintes SHA-256 des données et du son, paramètres, graines aléatoires, GPU, hypothèses ;
- un `report.md` par son : la lecture en français ;
- `ranking.md` : le classement par mesure ;
- les fichiers de la visionneuse.

## Validation

```bash
uv run python tests/test_engine_vs_brian.py    # moteur GPU = Brian2 spike pour spike (sous-réseau réel de 4 519 neurones)
uv run python tests/test_stage1_jo_abn1.py     # reproduit Shiu 2024 fig. 5 : JO-CE active aBN1, JO-F non
uv run python lab/ear.py                       # auto-test de l'oreille (sinusoïdes)
```

## Ce que la lecture dit et ne dit pas

Chaque phrase du rapport est calculée à partir d'un chiffre affiché à côté :
- l'activité déclenchée ;
- la propagation ;
- la corrélation avec le son ;
- la synchronisation sur la pulsation ;
- les bandes de fréquences suivies ;
- les neurones descendants activés ;
- les neurones dont le rôle est publié.

La lecture ne dit jamais « aime », « préfère » ou « ressent ».

Le modèle n'a pas d'activité spontanée : le silence donne zéro activité. C'est une propriété du modèle publié, pas une observation sur la mouche.

## Données, sources et licences

- **Connectome :** FlyWire FAFB v783, sous licence CC BY 4.0.
  - Dorkenwald et al. 2024, *Nature*, « Neuronal wiring diagram of an adult brain » ;
  - Schlegel et al. 2024, *Nature* (annotations) ;
  - Eckstein et al. 2024, *Cell* (neurotransmetteurs prédits).
- **Modèle et tables de connectivité :** Shiu et al. 2024, *Nature*, « A Drosophila computational brain model reveals sensorimotor processing », [philshiu/Drosophila_brain_model](https://github.com/philshiu/Drosophila_brain_model), licence MIT.
- **Musique de la banque :** enregistrements du domaine public ou sous CC0, issus de Wikimedia Commons. La licence de chaque fichier est notée dans `lab/stimuli.py` et dans `data/bank/bank.json`.

Aucune donnée tierce n'est redistribuée ici : tout est téléchargé depuis sa source.

Le code de ce dépôt est sous licence MIT (voir `LICENSE`). Les données et le modèle tiers gardent leurs propres licences (ci-dessus).
