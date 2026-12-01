"""
config.py : le SEUL fichier à modifier pour adapter le projet à votre machine.

Organisation attendue des dossiers (adaptez les noms plus bas si les vôtres diffèrent) :

    D:\\data\\HQReenact\\bona_fide\\...png      (vrais visages, version 224)
    D:\\data\\HQReenact\\DaGAN\\...png          (faux, une sous-dossier par attaque)
    D:\\data\\HQReenact\\HyperReenact\\...
    ... etc.

Les images peuvent être dans des sous-dossiers : la recherche est récursive.
"""
import os
from pathlib import Path

# --------------------------------------------------------------------------
# 1) Chemins
# --------------------------------------------------------------------------
PROJECT = Path(__file__).resolve().parent

# Dossier racine de vos données. Modifiez la valeur par défaut ci-dessous,
# ou définissez la variable d'environnement HQ_DATA_ROOT.
DATA_ROOT = Path(os.environ.get("HQ_DATA_ROOT", r"D:\data"))

CACHE_DIR = PROJECT / "cache"          # embeddings (.npy)
RESULTS_DIR = PROJECT / "results"      # tableaux CSV et figures
MANIFEST = PROJECT / "subset_manifest.csv"   # liste des images retenues + split
CACHE_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# --------------------------------------------------------------------------
# 2) Paramètres généraux
# --------------------------------------------------------------------------
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
SEED = 42
IMG_SIZE = 224                         # taille d'entrée des modèles (CLIP/DINOv2)

# Proportions train / val / test, appliquées PAR SUJET (voir common.split_of)
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)

# --------------------------------------------------------------------------
# 3) Description des datasets
# --------------------------------------------------------------------------
# Chaque "source" = (label, nom, dossier)
#   label : 0 = vrai (bona fide), 1 = faux
#   nom   : nom de l'attaque ("real" pour les vrais)
# n_fake_per_source : nombre d'images faux prises PAR attaque dans le sous-échantillon.
#   Le nombre de vrais est ensuite choisi pour que le jeu soit équilibré (50/50).
# group_regex : expression régulière (groupe 1) qui extrait l'identifiant du SUJET
#   depuis le nom de fichier. None => on utilise le nom de fichier sans extension.
#   Ce paramètre est important : voir le rapport d'audit (recouvrement des sujets).

DATASETS = {
    "HQReenact": {
        "enabled": True,
        "group_regex": None,
        "n_fake_per_source": 500,      # 6 attaques x 500 = 3000 faux  +  3000 vrais
        "sources": [
            (0, "real",        DATA_ROOT / "HQReenact" / "bona_fide"),
            (1, "DaGAN",       DATA_ROOT / "HQReenact" / "DaGAN"),
            (1, "HyperReenact", DATA_ROOT / "HQReenact" / "HyperReenact"),
            (1, "LIA",         DATA_ROOT / "HQReenact" / "LIA"),
            (1, "MCNet",       DATA_ROOT / "HQReenact" / "MCNet"),
            (1, "MRFA",        DATA_ROOT / "HQReenact" / "MRFA"),
            (1, "TPSMM",       DATA_ROOT / "HQReenact" / "TPSMM"),
        ],
    },
    # Datasets externes (cross-dataset). Mettez enabled=True quand vos dossiers sont prêts.
    "DF40": {
        "enabled": False,
        "group_regex": None,
        "n_fake_per_source": 1000,
        "sources": [
            (0, "real",     DATA_ROOT / "DF40" / "real"),
            (1, "fake_all", DATA_ROOT / "DF40" / "fake"),
        ],
    },
    "DFF": {
        "enabled": False,
        "group_regex": None,
        "n_fake_per_source": 500,
        "sources": [
            (0, "real",     DATA_ROOT / "DFF" / "real"),
            (1, "fake_all", DATA_ROOT / "DFF" / "fake"),
        ],
    },
}
