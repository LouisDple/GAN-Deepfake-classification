"""
common.py : fonctions partagées par tous les scripts.

Idées clés
----------
1. Catalogue : on parcourt les dossiers et on construit un tableau (pandas) avec une
   ligne par image : chemin, dataset, label (0 vrai / 1 faux), attaque, groupe (sujet).
2. Split par SUJET : une image est affectée à train/val/test d'après un hash de son
   identifiant de sujet. Deux images du même sujet (ex. la même cible attaquée par
   6 méthodes différentes) tombent donc TOUJOURS dans le même split. Sans cela, le
   modèle verrait au train le visage qu'il retrouve au test : fuite de données.
3. Échantillonnage équilibré : autant de vrais que de faux.
"""
import hashlib
import re

import numpy as np
import pandas as pd

import config


# ----------------------------------------------------------------------------
# Catalogue
# ----------------------------------------------------------------------------
def list_images(folder):
    """Liste récursive des images d'un dossier (None si le dossier n'existe pas)."""
    folder = config.Path(folder) if not hasattr(folder, "rglob") else folder
    if not folder.exists():
        return None
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in config.IMG_EXT)


def group_of(path, regex=None):
    """Identifiant de sujet d'une image : nom de fichier sans extension, ou groupe 1 d'une regex."""
    stem = path.stem if hasattr(path, "stem") else config.Path(path).stem
    if regex:
        m = re.search(regex, stem)
        if m:
            return m.group(1)
    return stem


def split_of(group, fractions=config.SPLIT_FRACTIONS, salt=config.SEED):
    """
    Affectation déterministe d'un sujet à 'train', 'val' ou 'test'.
    On hache l'identifiant (md5) pour obtenir un nombre pseudo-aléatoire u dans [0,1].
    Même identifiant => même u => même split, quelle que soit l'attaque ou la machine.
    """
    h = hashlib.md5(f"{salt}:{group}".encode()).hexdigest()
    u = int(h[:8], 16) / 0xFFFFFFFF
    if u < fractions[0]:
        return "train"
    if u < fractions[0] + fractions[1]:
        return "val"
    return "test"


def build_catalog(only=None, verbose=True):
    """
    Parcourt tous les datasets activés de config.DATASETS.
    Retourne un DataFrame : path, dataset, label, attack, group, split.
    Les dossiers introuvables sont signalés puis ignorés.
    """
    rows = []
    for ds_name, ds in config.DATASETS.items():
        if not ds["enabled"] or (only and ds_name not in only):
            continue
        for label, attack, folder in ds["sources"]:
            files = list_images(folder)
            if files is None:
                print(f"[ATTENTION] dossier introuvable, ignoré : {folder}")
                continue
            if verbose:
                print(f"  {ds_name:10s} {attack:14s} label={label}  {len(files):6d} images  <- {folder}")
            for p in files:
                g = group_of(p, ds["group_regex"])
                rows.append((str(p), ds_name, label, attack, f"{ds_name}:{g}", split_of(f"{ds_name}:{g}")))
    return pd.DataFrame(rows, columns=["path", "dataset", "label", "attack", "group", "split"])


# ----------------------------------------------------------------------------
# Échantillonnage équilibré
# ----------------------------------------------------------------------------
def sample_dataset(df, n_fake_per_source, seed, stratify_split=False):
    """
    Sous-échantillon d'UN dataset :
      - n_fake_per_source images faux par attaque,
      - autant de vrais au total que de faux au total (jeu équilibré).
    Si stratify_split=True, on tire séparément dans train/val/test selon SPLIT_FRACTIONS,
    pour que les proportions soient respectées pour chaque attaque.
    """
    rng = np.random.RandomState(seed)
    fake_src = sorted(df[df.label == 1].attack.unique())
    real_src = sorted(df[df.label == 0].attack.unique())
    n_fake_total = n_fake_per_source * len(fake_src)

    targets = {s: n_fake_per_source for s in fake_src}
    for s in real_src:
        targets[s] = n_fake_total // max(len(real_src), 1)

    parts = []
    for src, n in targets.items():
        d = df[df.attack == src]
        if stratify_split:
            for sp, frac in zip(("train", "val", "test"), config.SPLIT_FRACTIONS):
                dd = d[d.split == sp]
                k = min(len(dd), int(round(n * frac)))
                parts.append(dd.sample(k, random_state=rng))
        else:
            parts.append(d.sample(min(n, len(d)), random_state=rng))
    return pd.concat(parts) if parts else df.iloc[0:0]


# ----------------------------------------------------------------------------
# Métrique : EER (Equal Error Rate)
# ----------------------------------------------------------------------------
def compute_eer(y_true, scores):
    """
    EER = point où le taux de faux positifs (vrai classé faux) = taux de faux négatifs.
    C'est le 'D-EER' de l'article. scores élevés = 'faux'.
    """
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y_true, scores)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2)
