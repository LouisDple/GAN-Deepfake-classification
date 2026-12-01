"""
03_sanity_check.py : vérifier que le cache d'embeddings est sain, avec un premier coup d'œil.

1. Contrôles techniques : alignement manifeste/embeddings, absence de NaN, de lignes nulles.
2. Mini-probing : pour chaque couche et chaque type (CLS / moyenne des patchs), on entraîne une
   régression logistique sur 'train' et on mesure AUC et EER sur 'val' et 'test' du MÊME dataset.

ATTENTION : ce sont des résultats INTRA-dataset. Un score très élevé ne prouve PAS que le modèle
détecte le reenactment : il peut exploiter un raccourci (voir la phase 0). C'est seulement un test
de bon fonctionnement du pipeline, et le point de départ de la phase 2.

Usage :  python 03_sanity_check.py --model clip
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common
import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="clip")
    ap.add_argument("--layers", default="4,6,8,10,12", help="mêmes couches que lors de l'extraction")
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",")]

    man = pd.read_csv(config.MANIFEST)
    feats = np.load(config.CACHE_DIR / f"{args.model}_feats.npy", mmap_mode="r")
    prog = json.loads((config.CACHE_DIR / f"{args.model}_progress.json").read_text())

    print("=== Contrôles techniques ===")
    print(f"manifeste : {len(man)} lignes | embeddings : {feats.shape} | traités : {prog['done']}")
    assert feats.shape[0] == len(man), "Le cache n'a pas la même taille que le manifeste"
    assert feats.shape[1] == len(layers), "Nombre de couches différent : précisez --layers"
    done = prog["done"]
    if done < len(man):
        print(f"[ATTENTION] extraction incomplète ({done}/{len(man)}) : seules les images traitées sont utilisées")
    X_all = np.asarray(feats[:done], dtype=np.float32)
    print(f"NaN/inf : {(~np.isfinite(X_all)).sum()}  |  images à zéro : {(np.abs(X_all).sum(axis=(1, 2, 3)) == 0).sum()}"
          f"  |  images en échec : {len(prog['failed'])}")
    bad = np.zeros(done, dtype=bool)
    bad[prog["failed"]] = True            # on exclut les images illisibles (embeddings d'une image noire)
    man = man.iloc[:done]

    print("\n=== Mini-probing intra-dataset (train -> val / test) ===")
    rows = []
    for ds in man.dataset.unique():
        m = (man.dataset == ds).values & ~bad
        for li, layer in enumerate(layers):
            for pi, pool in enumerate(("CLS", "patch_moy")):
                X = X_all[m, li, pi, :]
                y = man.label.values[m]
                sp = man.split.values[m]
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
                clf.fit(X[sp == "train"], y[sp == "train"])
                res = dict(dataset=ds, couche=layer, pooling=pool)
                for s in ("val", "test"):
                    sc = clf.decision_function(X[sp == s])
                    res[f"AUC_{s}"] = roc_auc_score(y[sp == s], sc)
                    res[f"EER_{s}_%"] = 100 * common.compute_eer(y[sp == s], sc)
                rows.append(res)
    R = pd.DataFrame(rows).round(3)
    R.to_csv(config.RESULTS_DIR / f"sanity_{args.model}.csv", index=False)
    print(R.to_string(index=False))
    print(f"\nEcrit : {config.RESULTS_DIR / f'sanity_{args.model}.csv'}")


if __name__ == "__main__":
    main()
