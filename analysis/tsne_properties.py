"""Articulatory properties in the Study B phoneme representations (the user, 2026-12-02: RQ2 from Study B only,
claims limited to properties, class-level results as an extra). CPU only.

Inputs: the t-SNE extracts of analysis.protocol_tsne (CTC head input averaged per phone segment; 30 training and 30
test segments per phone; every encoder, capacity and seed). With the paper's 10-nearest-neighbour classifier (cosine,
majority vote of training items) each test segment's
  - phone (39), manner (7 classes, all phones), place (consonants) and voicing (consonants) are predicted;
  - chance is the same classifier with the training labels shuffled (mean of 20 shuffles), so it reflects the label
    shares and the vote, not only the majority class.
Class level (extra, not part of the property claim): phone 10-NN accuracy per manner class.
Mean and s.d. over seeds per encoder and capacity.

    python -m analysis.tsne_properties [--tsne ~/SAL_Project/runs/ANALYSIS/tsne/phoneme_ctc]
                                       [--out ~/SAL_Project/runs/ANALYSIS]
"""
import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np

from common.phonetics import MANNER, MANNERS, PLACE, VOICELESS

ENCS = {"d1024_L4": "Conformer, log-mel", "d1024_L4_patch": "Conformer, patch", "hubert_base": "HuBERT",
        "tera_large_s2": "TERA-20ms", "vit_base_s2": "ViT"}
CAPS = ["head", "lora_r8", "lora_r16", "lora_r32", "lora_r64", "lora_r128", "lora_r256", "full"]


def knn_pred(tr, ytr, te, k=10):
    a = tr / np.maximum(np.linalg.norm(tr, axis=1, keepdims=True), 1e-9)
    b = te / np.maximum(np.linalg.norm(te, axis=1, keepdims=True), 1e-9)
    nn = np.argsort(-(b @ a.T), axis=1)[:, :k]
    return np.array([np.bincount(v, minlength=ytr.max() + 1).argmax() for v in ytr[nn]])


def acc_and_chance(tr, ytr, te, yte, rng, shuffles=20):
    acc = float((knn_pred(tr, ytr, te) == yte).mean())
    ch = [float((knn_pred(tr, rng.permutation(ytr), te) == yte).mean()) for _ in range(shuffles)]
    return acc, float(np.mean(ch))


def encode(labels):
    names = sorted(set(labels))
    idx = {n: i for i, n in enumerate(names)}
    return np.array([idx[x] for x in labels])


def measures(z, rng):
    classes = [str(c) for c in z["classes"]]
    tr, te, ytr, yte = z["train_x"], z["test_x"], z["train_y"], z["test_y"]
    ph_tr, ph_te = [classes[i] for i in ytr], [classes[i] for i in yte]
    out = {}
    pred = knn_pred(tr, ytr, te)
    out["phone"] = (float((pred == yte).mean()), None)
    both = ph_tr + ph_te
    man = encode([MANNER[p] for p in both])
    out["manner"] = acc_and_chance(tr, man[:len(ph_tr)], te, man[len(ph_tr):], rng)
    ctr = np.array([MANNER[p] != "vowel" for p in ph_tr])
    cte = np.array([MANNER[p] != "vowel" for p in ph_te])
    cons_tr, cons_te = [p for p in ph_tr if MANNER[p] != "vowel"], [p for p in ph_te if MANNER[p] != "vowel"]
    pl = encode([PLACE[p] or "" for p in cons_tr + cons_te])
    out["place"] = acc_and_chance(tr[ctr], pl[:len(cons_tr)], te[cte], pl[len(cons_tr):], rng)
    vo = encode(["voiceless" if p in VOICELESS else "voiced" for p in cons_tr + cons_te])
    out["voicing"] = acc_and_chance(tr[ctr], vo[:len(cons_tr)], te[cte], vo[len(cons_tr):], rng)
    # class level: phone accuracy per manner class
    correct = pred == yte
    out["phone_by_manner"] = {m: float(correct[np.array([MANNER[p] == m for p in ph_te])].mean()) for m in MANNERS}
    return out


def ms(v):
    v = [x for x in v if x is not None]
    return {"mean": float(np.mean(v)), "sd": float(st.stdev(v)) if len(v) > 1 else 0.0, "n": len(v)} if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsne", default=str(Path.home() / "SAL_Project/runs/ANALYSIS/tsne/phoneme_ctc"))
    ap.add_argument("--out", default=str(Path.home() / "SAL_Project/runs/ANALYSIS"))
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    per = defaultdict(list)
    for f in sorted(Path(a.tsne).glob("*.npz")):
        enc, run = f.stem.split("__")
        cap = run.split("_s")[0]
        if enc in ENCS and cap in CAPS:
            per[(enc, cap)].append(measures(np.load(f), rng))
    res = {}
    for (enc, cap), rows in per.items():
        r = {k: {"acc": ms([x[k][0] for x in rows]), "chance": ms([x[k][1] for x in rows])}
             for k in ("phone", "manner", "place", "voicing")}
        r["phone_by_manner"] = {m: ms([x["phone_by_manner"][m] for x in rows]) for m in MANNERS}
        res[f"{enc}|{cap}"] = r
    out = Path(a.out)
    (out / "TSNE_PROPERTIES.json").write_text(json.dumps(res, indent=1))
    f2 = lambda c: "-" if c is None else f"{c['mean']:.2f}".replace("0.", ".", 1) + (f" ({c['n']})" if c["n"] < 3 else "")
    md = ["# Articulatory properties in the Study B phoneme representations", "",
          "10-NN accuracy (cosine, the paper's kNN) of each test segment's manner (all phones), place and voicing "
          "(consonants), mean over seeds; chance: the same classifier with shuffled training labels. "
          "analysis/tsne_properties.py.", ""]
    for enc, name in ENCS.items():
        md += [f"## {name}", "", "| capacity | phone | manner (chance) | place (chance) | voicing (chance) |",
               "|---|---|---|---|---|"]
        for cap in CAPS:
            r = res.get(f"{enc}|{cap}")
            if r:
                md.append(f"| {cap} | {f2(r['phone']['acc'])} | " + " | ".join(
                    f"{f2(r[k]['acc'])} ({f2(r[k]['chance'])})" for k in ("manner", "place", "voicing")) + " |")
        md += ["", "Phone 10-NN accuracy per manner class (class level):", "",
               "| capacity | " + " | ".join(MANNERS) + " |", "|---" * (len(MANNERS) + 1) + "|"]
        for cap in CAPS:
            r = res.get(f"{enc}|{cap}")
            if r:
                md.append(f"| {cap} | " + " | ".join(f2(r["phone_by_manner"][m]) for m in MANNERS) + " |")
        md.append("")
    (out / "TSNE_PROPERTIES.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
