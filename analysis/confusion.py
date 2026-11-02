"""Confusion-matrix analysis of every run's test predictions (`results.json`), CPU only.

    python -m analysis.confusion --runs ~/SAL_Project/runs     # -> analysis/results/phase2/confusion.json, figures

Phoneme: are errors phonetically structured? For every run, macro-F1 per manner / place / voicing
class, and for the errors (off-diagonal confusions):
  - the share that keeps the true phone's manner, place (consonant -> consonant) and voicing
    (consonant -> consonant);
  - the mean articulatory distance between true and predicted phone: the fraction of PanPhon's 24
    distinctive features that differ (Mortensen et al., 2016; diphthongs are the mean of their two
    vowels, affricates one tie-bar segment);
  - the same quantities expected by chance, with each true phone's errors spread over the other
    phones in proportion to how often the model predicts them; observed / chance > 1 means errors
    stay closer to the true phone than the model's own output distribution implies;
  - PFER-like: mean feature distance per token (0 for a correct token).
Emotion and intonation: row-normalised confusion (recall) per model family; for emotion, the
share of errors that keep the true class's valence (negative ANG DIS FEA SAD / positive HAP /
neutral NEU) and arousal (high ANG FEA HAP / low NEU SAD; DIS left out), against chance.
Speaker ID: the share of errors that pick a speaker of the true speaker's sex, against chance.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from common.data import task_meta
from common.phonetics import MANNER, MANNERS, PHONES, PLACE, PLACES, VOICELESS

ROOT = Path(__file__).resolve().parents[1]
CONDS = ["base", "mrec", "vicreg", "vicreg_mrec"]
RANKS = [8, 16, 32, 64, 128, 256]
IPA = {"AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ", "B": "b", "CH": "t͡ʃ", "D": "d",
       "DH": "ð", "EH": "ɛ", "ER": "ə˞", "EY": "eɪ", "F": "f", "G": "ɡ", "HH": "h", "IH": "ɪ", "IY": "i",
       "JH": "d͡ʒ", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ", "OW": "oʊ", "OY": "ɔɪ", "P": "p",
       "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ", "UH": "ʊ", "UW": "u", "V": "v", "W": "w", "Y": "j",
       "Z": "z", "ZH": "ʒ"}
VALENCE = {"ANG": "neg", "DIS": "neg", "FEA": "neg", "SAD": "neg", "HAP": "pos", "NEU": "neu"}
AROUSAL = {"ANG": "high", "FEA": "high", "HAP": "high", "NEU": "low", "SAD": "low"}


def feature_distance():
    import panphon
    ft = panphon.FeatureTable()
    vec = {}
    for p in PHONES:
        segs = ft.word_to_vector_list(IPA[p], numeric=True)
        assert segs, f"PanPhon has no segment for {p} ({IPA[p]})"
        vec[p] = np.mean(np.asarray(segs, float), axis=0)
    v = np.stack([vec[p] for p in PHONES])
    return np.abs(v[:, None, :] - v[None, :, :]).mean(-1) / 2  # fraction of features that differ


def runs_of(runs, task):
    """{(frontend, model, condition): results.json path} for head / lora_r<k> / full."""
    out = {}
    for fe, enc in (("fbank", "d1024_L4"), ("patch", "d1024_L4_patch")):
        dirs = [runs / task / enc] + ([runs / "pilot_frontends" / task / enc] if task == "phoneme" else [])
        for d in dirs:
            for f in sorted(d.glob("*/results.json")):
                name = f.parent.name
                if task != "phoneme" and not (name.endswith("_lr3e-4") and ("_pitch" in name) == (task != "speaker_id")):
                    continue
                if task == "phoneme" and "lr" in name.split("_s0")[-1]:
                    continue
                m = re.match(r"(lora_r\d+|full|head)_s0_?(.*)$", name)
                cond = re.sub(r"_?(pitch|lr3e-4)_?", "", m.group(2)) or "base"
                out[(fe, m.group(1), cond)] = f
    return out


def f1_per_class(cm):
    tp = np.diag(cm).astype(float)
    p = np.divide(tp, cm.sum(0), out=np.zeros_like(tp), where=cm.sum(0) > 0)
    r = np.divide(tp, cm.sum(1), out=np.zeros_like(tp), where=cm.sum(1) > 0)
    return np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=p + r > 0), r


def error_structure(cm, same):
    """Observed and chance share of errors with same[i, j] (a 0/1 or real matrix; mean over errors).
    Chance: each true class's errors spread over j != i in proportion to the predicted marginal."""
    e = cm.astype(float).copy()
    np.fill_diagonal(e, 0)
    valid = ~np.isnan(same)
    s = np.nan_to_num(same)
    q = cm.sum(0).astype(float)
    obs_n = (e * valid).sum()
    obs = (e * s * valid).sum() / max(obs_n, 1)
    exp_num, exp_den = 0.0, 0.0
    for i in range(len(cm)):
        w = q * valid[i]
        w[i] = 0
        if w.sum() == 0 or e[i].sum() == 0:
            continue
        w = w / w.sum()
        n_i = (e[i] * valid[i]).sum()
        exp_num += n_i * (w * s[i]).sum()
        exp_den += n_i
    chance = exp_num / max(exp_den, 1)
    return {"observed": round(float(obs), 4), "chance": round(float(chance), 4),
            "ratio": round(float(obs / chance), 3) if chance else None}


def phoneme(runs):
    dist = feature_distance()
    manner = np.array([MANNER[p] for p in PHONES])
    place = np.array([PLACE[p] or "" for p in PHONES])
    cons = manner != "vowel"
    voiced = np.array([p not in VOICELESS for p in PHONES])
    both_cons = np.where(cons[:, None] & cons[None, :], 1.0, np.nan)
    same = {"manner": (manner[:, None] == manner[None, :]).astype(float),
            "place": both_cons * (place[:, None] == place[None, :]),
            "voicing": both_cons * (voiced[:, None] == voiced[None, :]),
            "vowel_vs_consonant": (cons[:, None] == cons[None, :]).astype(float),
            "feature_distance": dist}
    out = {}
    for key, f in runs_of(runs, "phoneme").items():
        r = json.loads(f.read_text())["test"]
        cm = np.asarray(r["confusion"])
        f1, recall = f1_per_class(cm)
        groups = {"manner": {m: float(f1[manner == m].mean()) for m in MANNERS},
                  "place": {p: float(f1[place == p].mean()) for p in PLACES},
                  "voicing": {"voiced": float(f1[cons & voiced].mean()), "voiceless": float(f1[cons & ~voiced].mean())}}
        e = cm.copy()
        np.fill_diagonal(e, 0)
        top = np.dstack(np.unravel_index(np.argsort(-e, axis=None)[:15], e.shape))[0]
        out["/".join(key)] = {
            "accuracy": r["accuracy"], "macro_f1": r["macro_f1"], "group_f1": groups,
            "errors": {k: error_structure(cm, v) for k, v in same.items()},
            "pfer": round(float((cm * dist).sum() / cm.sum()), 4),
            "top_confusions": [[PHONES[i], PHONES[j], int(e[i, j]), round(float(e[i, j] / cm[i].sum()), 3)]
                               for i, j in top]}
    return out


def utterance_task(runs, task):
    meta = task_meta(task)
    classes = meta["classes"]
    out = {}
    for key, f in runs_of(runs, task).items():
        r = json.loads(f.read_text())["test"]
        cm = np.asarray(r["confusion"])
        f1, recall = f1_per_class(cm)
        rec = {"accuracy": r["accuracy"], "macro_f1": r["macro_f1"]}
        if task in ("emotion", "intonation"):
            rec["recall"] = {c: round(float(x), 4) for c, x in zip(classes, recall)}
            rec["row_normalised"] = (cm / np.maximum(cm.sum(1, keepdims=True), 1)).round(4).tolist()
        if task == "emotion":
            val = np.array([VALENCE[c] for c in classes])
            aro = np.array([AROUSAL.get(c, "") for c in classes])
            has = np.where((aro[:, None] != "") & (aro[None, :] != ""), 1.0, np.nan)
            rec["errors"] = {"valence": error_structure(cm, (val[:, None] == val[None, :]).astype(float)),
                             "arousal": error_structure(cm, has * (aro[:, None] == aro[None, :]))}
        if task == "speaker_id":
            sex = np.array(meta["sex"])
            rec["errors"] = {"same_sex": error_structure(cm, (sex[:, None] == sex[None, :]).astype(float))}
            rec["recall_quantiles"] = [round(float(x), 3) for x in np.quantile(recall, [0.1, 0.25, 0.5, 0.75, 0.9])]
        out["/".join(key)] = rec
    return out


def figures(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    runs = Path(res["runs"])
    order = sorted(range(len(PHONES)), key=lambda i: (MANNERS.index(MANNER[PHONES[i]]), PHONES[i]))
    paths = runs_of(runs, "phoneme")
    for fe in ("fbank", "patch"):
        fig, axes = plt.subplots(1, 4, figsize=(24, 6.4), constrained_layout=True)
        for ax, (model, title) in zip(axes, [("head", "head only"), ("lora_r8", "LoRA r8"),
                                              ("lora_r256", "LoRA r256"), ("full", "full rank")]):
            cm = np.asarray(json.loads(paths[(fe, model, "base")].read_text())["test"]["confusion"], float)
            cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            cm = cm[np.ix_(order, order)]
            im = ax.imshow(cm, cmap="magma_r", vmin=0, vmax=1)
            ax.set_xticks(range(39), [PHONES[i] for i in order], rotation=90, fontsize=6)
            ax.set_yticks(range(39), [PHONES[i] for i in order], fontsize=6)
            bounds = np.flatnonzero(np.diff([MANNERS.index(MANNER[PHONES[i]]) for i in order])) + 0.5
            for b in bounds:
                ax.axhline(b, color="#4a90d9", lw=0.6)
                ax.axvline(b, color="#4a90d9", lw=0.6)
            ax.set_title(f"{title} ({fe}): test recall, rows = true phone", fontsize=9)
            ax.set_xlabel("predicted")
        fig.colorbar(im, ax=axes, shrink=0.7)
        fig.savefig(out / f"phoneme_confusion_{fe}.png", dpi=130)
        plt.close(fig)
    for task in ("emotion", "intonation"):
        classes = task_meta(task)["classes"]
        paths = runs_of(runs, task)
        fig, axes = plt.subplots(2, 3, figsize=(13, 8.5), constrained_layout=True)
        for row, fe in enumerate(("fbank", "patch")):
            for ax, (model, title) in zip(axes[row], [("head", "head only"), ("lora_r256", "LoRA r256"),
                                                       ("full", "full rank")]):
                cm = np.asarray(json.loads(paths[(fe, model, "base")].read_text())["test"]["confusion"], float)
                cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
                ax.imshow(cm, cmap="magma_r", vmin=0, vmax=1)
                for i in range(len(classes)):
                    for j in range(len(classes)):
                        ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                                color="white" if cm[i, j] > 0.5 else "black")
                ax.set_xticks(range(len(classes)), classes)
                ax.set_yticks(range(len(classes)), classes)
                ax.set_title(f"{task}: {title} ({fe})", fontsize=9)
        fig.savefig(out / f"{task}_confusion.png", dpi=130)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", default=str(ROOT / "runs"))
    p.add_argument("--out", default=str(ROOT / "analysis" / "results" / "phase2"))
    args = p.parse_args()
    runs, out = Path(args.runs), Path(args.out)
    res = {"runs": str(runs), "phoneme": phoneme(runs),
           **{t: utterance_task(runs, t) for t in ("intonation", "emotion", "speaker_id")}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "confusion.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    figures(res, out / "figures")
    print(f"wrote {out / 'confusion.json'} and figures")


if __name__ == "__main__":
    main()
