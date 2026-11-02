"""Why does speaker ID reach ~.8 on held-out chapters, and why do some speakers fail completely?

    python -m analysis.speaker_deep stats                 # CPU: sessions, covariates, consistency
    python -m analysis.speaker_deep probe --device cuda   # GPU: embeddings, prototypes, spectrum swaps
    python -m analysis.speaker_deep figures               # plots from the two JSON files

Test = 20 utterances from one held-out chapter (recording session) per speaker; dev = 5 more from that
chapter; train = the speaker's other chapters. A chapter's acoustics are summarised by its long-term
average spectrum (LTAS: mean normalised log-mel over all its frames), its frame-energy floor (10th
percentile) and median, its median F0 (Praat) and its speaking rate (MFA phones per second of speech).

stats (all 58 speaker-ID runs, from their saved test confusions):
  - consistency: per-speaker recall across runs; speakers failing in every run; where a failing
    speaker's utterances go (one wrong speaker or many, same sex, same book);
  - covariates per speaker: training chapters and minutes, whether the test chapter's book is among the
    training chapters' books, and the session shift between the test chapter and the training chapters
    (LTAS distance, level, spectral tilt, energy floor, F0 in semitones, speaking rate);
  - which covariates separate failing speakers (Mann-Whitney AUC) and track mean recall (Spearman);
  - an LTAS-only classifier: each test utterance goes to the speaker whose training LTAS is nearest.

probe (head only, LoRA r8, LoRA r256, full rank; fbank and patch):
  - embeddings (the cosine head's input) of 20 training utterances per speaker, the 5 dev and the 20 test
    utterances; test classified by (a) the trained class weights, (b) the nearest training-session
    centroid, (c) the nearest centroid of the 5 dev utterances, i.e. 5 enrolment utterances from the
    new session itself;
  - spectrum swaps on the test utterances: own LTAS removed (per-utterance mean normalisation);
    the held-out chapter's LTAS replaced by the speaker's own training LTAS (an oracle channel match);
    replaced by a random same-sex speaker's training LTAS (does the long-term spectrum carry identity?);
  - for every misclassified test utterance, whether the wrong speaker is the LTAS-nearest one.
"""
import argparse
import io
import json
import re
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
TASK = "speaker_id"
SOURCE = "librispeech/train-clean-100"
PROBE_MODELS = ["head", "lora_r8", "lora_r256", "full"]
N_TRAIN_PER_SPEAKER = 20


def data_root():
    from common.data import ROOT as DATA_ROOT
    return DATA_ROOT


def chapter_books():
    """chapter id -> book id, from LibriSpeech's CHAPTERS.TXT (raw-metadata.tar.gz)."""
    path = data_root() / "data" / "raw" / "librispeech_meta" / "raw-metadata.tar.gz"
    with tarfile.open(path, "r:gz") as tf:
        member = next(m for m in tf if m.name.endswith("CHAPTERS.TXT"))
        text = tf.extractfile(member).read().decode("utf-8", "replace")
    books = {}
    for line in text.splitlines():
        if line.startswith(";") or "|" not in line:
            continue
        f = [x.strip() for x in line.split("|")]
        books[f[0]] = f[5]
    return books


def chapter_acoustics(index, utts, store, mfa):
    """Per chapter: LTAS (80), frame-energy p10 / p50, median F0 (Hz), phones per second of speech."""
    from common.data import global_norm
    mean, std = global_norm()
    acc = defaultdict(lambda: {"sum": np.zeros(80), "n": 0, "energy": [], "f0": [], "phones": 0, "speech": 0})
    for u in utts:
        fb, p = store.span(u, 0, int(store.n_frames[u]))
        x = (fb.astype(np.float32) - mean) / std
        c = acc[str(index.chapter[u])]
        c["sum"] += x.sum(0)
        c["n"] += len(x)
        c["energy"].append(x.mean(1)[::4])
        f0 = p[:, 0].astype(float)
        c["f0"].append(f0[f0 > 0][::4])
        segs = mfa.get(int(u), [])
        c["phones"] += len(segs)
        c["speech"] += sum(e - s for s, e in segs)
    out = {}
    for ch, c in acc.items():
        e = np.concatenate(c["energy"]) if c["energy"] else np.zeros(1)
        f0 = np.concatenate(c["f0"]) if c["f0"] else np.zeros(1)
        out[ch] = {"ltas": c["sum"] / max(c["n"], 1), "frames": c["n"], "e10": float(np.quantile(e, 0.1)),
                   "e50": float(np.quantile(e, 0.5)), "f0": float(np.median(f0)) if f0.size else np.nan,
                   "rate": c["phones"] / max(c["speech"] / 100.0, 1e-6)}
    return out


def weighted(chs, ac, key):
    w = np.array([ac[c]["frames"] for c in chs], float)
    v = np.array([ac[c][key] for c in chs], float)
    return (v * w[:, None]).sum(0) / w.sum() if v.ndim == 2 else float((v * w).sum() / w.sum())


def auc(score, positive):
    """Mann-Whitney AUC: probability that a positive scores higher than a negative."""
    s, y = np.asarray(score, float), np.asarray(positive, bool)
    pos, neg = s[y], s[~y]
    if not len(pos) or not len(neg):
        return None
    greater = (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()
    return float(greater)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def stats(args):
    from common.data import FeatureStore, load_table, task_meta
    meta = task_meta(TASK)
    classes, sex = meta["classes"], np.array(meta["sex"])
    test_ch = meta["test_chapter"]
    index = pq.read_table(data_root() / "data" / "features" / SOURCE / "index.parquet",
                          columns=["speaker", "chapter"]).to_pandas()
    index["speaker"], index["chapter"] = index.speaker.astype(str), index.chapter.astype(str)
    store = FeatureStore(SOURCE)
    ph = load_table("phoneme", "train")
    mfa = defaultdict(list)
    for u, s, e in zip(ph["utt"], ph["start"], ph["end"]):
        mfa[int(u)].append((int(s), int(e)))
    utts = np.flatnonzero(index.speaker.isin(classes).to_numpy())
    ac = chapter_acoustics(index, utts, store, mfa)
    books = chapter_books()
    tables = {s: load_table(TASK, s) for s in ("train", "dev", "test")}

    # per-run per-speaker recall and confusion targets, from the saved test confusions
    runs, R, targets = [], [], []
    for f in sorted(Path(args.runs, TASK).glob("d1024_L4*/*_lr3e-4/results.json")):
        cm = np.array(json.loads(f.read_text())["test"]["confusion"])
        runs.append(f"{'patch' if f.parent.parent.name.endswith('patch') else 'fbank'}/{f.parent.name}")
        R.append(np.diag(cm) / cm.sum(1))
        off = cm.copy()
        np.fill_diagonal(off, 0)
        targets.append(off.argmax(1))
    R, targets = np.array(R), np.array(targets)
    mean_rec = R.mean(0)
    failing = (R == 0).mean(0) >= 0.5

    per = []
    for k, s in enumerate(classes):
        chs = sorted(index.chapter[index.speaker == s].unique())
        tch = str(test_ch[s])
        trs = [c for c in chs if c != tch]
        tr_ltas = weighted(trs, ac, "ltas")
        d = ac[tch]["ltas"] - tr_ltas
        x = np.arange(80)
        per.append({
            "speaker": s, "sex": sex[k], "mean_recall": float(mean_rec[k]), "failing": bool(failing[k]),
            "runs_failing": int((R[:, k] == 0).sum()),
            "n_train_chapters": len(trs), "train_minutes": round(sum(ac[c]["frames"] for c in trs) / 6000, 1),
            "test_book_in_train_books": books.get(tch) in {books.get(c) for c in trs},
            "ltas_shift": float(np.sqrt((d ** 2).mean())),
            "level_shift": float(d.mean()),
            "tilt_shift": float(np.polyfit(x, d, 1)[0] * 80),
            "floor_shift": float(ac[tch]["e10"] - weighted(trs, ac, "e10")),
            "f0_shift_semitones": float(12 * np.log2(ac[tch]["f0"] / weighted(trs, ac, "f0"))),
            "rate_ratio": float(ac[tch]["rate"] / weighted(trs, ac, "rate")),
        })
    for r in per:
        r["abs_f0_shift"] = abs(r["f0_shift_semitones"])
        r["abs_level_shift"] = abs(r["level_shift"])
        r["abs_tilt_shift"] = abs(r["tilt_shift"])
        r["abs_floor_shift"] = abs(r["floor_shift"])
        r["abs_log_rate"] = abs(float(np.log(r["rate_ratio"])))

    # what separates failing speakers
    covs = ["ltas_shift", "abs_level_shift", "abs_tilt_shift", "abs_floor_shift", "abs_f0_shift", "abs_log_rate",
            "n_train_chapters", "train_minutes"]
    fail = np.array([r["failing"] for r in per])
    mrec = np.array([r["mean_recall"] for r in per])
    separation = {c: {"auc_failing_higher": auc([r[c] for r in per], fail),
                      "spearman_with_mean_recall": spearman([r[c] for r in per], mrec),
                      "median_failing": float(np.median([r[c] for r in per if r["failing"]])),
                      "median_others": float(np.median([r[c] for r in per if not r["failing"]]))} for c in covs}
    book = np.array([r["test_book_in_train_books"] for r in per])
    separation["test_book_in_train_books"] = {"share_failing": float(book[fail].mean()),
                                              "share_others": float(book[~fail].mean())}

    # where failing speakers' utterances go, per run
    tgt = []
    for k in np.flatnonzero(fail):
        tk = targets[:, k]
        common = np.bincount(tk, minlength=len(classes))
        top = int(common.argmax())
        tgt.append({"speaker": classes[k], "most_common_wrong_speaker": classes[top],
                    "share_of_runs_with_that_target": float(common[top] / len(tk)),
                    "same_sex": bool(sex[k] == sex[top]),
                    "target_reads_test_book": books.get(str(test_ch[classes[k]])) in
                    {books.get(c) for c in index.chapter[index.speaker == classes[top]].unique()}})

    # LTAS-only classifier on the test utterances
    from common.data import global_norm
    mean, std = global_norm()
    tr_ltas = np.stack([weighted([c for c in sorted(index.chapter[index.speaker == s].unique())
                                  if c != str(test_ch[s])], ac, "ltas") for s in classes])
    pred_ltas, y = [], []
    for u, lab in zip(tables["test"]["utt"], tables["test"]["label"]):
        fb, _ = store.span(u, 0, int(store.n_frames[u]))
        lt = ((fb.astype(np.float32) - mean) / std).mean(0)
        pred_ltas.append(int(np.argmin(((tr_ltas - lt) ** 2).sum(1))))
        y.append(int(lab))
    pred_ltas, y = np.array(pred_ltas), np.array(y)
    ltas_rec = np.array([(pred_ltas[y == k] == k).mean() for k in range(len(classes))])

    res = {"runs": runs, "consistency": {
               "median_corr_between_runs": float(np.median(np.corrcoef(R)[np.triu_indices(len(R), 1)])),
               "failing_in_every_run": int((R == 0).all(0).sum()), "failing_in_half": int(fail.sum()),
               "failing_in_any_run": int((R == 0).any(0).sum()), "perfect_in_every_run": int((R == 1).all(0).sum()),
               "mean_recall_hist": dict(zip(["<.05", ".05-.25", ".25-.5", ".5-.75", ".75-.95", ">=.95"],
                                            np.histogram(mrec, bins=[0, .05, .25, .5, .75, .95, 1.01])[0].tolist()))},
           "per_speaker": per, "separation": separation, "failing_targets": tgt,
           "ltas_classifier": {"accuracy": float((pred_ltas == y).mean()),
                               "spearman_recall_with_model_mean_recall": spearman(ltas_rec, mrec),
                               "accuracy_on_failing_speakers": float(np.mean([ltas_rec[k] for k in np.flatnonzero(fail)]))},
           "ltas_classifier_pred": pred_ltas.tolist(), "train_ltas": tr_ltas.round(4).tolist()}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("consistency", "separation", "ltas_classifier")}, indent=1))
    print(f"wrote {out}")


def probe(args):
    import torch
    from analysis.attribution import batches, load_model, make_batch, run_dir
    from common.data import SpanDataset, global_norm, task_meta
    from common.metrics import report
    from common.model import mean_std
    st = json.loads(Path(args.out).read_text())
    meta = task_meta(TASK)
    classes, sex = meta["classes"], np.array(meta["sex"])
    tr_ltas = np.array(st["train_ltas"], np.float32)
    ltas_pred_all = np.array(st["ltas_classifier_pred"])
    rng = np.random.default_rng(0)
    sets = {s: SpanDataset(TASK, s) for s in ("train", "dev", "test")}
    lab = {s: np.asarray(d.labels) for s, d in sets.items()}
    def crop(x):  # optional central crop, the same for every condition
        n = int(args.crop_seconds * 100) if args.crop_seconds else None
        return x if not n or len(x) <= n else x[(len(x) - n) // 2:(len(x) - n) // 2 + n]

    pick = []
    for k in range(len(classes)):  # training utterances per speaker (fixed seed)
        idx = np.flatnonzero(lab["train"] == k)
        pick += sorted(rng.choice(idx, min(args.train_per_speaker, len(idx)), replace=False).tolist())
    test_idx = [i for k in range(len(classes)) for i in np.flatnonzero(lab["test"] == k)[:args.test_per_speaker]]
    items = {"train": [(crop(sets["train"][i][0]), None, int(lab["train"][i]), None) for i in pick],
             "dev": [(crop(sets["dev"][i][0]), None, int(lab["dev"][i]), None) for i in range(len(sets["dev"]))],
             "test": [(crop(sets["test"][i][0]), None, int(lab["test"][i]), None) for i in test_idx]}
    y_tr, y_dev, y_te = (np.array([it[2] for it in items[s]]) for s in ("train", "dev", "test"))
    ltas_pred = ltas_pred_all[test_idx]
    test_ltas = np.stack([it[0].mean(0) for it in items["test"]])
    same_sex_other = []
    for k in y_te:  # a random same-sex other speaker per test utterance (fixed seed)
        cand = np.flatnonzero((sex == sex[k]) & (np.arange(len(classes)) != k))
        same_sex_other.append(int(rng.choice(cand)))
    same_sex_other = np.array(same_sex_other)
    all_swaps = {"as_is": None,
             "own_ltas_removed": lambda x, i, c: x - x.mean(0, keepdim=True),
             "oracle_own_training_ltas": lambda x, i, c: x - x.mean(0, keepdim=True) + torch.from_numpy(tr_ltas[y_te[i]]),
             "other_speaker_ltas": lambda x, i, c: x - x.mean(0, keepdim=True) + torch.from_numpy(tr_ltas[same_sex_other[i]])}
    swaps = {k: all_swaps[k] for k in args.variants.split(",")}

    def embed(model, its, transform=None):
        embs = np.zeros((len(its), model.decoder.out.weight.shape[1]), np.float32)
        logits = np.zeros((len(its), len(classes)), np.float32)
        with torch.no_grad():
            for pairs in batches(its, 1, args.max_frames):
                b = make_batch(its, pairs, args.device, transform)
                h, lengths = model.encoder(b["feats"], b["lengths"])
                e = model.decoder.net(mean_std(h, lengths))
                ix = [i for i, _ in pairs]
                embs[ix] = e.float().cpu().numpy()
                logits[ix] = model.decoder.out(e).float().cpu().numpy()
        return embs, logits

    def unit(v):
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)

    def centroid_pred(e, ref, yref):
        cent = unit(np.stack([e_.mean(0) for e_ in (ref[yref == k] for k in range(len(classes)))]))
        return (unit(e) @ cent.T).argmax(1)

    out = {}
    for fe in args.frontend.split(","):
        for m in args.models.split(","):
            model, _ = load_model(run_dir(Path(args.runs), TASK, fe, m), args.device)
            e_tr, _ = embed(model, items["train"])
            e_dev, _ = embed(model, items["dev"])
            rec = {}
            for name, fn in swaps.items():
                e_te, lg = embed(model, items["test"], fn)
                pred = lg.argmax(1)
                r = report(pred, y_te, classes)
                rec[name] = {"accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
                             "per_speaker_recall": [float((pred[y_te == k] == k).mean()) for k in range(len(classes))]}
                if name == "other_speaker_ltas":
                    rec[name]["predicted_as_ltas_donor"] = float((pred == same_sex_other).mean())
                if name == "as_is":
                    wrong = pred != y_te
                    rec["prototypes"] = {
                        "class_weights": float((pred == y_te).mean()),
                        "training_session_centroids": float((centroid_pred(e_te, e_tr, y_tr) == y_te).mean()),
                        "new_session_centroids_5_dev_utts": float((centroid_pred(e_te, e_dev, y_dev) == y_te).mean())}
                    w = unit(model.decoder.out.weight.detach().float().cpu().numpy())
                    cos = unit(e_te) @ w.T
                    own = cos[np.arange(len(y_te)), y_te]
                    cos_o = cos.copy()
                    cos_o[np.arange(len(y_te)), y_te] = -9
                    rec["margins"] = {"own_class_cosine_median": float(np.median(own)),
                                      "margin_median": float(np.median(own - cos_o.max(1)))}
                    tr_c = unit(np.stack([e_tr[y_tr == k].mean(0) for k in range(len(classes))]))
                    te_c = unit(np.stack([e_te[y_te == k].mean(0) for k in range(len(classes))]))
                    rec["session_shift"] = {
                        "cos_test_centroid_to_own_training_centroid": [float(v) for v in (te_c * tr_c).sum(1)],
                        "test_cohesion": [float(np.mean(unit(e_te[y_te == k]) @ te_c[k])) for k in range(len(classes))]}
                    rec["errors_to_ltas_nearest_speaker"] = float((pred[wrong] == ltas_pred[wrong]).mean()) if wrong.any() else None
                    rec["chance_errors_to_ltas_nearest"] = 1 / (len(classes) - 1)
            out[f"{fe}/{m}"] = rec
            p = rec["prototypes"]
            print(f"{fe} {m}: weights {p['class_weights']:.3f}  training centroids {p['training_session_centroids']:.3f}  "
                  f"new-session centroids {p['new_session_centroids_5_dev_utts']:.3f} | "
                  + "  ".join(f"{k} {rec[k]['accuracy']:.3f}" for k in swaps)
                  + f" | errors to LTAS-nearest {rec['errors_to_ltas_nearest_speaker']:.2f}", flush=True)
            del model
    st["probe"] = out
    st["probe_setup"] = {"test_per_speaker": args.test_per_speaker, "train_per_speaker": args.train_per_speaker,
                         "crop_seconds": args.crop_seconds, "variants": args.variants.split(",")}
    Path(args.out).write_text(json.dumps(st, indent=1))
    print(f"wrote probe into {args.out}")


def figures(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    st = json.loads(Path(args.out).read_text())
    per = st["per_speaker"]
    out = Path(args.figures)
    out.mkdir(parents=True, exist_ok=True)
    fail = np.array([r["failing"] for r in per])
    mrec = np.array([r["mean_recall"] for r in per])
    covs = [("ltas_shift", "long-term spectrum shift (RMS, z units)"), ("abs_f0_shift", "|F0 shift| (semitones)"),
            ("abs_floor_shift", "|energy floor shift| (z units)"), ("abs_log_rate", "|log speaking-rate ratio|"),
            ("n_train_chapters", "training chapters"), ("train_minutes", "training minutes")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for ax, (c, label) in zip(axes.flat, covs):
        v = np.array([r[c] for r in per])
        ax.scatter(v[~fail], mrec[~fail], s=12, color="#3b7dd8", alpha=0.7, label="others")
        ax.scatter(v[fail], mrec[fail], s=16, color="#d0342c", alpha=0.8, label="failing in >= half the runs")
        sep = st["separation"][c]
        ax.set_title(f"{label}\nAUC failing-higher {sep['auc_failing_higher']:.2f}, "
                     f"Spearman with recall {sep['spearman_with_mean_recall']:.2f}", fontsize=9)
        ax.set_xlabel(label)
        ax.set_ylabel("mean recall over 58 runs")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("speaker ID: per-speaker recall on the held-out chapter against the session shift", fontsize=11)
    fig.savefig(out / "speaker_session_shift.png", dpi=120)
    plt.close(fig)
    if "probe" in st:
        pr = st["probe"]
        keys = list(pr)
        fig, axes = plt.subplots(1, 2, figsize=(16, 4.8), constrained_layout=True)
        ax = axes[0]
        names = [("class_weights", "trained class weights"), ("training_session_centroids", "training-session centroids"),
                 ("new_session_centroids_5_dev_utts", "new-session centroids (5 dev utterances)")]
        x = np.arange(len(keys))
        for j, (k, label) in enumerate(names):
            ax.bar(x + (j - 1) * 0.27, [pr[m]["prototypes"][k] for m in keys], 0.27, label=label)
        ax.set_xticks(x, [k.replace("lora_", "LoRA ") for k in keys], rotation=30, fontsize=8)
        ax.set_ylabel("test accuracy")
        ax.set_title("same embeddings, different speaker prototypes", fontsize=10)
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
        ax = axes[1]
        sw = [("as_is", "as is"), ("own_ltas_removed", "own long-term spectrum removed"),
              ("oracle_own_training_ltas", "spectrum set to own training sessions (oracle)"),
              ("other_speaker_ltas", "spectrum set to another same-sex speaker")]
        sw = [(k, label) for k, label in sw if k in pr[keys[0]]]
        for j, (k, label) in enumerate(sw):
            ax.bar(x + (j - 1.5) * 0.2, [pr[m][k]["accuracy"] for m in keys], 0.2, label=label)
        ax.set_xticks(x, [k.replace("lora_", "LoRA ") for k in keys], rotation=30, fontsize=8)
        ax.set_title("swapping the long-term average spectrum of the test utterances", fontsize=10)
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
        fig.savefig(out / "speaker_prototypes_and_spectrum.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
    print(f"wrote figures to {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("what", choices=["stats", "probe", "figures"])
    p.add_argument("--runs", default=str(ROOT / "runs"))
    p.add_argument("--out", default=str(ROOT / "analysis" / "results" / "phase2" / "speaker_deep.json"))
    p.add_argument("--figures", default=str(ROOT / "analysis" / "results" / "phase2" / "figures"))
    p.add_argument("--models", default=",".join(PROBE_MODELS))
    p.add_argument("--frontend", default="fbank,patch")
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-frames", type=int, default=40000)
    p.add_argument("--test-per-speaker", type=int, default=20)
    p.add_argument("--train-per-speaker", type=int, default=N_TRAIN_PER_SPEAKER)
    p.add_argument("--crop-seconds", type=float, default=None, help="central crop of every utterance (CPU runs)")
    p.add_argument("--variants", default="as_is,own_ltas_removed,oracle_own_training_ltas,other_speaker_ltas")
    args = p.parse_args()
    {"stats": stats, "probe": probe, "figures": figures}[args.what](args)


if __name__ == "__main__":
    main()
