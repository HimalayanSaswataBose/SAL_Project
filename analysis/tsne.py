"""t-SNE of the train and test sets, per task, front end and model.

    python -m analysis.tsne extract phoneme --frontend fbank --device cuda   # GPU: representations
    python -m analysis.tsne plot                                              # CPU: t-SNE + figures

For every model (head only, LoRA r8 ... r256, full rank; base condition) two representations of the
same sampled items:
  encoder  what the decoder receives: the encoder output pooled over the phone segment (phoneme) or
           over the item (mean and std over time; the other tasks). For head only this is the frozen
           random encoder W0; LoRA and full rank show what training changed in the encoder.
  decoder  the decoder's last hidden layer, the input of its output layer (for speaker ID, the
           cosine head's input).

Train and test samples are embedded together (PCA to 50 dimensions, then t-SNE, perplexity 30), so the
two panels of a model share coordinates and show where test items fall relative to the training
clusters. Each panel title gives a k-nearest-neighbour score in the original representation: test items
classified by the majority of their 10 nearest training items (cosine).

Samples (fixed seed, the same items for every model):
  phoneme     30 segments per phone per split, coloured by manner, phones labelled at their centroid;
  intonation  300 phrases per class per split;
  emotion     150 clips per class from train, every test clip;
  speaker_id  24 speakers (the 12 that fail most often across the 58 runs and 12 that never fail):
              20 training and 20 test utterances each, coloured by speaker; failing speakers are
              drawn with crosses.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASKS = ["phoneme", "intonation", "emotion", "speaker_id"]
MODELS = ["head", "lora_r8", "lora_r16", "lora_r32", "lora_r64", "lora_r128", "lora_r256", "full"]
LABEL = {"head": "head only", "full": "full rank", **{f"lora_r{r}": f"LoRA r{r}" for r in (8, 16, 32, 64, 128, 256)}}
PER_PHONE, PER_CLASS = 30, {"intonation": 300, "emotion": 150}
N_SPEAKERS = 12  # failing + never-failing


def speaker_choice(runs):
    """12 speakers that fail most often across the 58 speaker-ID runs and 12 that never fail."""
    from common.data import task_meta
    classes = task_meta("speaker_id")["classes"]
    rec = []
    for f in sorted((Path(runs) / "speaker_id").glob("d1024_L4*/*_lr3e-4/results.json")):
        cm = np.array(json.loads(f.read_text())["test"]["confusion"])
        rec.append(np.diag(cm) / cm.sum(1))
    rec = np.array(rec)
    fails = (rec == 0).mean(0)
    order = np.argsort(-fails, kind="stable")
    failing = order[:N_SPEAKERS]
    never = np.flatnonzero(fails == 0)
    good = np.random.default_rng(0).choice(never, N_SPEAKERS, replace=False)
    return sorted(failing.tolist()), sorted(good.tolist()), classes


def sample(task, split, rng, speakers=None):
    """Items as (features, segments or None, labels) per utterance; returns items and per-point labels."""
    from common.data import SegmentDataset, SpanDataset
    pitch = task in ("intonation", "emotion")
    if task == "phoneme":
        ds = SegmentDataset(task, split)
        n = ds.lengths()
        pool = [(i, j, int(y)) for i in np.flatnonzero(n <= 1000) for j, y in enumerate(ds.segs[i][2])]
        by = {}
        for it in pool:
            by.setdefault(it[2], []).append(it)
        chosen = []
        for y in sorted(by):
            g = by[y]
            chosen += [g[k] for k in rng.choice(len(g), min(PER_PHONE, len(g)), replace=False)]
        per_utt = {}
        for i, j, y in chosen:
            per_utt.setdefault(i, []).append((j, y))
        items, labels = [], []
        for i, segs in sorted(per_utt.items()):
            s, e, _ = ds.segs[i]
            items.append((ds[i][0], [(int(s[j]), int(e[j])) for j, _ in segs]))
            labels += [y for _, y in segs]
        return items, np.array(labels), ds.meta["classes"]
    ds = SpanDataset(task, split, use_pitch=pitch)
    lab = np.asarray(ds.labels)
    if task == "speaker_id":
        idx = [i for k in speakers for i in rng.permutation(np.flatnonzero(lab == k))[:20]]
    elif task == "emotion" and split == "test":
        idx = list(range(len(lab)))
    else:
        idx = [i for y in np.unique(lab) for i in rng.permutation(np.flatnonzero(lab == y))[:PER_CLASS[task]]]
    return [(ds[i][0], None) for i in idx], lab[idx], ds.meta["classes"]


def represent(model, items, device, max_frames=40000):
    """Pooled encoder output and decoder last hidden layer, one row per segment (phoneme) or item."""
    import torch
    from common.model import encoder_span, mean_std, segment_mean
    enc, dec = [], []
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    batches, cur, longest = [], [], 0
    for i in order:
        t = len(items[i][0])
        if cur and max(longest, t) * (len(cur) + 1) > max_frames:
            batches.append(cur)
            cur, longest = [], 0
        cur.append(i)
        longest = max(longest, t)
    batches.append(cur)
    out = {}
    with torch.no_grad():
        for b in batches:
            lengths = torch.tensor([len(items[i][0]) for i in b])
            feats = torch.zeros(len(b), int(lengths.max()), items[b[0]][0].shape[1])
            for k, i in enumerate(b):
                feats[k, :len(items[i][0])] = torch.from_numpy(items[i][0])
            h, hl = model.encoder(feats.to(device), lengths.to(device))
            if items[b[0]][1] is not None:  # segments
                sb = torch.tensor([k for k, i in enumerate(b) for _ in items[i][1]], device=device)
                ss = torch.tensor([s for i in b for s, _ in items[i][1]], device=device)
                se = torch.tensor([e for i in b for _, e in items[i][1]], device=device)
                s0, e0 = encoder_span(ss, se, hl[sb])
                pooled = segment_mean(h, sb, s0, e0)
                counts = [len(items[i][1]) for i in b]
            else:
                pooled = mean_std(h, hl)
                counts = [1] * len(b)
            hidden = model.decoder.net(pooled)
            pe, ph = pooled.float().cpu().numpy(), hidden.float().cpu().numpy()
            pos = 0
            for i, c in zip(b, counts):
                out[i] = (pe[pos:pos + c], ph[pos:pos + c])
                pos += c
    for i in range(len(items)):
        enc.append(out[i][0])
        dec.append(out[i][1])
    return np.concatenate(enc), np.concatenate(dec)


def extract(args):
    from analysis.attribution import load_model, run_dir
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    speakers = failing = None
    if args.task == "speaker_id":
        failing, good, _ = speaker_choice(args.runs)
        speakers = failing + good
    data = {}
    for split in ("train", "test"):
        rng = np.random.default_rng({"train": 1, "test": 2}[split])
        data[split] = sample(args.task, split, rng, speakers)
    classes = data["train"][2]
    for fe in args.frontend.split(","):
        for m in args.models.split(","):
            model, _ = load_model(run_dir(Path(args.runs), args.task, fe, m), args.device)
            rec = {}
            for split, (items, labels, _) in data.items():
                e, d = represent(model, items, args.device)
                assert len(e) == len(labels)
                rec.update({f"{split}_encoder": e.astype(np.float16), f"{split}_decoder": d.astype(np.float16),
                            f"{split}_labels": labels})
            np.savez_compressed(out / f"{args.task}_{fe}_{m}.npz", classes=np.array(classes),
                                failing=np.array(failing or [], int), **rec)
            print(f"{args.task} {fe} {m}: train {len(rec['train_labels'])} test {len(rec['test_labels'])} points", flush=True)
            del model


def knn_score(tr, ytr, te, yte, k=10):
    a = tr / np.maximum(np.linalg.norm(tr, axis=1, keepdims=True), 1e-9)
    b = te / np.maximum(np.linalg.norm(te, axis=1, keepdims=True), 1e-9)
    nn = np.argsort(-(b @ a.T), axis=1)[:, :k]
    votes = ytr[nn]
    pred = np.array([np.bincount(v, minlength=ytr.max() + 1).argmax() for v in votes])
    return float((pred == yte).mean())


def plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from common.phonetics import MANNER, MANNERS
    src, figs = Path(args.out), Path(args.figures)
    figs.mkdir(parents=True, exist_ok=True)
    scores = {}
    for task in args.tasks.split(","):
        for fe in args.frontend.split(","):
            for rep in ("encoder", "decoder"):
                files = [(m, src / f"{task}_{fe}_{m}.npz") for m in MODELS if (src / f"{task}_{fe}_{m}.npz").exists()]
                if not files:
                    continue
                fig, axes = plt.subplots(len(files), 2, figsize=(11, 4.6 * len(files)), squeeze=False)
                for row, (m, f) in enumerate(files):
                    z = np.load(f)
                    classes = list(z["classes"])
                    tr, te = z[f"train_{rep}"].astype(np.float32), z[f"test_{rep}"].astype(np.float32)
                    ytr, yte = z["train_labels"], z["test_labels"]
                    x = np.concatenate([tr, te])
                    x = PCA(n_components=min(50, x.shape[1]), random_state=0).fit_transform(x)
                    emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=0, n_jobs=args.jobs).fit_transform(x)
                    etr, ete = emb[:len(tr)], emb[len(tr):]
                    score = knn_score(tr, ytr, te, yte)
                    scores[f"{task}/{fe}/{rep}/{m}"] = score
                    if task == "phoneme":
                        groups = list(MANNERS)
                        g = lambda y: np.array([groups.index(MANNER[classes[v]]) for v in y])
                        ctr, cte = g(ytr), g(yte)
                        cmap, n_col = plt.get_cmap("tab10"), len(groups)
                    elif task == "speaker_id":
                        spk = sorted(set(ytr.tolist()))
                        ctr = np.array([spk.index(v) for v in ytr])
                        cte = np.array([spk.index(v) for v in yte])
                        palette = [plt.get_cmap("tab20")(i) for i in range(20)] + [plt.get_cmap("Dark2")(i) for i in range(8)]
                        cmap, n_col = (lambda v: palette[v % len(palette)]), len(spk)
                    else:
                        ctr, cte, cmap, n_col = ytr, yte, plt.get_cmap("tab10"), len(classes)
                    for col, (e, c, y, name) in enumerate([(etr, ctr, ytr, "train"), (ete, cte, yte, "test")]):
                        ax = axes[row, col]
                        ax.scatter(emb[:, 0], emb[:, 1], s=2, color="#e6e6e6", zorder=0)  # the other split, for reference
                        if task == "speaker_id":
                            fail = set(z["failing"].tolist())
                            for v in np.unique(c):
                                sel = c == v
                                mk = "x" if spk[v] in fail else "o"
                                ax.scatter(e[sel, 0], e[sel, 1], s=22 if mk == "x" else 12, marker=mk, color=cmap(v),
                                           linewidths=1.2)
                        else:
                            ax.scatter(e[:, 0], e[:, 1], s=4, c=[cmap(v % 10) for v in c], linewidths=0)
                        if task == "phoneme":
                            for v in np.unique(y):
                                p = e[y == v].mean(0)
                                ax.text(p[0], p[1], classes[v], fontsize=6, ha="center", va="center")
                        if task == "speaker_id" and name == "test":  # each speaker's move, train centre -> test centre
                            for v in np.unique(ytr):
                                a, b = etr[ytr == v].mean(0), ete[yte == v].mean(0)
                                heavy = v in set(z["failing"].tolist())
                                ax.annotate("", xy=b, xytext=a, arrowprops=dict(
                                    arrowstyle="->", color=cmap(spk.index(v)), lw=1.6 if heavy else 0.6,
                                    alpha=0.95 if heavy else 0.5, shrinkA=0, shrinkB=0))
                        ax.set_xticks([])
                        ax.set_yticks([])
                        title = f"{LABEL[m]}: {name}"
                        if col == 1:
                            title += f"   (10-NN accuracy from train: {score:.2f})"
                        ax.set_title(title, fontsize=9)
                if task == "phoneme":
                    handles = [plt.Line2D([], [], marker="o", ls="", color=plt.get_cmap("tab10")(k), label=g_)
                               for k, g_ in enumerate(MANNERS)]
                elif task == "speaker_id":
                    handles = [plt.Line2D([], [], marker="x", ls="", color="#555", label="speaker failing in most runs"),
                               plt.Line2D([], [], marker="o", ls="", color="#555", label="speaker never failing"),
                               plt.Line2D([], [], color="#555", lw=1.6, label="test panel: arrow from the speaker's "
                                          "training centre to its test centre")]
                else:
                    handles = [plt.Line2D([], [], marker="o", ls="", color=plt.get_cmap("tab10")(k), label=cl)
                               for k, cl in enumerate(classes)]
                top = 1 - 0.75 / (4.6 * len(files))  # leave about 0.75 inch for the title and the legend
                fig.legend(handles=handles, loc="upper center", ncol=min(len(handles), 7), fontsize=9,
                           bbox_to_anchor=(0.5, 1 - 0.3 / (4.6 * len(files))))
                what = ("encoder output pooled per item (what the decoder receives)" if rep == "encoder"
                        else "decoder last hidden layer (input of the output layer)")
                fig.suptitle(f"t-SNE, {task} ({fe}): {what}; train and test embedded together, grey = the other split",
                             fontsize=11, y=1 - 0.05 / (4.6 * len(files)))
                fig.tight_layout(rect=(0, 0, 1, top))
                fig.savefig(figs / f"tsne_{task}_{fe}_{rep}.png", dpi=90, bbox_inches="tight")
                plt.close(fig)
                print(f"wrote tsne_{task}_{fe}_{rep}.png", flush=True)
    knn = Path(args.figures).parent.parent / "tsne_knn.json"
    old = json.loads(knn.read_text()) if knn.exists() else {}
    knn.write_text(json.dumps({**old, **scores}, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("what", choices=["extract", "plot"])
    p.add_argument("task", nargs="?", choices=TASKS)
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--frontend", default="fbank,patch")
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--runs", default=str(ROOT / "runs"))
    p.add_argument("--out", default=str(ROOT / "runs" / "tsne"))
    p.add_argument("--figures", default=str(ROOT / "analysis" / "results" / "phase2" / "figures" / "tsne"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    extract(args) if args.what == "extract" else plot(args)


if __name__ == "__main__":
    main()
