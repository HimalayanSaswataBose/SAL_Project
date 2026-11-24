"""Representations across the capacity axis for every architecture of the one-to-one protocols: t-SNE maps
(Phase 1's analysis/tsne.py, extended from our Conformers to the baselines; the user, 2026-11-21) and
numbers that say how well each representation lines up with the task's classes, so the maps are not read
by eye alone.

    python -m analysis.protocol_tsne extract --task kws --runs DIR [DIR ...] --out OUT [--device cuda]
    python -m analysis.protocol_tsne score --out OUT          # t-SNE, metrics, figures (CPU)

Representation: what each model's decoder receives, as in training (common/model.TaskModel): the pooled
encoder output (our Conformers: mean and std over time; the baselines: mean, ViT: its CLS token). Phoneme
recognition (CTC): the head's input (SUPERB's weighted layer sum) averaged over the frames inside each MFA
phone segment.

Samples (fixed seeds, the same items for every model):
  phoneme_ctc     30 phone segments per phone per split (train-clean-100 / test-clean), as Phase 1;
  speaker_cpc     20 speakers (seed 0) x 20 items per split (1.28 s crops: train centre crops, test windows);
  emotion_random  150 clips per class per split (train clips centre-cropped to 4 s, as training);
  kws             40 clips per word per split (35 words).

Scores per model, on the original representation (not the 2-D map):
  knn10       test items classified by the majority of their 10 nearest training items (cosine): Phase 1's
              score, how linearly-free the class structure is;
  silhouette  mean silhouette of the test items by class (cosine distance), in [-1, 1]: separation of the
              classes relative to their spread;
  nmi         normalised mutual information between k-means clusters (k = number of classes) and the classes;
  cka_head    linear CKA (Kornblith et al., 2019) with the same architecture's head-only model, i.e. W0:
              how much of the frozen random representation survives training at this rank;
  cka_full    linear CKA with the same architecture's full-rank model;
  trust       trustworthiness (Venna and Kaski, 2001; k = 10) of the t-SNE map of the test items: how far
              the 2-D picture can be trusted for that model.
"""
import argparse
import json
from pathlib import Path

import numpy as np

TASKS = ("phoneme_ctc", "speaker_cpc", "emotion_random", "kws")
MODES = ["head", "lora_r8", "lora_r16", "lora_r32", "lora_r64", "lora_r128", "lora_r256", "full"]
LABEL = {"head": "head", "full": "full", **{f"lora_r{r}": f"r{r}" for r in (8, 16, 32, 64, 128, 256)}}
ENC_ORDER = ["d1024_L4", "d1024_L4_patch", "hubert_base", "hubert_base_mel", "tera_large_s2", "vit_base",
             "vit_base_s2", "d1024_L4_vitfe", "d1024_L4_hubertfe"]
ENC_NAME = {"d1024_L4": "Conformer, log-mel", "d1024_L4_patch": "Conformer, patch", "hubert_base": "HuBERT",
            "hubert_base_mel": "MelHuBERT", "tera_large_s2": "TERA-20ms", "vit_base": "ViT", "vit_base_s2": "ViT-20ms",
            "d1024_L4_vitfe": "Conformer on ViT's patches", "d1024_L4_hubertfe": "Conformer on HuBERT's convs"}
CROP = {"speaker_cpc": 128, "emotion_random": 400}
N_SPEAKERS, PER_SPEAKER, PER_PHONE, PER_CLASS = 20, 20, 30, {"emotion_random": 150, "kws": 40}


# ------------------------------------------------------------------ samples

def sample(task, split, inp, use_pitch=False):
    """(items, labels, classes). Items: (input array, None) per item, or (input, [(start, end)]) per utterance
    for phone segments (labels then follow the segments in order)."""
    from common.data import CTCDataset, SegmentDataset, SpanDataset
    rng = np.random.default_rng({"train": 1, "test": 2}[split])
    if task == "phoneme_ctc":
        seg = SegmentDataset("phoneme", split)
        n = seg.lengths()
        pool = [(i, j, int(y)) for i in np.flatnonzero(n <= 1000) for j, y in enumerate(seg.segs[i][2])]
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
        ctc = CTCDataset("phoneme_ctc", split, input=inp)
        index = {int(u): k for k, u in enumerate(ctc.utt)}
        items, labels = [], []
        for i, segs in sorted(per_utt.items()):
            s, e, _ = seg.segs[i]
            items.append((ctc[index[int(seg.utts[i])]][0], [(int(s[j]), int(e[j])) for j, _ in segs]))
            labels += [y for _, y in segs]
        return items, np.array(labels), seg.meta["classes"]
    ds = SpanDataset(task, "test" if split == "test" else "train", crop=CROP.get(task), train=False,
                     use_pitch=use_pitch, input=inp)
    lab = np.asarray(ds.labels)
    if task == "speaker_cpc":
        speakers = sorted(np.random.default_rng(0).choice(np.unique(lab), N_SPEAKERS, replace=False).tolist())
        idx = [i for k in speakers for i in rng.permutation(np.flatnonzero(lab == k))[:PER_SPEAKER]]
    else:
        idx = [i for y in np.unique(lab) for i in rng.permutation(np.flatnonzero(lab == y))[:PER_CLASS[task]]]
    return [(ds[i][0], None) for i in idx], lab[idx], ds.meta["classes"]


# ------------------------------------------------------------------ representations

def represent(model, items, device, max_frames):
    """One row per item (or per phone segment): what the decoder receives."""
    import torch
    from analysis.ctc_attribution import ctc_logits, frame_map  # noqa: F401 (frame_map below)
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
            x0 = items[b[0]][0]
            feats = torch.zeros((len(b), int(lengths.max())) + tuple(x0.shape[1:]))
            for k, i in enumerate(b):
                feats[k, :len(items[i][0])] = torch.from_numpy(np.asarray(items[i][0], np.float32))
            feats, lengths = feats.to(device), lengths.to(device)
            if model.kind == "ctc":
                h, n, layers = model.encoder(feats, lengths, return_layers=True)
                head = model.decoder
                if head.layer_weights is not None:
                    w = torch.softmax(head.layer_weights.float(), 0)
                    h = sum(wi * l.float() for wi, l in zip(w, layers))
                rate, off = frame_map(model.encoder)
                for k, i in enumerate(b):
                    rows = []
                    for s, e in items[i][1]:
                        j = np.arange(h.shape[1])
                        t10 = rate * j + off
                        sel = np.flatnonzero((t10 >= s) & (t10 < e) & (j < int(n[k])))
                        if not len(sel):  # a phone shorter than one encoder frame: its nearest frame
                            sel = [int(np.clip(round(((s + e) / 2 - off) / rate), 0, int(n[k]) - 1))]
                        rows.append(h[k, sel].float().mean(0).cpu().numpy())
                    out[i] = np.stack(rows)
            else:
                model({"feats": feats, "lengths": lengths})
                p = model.pooled.float().cpu().numpy()
                for k, i in enumerate(b):
                    out[i] = p[k:k + 1]
    return np.concatenate([out[i] for i in range(len(items))])


def extract(args):
    import torch
    from analysis.protocol_models import input_of, load_run
    out = Path(args.out) / args.task
    out.mkdir(parents=True, exist_ok=True)
    cache = {}
    for run in args.runs:
        target = out / f"{Path(run).parent.name}__{Path(run).name}.npz"
        if target.exists():
            continue
        try:
            model, cfg = load_run(run, args.device)
            inp, pitch = input_of(cfg), bool(cfg.get("use_pitch"))
            key = (inp, pitch)
            if key not in cache:
                cache = {key: {s: sample(args.task, s, inp, pitch) for s in ("train", "test")}}
            budget = ({"wave": 1500, "fbank": 6000} if args.gpu_mem_gb else {"wave": 8000, "fbank": 24000})[inp]
            budget *= 160 if inp == "wave" else 1
            rec = {}
            for split, (items, labels, classes) in cache[key].items():
                while True:
                    try:
                        r = represent(model, items, args.device, budget)
                        break
                    except torch.cuda.OutOfMemoryError:  # GPU shared with a training run: smaller batches
                        torch.cuda.empty_cache()
                        if budget < 2000:
                            raise
                        budget //= 2
                assert len(r) == len(labels), (len(r), len(labels))
                rec[f"{split}_x"], rec[f"{split}_y"] = r.astype(np.float32), labels
            np.savez_compressed(target, classes=np.array(classes), mode=cfg["mode"], rank=cfg["rank"] or 0, **rec)
            print(f"{args.task} {Path(run).parent.name} {Path(run).name}: {len(rec['train_y'])} / {len(rec['test_y'])} points",
                  flush=True)
            del model
            import gc
            gc.collect()
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        except Exception as e:
            print(f"{run}: FAILED {type(e).__name__}: {e}", flush=True)


# ------------------------------------------------------------------ scores

def knn_score(tr, ytr, te, yte, k=10):
    a = tr / np.maximum(np.linalg.norm(tr, axis=1, keepdims=True), 1e-9)
    b = te / np.maximum(np.linalg.norm(te, axis=1, keepdims=True), 1e-9)
    nn = np.argsort(-(b @ a.T), axis=1)[:, :k]
    pred = np.array([np.bincount(v, minlength=ytr.max() + 1).argmax() for v in ytr[nn]])
    return float((pred == yte).mean())


def linear_cka(x, y):
    x = x - x.mean(0)
    y = y - y.mean(0)
    hsic = np.linalg.norm(x.T @ y, "fro") ** 2
    return float(hsic / (np.linalg.norm(x.T @ x, "fro") * np.linalg.norm(y.T @ y, "fro") + 1e-12))


def score(args):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE, trustworthiness
    from sklearn.metrics import normalized_mutual_info_score, silhouette_score
    root = Path(args.out)
    table = []
    for task in TASKS:
        files = sorted((root / task).glob("*.npz"))
        if not files:
            continue
        data = {}
        for f in files:
            enc, run = f.stem.split("__")
            mode = run.split("_s")[0]
            z = np.load(f)
            data[(enc, mode)] = {k: z[k] for k in z.files}
        maps = {}
        for (enc, mode), d in sorted(data.items()):
            tr, te, ytr, yte = d["train_x"], d["test_x"], d["train_y"], d["test_y"]
            k = len(np.unique(yte))
            row = {"task": task, "encoder": enc, "mode": mode, "knn10": knn_score(tr, ytr, te, yte),
                   "silhouette": float(silhouette_score(te, yte, metric="cosine")),
                   "nmi": float(normalized_mutual_info_score(yte, KMeans(k, n_init=4, random_state=0).fit_predict(
                       te / np.maximum(np.linalg.norm(te, axis=1, keepdims=True), 1e-9))))}
            for ref in ("head", "full"):
                r = data.get((enc, ref))
                row[f"cka_{ref}"] = linear_cka(te, r["test_x"]) if r is not None and len(r["test_x"]) == len(te) else None
            both = np.concatenate([tr, te])
            both = (both - both.mean(0)) / (both.std(0) + 1e-6)
            p = PCA(min(50, both.shape[1]), random_state=0).fit_transform(both)
            emb = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(p)
            row["trust"] = float(trustworthiness(p[len(tr):], emb[len(tr):], n_neighbors=10))
            maps[(enc, mode)] = (emb, len(tr))
            table.append(row)
            print(json.dumps(row), flush=True)
        figure(task, data, maps, table, root)
    (root / "scores.json").write_text(json.dumps(table, indent=1))


def figure(task, data, maps, table, root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    encs = [e for e in ENC_ORDER if any((e, m) in maps for m in MODES)]
    fig, axes = plt.subplots(len(encs), len(MODES), figsize=(2.1 * len(MODES), 2.1 * len(encs)), squeeze=False)
    cmap = plt.get_cmap("tab20")
    for r, enc in enumerate(encs):
        for c, mode in enumerate(MODES):
            ax = axes[r][c]
            ax.set_xticks([])
            ax.set_yticks([])
            if (enc, mode) not in maps:
                ax.set_axis_off()
                continue
            emb, ntr = maps[(enc, mode)]
            y = np.concatenate([data[(enc, mode)]["train_y"], data[(enc, mode)]["test_y"]])
            col = cmap((y % 20) / 19)
            ax.scatter(emb[:ntr, 0], emb[:ntr, 1], s=1, c=col[:ntr], alpha=0.25, linewidths=0)
            ax.scatter(emb[ntr:, 0], emb[ntr:, 1], s=2, c=col[ntr:], alpha=0.9, linewidths=0)
            row = next(t for t in table if t["task"] == task and t["encoder"] == enc and t["mode"] == mode)
            ax.set_title(f"{LABEL[mode]}  kNN {row['knn10']:.2f}", fontsize=7)
            if c == 0:
                ax.set_ylabel(ENC_NAME.get(enc, enc), fontsize=7)
    fig.suptitle(f"{task}: t-SNE of what the decoder receives (train faint, test solid)", fontsize=9)
    fig.tight_layout()
    fig.savefig(root / f"tsne_{task}.png", dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--task", choices=TASKS, required=True)
    e.add_argument("--runs", nargs="+", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--device", default="cpu")
    e.add_argument("--threads", type=int, default=None)
    e.add_argument("--gpu-mem-gb", type=float, default=None)
    e.add_argument("--wait-min", type=float, default=30)
    s = sub.add_parser("score")
    s.add_argument("--out", required=True)
    a = p.parse_args()
    if a.cmd == "extract":
        if a.threads:
            import torch
            torch.set_num_threads(a.threads)
        if a.gpu_mem_gb and a.device.startswith("cuda"):
            from analysis.ctc_attribution import EXIT_DEFERRED, wait_for_gpu
            if not wait_for_gpu(a.gpu_mem_gb, a.wait_min):
                print(f"less than {a.gpu_mem_gb} GB free on the GPU for {a.wait_min} min; deferred", flush=True)
                raise SystemExit(EXIT_DEFERRED)
        extract(a)
    else:
        score(a)


if __name__ == "__main__":
    main()
