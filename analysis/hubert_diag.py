"""Why does a frozen random HuBERT + LoRA learn CTC phones so poorly (test PER 0.88 at r256, against
0.30 for the Conformer at r8)? Layer-by-layer view of the frozen random encoders (seed-0 W0, no
training): how much phone identity a linear read-out finds in each layer, and how alike the frames of
one utterance are (temporal collapse).

    python -m analysis.hubert_diag --device cuda      # -> analysis/results/phase2/hubert_diag.json

Representations: the log-mel input; HuBERT's convolutional features (512-d, 20 ms), its feature
projection and its 12 Transformer layers; the log-mel-fed HuBERT (hubert_mel); the Conformer's front
end and its 4 blocks. Frame labels: the MFA phone covering each frame's centre (39 phones; frames in
silence are left out). Probe: ridge regression onto one-hot phones on standardised features, fitted on
frames of TRAIN_UTTS train-clean-100 utterances and scored on DEV_UTTS dev-clean utterances.
Collapse: the mean cosine between frames of the same utterance.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common.data import FeatureStore, WaveStore, global_norm, load_table, task_meta
from encoder.arch import build_arch
from encoder.build import build_encoder

ROOT = Path(__file__).resolve().parents[1]
TRAIN_UTTS, DEV_UTTS = 400, 120


def frame_labels(split, utts, store):
    """{utt row: int array of 10 ms frame labels (-1 = no phone)} from the phoneme task's segments."""
    t = load_table("phoneme", split)
    out = {u: np.full(int(store.n_frames[u]), -1, np.int64) for u in utts}
    keep = np.isin(t["utt"], list(out))
    for u, s, e, y in zip(t["utt"][keep], t["start"][keep], t["end"][keep], t["label"][keep]):
        out[int(u)][s:e] = y
    return out


def centre_index(kind, n):
    """10 ms label index of each output frame of an encoder kind."""
    j = np.arange(n)
    return {"mel": j, "hubert": 2 * j, "hubert_mel": 2 * j, "conformer": 4 * j + 3}[kind]


@torch.no_grad()
def representations(encoders, split, utts, device, per_utt, rng):
    """{name: (features of at most per_utt labelled frames per utterance, their labels)} and
    {name: mean within-utterance frame cosine}. Frames are subsampled as they are computed: every
    frame of 14 HuBERT layers would not fit the session's memory."""
    source = task_meta("phoneme")["sources"][split]
    store, waves = FeatureStore(source), WaveStore(source)
    mean, std = global_norm()
    labels10 = frame_labels(split, utts, store)
    feats, labs, cos = {}, {}, {}

    def add(name, kind, h, y10):
        h = h.astype(np.float32)
        idx = centre_index(kind, len(h))
        lab = np.where(idx < len(y10), y10[np.minimum(idx, len(y10) - 1)], -1)
        cos.setdefault(name, []).append(collapse([h]))
        keep = np.flatnonzero(lab >= 0)
        keep = rng.choice(keep, min(per_utt, len(keep)), replace=False) if len(keep) else keep
        feats.setdefault(name, []).append(h[keep].astype(np.float16))
        labs.setdefault(name, []).append(lab[keep])

    for u in utts:
        fb = (store.span(u, 0, int(store.n_frames[u]))[0].astype(np.float32) - mean) / std
        wave = waves.span(u, 0, 160 * int(store.n_frames[u]))
        y10 = labels10[u]
        add("log-mel input", "mel", fb, y10)
        for kind, enc in encoders.items():
            if kind == "hubert":
                x = torch.from_numpy(wave)[None].to(device)
                n = torch.tensor([x.shape[1]], device=device)
                conv, n_conv = enc.model.feature_extractor(x, n)
                layers = enc.model.encoder.extract_features(conv, n_conv)
                proj = enc.model.encoder.feature_projection(conv)
                named = [("HuBERT conv features", conv), ("HuBERT feature projection", proj)] + [
                    (f"HuBERT layer {i + 1}", h) for i, h in enumerate(layers)]
            else:
                x = torch.from_numpy(fb)[None].to(device)
                n = torch.tensor([x.shape[1]], device=device)
                h, n_out, layers = enc(x, n, return_layers=True)
                tag = "HuBERT (log-mel input)" if kind == "hubert_mel" else "Conformer"
                named = [(f"{tag} layer {i + 1}", l) for i, l in enumerate(layers)]
                if kind == "conformer":
                    front, _ = enc.subsample(x[..., :80], n)
                    named.insert(0, ("Conformer front end", front))
            for name, h in named:
                add(name, kind, h[0].float().cpu().numpy(), y10)
    return ({k: (np.concatenate(feats[k]), np.concatenate(labs[k])) for k in feats},
            {k: float(np.mean(v)) for k, v in cos.items()})


def probe(train_x, train_y, dev_x, dev_y, n_classes, device, lam=1e-1):
    mu, sd = train_x.mean(0), train_x.std(0) + 1e-6
    X = torch.from_numpy((train_x - mu) / sd).double().to(device)
    D = torch.from_numpy((dev_x - mu) / sd).double().to(device)
    X = torch.cat([X, torch.ones(len(X), 1, device=device, dtype=X.dtype)], 1)
    D = torch.cat([D, torch.ones(len(D), 1, device=device, dtype=D.dtype)], 1)
    Y = torch.nn.functional.one_hot(torch.from_numpy(train_y), n_classes).double().to(device)
    W = torch.linalg.solve(X.T @ X + lam * len(X) * torch.eye(X.shape[1], device=device, dtype=X.dtype), X.T @ Y)
    pred = (D @ W).argmax(1).cpu().numpy()
    return float((pred == dev_y).mean())


def collapse(arrays):
    cos = []
    for h in arrays:
        z = h / (np.linalg.norm(h, axis=1, keepdims=True) + 1e-9)
        n = len(z)
        s = z.sum(0)
        cos.append((s @ s - n) / max(1, n * (n - 1)))
    return float(np.mean(cos))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=str(ROOT / "analysis" / "results" / "phase2" / "hubert_diag.json"))
    args = p.parse_args()
    rng = np.random.default_rng(0)
    encoders = {"hubert": build_arch("hubert", 0), "hubert_mel": build_arch("hubert_mel", 0),
                "conformer": build_encoder("d1024_L4", seed=0)}
    for e in encoders.values():
        e.to(args.device).eval()
    n_classes = len(task_meta("phoneme")["classes"])
    split_utts = {}
    for split, n in (("train", TRAIN_UTTS), ("dev", DEV_UTTS)):
        utts = np.unique(load_table("phoneme", split)["utt"])
        split_utts[split] = sorted(rng.choice(utts, n, replace=False).tolist())
    tr, _ = representations(encoders, "train", split_utts["train"], args.device, 150, rng)
    dv, dv_cos = representations(encoders, "dev", split_utts["dev"], args.device, 400, rng)
    results = {}
    for name, (tx, ty) in tr.items():
        dx, dy = dv[name]
        results[name] = {"probe_acc": probe(tx.astype(np.float32), ty, dx.astype(np.float32), dy, n_classes, args.device),
                         "frame_cosine": dv_cos[name], "dim": int(tx.shape[1]),
                         "train_frames": int(len(tx)), "dev_frames": int(len(dx))}
        print(f"{name:34s} probe {results[name]['probe_acc']:.3f}  frame cosine {results[name]['frame_cosine']:.3f}",
              flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
