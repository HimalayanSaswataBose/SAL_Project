"""2-D t-SNE maps of the phoneme-recognition representations, saved for plotting (the paper's PGFPlots figures).

Same procedure as analysis/protocol_tsne.py `score` (which saved only a PNG and the scores): the extracted
representations of one model (train and test phone segments, 30 per phone each), standardised together, PCA to 50
dimensions, then t-SNE (2-D, perplexity 30, PCA initialisation, random_state 0). Writes OUT/<task>_maps.npz with,
per run `<encoder>__<run>`: `<key>__emb` (all items, train first), `<key>__ntr`, `<key>__y`; and `classes`.

    python -m analysis.tsne_maps --out ~/SAL_Project/runs/ANALYSIS/tsne [--task phoneme_ctc] [--jobs 8]
"""
import argparse
import time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default="phoneme_ctc")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    root = Path(a.out)
    out, classes = {}, None
    for f in sorted((root / a.task).glob("*.npz")):
        t0 = time.time()
        z = np.load(f)
        tr, te = z["train_x"], z["test_x"]
        classes = z["classes"]
        both = np.concatenate([tr, te])
        both = (both - both.mean(0)) / (both.std(0) + 1e-6)
        p = PCA(min(50, both.shape[1]), random_state=0).fit_transform(both)
        emb = TSNE(2, perplexity=30, init="pca", random_state=0, n_jobs=a.jobs).fit_transform(p)
        key = f.stem
        out[f"{key}__emb"] = emb.astype(np.float32)
        out[f"{key}__ntr"] = np.array(len(tr))
        out[f"{key}__y"] = np.concatenate([z["train_y"], z["test_y"]]).astype(np.int16)
        print(f"{key}: {len(both)} items, {time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(root / f"{a.task}_maps.npz", classes=classes, **out)
    print(f"wrote {root / f'{a.task}_maps.npz'} ({len(out) // 3} maps)", flush=True)


if __name__ == "__main__":
    main()
