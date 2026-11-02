"""Speaker-ID channel test: do the models identify speakers from pauses (recording channel) as well as
from speech?

    python -m analysis.pause_test --device cuda      # -> analysis/results/phase2/speaker_pause_test.json

The test set is one held-out chapter (recording session) per speaker, so recording-channel cues
learned from the training chapters need not carry over. Pauses are the frames no MFA phone segment
covers (leading and trailing silence and pauses between words; ~17% of the frames). Every model scores
each test utterance four ways:

  as is            the utterance unchanged;
  pauses removed   pause frames cut out, speech frames joined up;
  speech removed   the same number of frames cut out of the speech instead, in random 200 ms blocks
                   (a duration control: same length as "pauses removed", pauses kept);
  pauses only      only the pause frames, joined up (items with fewer than 30 pause frames are skipped).

Reading: if pauses carry speaker or channel identity, "pauses only" stays far above chance (1/209) and
removing pauses costs more than removing the same amount of speech. If removing pauses helps, the
held-out chapters' pauses mislead the models (a channel mismatch). Per-speaker recall is kept, so the
speakers that fail on the unseen chapter can be followed across conditions.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis.attribution import forward_scores, load_model, run_dir
from common.data import SpanDataset, load_table
from common.metrics import report

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["head", "lora_r8", "lora_r16", "lora_r32", "lora_r64", "lora_r128", "lora_r256", "full"]
VARIANTS = ["as_is", "pauses_removed", "speech_removed", "pauses_only"]
MIN_PAUSE = 30
BLOCK = 20


def speech_masks(ds):
    """Per test item, True on frames inside an MFA phone segment (from the phoneme task's training table,
    which covers every train-clean-100 utterance)."""
    ph = load_table("phoneme", "train")
    seg = defaultdict(list)
    for u, s, e in zip(ph["utt"], ph["start"], ph["end"]):
        seg[int(u)].append((int(s), int(e)))
    masks = []
    for u, s, e in zip(ds.utt, ds.start, ds.end):
        m = np.zeros(int(e - s), bool)
        for a, b in seg[int(u)]:
            m[max(0, a - s):max(0, b - s)] = True
        masks.append(m)
    return masks


def variants(ds, masks, seed=0, limit=None):
    """{variant: list of (features, None, label, meta)}, plus which items each variant keeps."""
    rng = np.random.default_rng(seed)
    out = {v: [] for v in VARIANTS}
    keep = {v: [] for v in VARIANTS}
    for i, m in enumerate(masks[:limit]):
        x, y = ds[i]
        meta = (int(ds.utt[i]), int(ds.start[i]))
        n_pause = int((~m).sum())
        drop = np.zeros(len(m), bool)  # random 200 ms blocks of speech, as many frames as the pauses
        speech_idx = np.flatnonzero(m)
        if n_pause and len(speech_idx) > n_pause:
            starts = rng.permutation(len(speech_idx) // BLOCK)
            for b in starts:
                if drop.sum() >= n_pause:
                    break
                drop[speech_idx[b * BLOCK:(b + 1) * BLOCK]] = True
            extra = np.flatnonzero(drop)[n_pause:] if drop.sum() > n_pause else []
            drop[extra] = False
        choices = {"as_is": np.ones(len(m), bool), "pauses_removed": m, "speech_removed": ~drop,
                   "pauses_only": ~m}
        for v, sel in choices.items():
            if v == "pauses_only" and sel.sum() < MIN_PAUSE:
                continue
            out[v].append((np.ascontiguousarray(x[sel]), None, int(y), meta))
            keep[v].append(i)
    return out, keep


def plot(path, out):
    """Bar chart of accuracy per model and condition; failing speakers (as-is recall 0) followed across
    conditions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = json.loads(Path(path).read_text())
    keys = list(res["models"])
    label = {"as_is": "as is", "pauses_removed": "pauses removed", "speech_removed": "same amount of speech removed",
             "pauses_only": "pauses only"}
    colours = {"as_is": "#555555", "pauses_removed": "#3b7dd8", "speech_removed": "#9fc3ef", "pauses_only": "#d9822b"}
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.6), sharey=True, constrained_layout=True)
    for ax, fe in zip(axes, ("fbank", "patch")):
        ks = [k for k in keys if k.startswith(fe + "/")]
        x = np.arange(len(ks))
        for j, v in enumerate(VARIANTS):
            ax.bar(x + (j - 1.5) * 0.2, [res["models"][k][v]["accuracy"] for k in ks], 0.2, color=colours[v], label=label[v])
        ax.axhline(1 / res["classes"], color="#d0342c", lw=0.8, ls=":", label="chance (1/209)")
        ax.set_xticks(x, [k.split("/")[1].replace("lora_", "LoRA ") for k in ks], fontsize=8)
        ax.set_title(f"speaker ID ({fe}), held-out chapters: accuracy", fontsize=10)
    axes[0].set_ylabel("accuracy")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, -0.09))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    failing = {}
    for k in keys:
        r = res["models"][k]
        zero = [c for c, v in r["as_is"]["recall"].items() if v == 0]
        failing[k] = {"n_failing": len(zero),
                      **{v: float(np.mean([r[v]["recall"].get(c, np.nan) for c in zero])) if zero else None
                         for v in VARIANTS[1:]}}
    return failing


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", default=str(ROOT / "runs"))
    p.add_argument("--out", default=str(ROOT / "analysis" / "results" / "phase2" / "speaker_pause_test.json"))
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--frontend", default="fbank,patch")
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-frames", type=int, default=40000)
    p.add_argument("--limit", type=int, default=None, help="first N test items only (smoke test)")
    p.add_argument("--plot", default=None, help="only plot an existing result JSON to this PNG")
    args = p.parse_args()
    if args.plot:
        print(json.dumps(plot(args.out, args.plot), indent=1))
        return
    ds = SpanDataset("speaker_id", "test")
    classes = ds.meta["classes"]
    masks = speech_masks(ds)
    items, keep = variants(ds, masks, limit=args.limit)
    pause_share = float(np.mean([1 - m.mean() for m in masks]))
    res = {"n_items": len(items["as_is"]), "pause_frame_share": pause_share,
           "items_per_variant": {v: len(keep[v]) for v in VARIANTS}, "classes": len(classes), "models": {}}
    labels = np.asarray(ds.labels)
    for fe in args.frontend.split(","):
        for m in args.models.split(","):
            model, cfg = load_model(run_dir(Path(args.runs), "speaker_id", fe, m), args.device)
            rec = {}
            for v in VARIANTS:
                pred = forward_scores(model, items[v], args.device, args.max_frames).argmax(1)
                y = labels[keep[v]]
                r = report(pred, y, classes)
                recall = {c: round(d["recall"], 3) for c, d in r["per_class"].items() if d["support"]}
                rec[v] = {"accuracy": r["accuracy"], "macro_f1": r["macro_f1"], "recall": recall}
                if v == "pauses_only":  # the same items, as is, for a like-for-like comparison
                    pred_all = forward_scores(model, [items["as_is"][i] for i in keep[v]], args.device,
                                              args.max_frames).argmax(1)
                    rec[v]["as_is_same_items_accuracy"] = float((pred_all == y).mean())
            res["models"][f"{fe}/{m}"] = rec
            print(f"speaker_id {fe} {m}: " + "  ".join(f"{v} acc {rec[v]['accuracy']:.3f}" for v in VARIANTS), flush=True)
            del model
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
