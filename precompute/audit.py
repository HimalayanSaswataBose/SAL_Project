"""Audit every task's splits and batches for leakage and bias.

    python -m precompute.audit       # prints a summary, writes data/reports/splits_audit.json

Split checks: speaker (or actor) overlap between splits, class-distribution shift between
train and test, sex balance; for the LibriSpeech tasks, identical transcripts across splits
(the same sentence read by different speakers). For speaker ID, where speakers are shared by
design, the check is that no dev or test chapter (recording session) appears in training.
Batch checks: one simulated epoch of the task's sampler vs. reading in storage order --
distinct speakers per batch, the largest single-speaker share of a batch, class
proportions per batch and how much of the training split one epoch covers.
"""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from common.samplers import BucketBatchSampler, ClassBalancedBatchSampler
from precompute.labels import cremad_csv, librispeech_sex

ROOT = Path(__file__).resolve().parents[1]
FEAT, TASKS, REPORTS = ROOT / "data" / "features", ROOT / "data" / "tasks", ROOT / "data" / "reports"

# Sampler settings must mirror the task train.py files.
SAMPLERS = {
    "phoneme": ("bucket", 24000), "place_manner": ("bucket", 24000),
    "intonation": ("balanced", (3, 8)), "emotion": ("balanced", (6, 8)), "speaker_id": ("balanced", (32, 2)),
}


def index_columns(source, cols):
    return pq.read_table(FEAT / source / "index.parquet", columns=cols).to_pandas()


def batch_stats(batches, speakers, labels=None, n_classes=None):
    distinct = [len(set(speakers[b])) for b in batches]
    top = [np.unique(speakers[b], return_counts=True)[1].max() / len(b) for b in batches]
    out = {"batches": len(batches), "mean_items": round(float(np.mean([len(b) for b in batches])), 1),
           "distinct_speakers_per_batch": {"mean": round(float(np.mean(distinct)), 1), "min": int(min(distinct))},
           "largest_speaker_share": {"mean": round(float(np.mean(top)), 3), "max": round(float(max(top)), 3)}}
    if labels is not None:
        props = np.array([np.bincount(labels[b], minlength=n_classes) / len(b) for b in batches])
        out["class_share_per_batch"] = {"min": round(float(props.min()), 3), "max": round(float(props.max()), 3)}
        seen = len(set(np.concatenate(batches).tolist()))
        out["epoch_coverage_of_train"] = round(seen / len(labels), 3)
    return out


def audit_task(task, sex_of):
    meta = json.loads((TASKS / task / "meta.json").read_text())
    tables = {s: dict(np.load(TASKS / task / f"{s}.npz")) for s in meta["sources"]}
    speakers, texts, report = {}, {}, {"splits": {}}
    for split, t in tables.items():
        idx = index_columns(meta["sources"][split], ["speaker", "n_frames"] + (
            ["chapter", "text"] if meta["sources"][split].startswith("librispeech") else []))
        spk = idx.speaker.to_numpy()[t["utt"]]
        speakers[split] = set(spk.tolist())
        label_key = "label" if "label" in t else "manner"
        lab = t[label_key].astype(np.int64)
        names = meta.get("classes") or meta["manner_classes"]
        dist = np.bincount(lab, minlength=len(names)) / len(lab)
        corpus = meta["sources"][split].split("/")[0]
        sexes = [sex_of[corpus].get(s, "?") for s in speakers[split]]
        if corpus == "librispeech":
            texts[split] = set(" ".join(x.upper().split()) for x in idx.text.to_numpy()[np.unique(t["utt"])])
        report["splits"][split] = {"items": int(len(lab)), "speakers": len(speakers[split]),
                                   "female": sexes.count("F"), "male": sexes.count("M"),
                                   "class_share": {n: round(float(p), 4) for n, p in zip(names, dist)}}
        if split == "train":
            train_speakers, train_lab, train_utt, train_idx = spk, lab, t["utt"], idx

    splits = [s for s in ("train", "dev", "test") if s in speakers]
    overlap = {f"{a}&{b}": len(speakers[a] & speakers[b]) for i, a in enumerate(splits) for b in splits[i + 1:]}
    report["speaker_overlap"] = overlap
    if task != "speaker_id" and texts:  # speaker ID splits one corpus split by chapter
        report["identical_transcripts"] = {f"{a}&{b}": len(texts[a] & texts[b])
                                           for i, a in enumerate(splits) for b in splits[i + 1:]}
    tr = np.array(list(report["splits"]["train"]["class_share"].values()))
    te = np.array(list(report["splits"]["test"]["class_share"].values()))
    report["max_class_share_shift_train_vs_test"] = round(float(np.abs(tr - te).max()), 4)
    if task == "speaker_id":
        spk, ch = train_idx.speaker.to_numpy(), train_idx.chapter.to_numpy()
        sessions = {s: set(zip(spk[tables[s]["utt"]], ch[tables[s]["utt"]])) for s in splits}
        report["test_sessions_seen_in_train"] = len(sessions["train"] & sessions["test"])
        report["dev_sessions_seen_in_train"] = len(sessions["train"] & sessions["dev"])

    kind, arg = SAMPLERS[task]
    if kind == "bucket":
        utts, first = np.unique(train_utt, return_index=True)
        utt_spk = train_speakers[first]
        lengths = train_idx.n_frames.to_numpy()[utts]
        sampled = BucketBatchSampler(lengths, arg, seed=0).batches()
        avg = max(1, int(arg // lengths.mean()))
        in_order = [list(range(i, min(i + avg, len(utts)))) for i in range(0, len(utts), avg)]
        report["batches"] = {"sampler": batch_stats(sampled, utt_spk), "storage_order": batch_stats(in_order, utt_spk)}
    else:
        cpb, per = arg
        sampled = ClassBalancedBatchSampler(train_lab, cpb, per, seed=0).batches()
        n = cpb * per
        in_order = [list(range(i, min(i + n, len(train_lab)))) for i in range(0, len(train_lab), n)]
        k = len(np.unique(train_lab))
        report["batches"] = {"sampler": batch_stats(sampled, train_speakers, train_lab, k),
                             "storage_order": batch_stats(in_order, train_speakers, train_lab, k)}
    return report


def main():
    sex_of = {"librispeech": librispeech_sex(),
              "cremad": {r["ActorID"]: r["Sex"][0] for r in cremad_csv("VideoDemographics.csv")}}
    out = {}
    for task in SAMPLERS:
        out[task] = r = audit_task(task, sex_of)
        s, o = r["batches"]["sampler"], r["batches"]["storage_order"]
        print(f"\n== {task}")
        for split, v in r["splits"].items():
            print(f"  {split:13s} {v['items']:>9,} items  {v['speakers']:>3} speakers (F {v['female']}, M {v['male']})")
        print(f"  speaker overlap {r['speaker_overlap']}  max class-share shift train/test "
              f"{r['max_class_share_shift_train_vs_test']}"
              + (f"  test/dev sessions in train {r['test_sessions_seen_in_train']}/{r['dev_sessions_seen_in_train']}"
                 if "test_sessions_seen_in_train" in r else "")
              + (f"  identical transcripts {r['identical_transcripts']}" if "identical_transcripts" in r else ""))
        print(f"  batches  sampler: {s['distinct_speakers_per_batch']['mean']} speakers/batch, largest share "
              f"{s['largest_speaker_share']['mean']}  |  storage order: {o['distinct_speakers_per_batch']['mean']} "
              f"speakers/batch, largest share {o['largest_speaker_share']['mean']}")
        if "class_share_per_batch" in s:
            print(f"           class share per batch {s['class_share_per_batch']} (storage order "
                  f"{o['class_share_per_batch']}), epoch covers {s['epoch_coverage_of_train']:.0%} of train")
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "splits_audit.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
