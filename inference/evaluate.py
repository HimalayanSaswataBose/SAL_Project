"""Score a trained run on the packaged test set (inference/make_testset.py; public Google Drive copy) with the
training code's own data pipeline and evaluate(): the numbers match the run's results.json (CPU runs in float32,
training evaluated in bfloat16 on GPU, so the last digit can differ).

    python -m inference.evaluate --run RUN_DIR --data TESTSET_DIR [--device cuda] [--split test]

RUN_DIR holds config.json and best.pt: a run folder of the weights repo
(https://huggingface.co/SaswataBose/SAL_Project-weights, checkpoints/<task>/<encoder>/<run>/) or of checkpoints/ in
this repository. The first call rebuilds the model inputs into TESTSET_DIR/_prepared (log-mel from the FLAC audio
with precompute/fbank.py, bit-identical to the training features; pitch tracks as shipped; int16 waveforms for the
waveform encoders); later calls reuse them.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

import common.data as data
from analysis.protocol_models import input_of, load_run
from common.samplers import BucketBatchSampler
from common.trainer import evaluate
from precompute.fbank import fbank

EVAL_FRAMES = {"fbank": 24000, "wave": 8000}   # the batch budgets of the task scripts' evaluation loaders


def prepare(data_dir, cache, corpora):
    """TESTSET_DIR/corpora/<corpus> -> cache/features/<corpus> (fbank.npy, pitch.npy, wave.npy, wave_offsets.npy,
    index.parquet), for the corpora a run needs."""
    for corpus in corpora:
        src = data_dir / "corpora" / corpus / "index.parquet"
        out = cache / "features" / corpus
        if (out / "fbank.npy").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        idx = pd.read_parquet(src)
        n_frames, n_samples = idx["n_frames"].to_numpy(), idx["n_samples"].to_numpy()
        fb = np.lib.format.open_memmap(out / "fbank.npy", mode="w+", dtype=np.float16, shape=(int(n_frames.sum()), 80))
        wv = np.lib.format.open_memmap(out / "wave.npy", mode="w+", dtype=np.int16, shape=(int(n_samples.sum()),))
        offs, fo, wo = [], 0, 0
        for i, row in idx.iterrows():
            x, sr = sf.read(src.parent / row["file"], dtype="int16")
            assert sr == 16000 and len(x) == row["n_samples"], row["file"]
            f = fbank(x)
            assert len(f) == row["n_frames"], row["file"]
            fb[fo:fo + len(f)] = f.astype(np.float16)
            wv[wo:wo + len(x)] = x
            offs.append((wo, len(x)))
            fo, wo = fo + len(f), wo + len(x)
        fb.flush(), wv.flush()
        np.save(out / "wave_offsets.npy", np.array(offs, dtype=np.int64))
        shutil.copy(src.parent / "pitch.npy", out / "pitch.npy")
        idx.to_parquet(out / "index.parquet")
        print(f"prepared {corpus}: {len(idx)} files", flush=True)
    norm = cache / "features" / data.NORM_SOURCE / "stats.json"
    norm.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(data_dir / "norm" / "stats.json", norm)
    if not (cache / "tasks").exists():
        shutil.copytree(data_dir / "tasks", cache / "tasks")


def dataset(cfg, split):
    task, inp = cfg["task"], input_of(cfg)
    kw = {"input": inp} if inp == "wave" else {"use_pitch": bool(cfg.get("use_pitch"))}
    if task == "phoneme_ctc":
        return data.CTCDataset(task, split, **kw), data.collate_ctc, inp
    if task == "phoneme":
        return data.SegmentDataset(task, split, **kw), data.collate_segments, inp
    return data.SpanDataset(task, split, **kw), data.collate_spans, inp


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--split", default="test", help="test (all tasks) or test_utt (speaker_cpc: whole utterances)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    cache = a.data / "_prepared"
    task = json.loads((a.run / "config.json").read_text())["task"]
    meta = json.loads((a.data / "tasks" / task / "meta.json").read_text())
    prepare(a.data, cache, [meta["sources"][a.split]])
    data.FEAT, data.TASKS = cache / "features", cache / "tasks"     # the pipeline now reads the test package
    model, cfg = load_run(a.run, a.device)
    ds, collate, inp = dataset(cfg, a.split)
    loader = torch.utils.data.DataLoader(ds, batch_sampler=BucketBatchSampler(ds.lengths(), EVAL_FRAMES[inp],
                                                                             shuffle=False), collate_fn=collate)
    classes = data.task_meta(cfg["task"])["classes"]
    r = evaluate(model, loader, a.device, classes, torch.nn.CrossEntropyLoss())
    name = {"test": "test", "test_utt": "test_utt"}[a.split]
    if "per" in r:
        print(f"{cfg['task']} {a.run.name}: PER {r['per']:.4f} over {r['phones']} phones")
    else:
        print(f"{cfg['task']} {a.run.name}: accuracy {r['accuracy']:.4f}, macro-F1 {r['macro_f1']:.4f}")
    ref = a.run / "results.json"
    if ref.exists():
        want = json.loads(ref.read_text()).get(name)
        if want:
            key = "per" if "per" in r else "accuracy"
            print(f"results.json ({name}): {key} {want[key]:.4f}")


if __name__ == "__main__":
    main()
