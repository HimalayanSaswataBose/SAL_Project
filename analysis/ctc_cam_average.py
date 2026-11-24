"""Average Grad-CAM per phoneme over the test set, for every capacity (head only ... full rank) of the CTC
phoneme-recognition models with a spectrogram input (the user, 2026-11-21: "average GradCAM charts across models
(full rank to head only) per phoneme over the test set").

Items: up to --per-phone segments of each phoneme from test-clean utterances of at most 10 s (seed 0; every
segment of the rarer phonemes; --per-phone 0 = all 189,327). The same items for every model.

Per item: the phone's pre-softmax logit at the frame where the CTC forced alignment of the reference emits it
(analysis/ctc_attribution.py), one backward pass, and
  cam    Grad-CAM (Selvaraju et al., 2017) at the front end's output: channel weights = the mean gradient, ReLU,
         mapped to 10 ms frames x 80 mel bins through each unit's receptive field. Only the front ends that keep
         a frequency axis have one: the Conformers (19 conv rows / 9 patch rows) and ViT-20ms (7 patch rows).
  hires  HiResCAM (Draelos & Collins, 2020): the same with element-wise gradient x activation.
  gxi    |gradient x input| on the log-mel; for MelHuBERT and TERA, whose first layer is a per-frame linear map
         of the 80 bins (no frequency axis left for a Grad-CAM), this is the frequency-resolved map (HiResCAM at
         the input).
Each map is divided by its total over the utterance (shares of the evidence) and cut to +-W frames around the
segment's centre; per phoneme we keep the sum of those windows, the sum of the per-item frequency profiles inside
the segment, and the input log-mel (normalised) the same way, so the average charts and the average spectrogram
of the sound line up.

    python -m analysis.ctc_cam_average --runs DIR [DIR ...] --out OUT [--per-phone 300] [--gpu-mem-gb 1.6]
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchaudio.functional as taf

from analysis.ctc_attribution import EXIT_DEFERRED, FrontEnd, ctc_logits, frame_map, wait_for_gpu
from analysis.protocol_models import input_of, load_run
from common.data import CTCDataset, SegmentDataset
from encoder.conformer import N_MELS

W = 15  # frames either side of the segment's centre: +-150 ms


def test_sample(per_phone=300, seed=0, max_frames=1000):
    """[(utt, j, start, end, label)]: up to per_phone segments per phoneme (all if per_phone <= 0)."""
    rng = np.random.default_rng(seed)
    ds = SegmentDataset("phoneme", "test")
    n = ds.lengths()
    by_label = {}
    for i in np.flatnonzero(n <= max_frames):
        for j, y in enumerate(ds.segs[i][2]):
            by_label.setdefault(int(y), []).append((i, j))
    items = []
    for y in sorted(by_label):
        g = by_label[y]
        pick = range(len(g)) if per_phone <= 0 or len(g) <= per_phone else sorted(rng.choice(len(g), per_phone, replace=False))
        for k in pick:
            i, j = g[k]
            items.append((int(ds.utts[i]), j, int(ds.segs[i][0][j]), int(ds.segs[i][1][j]), y))
    return items, ds.meta["classes"]


def window(a, c):
    """Rows c-W .. c+W of a (T, ...), zero-padded past the ends; also which rows exist."""
    T = len(a)
    out = np.zeros((2 * W + 1,) + a.shape[1:], np.float64)
    lo, hi = max(0, c - W), min(T, c + W + 1)
    out[lo - (c - W): hi - (c - W)] = a[lo:hi]
    have = np.zeros(2 * W + 1, bool)
    have[lo - (c - W): hi - (c - W)] = True
    return out, have


def out_path(out_dir, cfg, run):
    enc = cfg["encoder"]["name"]
    if cfg["encoder"]["arch"] == "conformer":
        enc = "d1024_L4" if cfg["encoder"]["frontend"] == "fbank" else "d1024_L4_patch"
    return Path(out_dir) / enc / f"{Path(run).name}.npz"


def analyse(run, out_dir, device, items, classes, chunk=4):
    t0 = time.time()
    cfg = json.loads((Path(run) / "config.json").read_text())
    out = out_path(out_dir, cfg, run)
    if out.exists():
        print(f"{run}: done already", flush=True)
        return
    if input_of(cfg) == "wave":
        print(f"{run}: waveform input, no spectrogram; skipped", flush=True)
        return
    model, cfg = load_run(run, device)
    enc = model.encoder
    blank = model.blank
    fe = FrontEnd(enc)
    maps = ("cam", "hires", "gxi") if fe.f_rng is not None else ("gxi",)
    ctc = CTCDataset("phoneme_ctc", "test", input="fbank")
    index = {int(u): k for k, u in enumerate(ctc.utt)}
    K, F, Wn = len(classes), N_MELS, 2 * W + 1
    acc = {m: np.zeros((K, Wn, F)) for m in maps}            # sum over items of the window (shares of the utterance's map)
    prof = {m: np.zeros((K, F)) for m in maps}               # sum over items of the frequency profile inside the segment
    inside = {m: np.zeros(K) for m in maps}                  # sum over items of the share inside the segment +-2 frames
    n_map = {m: np.zeros(K) for m in maps}
    empty = {m: np.zeros(K) for m in maps}
    spec, spec_n = np.zeros((K, Wn, F)), np.zeros((K, Wn))   # the input log-mel, same windows
    spec_in, n_item, dur, n_skip = np.zeros((K, F)), np.zeros(K), np.zeros(K), 0
    by_utt = {}
    for k, it in enumerate(items):
        by_utt.setdefault(it[0], []).append(k)

    def one(u, ks, chunk):
        x_np, ref = ctc[index[u]]
        x_np = np.asarray(x_np, np.float32)
        T = len(x_np)
        x = torch.from_numpy(x_np)
        L = torch.tensor([T])
        with torch.no_grad():
            logits, n = ctc_logits(model, x[None].to(device), L.to(device))
        logits, n = logits[0].float().cpu(), int(n[0])
        try:
            ali, sc = taf.forced_align(torch.log_softmax(logits[:n], -1)[None],
                                       torch.as_tensor(ref, dtype=torch.int32)[None], blank=blank)
            spans = taf.merge_tokens(ali[0], sc[0].exp(), blank=blank)
        except RuntimeError:
            return 0
        tk = {k: spans[items[k][1]].start for k in ks if items[k][1] < len(spans)}
        ks = [k for k in ks if k in tk]
        results = []
        for c0 in range(0, len(ks), chunk):
            part = ks[c0:c0 + chunk]
            xb = x[None].repeat(len(part), 1, 1).to(device).requires_grad_(True)
            with fe:
                lg, _ = ctc_logits(model, xb, L.repeat(len(part)).to(device))
                tgt = torch.stack([lg[b, tk[k], items[k][4]] for b, k in enumerate(part)])
                tgt.sum().backward()
                a, g = fe.maps()
            gx = (xb.grad * xb).detach().abs().cpu().numpy()
            a, g = a.detach().float().cpu(), g.detach().float().cpu()
            for b, k in enumerate(part):
                grids = {"gxi": gx[b][:T, :F].astype(np.float64)}
                if "cam" in maps:
                    ab, gb = a[b], g[b]
                    grids["cam"] = fe.to_grid(torch.relu((ab * gb.mean(dim=(0, 1))).sum(-1)).numpy(), T).astype(np.float64)
                    grids["hires"] = fe.to_grid(torch.relu((ab * gb).sum(-1)).numpy(), T).astype(np.float64)
                results.append((k, grids))
            xb.grad = None
        # accumulate only once the whole utterance went through (an OOM retry must not count items twice)
        for k, grids in results:
            _, j, s, e, y = items[k]
            c = (s + e - 1) // 2
            w, have = window(x_np[:, :F].astype(np.float64), c)
            spec[y] += w
            spec_n[y] += have
            spec_in[y] += x_np[s:e, :F].mean(0)
            n_item[y] += 1
            dur[y] += e - s
            for m, grid in grids.items():
                tot = grid.sum()
                if not tot > 0:
                    empty[m][y] += 1
                    continue
                grid = grid / tot
                acc[m][y] += window(grid, c)[0]
                p = grid[s:e].sum(0)
                prof[m][y] += p / max(p.sum(), 1e-12)
                inside[m][y] += grid[max(0, s - 2): e + 2].sum()
                n_map[m][y] += 1
        return len(results)

    done = 0
    for u, ks in by_utt.items():
        c = chunk
        while True:
            try:
                done += one(u, ks, c)
                break
            except torch.cuda.OutOfMemoryError:  # the GPU is shared with a training run: smaller batches
                torch.cuda.empty_cache()
                if c == 1:
                    n_skip += len(ks)
                    print(f"utterance {u}: out of GPU memory even one copy at a time; skipped", flush=True)
                    break
                c = max(1, c // 2)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"spec": spec, "spec_n": spec_n, "spec_in": spec_in, "n_item": n_item, "dur": dur,
              "classes": np.array(classes)}
    for m in maps:
        arrays.update({f"{m}_acc": acc[m].astype(np.float32), f"{m}_prof": prof[m], f"{m}_inside": inside[m],
                       f"{m}_n": n_map[m], f"{m}_empty": empty[m]})
    np.savez_compressed(out, **arrays)
    summary = {"run": Path(run).name, "encoder": out.parent.name, "mode": cfg["mode"], "items": len(items),
               "analysed": int(done), "skipped_oom": int(n_skip), "maps": list(maps), "seconds": time.time() - t0}
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print(f"{run}: {done} of {len(items)} items, {n_skip} skipped (memory), maps {maps}; {summary['seconds']:.0f} s",
          flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--per-phone", type=int, default=300)
    p.add_argument("--max-items", type=int, default=None, help="first n items only (testing)")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--gpu-mem-gb", type=float, default=None)
    p.add_argument("--wait-min", type=float, default=20)
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    items, classes = test_sample(a.per_phone)
    if a.max_items:
        items = items[:a.max_items]
    print(f"{len(items)} items", flush=True)
    for run in a.runs:
        if a.gpu_mem_gb and a.device.startswith("cuda") and not wait_for_gpu(a.gpu_mem_gb, a.wait_min):
            print(f"{run}: less than {a.gpu_mem_gb} GB free on the GPU for {a.wait_min} min; deferred", flush=True)
            sys.exit(EXIT_DEFERRED)
        try:
            analyse(run, a.out, a.device, items, classes, a.chunk)
        except Exception as e:  # one broken run must not stop the others
            print(f"{run}: FAILED {type(e).__name__}: {e}", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
