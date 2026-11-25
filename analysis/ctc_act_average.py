"""Activation-only control for the average maps of analysis/ctc_cam_average.py (proposed 2026-11-21, started on the
user's go-ahead 2026-11-25: "push the activation only control now").

HiResCAM is relu(sum_c A_c * dy/dA_c) at the front end's output A. For head only and LoRA, that front end is frozen
(the Conformers' random W0 convs / patch projection, ViT-20ms's pretrained patch projection), so a sharp map at low
capacity may only be the spectrum passed through A, not evidence the model learned to use. The control drops the
gradient and keeps the activation:
  act    relu(sum_c A_c)    HiResCAM with the gradient set to 1
  anorm  ||A||_2 over the channels: the activation's magnitude (the patch projections are linear, so A is signed)
mapped to 10 ms frames x 80 mel bins through each unit's receptive field exactly as cam_avg maps its Grad-CAMs.
The map does not depend on the target phone, so one forward pass per utterance (no backward) serves all its items.

Same items as cam_avg (test_sample, same seed), same CTC forced alignment (an item cam_avg dropped because the
alignment failed is dropped here too), same normalisation (share of the utterance's map), windows (+-W frames around
the segment's centre), profiles and inside shares. Output: OUT/<encoder>/<run>.npz with the cam_avg keys for the
maps act and anorm, so ctc_cam_average_report can merge it with the cam_avg file of the same run.

    python -m analysis.ctc_act_average --runs DIR [DIR ...] --out OUT [--per-phone 300]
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

from analysis.ctc_attribution import FrontEnd, ctc_logits
from analysis.ctc_cam_average import W, out_path, test_sample, window
from analysis.protocol_models import input_of, load_run
from common.data import CTCDataset
from encoder.conformer import N_MELS

MAPS = ("act", "anorm")


def analyse(run, out_dir, device, items, classes):
    t0 = time.time()
    cfg = json.loads((Path(run) / "config.json").read_text())
    out = out_path(out_dir, cfg, run)
    if out.exists():
        print(f"{run}: done already", flush=True)
        return
    if input_of(cfg) == "wave":
        print(f"{run}: waveform input; skipped", flush=True)
        return
    model, cfg = load_run(run, device)
    model.eval()
    fe = FrontEnd(model.encoder)
    if fe.f_rng is None:
        print(f"{run}: front end without a frequency axis; skipped", flush=True)
        return
    blank = model.blank
    ctc = CTCDataset("phoneme_ctc", "test", input="fbank")
    index = {int(u): k for k, u in enumerate(ctc.utt)}
    K, F, Wn = len(classes), N_MELS, 2 * W + 1
    acc = {m: np.zeros((K, Wn, F)) for m in MAPS}
    prof = {m: np.zeros((K, F)) for m in MAPS}
    inside = {m: np.zeros(K) for m in MAPS}
    n_map = {m: np.zeros(K) for m in MAPS}
    empty = {m: np.zeros(K) for m in MAPS}
    spec, spec_n = np.zeros((K, Wn, F)), np.zeros((K, Wn))
    spec_in, n_item, dur = np.zeros((K, F)), np.zeros(K), np.zeros(K)
    by_utt = {}
    for k, it in enumerate(items):
        by_utt.setdefault(it[0], []).append(k)
    front = {}  # the front end of head only: to check that LoRA leaves it as it is
    done = 0
    for u, ks in by_utt.items():
        x_np, ref = ctc[index[u]]
        x_np = np.asarray(x_np, np.float32)
        T = len(x_np)
        x = torch.from_numpy(x_np)
        with torch.no_grad(), fe:
            logits, n = ctc_logits(model, x[None].to(device), torch.tensor([T]).to(device))
            a = fe.shape(fe.store["a"])[0].float().cpu()  # (T_f, F_f, C)
        logits, n = logits[0].float().cpu(), int(n[0])
        if len(front) < 3:  # the same first utterances for every model, whatever its alignment
            front[str(u)] = a.sum().item()
        try:
            ali, sc = taf.forced_align(torch.log_softmax(logits[:n], -1)[None],
                                       torch.as_tensor(ref, dtype=torch.int32)[None], blank=blank)
            spans = taf.merge_tokens(ali[0], sc[0].exp(), blank=blank)
        except RuntimeError:
            continue
        ks = [k for k in ks if items[k][1] < len(spans)]
        if not ks:
            continue
        grids = {"act": fe.to_grid(torch.relu(a.sum(-1)).numpy(), T).astype(np.float64),
                 "anorm": fe.to_grid(a.norm(dim=-1).numpy(), T).astype(np.float64)}
        tot = {m: g.sum() for m, g in grids.items()}
        for k in ks:
            _, j, s, e, y = items[k]
            c = (s + e - 1) // 2
            w, have = window(x_np[:, :F].astype(np.float64), c)
            spec[y] += w
            spec_n[y] += have
            spec_in[y] += x_np[s:e, :F].mean(0)
            n_item[y] += 1
            dur[y] += e - s
            for m, grid in grids.items():
                if not tot[m] > 0:
                    empty[m][y] += 1
                    continue
                g = grid / tot[m]
                acc[m][y] += window(g, c)[0]
                p = g[s:e].sum(0)
                prof[m][y] += p / max(p.sum(), 1e-12)
                inside[m][y] += g[max(0, s - 2): e + 2].sum()
                n_map[m][y] += 1
            done += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"spec": spec, "spec_n": spec_n, "spec_in": spec_in, "n_item": n_item, "dur": dur,
              "classes": np.array(classes)}
    for m in MAPS:
        arrays.update({f"{m}_acc": acc[m].astype(np.float32), f"{m}_prof": prof[m], f"{m}_inside": inside[m],
                       f"{m}_n": n_map[m], f"{m}_empty": empty[m]})
    np.savez_compressed(out, **arrays)
    summary = {"run": Path(run).name, "encoder": out.parent.name, "mode": cfg["mode"], "items": len(items),
               "analysed": int(done), "maps": list(MAPS), "front_end_checksum": front,
               "seconds": time.time() - t0}
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print(f"{run}: {done} of {len(items)} items; {summary['seconds']:.0f} s", flush=True)



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--per-phone", type=int, default=300)
    p.add_argument("--max-items", type=int, default=None, help="first n items only (testing)")
    p.add_argument("--threads", type=int, default=None)
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    items, classes = test_sample(a.per_phone)
    if a.max_items:
        items = items[:a.max_items]
    print(f"{len(items)} items", flush=True)
    failed = 0
    for run in a.runs:
        try:
            analyse(run, a.out, a.device, items, classes)
        except Exception as e:  # one broken run must not stop the others
            failed += 1
            print(f"{run}: FAILED {type(e).__name__}: {e}", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
