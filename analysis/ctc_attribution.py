"""Phoneme-level interpretability of the CTC phoneme-recognition models: the Phase 1 phoneme analysis
(analysis/attribution.py; PROJECT_REPORT.md 5.6.2) replicated on every architecture of the one-to-one
protocol, our Conformers and the baselines (the user, 2026-11-21), with Grad-CAM as the common method.

Items: the Phase 1 phoneme test sample (40 segments per phone, seed 0, utterances of at most 10 s; 1,558
segments of test-clean). Its segments are the CTC references' phones one to one (the same MFA alignment with
[SIL] / [UNK] removed: 189,327 segments, 189,327 reference phones), so sampled segment j of utterance u is
phone j of u's reference, with its true boundaries.

Per model, on whole test utterances:
  alignment  CTC forced alignment of the reference (torchaudio forced_align): the encoder frame t_j where
             phone j is emitted, its time against the MFA segment, and whether greedy decoding emits the
             phone within 50 ms of its segment ("recognised").
  target     the phone's pre-softmax logit at t_j.
  Grad-CAM   (Selvaraju et al., 2017) at the front end's output, the last representation before the sequence
             model mixes time: time x frequency where the front end keeps a frequency axis (the Conformers'
             conv rows or patches, ViT's patches), time only otherwise (HuBERT's convolutions, MelHuBERT's and
             TERA's input maps). Channel weights: the mean gradient over valid cells; ReLU; mapped back to
             10 ms frames (and mel bins) through each unit's receptive field.
  grad x input  from the same backward pass (log-mel cells; waveform samples summed per 10 ms frame).
  IG         optional (--ig-steps n): Integrated Gradients from the blur baseline (log-mel, Phase 1's
             faithful baseline) or, for waveforms, from Gaussian noise at the RMS of the item's quietest 10%
             of 10 ms frames (the waveform analogue of the silence baseline); completeness gap kept.
  occlusion  as Phase 1: the phone's frames, or everything but the phone +-2 frames, set to the training
             mean (log-mel 0) or to silence (waveform 0); is the phone still emitted within 50 ms?
  deletion   faithfulness of each map (Petsiuk et al., 2018): the utterance's top 10% frames by the map set
             to the mean / silence, against the same number of random frames; drop of the target logit.

    python -m analysis.ctc_attribution --runs DIR [DIR ...] --out OUT [--device cuda] [--ig-steps 32]

Each DIR holds a run's config.json and best.pt (analysis/protocol_models.py). Writes OUT/<encoder>/<run>.npz
(per item) and .json (summary); analysis/ctc_attribution_report.py tabulates them.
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

from analysis.attribution import CONTEXT_BINS, baseline_for
from analysis.protocol_models import input_of, load_run
from common.data import CTCDataset, SegmentDataset
from encoder.conformer import N_MELS

HOP = 160          # waveform samples per 10 ms frame
TOL = 5            # 50 ms: "emitted near its segment"
DELETE = 0.10      # share of frames removed in the deletion test
N_EXAMPLES = 2     # full maps kept per phone group
MAPS = ("cam", "hires", "layercam", "gxi", "ig")


# ------------------------------------------------------------------ items

def phase1_sample(per_phone=40, seed=0, max_frames=1000):
    """The Phase 1 sample (analysis/attribution.sample_items, segment kind): [(utt, j, start, end, label)]."""
    rng = np.random.default_rng(seed)
    ds = SegmentDataset("phoneme", "test")
    n = ds.lengths()
    pool = [(i, j, int(y)) for i in np.flatnonzero(n <= max_frames) for j, y in enumerate(ds.segs[i][2])]
    by_label = {}
    for it in pool:
        by_label.setdefault(it[2], []).append(it)
    chosen = []
    for y in sorted(by_label):
        group = by_label[y]
        chosen += [group[k] for k in sorted(rng.choice(len(group), min(per_phone, len(group)), replace=False))]
    return [(int(ds.utts[i]), j, int(ds.segs[i][0][j]), int(ds.segs[i][1][j]), y) for i, j, y in chosen], ds.meta["classes"]


# ------------------------------------------------------------------ model pieces

def ctc_logits(model, x, lengths):
    """Pre-softmax CTC logits (B, T', 40) and encoder lengths, as CTCHead computes them."""
    h, n, layers = model.encoder(x, lengths, return_layers=True)
    head = model.decoder
    if head.layer_weights is not None:
        w = torch.softmax(head.layer_weights.float(), 0)
        h = sum(wi * l.float() for wi, l in zip(w, layers))
    return head.out(h.float()), n


def frame_map(enc):
    """Encoder frame j <-> 10 ms frame rate * j + offset (its centre)."""
    lm = getattr(enc, "label_map", None)
    if lm is not None:
        return lm
    return (4, 3) if type(enc).__name__ == "Conformer" else (getattr(enc, "rate", 1), 0)


class FrontEnd:
    """Grabs the front end's output A as (B, T_f, F, C) with its gradient, and maps (T_f, F) cells to the
    10 ms frames and mel bins they see. F = 1 for front ends without a frequency axis."""

    def __init__(self, enc):
        self.enc, self.store, name = enc, {}, type(enc).__name__
        self.f_rng = None
        if name == "Conformer":
            sub = enc.subsample
            patch = type(sub).__name__ == "PatchEmbedding4"
            nf = sub.n_freq if patch else ((N_MELS - 1) // 2 - 1) // 2
            self.module, self.pre = sub.out, True
            self.shape = (lambda a: a.view(*a.shape[:2], nf, -1)) if patch else \
                (lambda a: a.view(*a.shape[:2], -1, nf).transpose(2, 3))
            self.t_rng = lambda j: (4 * j, 4 * j + 7)
            self.f_rng = (lambda f: (8 * f, 8 * f + 16)) if patch else (lambda f: (4 * f, 4 * f + 7))
        elif name == "HubertEncoder":
            self.module, self.pre, self.shape = enc.model.feature_extractor, False, lambda t: t.unsqueeze(2)
            self.t_rng = lambda j: (2 * j, 2 * j + 3)   # samples 320j .. 320j + 399
        elif name == "HubertMelEncoder":
            self.module, self.pre, self.shape = enc.mel_proj, False, lambda t: t.unsqueeze(2)
            self.t_rng = lambda j: (2 * j, 2 * j + 2)
        elif name == "TeraEncoder":
            s = enc.stack
            self.module, self.pre, self.shape = enc.input, False, lambda t: t.unsqueeze(2)
            self.t_rng = lambda j: (s * j, s * j + s)
        elif name == "ViTFrameEncoder":
            self.module, self.pre, self.shape = enc.proj, False, lambda t: t.permute(0, 3, 2, 1)
            left = (enc.patch - enc.step) // 2
            self.t_rng = lambda j: (enc.step * j - left, enc.step * j - left + enc.patch)
            self.f_rng = lambda f: (10 * f, 10 * f + 16)
        elif name == "ConformerOn" and enc.arch.startswith("conformer_hubertfe"):
            self.module, self.pre, self.shape = enc.front, False, lambda t: t.unsqueeze(2)
            self.t_rng = lambda j: (2 * j, 2 * j + 3)
        else:
            raise NotImplementedError(name)

    def __enter__(self):
        def grab(t):
            if t.requires_grad:
                t.retain_grad()
            self.store["a"] = t
        if self.pre:
            self.handle = self.module.register_forward_pre_hook(lambda m, inp: grab(inp[0]))
        else:
            self.handle = self.module.register_forward_hook(
                lambda m, inp, out: grab(out[0] if isinstance(out, tuple) else out))
        return self

    def __exit__(self, *exc):
        self.handle.remove()

    def maps(self):
        """The grabbed output A and its gradient, each (B, T_f, F, C)."""
        a = self.store["a"]
        return self.shape(a), self.shape(a.grad)

    def to_grid(self, cam, T):
        """(T_f, F) -> (T, 80) if the front end has a frequency axis, else (T,); averages over covering units."""
        tf, nf = cam.shape
        two_d = self.f_rng is not None and nf > 1
        out = np.zeros((T, N_MELS) if two_d else T, np.float64)
        cover = np.zeros_like(out)
        for j in range(tf):
            lo, hi = self.t_rng(j)
            lo, hi = max(lo, 0), min(hi, T)
            if lo >= hi:
                continue
            if two_d:
                for f in range(nf):
                    b0, b1 = self.f_rng(f)
                    out[lo:hi, b0:min(b1, N_MELS)] += cam[j, f]
                    cover[lo:hi, b0:min(b1, N_MELS)] += 1
            else:
                out[lo:hi] += cam[j].sum()
                cover[lo:hi] += 1
        return np.divide(out, cover, out=np.zeros_like(out), where=cover > 0).astype(np.float32)


# ------------------------------------------------------------------ helpers

def emissions(logits, n, blank, rate, off):
    """Greedy decoding: [(token, 10 ms time of its first frame)]."""
    a = logits[:n].argmax(-1).tolist()
    return [(t, rate * k + off) for k, t in enumerate(a) if t != blank and (k == 0 or a[k - 1] != t)]


def detected(ems, y, s, e):
    return any(t == y and s - TOL <= t10 < e + TOL for t, t10 in ems)


def temporal(profile, s, e):
    """Phase 1's temporal bins (analysis.attribution.summarise): [[mass, frames]] for inside the segment,
    1-5, 6-15, 16-30 and > 30 frames from it, of a profile normalised to 1."""
    p = profile / max(profile.sum(), 1e-12)
    idx = np.arange(len(p))
    dist = np.maximum(np.maximum(s - idx, idx - (e - 1)), 0)
    return [[p[(dist >= lo) & (dist <= hi)].sum(), ((dist >= lo) & (dist <= hi)).sum()] for lo, hi in CONTEXT_BINS]


def point(profile, s, e):
    """Pointing game: the profile's maximum lies within 50 ms of the segment."""
    k = int(np.argmax(profile))
    return s - TOL <= k < e + TOL


def seg_bands(grid, s, e):
    if grid.ndim == 1:
        return np.full(N_MELS, np.nan, np.float32)
    w = np.abs(grid[max(0, s - 2): e + 2]).sum(0)
    return (w / max(w.sum(), 1e-12)).astype(np.float32)


def quiet_noise(wave, rng):
    """Waveform baseline: Gaussian noise at the RMS of the item's quietest 10% of 10 ms frames."""
    n = len(wave) // HOP
    rms = np.sqrt((wave[: n * HOP].reshape(n, HOP) ** 2).mean(1) + 1e-12)
    level = np.sort(rms)[: max(1, n // 10)].mean()
    return (rng.standard_normal(len(wave)) * level).astype(np.float32)


def blank_frames(x, frames, wave):
    """x with the given 10 ms frames set to the mean (log-mel) or silence (waveform)."""
    y = x.clone()
    if wave:
        for f in frames:
            y[f * HOP:(f + 1) * HOP] = 0
    else:
        y[frames] = 0
    return y


# ------------------------------------------------------------------ one model

def analyse(run, out_dir, device, ig_steps, max_items=None, chunk=8, ig_per_phone=None):
    t0 = time.time()
    model, cfg = load_run(run, device)
    wave = input_of(cfg) == "wave"
    enc = model.encoder
    rate, off = frame_map(enc)
    items, classes = phase1_sample()
    if max_items:
        items = items[:max_items]
    ctc = CTCDataset("phoneme_ctc", "test", input="wave" if wave else "fbank")
    fb = ctc if not wave else CTCDataset("phoneme_ctc", "test", input="fbank")
    index = {int(u): k for k, u in enumerate(ctc.utt)}
    blank = model.blank
    by_utt = {}
    for k, it in enumerate(items):
        by_utt.setdefault(it[0], []).append(k)
    N = len(items)
    rank_in_phone, seen = np.zeros(N, int), {}
    for k, it in enumerate(items):  # IG on the first ig_per_phone sampled items of each phone (it is the costly map)
        rank_in_phone[k] = seen.get(it[4], 0)
        seen[it[4]] = rank_in_phone[k] + 1
    res = {"spike_t10": np.full(N, np.nan, np.float32), "logit": np.full(N, np.nan, np.float32),
           "del_rand": np.full(N, np.nan, np.float32), "ig_gap": np.full(N, np.nan, np.float32),
           "seg_spectrum": np.full((N, N_MELS), np.nan, np.float32)}
    for key in ("spike_inside", "recognised", "occ_phone", "occ_context"):
        res[key] = np.zeros(N, bool)
    for m in MAPS:
        res[f"{m}_temporal"] = np.full((N, len(CONTEXT_BINS), 2), np.nan, np.float32)
        res[f"{m}_bands"] = np.full((N, N_MELS), np.nan, np.float32)
        res[f"{m}_point"], res[f"{m}_empty"] = np.zeros(N, bool), np.zeros(N, bool)
        res[f"del_{m}"] = np.full(N, np.nan, np.float32)
    examples, kept_groups = {}, {}
    rng = np.random.default_rng(0)
    fe = FrontEnd(enc)
    def one(u, ks, chunk):
        x_np, ref = ctc[index[u]]
        mel_np = x_np if not wave else fb[index[u]][0]
        T = len(mel_np)
        x = torch.from_numpy(np.asarray(x_np, np.float32))
        L = torch.tensor([len(x)])
        # ---- intact forward, forced alignment, greedy emissions
        with torch.no_grad():
            logits, n = ctc_logits(model, x[None].to(device), L.to(device))
        logits, n = logits[0].float().cpu(), int(n[0])
        ems = emissions(logits, n, blank, rate, off)
        try:
            ali, sc = taf.forced_align(torch.log_softmax(logits[:n], -1)[None], torch.as_tensor(ref, dtype=torch.int32)[None],
                                       blank=blank)
            spans = taf.merge_tokens(ali[0], sc[0].exp(), blank=blank)  # its default blank is 0 (= AA here)
        except RuntimeError:
            spans = None
        tk = {}
        for k in ks:
            _, j, s, e, y = items[k]
            res["seg_spectrum"][k] = mel_np[s:e, :N_MELS].mean(0)
            res["recognised"][k] = detected(ems, y, s, e)
            if spans is None or j >= len(spans):
                continue
            t = spans[j].start
            tk[k] = t
            t10 = rate * t + off
            res["spike_t10"][k] = t10
            res["spike_inside"][k] = s - 2 <= t10 < e + 2
        ks = [k for k in ks if k in tk]
        if not ks:
            return
        # ---- Grad-CAM and grad x input: one copy of the utterance per target
        for c0 in range(0, len(ks), chunk):
            part = ks[c0:c0 + chunk]
            xb = x[None].repeat(len(part), *([1] * x.dim())).to(device).requires_grad_(True)
            with fe:
                lg, _ = ctc_logits(model, xb, L.repeat(len(part)).to(device))
                tgt = torch.stack([lg[b, tk[k], items[k][4]] for b, k in enumerate(part)])
                tgt.sum().backward()
                a, g = fe.maps()
            gx = (xb.grad * xb).detach().cpu().numpy()
            a, g = a.detach().float().cpu(), g.detach().float().cpu()
            for b, k in enumerate(part):
                _, j, s, e, y = items[k]
                res["logit"][k] = float(tgt[b])
                ab, gb = a[b], g[b]                                          # (T_f, F, C)
                cams = {"cam": torch.relu((ab * gb.mean(dim=(0, 1))).sum(-1)),  # Grad-CAM: channel weights = mean gradient
                        "hires": torch.relu((ab * gb).sum(-1)),                 # HiResCAM: element-wise gradient x activation
                        "layercam": torch.relu((ab * torch.relu(gb)).sum(-1))}  # LayerCAM: positive gradients only
                grids = {m: fe.to_grid(c.numpy(), T) for m, c in cams.items()}
                if wave:
                    grids["gxi"] = np.abs(gx[b][: T * HOP]).reshape(T, HOP).sum(1)
                else:
                    grids["gxi"] = np.abs(gx[b][:T])
                maps = {}
                for m, grid in grids.items():
                    prof = grid.sum(1) if grid.ndim == 2 else grid
                    res[f"{m}_empty"][k] = not prof.sum() > 0   # e.g. every weighted channel negative: no evidence shown
                    if res[f"{m}_empty"][k]:
                        continue
                    res[f"{m}_temporal"][k] = temporal(prof, s, e)
                    res[f"{m}_point"][k] = point(prof, s, e)
                    res[f"{m}_bands"][k] = seg_bands(grid, s, e)
                    maps[m] = prof
                group = phone_group(classes[y])
                if kept_groups.get(group, 0) < N_EXAMPLES:
                    kept_groups[group] = kept_groups.get(group, 0) + 1
                    for m, grid in grids.items():
                        examples[f"ex{k}_{m}"] = grid.astype(np.float16)
                    examples[f"ex{k}_mel"] = mel_np[:, :N_MELS].astype(np.float16)
                res.setdefault("_maps", {})[k] = maps
            xb.grad = None
        # ---- IG (optional)
        if ig_steps:
            nodes = (np.arange(ig_steps) + 0.5) / ig_steps
            base = (torch.from_numpy(quiet_noise(np.asarray(x_np, np.float32), rng)) if wave
                    else torch.from_numpy(baseline_for(np.asarray(x_np, np.float32), "blur")))
            for k in ks:
                if ig_per_phone is not None and rank_in_phone[k] >= ig_per_phone:
                    continue
                _, j, s, e, y = items[k]
                total = torch.zeros_like(x)
                for c0 in range(0, ig_steps, chunk):
                    al = torch.tensor(nodes[c0:c0 + chunk], dtype=torch.float32)
                    shape = (len(al),) + (1,) * x.dim()
                    xb = (base[None] + al.view(shape) * (x - base)[None]).to(device).requires_grad_(True)
                    lg, _ = ctc_logits(model, xb, L.repeat(len(al)).to(device))
                    lg[:, tk[k], y].sum().backward()
                    total += xb.grad.detach().cpu().sum(0)
                ig = ((x - base) * total / ig_steps).numpy()
                with torch.no_grad():
                    f0 = float(ctc_logits(model, base[None].to(device), L.to(device))[0][0, tk[k], y])
                gap = abs(ig.sum() - (res["logit"][k] - f0)) / max(1e-6, abs(res["logit"][k] - f0))
                res["ig_gap"][k] = gap
                if wave:
                    igt = np.abs(ig[: T * HOP]).reshape(T, HOP).sum(1)
                    ig_grid = igt
                else:
                    ig_grid = np.abs(ig[:T])
                    igt = ig_grid.sum(1)
                res["ig_temporal"][k] = temporal(igt, s, e)
                res["ig_point"][k] = point(igt, s, e)
                res["ig_bands"][k] = seg_bands(ig_grid, s, e)
                res["_maps"][k]["ig"] = igt
        # ---- occlusion and deletion: forward passes only
        variants = []
        for k in ks:
            _, j, s, e, y = items[k]
            keep = np.zeros(T, bool)
            keep[max(0, s - 2): e + 2] = True
            variants.append((k, "occ_phone", blank_frames(x, list(range(s, e)), wave)))
            variants.append((k, "occ_context", blank_frames(x, list(np.flatnonzero(~keep)), wave)))
            m = max(1, int(round(DELETE * T)))
            for name, prof in res["_maps"][k].items():
                variants.append((k, f"del_{name}", blank_frames(x, list(np.argsort(-prof)[:m]), wave)))
            variants.append((k, "del_rand", blank_frames(x, list(rng.choice(T, m, replace=False)), wave)))
        with torch.no_grad():
            for c0 in range(0, len(variants), chunk):
                part = variants[c0:c0 + chunk]
                xb = torch.stack([v[2] for v in part]).to(device)
                lg, nn_ = ctc_logits(model, xb, L.repeat(len(part)).to(device))
                lg = lg.float().cpu()
                for b, (k, name, _) in enumerate(part):
                    _, j, s, e, y = items[k]
                    if name.startswith("occ"):
                        res[name][k] = detected(emissions(lg[b], int(nn_[b]), blank, rate, off), y, s, e)
                    else:
                        res[name][k] = res["logit"][k] - float(lg[b, tk[k], y])
        for k in ks:
            res["_maps"].pop(k, None)

    for u, ks in by_utt.items():
        c = chunk
        while True:
            try:
                one(u, ks, c)
                break
            except torch.cuda.OutOfMemoryError:  # the GPU is shared with a training run: smaller batches
                for k in ks:
                    res.get("_maps", {}).pop(k, None)
                torch.cuda.empty_cache()
                if c == 1:
                    print(f"utterance {u}: out of GPU memory even one copy at a time; skipped", flush=True)
                    break
                c = max(1, c // 2)
    res.pop("_maps", None)
    meta = np.array([it for it in items], np.int32)
    out = Path(out_dir) / cfg["encoder"]["name"] / Path(run).name
    if cfg["encoder"]["arch"] == "conformer":
        out = Path(out_dir) / ("d1024_L4" if cfg["encoder"]["frontend"] == "fbank" else "d1024_L4_patch") / Path(run).name
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix(".npz"), items=meta, **res, **examples)
    summary = summarise(res, cfg, fe.f_rng is not None, time.time() - t0)
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print(f"{run}: {N} items, recognised {summary['recognised']:.3f}, spike inside {summary['spike_inside']:.3f}, "
          f"pointing: Grad-CAM {summary.get('cam_point')}, HiResCAM {summary.get('hires_point')}, "
          f"LayerCAM {summary.get('layercam_point')}, grad x input {summary.get('gxi_point')}; {summary['seconds']:.0f} s", flush=True)
    return summary


def phone_group(p):
    from common.phonetics import VOWELS
    if p in VOWELS:
        return "vowel"
    if p in ("S", "Z", "SH", "ZH"):
        return "sibilant"
    if p in ("M", "N", "NG"):
        return "nasal"
    if p in ("P", "B", "T", "D", "K", "G"):
        return "stop"
    return "other"


def density(temp):
    """Phase 1's table: mass per frame relative to an even spread over the utterance, per bin; share > 300 ms."""
    temp = temp[~np.isnan(temp[:, 0, 0])]
    total = temp[:, :, 1].sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        dens = temp[:, :, 0] / np.maximum(temp[:, :, 1], 1) * total
    return [float(np.nanmean(dens[:, b])) for b in range(temp.shape[1])], float(np.nanmean(temp[:, -1, 0]))


def summarise(res, cfg, two_d, seconds):
    ok = ~np.isnan(res["spike_t10"])
    s = {"task": cfg["task"], "arch": cfg["encoder"]["arch"], "mode": cfg["mode"], "rank": cfg["rank"],
         "frontend": cfg["encoder"].get("frontend"), "items": int(len(ok)), "aligned": int(ok.sum()),
         "recognised": float(res["recognised"].mean()), "spike_inside": float(res["spike_inside"][ok].mean()),
         "time_frequency_cam": two_d, "seconds": seconds}
    for m in MAPS:
        if np.isnan(res[f"{m}_temporal"]).all():
            continue
        s[f"{m}_empty"] = float(res[f"{m}_empty"][ok].mean())
        d, far = density(res[f"{m}_temporal"])
        s[f"{m}_density"], s[f"{m}_far_share"] = d, far
        has = ok & ~np.isnan(res[f"{m}_temporal"][:, 0, 0])
        s[f"{m}_point"] = float(res[f"{m}_point"][has].mean()) if has.any() else None
        dl = res[f"del_{m}"][ok]
        s[f"del_{m}"] = float(np.nanmean(dl))
    s["del_rand"] = float(np.nanmean(res["del_rand"][ok]))
    s["occ_phone"], s["occ_context"] = float(res["occ_phone"][ok].mean()), float(res["occ_context"][ok].mean())
    if not np.isnan(res["ig_gap"]).all():
        s["ig_gap_median"] = float(np.nanmedian(res["ig_gap"]))
    return s


EXIT_DEFERRED = 3


def wait_for_gpu(gb, minutes):
    """Cap this process at gb GB of the device and wait until that much (+ 0.1 GB) is free. True when it is."""
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(1.0, gb * 2 ** 30 / total))
    end = time.time() + 60 * minutes
    while True:
        free, _ = torch.cuda.mem_get_info()
        if free >= (gb + 0.1) * 2 ** 30:  # measured after this process made its own CUDA context
            return True
        if time.time() > end:
            return False
        time.sleep(30)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--ig-steps", type=int, default=0)
    p.add_argument("--max-items", type=int, default=None, help="first n sampled items only (testing)")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--chunk", type=int, default=8, help="utterance copies per forward pass")
    p.add_argument("--gpu-mem-gb", type=float, default=None,
                   help="share the GPU with another process: cap this one's memory, wait for this much free")
    p.add_argument("--wait-min", type=float, default=30)
    p.add_argument("--ig-per-phone", type=int, default=None, help="IG on the first n sampled items of each phone only")
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    for run in a.runs:
        out = Path(a.out)
        if a.gpu_mem_gb and a.device.startswith("cuda") and not wait_for_gpu(a.gpu_mem_gb, a.wait_min):
            print(f"{run}: less than {a.gpu_mem_gb} GB free on the GPU for {a.wait_min} min; deferred", flush=True)
            sys.exit(EXIT_DEFERRED)
        try:
            analyse(run, out, a.device, a.ig_steps, a.max_items, a.chunk, a.ig_per_phone)
        except Exception as e:  # one broken run must not stop the others
            print(f"{run}: FAILED {type(e).__name__}: {e}", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # give the shared GPU back before waiting for room for the next model


if __name__ == "__main__":
    main()
