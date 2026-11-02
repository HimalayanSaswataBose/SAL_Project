"""Input attribution: what in the input (time x mel frequency, pitch) drives each prediction.

    python -m analysis.attribution phoneme --frontend fbank --models head,lora_r8,lora_r256,full
    python -m analysis.attribution emotion --smoke --device cpu      # 2 items per class, 4 IG steps

Every explanation is for the class the model predicts, at the best dev checkpoint of a run
(base condition). Three established methods:

  Integrated Gradients (Sundararajan et al., 2017) on the normalised input, the 80 log-mel bins
      plus the 2 pitch channels where a task uses them. The baseline is the all-zero input, which
      after normalisation is the training-mean frame (and mean pitch). m midpoint-rule steps; the
      completeness gap |sum(IG) - (f(x) - f(0))| / |f(x) - f(0)| is kept for every item.
  Grad-CAM (Selvaraju et al., 2017) at the last front-end layer that still has a frequency axis:
      the input of `subsample.out`. That is the second conv's ReLU output for fbank (19 frequency
      rows) and the 9 frequency patches for patch. alpha_c is the mean gradient over valid time and
      frequency; ReLU(sum_c alpha_c A_c) is mapped back to input frames and mel bins through each
      unit's receptive field (frames 4t..4t+6; bins 4f..4f+6 for fbank, 8f..8f+15 for patch).
      It sees the mel input only: the pitch branch joins after the front end.
  Occlusion (Zeiler and Fergus, 2014): mel bands, the pitch channels, or time regions are set to the
      baseline (0), and the change in the predicted class's score and in accuracy is recorded.

Scores are pre-softmax: logits, or cosines for speaker ID's cosine decoder. Outputs, per run:
<out>/<task>/<encoder dir>/<model>.npz (per-item summaries + a few full maps) and .json (aggregates).
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from common.cli import encoder_dir
from common.data import SegmentDataset, SpanDataset, task_meta
from common.lora import configure_encoder
from common.model import TaskModel, encoder_span, mean_std, segment_mean
from encoder.build import build_encoder, fingerprint
from encoder.conformer import N_MELS, SUBSAMPLING

ROOT = Path(__file__).resolve().parents[1]
TASKS = {  # kind, pitch input, run-name suffix after _s0
    "phoneme": ("segment", False, ""),
    "intonation": ("utterance", True, "_pitch_lr3e-4"),
    "emotion": ("utterance", True, "_pitch_lr3e-4"),
    "speaker_id": ("utterance", False, "_lr3e-4"),
}
MEL_BANDS = [(i, i + 10) for i in range(0, 80, 10)]  # 8 occlusion bands of 10 mel bins
CONTEXT_BINS = [(0, 0), (1, 5), (6, 15), (16, 30), (31, 10 ** 6)]  # phoneme: frames from the segment (0 = inside)
FINAL = 30  # intonation label window: the phrase's final 300 ms (precompute/labels.py)
N_EXAMPLES = 3  # full maps kept per class
MAX_EXAMPLES = {"speaker_id": 12}  # and at most this many in total


def mel_centres_hz(n=80, low=20.0, high=8000.0):
    """Centre frequencies of the Kaldi mel bins (precompute/fbank.py)."""
    mel = lambda f: 1127.0 * math.log(1 + f / 700.0)
    lo, hi = mel(low), mel(high)
    d = (hi - lo) / (n + 1)
    return [700.0 * (math.exp((lo + (b + 1) * d) / 1127.0) - 1) for b in range(n)]


def run_dir(runs, task, frontend, model):
    enc = encoder_dir("d1024_L4", frontend)
    if task == "phoneme":
        base = runs / "pilot_frontends" / "phoneme" / enc if model.startswith("lora") else runs / "phoneme" / enc
        return base / f"{model}_s0"
    return runs / task / enc / f"{model}_s0{TASKS[task][2]}"


def load_model(path, device):
    cfg = json.loads((path / "config.json").read_text())
    enc, lora = cfg["encoder"], cfg.get("lora")
    encoder = build_encoder(enc["name"], seed=enc["seed"], in_dim=enc["in_dim"], frontend=enc["frontend"])
    assert fingerprint(encoder) == enc["fingerprint"], f"W0 does not match {path}"
    configure_encoder(encoder, cfg["mode"], lora["targets"] if lora else (), cfg["rank"],
                      lora["alpha"] if lora else None, 0.0)
    kind = TASKS[cfg["task"]][0]
    model = TaskModel(encoder, len(task_meta(cfg["task"])["classes"]), kind, **(cfg.get("decoder") or {}))
    state = torch.load(path / "best.pt", map_location="cpu", weights_only=False)["trainable"]
    own = model.state_dict()
    used = {k: v for k, v in state.items() if k in own}
    need = [k for k in own if "lora_" in k or k.startswith("decoder.") or (cfg["mode"] == "full" and k.startswith("encoder."))]
    missing = [k for k in need if k not in used]
    assert not missing, f"{path}: trainable tensors missing from best.pt: {missing[:5]}"
    model.load_state_dict(used, strict=False)
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval().to(device), cfg


def scores(model, batch):
    """Pre-softmax class scores, one row per batch item (one target segment per item)."""
    h, lengths = model.encoder(batch["feats"], batch["lengths"])
    if model.kind == "segment":
        b = torch.arange(len(batch["lengths"]), device=h.device)
        s, e = encoder_span(batch["seg_start"], batch["seg_end"], lengths)
        pooled = segment_mean(h, b, s, e)
    else:
        pooled = mean_std(h, lengths)
    d = model.decoder
    return d.out(d.net(pooled)).float()


# --------------------------------------------------------------------------------------------
# Items


def sample_items(task, n_per_class, seed=0, max_frames=1000):
    """Test items as (features (T, D) float32, (start, end) or None, label, (utt, first frame)),
    with the feature source. Fixed seed. (utt, first frame) locate the item in the source's audio.
    Phoneme: up to n_per_class segments per phone, from utterances of at most max_frames (10 s)."""
    rng = np.random.default_rng(seed)
    kind, pitch, _ = TASKS[task]
    if kind == "segment":
        ds = SegmentDataset(task, "test", use_pitch=pitch)
        n = ds.lengths()
        pool = [(i, j, int(y)) for i in np.flatnonzero(n <= max_frames) for j, y in enumerate(ds.segs[i][2])]
        by_label = {}
        for it in pool:
            by_label.setdefault(it[2], []).append(it)
        chosen = []
        for y in sorted(by_label):
            group = by_label[y]
            chosen += [group[k] for k in sorted(rng.choice(len(group), min(n_per_class, len(group)), replace=False))]
        cache, items = {}, []
        for i, j, y in chosen:
            if i not in cache:
                cache[i] = ds[i][0]
            s, e, _ = ds.segs[i]
            items.append((cache[i], (int(s[j]), int(e[j])), y, (int(ds.utts[i]), 0)))
        return items, ds.meta["classes"], ds.meta["sources"]["test"]
    ds = SpanDataset(task, "test", use_pitch=pitch)
    idx = []
    for y in np.unique(ds.labels):
        group = np.flatnonzero(ds.labels == y)
        idx += sorted(rng.choice(group, min(n_per_class, len(group)), replace=False).tolist())
    items = [(ds[i][0], None, int(ds.labels[i]), (int(ds.utt[i]), int(ds.start[i]))) for i in idx]
    return items, ds.meta["classes"], ds.meta["sources"]["test"]


def batches(items, copies, max_frames):
    """Pack (item index, copy index) pairs into batches under a padded-frame budget."""
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    pairs = [(i, c) for i in order for c in range(copies)]
    out, cur, longest = [], [], 0
    for i, c in pairs:
        t = len(items[i][0])
        if cur and max(longest, t) * (len(cur) + 1) > max_frames:
            out.append(cur)
            cur, longest = [], 0
        cur.append((i, c))
        longest = max(longest, t)
    return out + ([cur] if cur else [])


def make_batch(items, pairs, device, transform=None):
    """transform(features (T, D) tensor, item index, copy index) -> modified features."""
    lengths = torch.tensor([len(items[i][0]) for i, _ in pairs])
    d = items[0][0].shape[1]
    feats = torch.zeros(len(pairs), int(lengths.max()), d)
    for b, (i, c) in enumerate(pairs):
        x = torch.from_numpy(items[i][0])
        feats[b, : len(x)] = x if transform is None else transform(x, i, c)
    batch = {"feats": feats.to(device), "lengths": lengths.to(device)}
    if items[0][1] is not None:
        batch["seg_start"] = torch.tensor([items[i][1][0] for i, _ in pairs], device=device)
        batch["seg_end"] = torch.tensor([items[i][1][1] for i, _ in pairs], device=device)
    return batch


# --------------------------------------------------------------------------------------------
# Methods


@torch.no_grad()
def forward_scores(model, items, device, max_frames, transform=None):
    out = None
    for pairs in batches(items, 1, max_frames):
        s = scores(model, make_batch(items, pairs, device, transform)).cpu().numpy()
        out = np.zeros((len(items), s.shape[1]), np.float32) if out is None else out
        out[[i for i, _ in pairs]] = s
    return out


def gradcam_and_saliency(model, items, targets, device, max_frames):
    """Grad-CAM maps at the front end (mapped to (T, 80)) and gradient x input (T, D), one pass."""
    front = model.encoder.subsample
    patch = front.__class__.__name__ == "PatchEmbedding4"
    n_freq = front.n_freq if patch else (((N_MELS - 1) // 2 - 1) // 2)
    grabbed = {}

    def hook(_module, inputs):
        a = inputs[0]
        a.retain_grad()
        grabbed["a"] = a

    handle = front.out.register_forward_pre_hook(hook)
    cams, sal = [None] * len(items), [None] * len(items)
    try:
        for pairs in batches(items, 1, max_frames):
            batch = make_batch(items, pairs, device)
            batch["feats"].requires_grad_(True)
            s = scores(model, batch)
            idx = torch.tensor([targets[i] for i, _ in pairs], device=device)
            s.gather(1, idx[:, None]).sum().backward()
            a, g = grabbed["a"].detach(), grabbed["a"].grad.detach()  # (B, T', n_freq * C) in module order
            b, tp, _ = a.shape
            if patch:   # (f, e): frequency-major
                a, g = a.view(b, tp, n_freq, -1), g.view(b, tp, n_freq, -1)
            else:       # (c, f): channel-major
                a, g = a.view(b, tp, -1, n_freq).transpose(2, 3), g.view(b, tp, -1, n_freq).transpose(2, 3)
            gx = (batch["feats"].grad * batch["feats"]).detach()
            for k, (i, _) in enumerate(pairs):
                t_in = len(items[i][0])
                t_enc = min(tp, ((t_in - 1) // 2 - 1) // 2)
                alpha = g[k, :t_enc].mean(dim=(0, 1))                       # (C,)
                cam = torch.relu((a[k, :t_enc] * alpha).sum(-1)).cpu().numpy()  # (T', n_freq)
                cams[i] = upsample_cam(cam, t_in, patch, front)
                sal[i] = gx[k, :t_in].cpu().numpy()
    finally:
        handle.remove()
    return cams, sal


def upsample_cam(cam, t_in, patch, front):
    """(T', n_freq) -> (T, 80): average over the input cells each unit sees."""
    out, cover = np.zeros((t_in, N_MELS), np.float32), np.zeros((t_in, N_MELS), np.float32)
    f_size, f_stride = (front.proj.kernel_size[1], front.proj.stride[1]) if patch else (7, 4)
    for t in range(cam.shape[0]):
        t0 = SUBSAMPLING * t
        for f in range(cam.shape[1]):
            f0 = f_stride * f
            out[t0:t0 + 7, f0:f0 + f_size] += cam[t, f]
            cover[t0:t0 + 7, f0:f0 + f_size] += 1
    return np.divide(out, cover, out=np.zeros_like(out), where=cover > 0)


def quadrature(steps, rule):
    """Nodes and weights on [0, 1]. "midpoint"; "gl" (Gauss-Legendre); "power<p>": the midpoint rule in
    t with alpha = t^p, i.e. nodes ((j + 0.5) / m)^p, weights p t^(p-1) / m, which crowds the nodes
    near the baseline. Near alpha = 0 the frozen random W0 (zero biases) feeds LayerNorm an almost
    zero vector, so its output switches from 0 to unit scale within alpha ~ 1e-3: a uniform grid
    steps over that switch and the attributions stop summing to f(x) - f(0)."""
    if rule == "gl":
        x, w = np.polynomial.legendre.leggauss(steps)
        return (x + 1) / 2, w / 2
    t = (np.arange(steps) + 0.5) / steps
    if rule.startswith("power"):
        p = float(rule[5:])
        return t ** p, p * t ** (p - 1) / steps
    return t, np.full(steps, 1.0 / steps)


def integrated_gradients(model, items, targets, device, max_frames, steps, rule="midpoint"):
    """IG with an all-zero baseline; returns maps (T, D) and the completeness gap per item."""
    nodes, weights = quadrature(steps, rule)
    grads = [np.zeros_like(it[0]) for it in items]
    for pairs in batches(items, steps, max_frames):
        batch = make_batch(items, pairs, device, transform=lambda x, i, c: x * float(nodes[c]))
        batch["feats"].requires_grad_(True)
        s = scores(model, batch)
        idx = torch.tensor([targets[i] for i, _ in pairs], device=device)
        s.gather(1, idx[:, None]).sum().backward()
        g = batch["feats"].grad.detach().cpu().numpy()
        for k, (i, c) in enumerate(pairs):
            grads[i] += g[k, : len(items[i][0])] * weights[c]
    maps = [it[0] * g for it, g in zip(items, grads)]
    integrated_gradients.mean_grads = grads  # path-averaged gradients (sensitivity, without x input)
    f_x = forward_scores(model, items, device, max_frames)
    f_0 = forward_scores(model, items, device, max_frames, transform=lambda x, i, c: torch.zeros_like(x))
    gap = np.array([abs(m.sum() - (f_x[i, t] - f_0[i, t])) / max(1e-6, abs(f_x[i, t] - f_0[i, t]))
                    for i, (m, t) in enumerate(zip(maps, targets))], np.float32)
    return maps, gap


SILENCE_QUANTILE = 0.10  # silence baseline: mean of the item's quietest 10% of frames
BLUR_SIGMA = (10.0, 8.0)  # blur baseline: Gaussian sigma in frames (10 ms) and mel bins


def baseline_for(x, kind):
    """IG baseline for one item's normalised input x (T, D).

    zero:    the all-zero input (training-mean frame); degenerate for the zero-bias W0 (LayerNorm on
             an almost-zero vector), see the completeness gaps.
    silence: every frame is the mean of the item's own quietest 10% of frames (same recording and
             channel); pitch channels at their unvoiced value (log-F0 at its mean, voicing 0).
    blur:    the input smoothed with a Gaussian of 100 ms x 8 mel bins (pitch channels over time only):
             keeps the slow energy envelope, removes formant, harmonic and burst detail
             (Sturmfels et al., 2020, "Visualizing the impact of feature attribution baselines")."""
    from common.data import PITCH_MEAN, PITCH_STD
    if kind == "zero":
        return np.zeros_like(x)
    mel = x[:, :N_MELS]
    if kind == "silence":
        energy = mel.mean(1)
        quiet = np.argsort(energy)[:max(1, int(round(SILENCE_QUANTILE * len(energy))))]
        out = np.repeat(mel[quiet].mean(0, keepdims=True), len(x), 0)
        if x.shape[1] > N_MELS:
            unvoiced = (np.array([0.0, 0.0], np.float32) - PITCH_MEAN) / PITCH_STD
            out = np.concatenate([out, np.repeat(unvoiced[None, :], len(x), 0)], 1)
        return out.astype(np.float32)
    if kind == "blur":
        from scipy.ndimage import gaussian_filter, gaussian_filter1d
        out = np.empty_like(x)
        out[:, :N_MELS] = gaussian_filter(mel, sigma=BLUR_SIGMA, mode="nearest")
        if x.shape[1] > N_MELS:
            out[:, N_MELS:] = gaussian_filter1d(x[:, N_MELS:], sigma=BLUR_SIGMA[0], axis=0, mode="nearest")
        return out
    raise ValueError(kind)


def integrated_gradients_from(model, items, targets, device, max_frames, steps, kind):
    """IG along the straight path from baseline_for(x, kind) to x (midpoint rule). Returns maps (T, D),
    the completeness gap and the target score at x and at the baseline."""
    base = [torch.from_numpy(baseline_for(it[0], kind)) for it in items]
    nodes, weights = quadrature(steps, "midpoint")
    grads = [np.zeros_like(it[0]) for it in items]
    for pairs in batches(items, steps, max_frames):
        batch = make_batch(items, pairs, device, transform=lambda x, i, c: base[i] + float(nodes[c]) * (x - base[i]))
        batch["feats"].requires_grad_(True)
        s = scores(model, batch)
        idx = torch.tensor([targets[i] for i, _ in pairs], device=device)
        s.gather(1, idx[:, None]).sum().backward()
        g = batch["feats"].grad.detach().cpu().numpy()
        for k, (i, c) in enumerate(pairs):
            grads[i] += g[k, : len(items[i][0])] * weights[c]
    maps = [(it[0] - b.numpy()) * g for it, b, g in zip(items, base, grads)]
    f_x = forward_scores(model, items, device, max_frames)
    f_0 = forward_scores(model, items, device, max_frames, transform=lambda x, i, c: base[i])
    t = np.asarray(targets)
    fx, f0 = f_x[np.arange(len(t)), t], f_0[np.arange(len(t)), t]
    gap = np.array([abs(m.sum() - (a - b)) / max(1e-6, abs(a - b)) for m, a, b in zip(maps, fx, f0)], np.float32)
    return maps, gap, fx, f0


def per_item_profiles(maps, items, kind, low_quarter=0.25):
    """Per item, from |IG|: the share on the segment +-2 frames per channel (segment tasks) with the
    segment's mean input spectrum, and the share on low-energy frames (frame energy in the bottom
    quarter of the item's own range: pauses and silence) with the share of such frames."""
    seg_bands, seg_input, low = [], [], []
    for m, it in zip(maps, items):
        x, seg = it[0], it[1]
        a = np.abs(m)
        if kind == "segment":
            s, e = seg
            w = a[max(0, s - 2): e + 2].sum(0)
            seg_bands.append(w / max(w.sum(), 1e-12))
            seg_input.append(x[s:e, :N_MELS].mean(0))
        energy = x[:, :N_MELS].mean(1)
        is_low = energy < energy.min() + low_quarter * (energy.max() - energy.min())
        low.append([a[is_low].sum() / max(a.sum(), 1e-12), is_low.mean()])
    return (np.asarray(seg_bands, np.float32) if seg_bands else None,
            np.asarray(seg_input, np.float32) if seg_input else None, np.asarray(low, np.float32))


def ig_rerun(task, frontend, model_name, kind, args, example_idx=None):
    """Integrated Gradients only, from a non-zero baseline, on the same seeded items as analyse().
    Writes <out>/<task>/<encoder dir>/<model>_ig_<kind>.npz: per-item channel and temporal profiles,
    segment-restricted profiles (phoneme), low-energy shares, completeness gaps, plus full maps for
    example_idx (indices into the sample) if given. Grad-CAM and occlusion do not depend on the IG
    baseline and stay in <model>.npz / .json."""
    t0 = time.time()
    path = run_dir(Path(args.runs), task, frontend, model_name)
    model, cfg = load_model(path, args.device)
    items, classes, source = sample_items(task, args.per_class)
    labels = np.array([it[2] for it in items])
    kind_task = TASKS[task][0]
    preds = forward_scores(model, items, args.device, args.max_frames).argmax(1)
    maps, gap, fx, f0 = integrated_gradients_from(model, items, preds.tolist(), args.device, args.max_frames,
                                                  args.steps, kind)
    bands, temporal = summarise(maps, items, kind_task)
    seg_bands, seg_input, low = per_item_profiles(maps, items, kind_task)
    extra = {}
    for i in (example_idx or []):
        extra.update({f"ex{i}_feats": items[i][0].astype(np.float16), f"ex{i}_ig": maps[i].astype(np.float16),
                      f"ex{i}_base": baseline_for(items[i][0], kind).astype(np.float16)})
    out = Path(args.out) / task / encoder_dir("d1024_L4", frontend)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{model_name}_ig_{kind}.npz", labels=labels, preds=preds, gap=gap, f_x=fx, f_0=f0,
                        ig_bands=bands, ig_time=temporal, low_energy=low,
                        **({"seg_bands": seg_bands, "seg_input": seg_input} if seg_bands is not None else {}),
                        segs=np.array([it[1] if it[1] else (-1, -1) for it in items]),
                        item_utt=np.array([it[3][0] for it in items]), item_start=np.array([it[3][1] for it in items]),
                        example_index=np.asarray(example_idx or [], int), **extra)
    summary = {"task": task, "frontend": frontend, "model": model_name, "baseline": kind, "ig_steps": args.steps,
               "n_items": len(items), "accuracy_on_items": float((labels == preds).mean()),
               "ig_completeness_gap": {"median": float(np.median(gap)), "p90": float(np.quantile(gap, 0.9))},
               "score_x_minus_baseline_median": float(np.median(fx - f0)),
               "pitch_share_ig": float(bands[:, N_MELS:].sum(1).mean()) if TASKS[task][1] else None,
               "low_energy": {"ig_share": float(low[:, 0].mean()), "frame_share": float(low[:, 1].mean())},
               "seconds": round(time.time() - t0, 1)}
    (out / f"{model_name}_ig_{kind}.json").write_text(json.dumps(summary, indent=1))
    print(f"{task} {frontend} {model_name} IG[{kind}]: {len(items)} items, gap median {summary['ig_completeness_gap']['median']:.3f} "
          f"p90 {summary['ig_completeness_gap']['p90']:.3f}, {summary['seconds']} s", flush=True)
    del model
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()


def occlusion(model, items, targets, labels, device, max_frames, pitch, segment):
    """Score of the predicted class and accuracy after setting parts of the input to the baseline."""
    variants = {f"mel_{a}-{b}": (lambda a, b: lambda x, i, c: _zero(x, cols=slice(a, b)))(a, b) for a, b in MEL_BANDS}
    if pitch:
        variants["pitch_off"] = lambda x, i, c: _zero(x, cols=slice(N_MELS, None))
        variants["mel_off"] = lambda x, i, c: _zero(x, cols=slice(0, N_MELS))
    if segment:
        variants["segment_off"] = lambda x, i, c: _zero(x, rows=slice(*items[i][1]))
        variants["context_off"] = lambda x, i, c: _keep_rows(x, *items[i][1])
    else:
        variants["final300_off"] = lambda x, i, c: _zero(x, rows=slice(max(0, len(x) - FINAL), None))
        variants["first300_off"] = lambda x, i, c: _zero(x, rows=slice(0, min(len(x), FINAL)))
    base = forward_scores(model, items, device, max_frames)
    t = np.asarray(targets)
    out = {"none": {"score": float(base[np.arange(len(t)), t].mean()),
                    "accuracy": float((base.argmax(1) == labels).mean())}}
    for name, fn in variants.items():
        s = forward_scores(model, items, device, max_frames, transform=fn)
        out[name] = {"score": float(s[np.arange(len(t)), t].mean()),
                     "score_drop": float((base[np.arange(len(t)), t] - s[np.arange(len(t)), t]).mean()),
                     "accuracy": float((s.argmax(1) == labels).mean()),
                     "kept_prediction": float((s.argmax(1) == t).mean())}
    return out


def _zero(x, rows=slice(None), cols=slice(None)):
    x = x.clone()
    x[rows, cols] = 0
    return x


def _keep_rows(x, start, end):
    y = torch.zeros_like(x)
    y[start:end] = x[start:end]
    return y


# --------------------------------------------------------------------------------------------
# Summaries


def summarise(maps, items, kind):
    """Per item: |map| mass per input channel, normalised to 1; temporal profile as (mass, frames) per
    bin. Phoneme bins: inside the segment, 1-5, 6-15, 16-30, > 30 frames from it. Utterance tasks: the
    ten tenths of the item, then its final 300 ms."""
    bands, temporal = [], []
    for m, it in zip(maps, items):
        x, seg = it[0], it[1]
        a = np.abs(m)
        total = a.sum() or 1.0
        bands.append(a.sum(0) / total)
        per_frame = a.sum(1) / total
        if kind == "segment":
            s, e = seg
            dist = np.maximum(np.maximum(s - np.arange(len(x)), np.arange(len(x)) - (e - 1)), 0)
            sel = [(dist >= lo) & (dist <= hi) for lo, hi in CONTEXT_BINS]
        else:
            edges = np.linspace(0, len(x), 11).astype(int)
            idx = np.arange(len(x))
            sel = [(idx >= a_) & (idx < b_) for a_, b_ in zip(edges[:-1], edges[1:])] + [idx >= len(x) - FINAL]
        temporal.append([[per_frame[k].sum(), k.sum()] for k in sel])
    return np.asarray(bands, np.float32), np.asarray(temporal, np.float32)


@torch.no_grad()
def verify(model, task, device):
    """Test macro-F1 of the rebuilt model on the whole test split, the way training scored it."""
    from common.data import collate_segments, collate_spans
    from common.metrics import report
    from common.samplers import BucketBatchSampler
    kind, pitch, _ = TASKS[task]
    ds = (SegmentDataset if kind == "segment" else SpanDataset)(task, "test", use_pitch=pitch)
    dl = torch.utils.data.DataLoader(ds, batch_sampler=BucketBatchSampler(ds.lengths(), 24000, shuffle=False),
                                     collate_fn=collate_segments if kind == "segment" else collate_spans,
                                     num_workers=2)
    preds, ys = [], []
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        preds.append(model(batch).argmax(1).cpu())
        ys.append(batch["labels"].cpu())
    return report(torch.cat(preds).numpy(), torch.cat(ys).numpy(), ds.meta["classes"])["macro_f1"]


def analyse(task, frontend, model_name, args):
    t0 = time.time()
    path = run_dir(Path(args.runs), task, frontend, model_name)
    model, cfg = load_model(path, args.device)
    checked = None
    if args.verify:
        saved = json.loads((path / "results.json").read_text())["test"]["macro_f1"]
        checked = {"saved_test_macro_f1": saved, "rebuilt_test_macro_f1": verify(model, task, args.device)}
        print(f"{task} {frontend} {model_name}: test macro-F1 saved {saved:.4f}, rebuilt "
              f"{checked['rebuilt_test_macro_f1']:.4f}", flush=True)
        assert abs(checked["rebuilt_test_macro_f1"] - saved) < 0.01, "rebuilt model does not match the run"
    items, classes, source = sample_items(task, args.per_class)
    labels = np.array([it[2] for it in items])
    kind, pitch, _ = TASKS[task]
    base = forward_scores(model, items, args.device, args.max_frames)
    targets = base.argmax(1).tolist()
    cams, sal = gradcam_and_saliency(model, items, targets, args.device, args.max_frames)
    ig, gap = integrated_gradients(model, items, targets, args.device, args.max_frames, args.steps)
    occ = occlusion(model, items, targets, labels, args.device, args.max_frames, pitch, kind == "segment")
    ig_bands, ig_time = summarise(ig, items, kind)
    grads = integrated_gradients.mean_grads
    grad_bands, _ = summarise(grads, items, kind)
    extra = {"grad_bands": grad_bands}
    if kind == "segment":  # inside the target segment only: |IG|, |path-averaged gradient|, |input| per channel
        def seg_profile(arrs):
            out = []
            for a, it in zip(arrs, items):
                v = np.abs(a[it[1][0]:it[1][1]]).sum(0)
                out.append(v / (v.sum() or 1.0))
            return np.asarray(out, np.float32)
        extra.update(ig_seg_bands=seg_profile(ig), grad_seg_bands=seg_profile(grads),
                     x_seg_bands=seg_profile([it[0] for it in items]))
    cam_bands, cam_time = summarise(cams, items, kind)
    sal_bands, _ = summarise(sal, items, kind)
    keep = []
    for y in range(len(classes)):
        keep += [i for i in np.flatnonzero(labels == y)[:N_EXAMPLES]]
    keep = sorted(keep)[:MAX_EXAMPLES.get(task)]  # speaker ID: 209 classes x 3 full maps would be ~230 MB
    out = Path(args.out) / task / encoder_dir("d1024_L4", frontend)
    out.mkdir(parents=True, exist_ok=True)
    examples = {f"ex{i}_{k}": v for i in keep for k, v in
                (("feats", items[i][0]), ("ig", ig[i]), ("cam", cams[i]))}
    np.savez_compressed(out / f"{model_name}.npz", labels=labels, preds=np.asarray(targets), gap=gap,
                        ig_bands=ig_bands, ig_time=ig_time, cam_bands=cam_bands, cam_time=cam_time,
                        sal_bands=sal_bands, **extra, segs=np.array([it[1] if it[1] else (-1, -1) for it in items]),
                        item_utt=np.array([it[3][0] for it in items]), item_start=np.array([it[3][1] for it in items]),
                        example_index=np.asarray(keep), **{k: v.astype(np.float16) for k, v in examples.items()})
    summary = {"task": task, "frontend": frontend, "model": model_name, "run": str(path),
               "mode": cfg["mode"], "rank": cfg["rank"], "classes": classes, "n_items": len(items), "source": source,
               "ig_steps": args.steps, "accuracy_on_items": float((labels == np.asarray(targets)).mean()),
               "ig_completeness_gap": {"median": float(np.median(gap)), "p90": float(np.quantile(gap, 0.9))},
               "pitch_share_ig": float(ig_bands[:, N_MELS:].sum(1).mean()) if pitch else None,
               "occlusion": occ, "verify": checked, "seconds": round(time.time() - t0, 1)}
    (out / f"{model_name}.json").write_text(json.dumps(summary, indent=1))
    print(f"{task} {frontend} {model_name}: {len(items)} items, acc {summary['accuracy_on_items']:.3f}, "
          f"IG gap median {summary['ig_completeness_gap']['median']:.3f}, {summary['seconds']} s", flush=True)
    del model
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()


def examples_only(task, frontend, model_name, idx, args):
    """Full IG and Grad-CAM maps for chosen items of the same seeded sample (indices into it), for
    example figures: <out>/<task>/<encoder dir>/<model>_examples.npz. The main per-item outputs are
    left untouched."""
    path = run_dir(Path(args.runs), task, frontend, model_name)
    model, cfg = load_model(path, args.device)
    items, classes, source = sample_items(task, args.per_class)
    items = [items[i] for i in idx]
    labels = np.array([it[2] for it in items])
    preds = forward_scores(model, items, args.device, args.max_frames).argmax(1)
    cams, _ = gradcam_and_saliency(model, items, preds.tolist(), args.device, args.max_frames)
    ig, gap = integrated_gradients(model, items, preds.tolist(), args.device, args.max_frames, args.steps)
    out = Path(args.out) / task / encoder_dir("d1024_L4", frontend)
    out.mkdir(parents=True, exist_ok=True)
    maps = {f"ex{i}_{k}": v.astype(np.float16) for i, it, g, c in zip(idx, items, ig, cams)
            for k, v in (("feats", it[0]), ("ig", g), ("cam", c))}
    np.savez_compressed(out / f"{model_name}_examples.npz", example_index=np.asarray(idx), labels=labels, preds=preds,
                        gap=gap, item_utt=np.array([it[3][0] for it in items]),
                        item_start=np.array([it[3][1] for it in items]),
                        segs=np.array([it[1] if it[1] else (-1, -1) for it in items]),
                        classes=np.array(classes), source=np.array(source), **maps)
    wrong = [f"{i}: {classes[y]} -> {classes[q]}" for i, y, q in zip(idx, labels, preds) if y != q]
    print(f"{task} {frontend} {model_name}: {len(idx)} example items, wrong: {wrong or 'none'}", flush=True)
    del model
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("task", choices=list(TASKS))
    p.add_argument("--frontend", default="fbank,patch")
    p.add_argument("--models", default="head,lora_r8,lora_r64,lora_r256,full")
    p.add_argument("--runs", default=str(ROOT / "runs"))
    p.add_argument("--out", default=str(ROOT / "runs" / "attribution"))
    p.add_argument("--per-class", type=int, default=None, help="items per class (default: task-specific)")
    p.add_argument("--steps", type=int, default=64, help="Integrated Gradients steps")
    p.add_argument("--max-frames", type=int, default=12000, help="padded input frames per batch")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--verify", action="store_true", help="first rescore the whole test split and compare")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--ig-baseline", default=None, choices=["silence", "blur", "zero"],
                   help="only re-run Integrated Gradients from this baseline (writes <model>_ig_<baseline>.npz)")
    p.add_argument("--examples", default=None,
                   help="JSON {task: {frontend: [item index]}}: only compute full example maps for these items")
    args = p.parse_args()
    default_n = {"phoneme": 40, "intonation": 200, "emotion": 140, "speaker_id": 4}
    args.per_class = args.per_class or default_n[args.task]
    if args.smoke:
        args.per_class, args.steps, args.out = 1, 4, str(Path(args.out) / "_smoke")
    chosen = json.loads(Path(args.examples).read_text())[args.task] if args.examples else None
    for frontend in args.frontend.split(","):
        for m in args.models.split(","):
            if args.ig_baseline:
                ig_rerun(args.task, frontend, m, args.ig_baseline, args, chosen[frontend] if chosen else None)
            elif chosen is not None:
                examples_only(args.task, frontend, m, chosen[frontend], args)
            else:
                analyse(args.task, frontend, m, args)


if __name__ == "__main__":
    main()
