"""HuBERT-style self-supervised pre-training on LibriSpeech train-clean-100 (the user, 2026-11-03):
masked prediction of k-means units (iteration 1: MFCC k-means with 100 clusters,
precompute/kmeans_targets.py), with LoRA on the frozen random W0 or at full rank.

    python -m tasks.ssl_hubert.train --arch hubert_cnn --mode lora --rank 64     # HuBERT, waveform
    python -m tasks.ssl_hubert.train --arch hubert_mel --mode full               # HuBERT on log-mel
    python -m tasks.ssl_hubert.train --arch conformer_mel20 --mode lora --rank 64  # our Conformer, MelHuBERT input

Compute-matched to the published single-GPU runs on the same 100 h: 200 epochs, as MelHuBERT and its
HuBERT baseline (Lin et al., ICASSP 2023: ~49 and ~71 RTX 3090 hours). The objective follows HuBERT
(Hsu et al., 2021): spans of 10 frames start at 8% of the frames (about half the frames masked) and are
replaced by a learned mask embedding after the front end; the last layer is projected to 256, compared
by cosine (temperature 0.1) with one embedding per unit, and cross-entropy is taken over masked frames.
Crops of at most 15.6 s; batches under a budget of 10 ms frames.

Runs survive 6 h sessions: every --save-every seconds and at --deadline the run writes resume.pt
(trainable tensors, optimiser, schedule, position in the epoch, RNG) and exits with code 3; started
again on the same --out (any node: --out should be in home), it carries on where it stopped. The end
product, ssl_final.pt, holds the encoder's trained tensors for tasks.phoneme_ctc.train --encoder-init
(SUPERB phoneme recognition: frozen encoder, weighted layer sum, linear CTC, PER).
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.cli import stream_seed
from common.data import FEAT, HOP, WaveStore, global_norm, load_table
from common.lora import configure_encoder
from common.samplers import BucketBatchSampler
from encoder.arch import INPUT, LORA_TARGETS, build_arch
from encoder.build import fingerprint

SOURCE = "librispeech/train-clean-100"
EXIT_DEFERRED = 3


class SSLData(torch.utils.data.Dataset):
    """train-clean-100 utterances (those of phoneme_ctc's train table), cropped to `crop` frames, with
    their 10 ms k-means labels."""

    def __init__(self, input, crop, seed):
        d = FEAT / SOURCE
        idx = pq.read_table(d / "index.parquet", columns=["offset", "n_frames"]).to_pandas()
        self.offset, self.n_frames = idx.offset.to_numpy(), idx.n_frames.to_numpy()
        self.rows = np.unique(load_table("phoneme_ctc", "train")["utt"]).astype(np.int64)
        self.labels = np.load(d / "km100_mfcc.npy", mmap_mode="r")
        self.fbank = np.load(d / "fbank.npy", mmap_mode="r")
        self.waves = WaveStore(SOURCE) if input == "wave" else None
        self.mean, self.std = global_norm()
        self.crop, self.seed = crop, seed

    def __len__(self):
        return len(self.rows)

    def lengths(self):
        return np.minimum(self.n_frames[self.rows], self.crop)

    def __getitem__(self, i):
        u = int(self.rows[i])
        n = int(self.n_frames[u])
        rng = np.random.default_rng([self.seed, i, torch.initial_seed() % 2 ** 32])
        s = int(rng.integers(0, n - self.crop + 1)) if n > self.crop else 0
        e = min(n, s + self.crop)
        o = int(self.offset[u])
        y = self.labels[o + s:o + e].astype(np.int64)
        if self.waves is not None:
            x = self.waves.span(u, HOP * s, HOP * e)
        else:
            x = (self.fbank[o + s:o + e].astype(np.float32) - self.mean) / self.std
        return x, y


def collate(items):
    xs, ys = zip(*items)
    lengths = torch.tensor([len(x) for x in xs])
    x = torch.zeros(len(xs), int(lengths.max()), *xs[0].shape[1:])
    y = torch.full((len(ys), max(len(t) for t in ys)), -100, dtype=torch.long)
    for b, (a, t) in enumerate(zip(xs, ys)):
        x[b, : len(a)] = torch.from_numpy(np.ascontiguousarray(a))
        y[b, : len(t)] = torch.from_numpy(t)
    return {"feats": x, "lengths": lengths, "labels": y}


class HuBERTHead(nn.Module):
    """Mask embedding (uniform init, as torchaudio's) and HuBERT's prediction head."""

    def __init__(self, d, n_units, d_proj=256, temperature=0.1):
        super().__init__()
        self.mask_emb = nn.Parameter(torch.rand(d))
        self.proj = nn.Linear(d, d_proj)
        self.units = nn.Parameter(torch.randn(n_units, d_proj) * 0.02)
        self.temperature = temperature

    def forward(self, h):
        z = F.normalize(self.proj(h.float()), dim=-1)
        return z @ F.normalize(self.units, dim=-1).T / self.temperature


def span_mask(lengths, t, prob, span, gen):
    """HuBERT/wav2vec 2.0 masking: about prob * length span starts per item, spans of `span` frames."""
    mask = torch.zeros(len(lengths), t, dtype=torch.bool)
    for b, n in enumerate(lengths.tolist()):
        k = max(1, int(round(prob * n)))
        starts = torch.randint(0, max(1, n - span), (k,), generator=gen)
        for s in starts.tolist():
            mask[b, s:s + span] = True
        mask[b, n:] = False
    return mask


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--arch", required=True, choices=["hubert", "hubert_cnn", "hubert_mel", "conformer_mel20"])
    p.add_argument("--mode", choices=["lora", "full"], default="lora")
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--max-frames", type=int, default=8000, help="10 ms frames of audio per batch")
    p.add_argument("--crop", type=int, default=1560, help="frames per utterance at most (15.6 s)")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--warmup-frac", type=float, default=0.08)
    p.add_argument("--mask-prob", type=float, default=0.08)
    p.add_argument("--mask-span", type=int, default=10)
    p.add_argument("--deadline", type=float, default=None, help="unix time: save resume.pt and exit 3 before it")
    p.add_argument("--save-every", type=float, default=1800)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--num-workers", type=int, default=3)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", required=True)
    p.add_argument("--smoke", action="store_true", help="tiny model, 3 steps, CPU")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "ssl_final.pt").exists():
        print(f"{out} is finished")
        return
    train_seed = stream_seed(args.seed, "train")
    random.seed(train_seed)
    np.random.seed(train_seed)
    encoder = build_arch(args.arch, seed=args.seed, small=args.smoke)
    w0 = fingerprint(encoder)
    torch.manual_seed(train_seed)
    alpha = 4.0 * math.sqrt(args.rank) if args.mode == "lora" else None
    configure_encoder(encoder, args.mode, LORA_TARGETS[args.arch], args.rank if args.mode == "lora" else None,
                      alpha, 0.05)
    head = HuBERTHead(encoder.cfg.d_model, 100)
    encoder.to(args.device).train()
    head.to(args.device).train()
    rate = encoder.cfg.frame_ms // 10  # 10 ms labels per encoder frame
    data = SSLData(INPUT[args.arch], args.crop, args.seed)
    sampler = BucketBatchSampler(data.lengths(), args.max_frames, seed=args.seed, shuffle=True)
    steps_per_epoch = len(sampler)
    epochs = 1 if args.smoke else args.epochs
    total = 3 if args.smoke else epochs * steps_per_epoch
    warmup = max(1, int(args.warmup_frac * total))
    params = [q for q in encoder.parameters() if q.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.98), eps=1e-6, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warmup, max(0.0, (total - s) / max(1, total - warmup))))
    names = [n for n, q in encoder.named_parameters() if q.requires_grad]
    info = {"arch": args.arch, "mode": args.mode, "rank": args.rank if args.mode == "lora" else None, "alpha": alpha,
            "lora_targets": LORA_TARGETS[args.arch] if args.mode == "lora" else None, "seed": args.seed,
            "w0_fingerprint": w0, "epochs": epochs, "steps_per_epoch": steps_per_epoch, "total_steps": total,
            "lr": args.lr, "max_frames": args.max_frames, "crop": args.crop, "mask_prob": args.mask_prob,
            "mask_span": args.mask_span, "targets": "km100_mfcc (iteration 1)", "encoder_trainable_params":
            sum(q.numel() for q in encoder.parameters() if q.requires_grad),
            "encoder_params": sum(q.numel() for n, q in encoder.named_parameters() if ".lora_" not in n),
            "torch": str(torch.__version__)}
    (out / "config.json").write_text(json.dumps(info, indent=1))
    step, epoch, skip, sec_before = 0, 0, 0, 0.0
    gen = torch.Generator().manual_seed(stream_seed(args.seed, "train") + 1)
    if (out / "resume.pt").exists():
        r = torch.load(out / "resume.pt", map_location="cpu", weights_only=False)
        enc_state = dict(encoder.named_parameters())
        for n, v in r["encoder"].items():
            enc_state[n].data.copy_(v)
        head.load_state_dict(r["head"])
        opt.load_state_dict(r["opt"])
        sched.load_state_dict(r["sched"])
        step, epoch, skip, sec_before = r["step"], r["epoch"], r["batch_in_epoch"], r["sec"]
        gen.set_state(r["gen"])
        torch.set_rng_state(r["torch_rng"])
        print(f"resumed at step {step} (epoch {epoch}, batch {skip})", flush=True)
    print(f"{args.arch} {args.mode}: {info['encoder_trainable_params']:,} of {info['encoder_params']:,} encoder "
          f"parameters train; {steps_per_epoch} steps per epoch, {total} in all", flush=True)

    def save_resume(batch_in_epoch):
        state = {"encoder": {n: q.detach().cpu() for n, q in encoder.named_parameters() if q.requires_grad},
                 "head": head.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                 "epoch": epoch, "batch_in_epoch": batch_in_epoch, "sec": sec_before + time.time() - t0,
                 "gen": gen.get_state(), "torch_rng": torch.get_rng_state()}
        torch.save(state, out / "resume.pt.tmp")
        os.replace(out / "resume.pt.tmp", out / "resume.pt")

    log = open(out / "log.jsonl", "a")
    t0, last_save = time.time(), time.time()
    run_loss, run_acc = [], []
    make_mask = lambda n, t: span_mask(n.cpu(), t, args.mask_prob, args.mask_span, gen).to(n.device)
    while step < total:
        sampler.set_epoch(epoch)
        batches = list(sampler)[skip:]  # a resumed epoch starts at the first batch it had not trained on
        loader = torch.utils.data.DataLoader(data, batch_sampler=batches, collate_fn=collate,
                                             num_workers=0 if args.smoke else args.num_workers,
                                             pin_memory=args.device.startswith("cuda"))
        for b, batch in enumerate(loader, start=skip):
            batch = {k: v.to(args.device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
                h, n, mask = encoder.ssl_forward(batch["feats"], batch["lengths"], make_mask, head.mask_emb)
                y = batch["labels"][:, ::rate][:, : h.shape[1]]
                y = F.pad(y, (0, h.shape[1] - y.shape[1]), value=-100)
                sel = mask[:, : h.shape[1]] & (y >= 0)
                logits = head(h[sel])
            loss = F.cross_entropy(logits.float(), y[sel])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()
            sched.step()
            step += 1
            run_loss.append(loss.item())
            run_acc.append((logits.argmax(-1) == y[sel]).float().mean().item())
            if step % args.log_every == 0 or step == total:
                row = {"step": step, "epoch": epoch, "loss": float(np.mean(run_loss)), "masked_acc": float(np.mean(run_acc)),
                       "lr": sched.get_last_lr()[0], "sec": round(sec_before + time.time() - t0, 1)}
                if args.device.startswith("cuda"):
                    row["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(row, flush=True)
                run_loss, run_acc = [], []
            near_deadline = args.deadline and time.time() > args.deadline
            if step >= total or near_deadline or time.time() - last_save > args.save_every:
                save_resume(b + 1)
                last_save = time.time()
                if near_deadline and step < total:
                    print(f"deadline: saved resume.pt at step {step}; exiting to resume in the next session", flush=True)
                    sys.exit(EXIT_DEFERRED)
            if step >= total:
                break
        skip = 0
        epoch += 1
    torch.save({"encoder": {n: q.detach().cpu() for n, q in encoder.named_parameters() if q.requires_grad},
                "config": info}, out / "ssl_final.pt")
    (out / "results.json").write_text(json.dumps({"steps": step, "epochs": epoch, "sec": sec_before + time.time() - t0},
                                                 indent=1))
    print(f"done: {step} steps; {out / 'ssl_final.pt'}", flush=True)


if __name__ == "__main__":
    main()
