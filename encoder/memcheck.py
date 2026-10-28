"""Estimate the GPU memory of one training step without a GPU.

Runs one bf16-autocast forward on CPU over `--frames` input frames (10 ms), sums the
unique tensors autograd keeps for backward (activation memory), and adds weights,
gradients and AdamW state for the chosen mode. Peak GPU use is roughly this total plus
the CUDA context (~0.5 GB) and allocator fragmentation.

    python -m encoder.memcheck --frames 12000 --mode lora --rank 16
"""
import argparse
import time

import torch

from common.lora import configure_encoder
from common.model import TaskModel
from encoder.build import build_encoder
from encoder.configs import CONFIGS, DEFAULT, TARGETS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default=DEFAULT, choices=list(CONFIGS))
    ap.add_argument("--frames", type=int, default=12000, help="total input frames in the batch")
    ap.add_argument("--utt-frames", type=int, default=1500, help="frames per utterance")
    ap.add_argument("--mode", choices=["lora", "full", "head"], default="lora")
    ap.add_argument("--rank", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    enc = build_encoder(args.encoder, seed=0)
    configure_encoder(enc, args.mode, TARGETS["attn"], args.rank if args.mode == "lora" else None,
                      args.rank, 0.0)
    model = TaskModel(enc, n_classes=39, kind="utterance").train()
    b = max(1, args.frames // args.utt_frames)
    batch = {"feats": torch.randn(b, args.utt_frames, 80), "lengths": torch.full((b,), args.utt_frames)}

    seen, saved = set(), 0

    def pack(t):
        nonlocal saved
        key = (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
        if key not in seen:
            seen.add(key)
            saved += key[1]
        return t

    t0 = time.time()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t), \
            torch.autocast("cpu", dtype=torch.bfloat16):
        loss = model(batch).logsumexp(-1).mean()
    fwd = time.time() - t0
    t0 = time.time()
    loss.backward()
    bwd = time.time() - t0

    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    weights_gb = params * 4 / 2 ** 30
    states_gb = trainable * (4 + 8) / 2 ** 30  # fp32 grads + AdamW exp_avg, exp_avg_sq
    act_gb = saved / 2 ** 30
    print(f"{args.encoder} mode={args.mode} rank={args.rank if args.mode == 'lora' else '-'}  "
          f"batch {b} x {args.utt_frames} = {b * args.utt_frames} frames")
    print(f"  weights {weights_gb:.2f} GB | grads+AdamW {states_gb:.2f} GB ({trainable:,} trainable) | "
          f"saved activations {act_gb:.2f} GB ({act_gb / (b * args.utt_frames) * 1e3:.3f} MB per input frame)")
    print(f"  estimated step total {weights_gb + states_gb + act_gb:.2f} GB (+ ~0.5 GB CUDA context)")
    print(f"  CPU time: forward {fwd:.1f}s, backward {bwd:.1f}s (not indicative of GPU speed)")


if __name__ == "__main__":
    main()
