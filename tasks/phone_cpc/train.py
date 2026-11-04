"""Phone classification on CPC's protocol (van den Oord et al., 2018; the user, 2026-11-04): one of 41
Kaldi phone classes per 10 ms frame, LibriSpeech train-clean-100 split at random into CPC's train and test
utterances (precompute/labels.py phone_cpc), scored by frame accuracy. Published, a linear classifier on
frozen features: random initialisation 27.6%, MFCC 39.7%, CPC 64.6%; supervised end to end 74.6%.

    python -m tasks.phone_cpc.train --mode head --lr 3e-4                  # our Conformer, frozen W0
    python -m tasks.phone_cpc.train --arch cpc --mode full --lr 3e-4       # CPC (waveform), end to end
    python -m tasks.phone_cpc.train --arch fbank --mode head --lr 3e-4     # log-mel + deltas, linear (no encoder)

Training items are random 1.28 s crops (CPC_audio's window), 64 per batch for every encoder. The head is
CPC's linear phone classifier, applied per 10 ms frame to SUPERB's learned weighted sum of the encoder's
layers (CPC: its last layer c_t, as CPC_audio); encoder frames are matched to labels by their centres (common/model.py FrameHead, encoder
label_map). Scored on non-overlapping 1.28 s test windows (`test`, CPC_audio's unit) and on whole test
utterances (`test_utt`); checkpoints are picked on dev frame accuracy. SpecAugment masks frequency bands
only, as time masks would hide labelled frames.
"""
import torch.nn as nn

from common.augment import spec_augment
from common.cli import loader, parser, setup
from common.data import FrameDataset, collate_frames
from common.samplers import BucketBatchSampler
from common.trainer import fit
from encoder.arch import INPUT
from tasks.phone_cpc.lora import LORA

TASK = "phone_cpc"
CROP = 128           # 1.28 s = 20480 samples
WINDOWS = 64         # training crops per batch
EVAL_FRAMES = {"fbank": 24000, "wave": 8000}
ARCHS = ("conformer", "fbank", "cpc", "hubert", "hubert_cnn", "hubert_mel", "tera")  # encoders with a label_map


def main():
    args = parser(TASK, {"max_steps": 10000, "eval_every": 500, "patience": 20}).parse_args()
    assert args.arch in ARCHS, f"{args.arch}: no frame-to-label map (encoder label_map) for this architecture"
    wave = INPUT.get(args.arch) == "wave"
    kw = {"in_memory": args.in_memory, "input": "wave" if wave else "fbank"}
    train = FrameDataset(TASK, "train", crop=CROP, train=True, **kw)
    dev, test, test_utt = (FrameDataset(TASK, s, **kw) for s in ("dev", "test", "test_utt"))
    classes = train.meta["classes"]
    # CPC: c_t only, as CPC_audio's probe (its two layers, z and c, differ in width); the rest: SUPERB's sum
    model, cfg, run_dir, info = setup(TASK, args, LORA, len(classes), "frame", train.feat_dim,
                                      model_kw={"layer_sum": args.arch != "cpc"})
    info["loss"] = {"name": "cross_entropy"}
    eval_frames = 4000 if args.smoke else EVAL_FRAMES["wave" if wave else "fbank"]
    evaluate = lambda d: loader(d, BucketBatchSampler(d.lengths(), eval_frames, shuffle=False), collate_frames, args)
    fit(model, loader(train, BucketBatchSampler(train.lengths(), WINDOWS * CROP, seed=args.seed), collate_frames, args),
        evaluate(dev), {"test": evaluate(test), "test_utt": evaluate(test_utt)}, nn.CrossEntropyLoss(), classes,
        cfg, run_dir, info, augment=None if wave else (lambda x, n: spec_augment(x, n, freq_masks=2, time_masks=0)))


if __name__ == "__main__":
    main()
