"""Emotion on a random CREMA-D split (one-to-one with the ViT trained from scratch in SepTr, 67.81%
accuracy; the user, 2026-11-03).

    python -m tasks.emotion_random.train --mode lora --rank 8 --use-pitch --lr 3e-4   # our Conformer
    python -m tasks.emotion_random.train --arch vit --mode full --lr 3e-4             # ViT (log-mel)

Clips split at random 70 / 15 / 15 % within each emotion (SepTr's proportions; its split is not
published), so actors are shared across splits: the baseline's protocol, leakage included. Batching,
crops, augmentation and loss as tasks/emotion. The ViT reads fixed 4 s log-mel inputs (padded or
centre-cropped, as SepTr standardises clips to 4 s) and classifies its CLS token with one linear layer.
"""
from common.augment import spec_augment
from common.cli import loader, parser, setup
from common.data import SpanDataset, collate_spans
from common.samplers import BucketBatchSampler, ClassBalancedBatchSampler
from common.trainer import fit
from encoder.arch import INPUT
from tasks.emotion.loss import build_loss
from tasks.emotion_random.lora import LORA

TASK = "emotion_random"
PER_CLASS = 8        # 6 classes x 8 = 48 clips per training batch
CROP = 400           # 4 s
# waveform encoders (HuBERT; the user, 2026-11-13) evaluate in smaller batches, as phoneme_ctc / speaker_cpc
EVAL_FRAMES = {"fbank": 24000, "wave": 8000}


def main():
    args = parser(TASK, {"max_steps": 5000, "eval_every": 250, "patience": 20}).parse_args()
    wave = INPUT.get(args.arch) == "wave"
    kw = {"use_pitch": args.use_pitch and args.arch == "conformer", "in_memory": args.in_memory,
          "input": "wave" if wave else "fbank"}
    train = SpanDataset(TASK, "train", crop=CROP, train=True, **kw)
    dev, test = (SpanDataset(TASK, s, **kw) for s in ("dev", "test"))
    classes = train.meta["classes"]
    if args.arch == "vit":
        extra = {"decoder_kw": {"hidden": ()}, "model_kw": {"pool": "cls"}, "arch_kw": {"frames": CROP}}
    elif args.arch == "conformer_vitfe":  # ViT's input system and head, our Conformer (no CLS token: mean)
        extra = {"decoder_kw": {"hidden": ()}, "model_kw": {"pool": "mean"}, "arch_kw": {"frames": CROP}}
    else:
        extra = {}
    model, cfg, run_dir, info = setup(TASK, args, LORA, len(classes), "utterance", train.feat_dim, **extra)
    eval_frames = EVAL_FRAMES["wave" if wave else "fbank"]
    evaluate = lambda d: loader(d, BucketBatchSampler(d.lengths(), eval_frames, shuffle=False), collate_spans, args)
    fit(model, loader(train, ClassBalancedBatchSampler(train.labels, len(classes), PER_CLASS, seed=args.seed),
                      collate_spans, args),
        evaluate(dev), {"test": evaluate(test)}, build_loss(), classes, cfg, run_dir, info,
        augment=None if wave else (lambda x, n: spec_augment(x, n, freq_masks=2, time_masks=2)))


if __name__ == "__main__":
    main()
