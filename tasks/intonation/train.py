"""Intonation identification: final pitch movement (fall / level / rise) of a phrase.

    python -m tasks.intonation.train --mode lora --rank 16 --use-pitch

Items are pause-delimited phrases from LibriSpeech (labels from Praat F0, see
precompute/labels.py), cropped to their final 8 s. Training batches hold equal numbers
of each class; the input is otherwise untouched (no SpecAugment: masks could hide the
very contour being classified).
"""
from common.cli import loader, parser, setup
from common.data import SpanDataset, collate_spans
from common.samplers import BucketBatchSampler, ClassBalancedBatchSampler
from common.trainer import fit
from tasks.intonation.loss import build_loss
from tasks.intonation.lora import LORA

TASK = "intonation"
PER_CLASS = 8       # 3 classes x 8 = 24 phrases (<= 19.2k frames at the 8 s cap) per training batch
EVAL_FRAMES = 24000


def main():
    args = parser(TASK, {"max_steps": 10000, "eval_every": 500, "patience": 20}).parse_args()
    kw = {"use_pitch": args.use_pitch, "in_memory": args.in_memory}
    train, dev, test = (SpanDataset(TASK, s, **kw) for s in ("train", "dev", "test"))
    classes = train.meta["classes"]
    model, cfg, run_dir, info = setup(TASK, args, LORA, len(classes), "utterance", train.feat_dim)
    evaluate = lambda d: loader(d, BucketBatchSampler(d.lengths(), EVAL_FRAMES, shuffle=False), collate_spans, args)
    fit(model, loader(train, ClassBalancedBatchSampler(train.labels, len(classes), PER_CLASS, seed=args.seed),
                      collate_spans, args),
        evaluate(dev), {"test": evaluate(test)}, build_loss(), classes, cfg, run_dir, info)


if __name__ == "__main__":
    main()
