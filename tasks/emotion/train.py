"""Emotion recognition of a whole clip (CREMA-D: anger, disgust, fear, happy, neutral, sad).

    python -m tasks.emotion.train --mode lora --rank 16 --use-pitch

Splits are actor-disjoint and sex-stratified (precompute/labels.py). Training batches
hold 8 clips of each emotion drawn across actors, randomly cropped to 4 s; evaluation
uses whole clips. Also scored on RAVDESS (24 other actors, other microphones) as a
cross-corpus test.
"""
from common.augment import spec_augment
from common.cli import loader, parser, setup
from common.data import SpanDataset, collate_spans
from common.samplers import BucketBatchSampler, ClassBalancedBatchSampler
from common.trainer import fit
from tasks.emotion.loss import build_loss
from tasks.emotion.lora import LORA

TASK = "emotion"
PER_CLASS = 8        # 6 classes x 8 = 48 clips per training batch
CROP = 400           # 4 s training crops
EVAL_FRAMES = 24000


def main():
    args = parser(TASK, {"max_steps": 5000, "eval_every": 250, "patience": 20}).parse_args()
    kw = {"use_pitch": args.use_pitch, "in_memory": args.in_memory}
    train = SpanDataset(TASK, "train", crop=CROP, train=True, **kw)
    dev, test, ravdess = (SpanDataset(TASK, s, **kw) for s in ("dev", "test", "ravdess_test"))
    classes = train.meta["classes"]
    model, cfg, run_dir, info = setup(TASK, args, LORA, len(classes), "utterance", train.feat_dim)
    evaluate = lambda d: loader(d, BucketBatchSampler(d.lengths(), EVAL_FRAMES, shuffle=False), collate_spans, args)
    fit(model, loader(train, ClassBalancedBatchSampler(train.labels, len(classes), PER_CLASS, seed=args.seed),
                      collate_spans, args),
        evaluate(dev), {"test": evaluate(test), "ravdess_test": evaluate(ravdess)},
        build_loss(), classes, cfg, run_dir, info,
        augment=lambda x, n: spec_augment(x, n, freq_masks=2, time_masks=2))


if __name__ == "__main__":
    main()
