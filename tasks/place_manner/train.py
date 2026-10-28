"""Place or manner of articulation of a given phone segment.

    python -m tasks.place_manner.train --target manner --mode lora --rank 16
    python -m tasks.place_manner.train --target place    # consonant segments only
    python -m tasks.place_manner.train --target voicing

Same segments, inputs, batching and augmentation as tasks/phoneme; labels are a lookup
from the phone (common/phonetics.py). Manner covers every segment (7 classes); place has
no value for vowels, so the place task keeps consonant segments only (9 classes).
"""
from common.augment import spec_augment
from common.cli import loader, parser, setup, train_frames
from common.data import SegmentDataset, collate_segments
from common.samplers import BucketBatchSampler
from common.trainer import fit
from tasks.place_manner.loss import build_loss
from tasks.place_manner.lora import LORA

TASK = "place_manner"
EVAL_FRAMES = 24000
CLASSES = {"manner": "manner_classes", "place": "place_classes", "voicing": "voicing_classes"}


def main():
    p = parser(TASK, {"max_steps": 20000, "eval_every": 1000})
    p.add_argument("--target", choices=list(CLASSES), default="manner")
    args = p.parse_args()
    mask = (lambda t: t["place"] >= 0) if args.target == "place" else None
    kw = {"use_pitch": args.use_pitch, "in_memory": args.in_memory, "label_key": args.target, "segment_mask": mask}
    train, dev, test = (SegmentDataset(TASK, s, **kw) for s in ("train", "dev", "test"))
    classes = train.meta[CLASSES[args.target]]
    model, cfg, run_dir, info = setup(TASK, args, LORA, len(classes), "segment", train.feat_dim,
                                      run_group=f"{TASK}_{args.target}")
    info["target"] = args.target
    batches = lambda d, frames, shuffle: BucketBatchSampler(d.lengths(), frames, seed=args.seed, shuffle=shuffle)
    fit(model, loader(train, batches(train, train_frames(args), True), collate_segments, args),
        loader(dev, batches(dev, EVAL_FRAMES, False), collate_segments, args),
        {"test": loader(test, batches(test, EVAL_FRAMES, False), collate_segments, args)},
        build_loss(train.labels, len(classes)), classes, cfg, run_dir, info,
        augment=lambda x, n: spec_augment(x, n, freq_masks=2, time_masks=0))


if __name__ == "__main__":
    main()
