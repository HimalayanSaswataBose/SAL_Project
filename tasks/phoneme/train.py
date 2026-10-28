"""Phoneme identification of a given phone segment (39 ARPAbet classes).

    python -m tasks.phoneme.train --mode lora --rank 16
    python -m tasks.phoneme.train --smoke          # pipeline check on CPU

Data: LibriSpeech train-clean-100 / dev-clean / test-clean with MFA phone boundaries.
The encoder sees each whole utterance; every labelled segment is the mean of the encoder
frames whose centres fall inside it. Batches: all utterances once per epoch, shuffled over
the whole split, under a padded-frame budget. Frequency masking only (a time mask could
erase the phone being classified).
"""
from common.augment import spec_augment
from common.cli import loader, parser, setup, train_frames
from common.data import SegmentDataset, collate_segments
from common.samplers import BucketBatchSampler
from common.trainer import fit
from tasks.phoneme.loss import build_loss
from tasks.phoneme.lora import LORA

TASK = "phoneme"
EVAL_FRAMES = 24000  # no saved activations at eval time


def main():
    args = parser(TASK, {"max_steps": 20000, "eval_every": 1000}).parse_args()
    kw = {"use_pitch": args.use_pitch, "in_memory": args.in_memory}
    train, dev, test = (SegmentDataset(TASK, s, **kw) for s in ("train", "dev", "test"))
    classes = train.meta["classes"]
    model, cfg, run_dir, info = setup(TASK, args, LORA, len(classes), "segment", train.feat_dim)
    batches = lambda d, frames, shuffle: BucketBatchSampler(d.lengths(), frames, seed=args.seed, shuffle=shuffle)
    fit(model, loader(train, batches(train, train_frames(args), True), collate_segments, args),
        loader(dev, batches(dev, EVAL_FRAMES, False), collate_segments, args),
        {"test": loader(test, batches(test, EVAL_FRAMES, False), collate_segments, args)},
        build_loss(train.labels, len(classes)), classes, cfg, run_dir, info,
        augment=lambda x, n: spec_augment(x, n, freq_masks=2, time_masks=0))


if __name__ == "__main__":
    main()
