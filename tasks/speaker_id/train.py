"""Closed-set speaker identification over 209 LibriSpeech train-clean-100 speakers.

    python -m tasks.speaker_id.train --mode lora --rank 16

The test set is one whole held-out chapter per speaker (a different recording session),
so the score reflects the voice rather than the microphone and room. Training batches
are P=32 speakers x K=2 random 3 s crops (19.2k frames, sized for a 12 GB GPU);
evaluation uses whole utterances. The decoder ends in a cosine classifier trained with
AAM-softmax (tasks/speaker_id/loss.py); prediction is the nearest speaker by cosine.
"""
from common.augment import spec_augment
from common.cli import loader, parser, setup
from common.data import SpanDataset, collate_spans
from common.samplers import BucketBatchSampler, ClassBalancedBatchSampler
from common.trainer import fit
from tasks.speaker_id.loss import build_loss
from tasks.speaker_id.lora import LORA

TASK = "speaker_id"
P, K = 32, 2
CROP = 300           # 3 s training crops
EVAL_FRAMES = 24000


def main():
    args = parser(TASK, {"max_steps": 10000, "eval_every": 500, "patience": 20}).parse_args()
    kw = {"use_pitch": args.use_pitch, "in_memory": args.in_memory}
    train = SpanDataset(TASK, "train", crop=CROP, train=True, **kw)
    dev, test = (SpanDataset(TASK, s, **kw) for s in ("dev", "test"))
    classes = train.meta["classes"]
    model, cfg, run_dir, info = setup(TASK, args, LORA, len(classes), "utterance", train.feat_dim,
                                      decoder_kw={"cosine": True})
    loss = build_loss()
    info["loss"] = {"name": "aam_softmax", "margin": loss.margin, "scale": loss.scale,
                    "margin_warmup_steps": loss.warmup}
    evaluate = lambda d: loader(d, BucketBatchSampler(d.lengths(), EVAL_FRAMES, shuffle=False), collate_spans, args)
    fit(model, loader(train, ClassBalancedBatchSampler(train.labels, P, K, seed=args.seed), collate_spans, args),
        evaluate(dev), {"test": evaluate(test)}, loss, classes, cfg, run_dir, info,
        augment=lambda x, n: spec_augment(x, n, freq_masks=2, time_masks=2))


if __name__ == "__main__":
    main()
