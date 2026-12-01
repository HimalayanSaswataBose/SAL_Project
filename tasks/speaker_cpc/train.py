"""Speaker ID on the CPC split (one-to-one with CPC trained end to end, 98.5%; the user, 2026-11-03).

    python -m tasks.speaker_cpc.train --mode lora --rank 8 --lr 3e-4                # our Conformer
    python -m tasks.speaker_cpc.train --arch cpc --mode full --lr 3e-4               # CPC (waveform)

251 train-clean-100 speakers, utterances split at random (van den Oord et al., 2018), so test
speakers and sessions are also in training: the baseline's protocol, leakage included. Training
items are random 1.28 s crops (CPC_audio's window), scored on non-overlapping 1.28 s test windows
(`test`, the one-to-one number) and on whole test utterances (`test_utt`). The Conformer keeps the
speaker-ID task's decoder (mean + std, cosine classifier, AAM-softmax); CPC keeps CPC_audio's speaker
classifier: the mean of c_t and one linear layer, cross-entropy. --linear-head (2026-12-01, the user) gives our
Conformer the baselines' head instead: mean pooling, one linear layer, cross-entropy.
"""
import torch.nn as nn

from common.augment import spec_augment
from common.cli import loader, parser, setup
from common.data import SpanDataset, collate_spans
from common.samplers import BucketBatchSampler, ClassBalancedBatchSampler
from common.trainer import fit
from encoder.arch import INPUT
from tasks.speaker_cpc.lora import LORA
from tasks.speaker_id.loss import build_loss as aam_loss

TASK = "speaker_cpc"
P, K = 32, 2
CROP = 128           # 1.28 s = 20480 samples
# waveform input in smaller eval batches (2026-11-13: conformer_cpcfe full rank ran out of memory on an
# 11.6 GB GPU in the dev evaluation, as phone_cpc already does); training is unchanged
EVAL_FRAMES = {"fbank": 24000, "wave": 8000}


def main():
    p = parser(TASK, {"max_steps": 10000, "eval_every": 500, "patience": 20})
    p.add_argument("--linear-head", action="store_true",
                   help="our Conformer with the baselines' head (mean pooling, one linear layer, cross-entropy)")
    args = p.parse_args()
    wave = INPUT.get(args.arch) == "wave"
    kw = {"in_memory": args.in_memory, "input": "wave" if wave else "fbank"}
    train = SpanDataset(TASK, "train", crop=CROP, train=True, **kw)
    dev, test, test_utt = (SpanDataset(TASK, s, **kw) for s in ("dev", "test", "test_utt"))
    classes = train.meta["classes"]
    if args.arch == "conformer" and not args.linear_head:
        loss = aam_loss()
        model, cfg, run_dir, info = setup(TASK, args, LORA, len(classes), "utterance", train.feat_dim,
                                          decoder_kw={"cosine": True})
        info["loss"] = {"name": "aam_softmax", "margin": loss.margin, "scale": loss.scale}
    else:
        loss = nn.NLLLoss()
        # ViT (the user, 2026-11-13): fixed 1.28 s input (longer inputs centre-cropped, so test_utt scores the
        # middle 1.28 s of each utterance) and its CLS token, as in emotion_random / kws
        extra = ({"model_kw": {"pool": "cls"}, "arch_kw": {"frames": CROP}} if args.arch == "vit"
                 else {"model_kw": {"pool": "mean"}})
        model, cfg, run_dir, info = setup(TASK, args, LORA, len(classes), "utterance", train.feat_dim,
                                          decoder_kw={"hidden": ()}, **extra)
        info["loss"] = {"name": "cross_entropy"}
    eval_frames = 4000 if args.smoke else EVAL_FRAMES["wave" if wave else "fbank"]  # the login node allows 2 GiB
    evaluate = lambda d: loader(d, BucketBatchSampler(d.lengths(), eval_frames, shuffle=False), collate_spans, args)
    fit(model, loader(train, ClassBalancedBatchSampler(train.labels, P, K, seed=args.seed), collate_spans, args),
        evaluate(dev), {"test": evaluate(test), "test_utt": evaluate(test_utt)}, loss, classes, cfg, run_dir, info,
        augment=None if wave else (lambda x, n: spec_augment(x, n, freq_masks=2, time_masks=2)))


if __name__ == "__main__":
    main()
