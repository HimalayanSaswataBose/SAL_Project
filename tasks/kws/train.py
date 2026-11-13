"""Keyword spotting: Speech Commands v0.02, 35 words, official splits (Warden, 2018). It replaced
intonation in the linguistic hierarchy (lexical level; the user, 2026-11-03). Data-matched baselines
trained from scratch on it: the Keyword Transformer (Berg et al., 2021) and the ViT of SepTr.

    python -m tasks.kws.train --mode lora --rank 8 --lr 3e-4              # our Conformer
    python -m tasks.kws.train --arch vit --mode full --lr 3e-4             # ViT (log-mel)

About 1 s clips (98 frames), batches of ~128 clips, SpecAugment (2 frequency, 2 time masks),
label-smoothed NLL; mean + std pooling for the Conformer, CLS token + linear for the ViT (inputs
padded to 1 s).
"""
from common.augment import spec_augment
from common.cli import loader, parser, setup
from common.data import SpanDataset, collate_spans
from common.samplers import BucketBatchSampler
from common.trainer import fit
from encoder.arch import INPUT
from tasks.kws.loss import build_loss
from tasks.kws.lora import LORA

TASK = "kws"
TRAIN_FRAMES = 12800   # ~128 clips of 98-100 frames
# waveform encoders (HuBERT; the user, 2026-11-13) evaluate in smaller batches, as phoneme_ctc / speaker_cpc
EVAL_FRAMES = {"fbank": 24000, "wave": 8000}
VIT_FRAMES = 100


def main():
    args = parser(TASK, {"max_steps": 10000, "eval_every": 500, "patience": 20}).parse_args()
    wave = INPUT.get(args.arch) == "wave"
    kw = {"in_memory": args.in_memory, "input": "wave" if wave else "fbank"}
    train, dev, test = (SpanDataset(TASK, s, **kw) for s in ("train", "dev", "test"))
    classes = train.meta["classes"]
    extra = ({"decoder_kw": {"hidden": ()}, "model_kw": {"pool": "cls"}, "arch_kw": {"frames": VIT_FRAMES}}
             if args.arch == "vit" else
             # ViT's input system and head with our Conformer (no CLS token: mean pooling)
             {"decoder_kw": {"hidden": ()}, "model_kw": {"pool": "mean"}, "arch_kw": {"frames": VIT_FRAMES}}
             if args.arch == "conformer_vitfe" else {})
    model, cfg, run_dir, info = setup(TASK, args, LORA, len(classes), "utterance", train.feat_dim, **extra)
    batches = lambda d, n, shuffle: BucketBatchSampler(d.lengths(), n, seed=args.seed, shuffle=shuffle)
    fit(model, loader(train, batches(train, args.max_frames or TRAIN_FRAMES, True), collate_spans, args),
        loader(dev, batches(dev, EVAL_FRAMES["wave" if wave else "fbank"], False), collate_spans, args),
        {"test": loader(test, batches(test, EVAL_FRAMES["wave" if wave else "fbank"], False), collate_spans, args)},
        build_loss(), classes, cfg, run_dir, info,
        augment=None if wave else (lambda x, n: spec_augment(x, n, freq_masks=2, time_masks=2)))


if __name__ == "__main__":
    main()
