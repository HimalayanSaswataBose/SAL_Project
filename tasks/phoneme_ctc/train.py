"""Phoneme recognition with CTC on SUPERB's protocol (one-to-one with HuBERT Base pre-trained on
LibriSpeech-100 h only, PER 13.89; the user, 2026-11-03).

    python -m tasks.phoneme_ctc.train --mode lora --rank 8                  # our Conformer (log-mel)
    python -m tasks.phoneme_ctc.train --arch hubert --mode lora --rank 8    # HuBERT Base (waveform)

train-clean-100 / dev-clean / test-clean whole utterances with their phone sequences and no phone
boundaries (precompute/labels.py phoneme_ctc). As in SUPERB PR, a learned weighted sum of the
encoder's layer outputs feeds one linear layer to the 39 phones + blank (common/model.py CTCHead);
greedy decoding; PER = edit distance / reference phones. Checkpoints are picked on dev PER.
"""
from common.augment import spec_augment
from common.cli import loader, parser, setup, train_frames
from common.data import CTCDataset, collate_ctc
from common.samplers import BucketBatchSampler
from common.trainer import fit
from encoder.arch import INPUT
from tasks.phoneme_ctc.lora import LORA

TASK = "phoneme_ctc"
EVAL_FRAMES = 24000
# 10 ms frames of audio per batch for the waveform encoder: HuBERT's convolutions run on raw samples
WAVE_FRAMES = {"lora": 6000, "head": 6000, "full": 4000}
WAVE_EVAL_FRAMES = 8000
# TERA-large attends over 10 ms frames: peak memory ~1.0 GB + 0.38 GB per 1000 frames (LoRA r256, measured
# 2026-11-04), so 24k frames would need ~10 GB of a 12 GB GPU; 16k (~7.2 GB LoRA, ~7.9 GB full rank)
ARCH_FRAMES = {"tera": 16000, "tera_s2": 16000}  # tera_s2: the same audio per batch as tera


def main():
    # patience 20 = the whole step budget (the user, 2026-11-04: higher patience, as the other one-to-one
    # tasks): at 5, HuBERT conv-LoRA r256 stopped at step 6000 in CTC's blank-only phase, dev loss still falling
    args = parser(TASK, {"max_steps": 20000, "eval_every": 1000, "patience": 20}).parse_args()
    wave = INPUT.get(args.arch) == "wave"
    kw = {"in_memory": args.in_memory, "input": "wave" if wave else "fbank"}
    train, dev, test = (CTCDataset(TASK, s, **kw) for s in ("train", "dev", "test"))
    classes = train.meta["classes"]
    model, cfg, run_dir, info = setup(TASK, args, LORA, len(classes), "ctc", train.feat_dim,
                                      model_kw={"layer_sum": True})
    frames = (args.max_frames or WAVE_FRAMES[args.mode]) if wave else (args.max_frames or ARCH_FRAMES.get(args.arch)
                                                                         or train_frames(args))
    eval_frames = WAVE_EVAL_FRAMES if wave else EVAL_FRAMES
    if args.smoke:  # the login node allows 2 GiB: a few seconds of audio per batch
        frames = eval_frames = 4000
    batches = lambda d, n, shuffle: BucketBatchSampler(d.lengths(), n, seed=args.seed, shuffle=shuffle)
    fit(model, loader(train, batches(train, frames, True), collate_ctc, args),
        loader(dev, batches(dev, eval_frames, False), collate_ctc, args),
        {"test": loader(test, batches(test, eval_frames, False), collate_ctc, args)},
        None, classes, cfg, run_dir, info,
        augment=None if wave else (lambda x, n: spec_augment(x, n, freq_masks=2, time_masks=0)))


if __name__ == "__main__":
    main()
