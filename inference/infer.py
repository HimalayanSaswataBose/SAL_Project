"""Run a trained checkpoint on new audio files: phone sequence (phoneme_ctc), or the top classes with probabilities
(speaker, emotion, keywords).

    python -m inference.infer --run RUN_DIR AUDIO [AUDIO ...] [--top 3] [--device cuda]

RUN_DIR holds config.json and best.pt (see inference/evaluate.py). Audio is read with soundfile (wav, flac, ...),
mixed to mono and resampled to 16 kHz. Inputs are built as in training: Kaldi log-mel (precompute/fbank.py),
normalised with the LibriSpeech train-clean-100 statistics (inference/norm_stats.json); runs that used pitch get the
two Praat pitch channels, with the speaker-adaptive range estimated from the file itself (training estimated it per
speaker over the corpus, so emotion predictions on new audio are an approximation); waveform encoders get the samples.
"""
import argparse
import json
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from analysis.protocol_models import input_of, load_run
from common.data import pitch_channels, task_meta
from common.model import ctc_greedy
from precompute.fbank import fbank
from precompute.pitch import praat_f0, speaker_range, to_fbank_frames

NORM = Path(__file__).with_name("norm_stats.json")


def read16k(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != 16000:
        g = gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return np.clip(np.round(x * 32768.0), -32768, 32767).astype(np.int16)


def features(x, cfg, mean, std):
    if input_of(cfg) == "wave":
        return x.astype(np.float32) / 32768.0
    fb = fbank(x).astype(np.float16).astype(np.float32)          # stored as float16 in training
    feat = (fb - mean) / std
    if cfg.get("use_pitch"):
        floor, ceiling = speaker_range([x], 16000, ceiling_factor=2.0)
        r = praat_f0(x, 16000, floor, ceiling)
        p = to_fbank_frames(r, len(fb)).astype(np.float16)   # float16, as stored in training
        feat = np.concatenate([feat, pitch_channels(np.asarray(p))], axis=1)
    return feat


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("audio", nargs="+", type=Path)
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    stats = json.loads(NORM.read_text())
    mean, std = np.asarray(stats["mean"], np.float32), np.asarray(stats["std"], np.float32)
    model, cfg = load_run(a.run, a.device)
    classes = task_meta(cfg["task"])["classes"]
    for path in a.audio:
        x = features(read16k(path), cfg, mean, std)
        batch = {"feats": torch.from_numpy(np.ascontiguousarray(x))[None].to(a.device),
                 "lengths": torch.tensor([len(x)], device=a.device)}
        with torch.no_grad():
            if cfg["task"] == "phoneme_ctc":
                batch.update(targets=torch.zeros(0, dtype=torch.long), target_lengths=torch.zeros(1, dtype=torch.long))
                out = model(batch)
                phones = ctc_greedy(out, model.out_lengths, model.blank)[0]
                print(f"{path}: {' '.join(classes[p] for p in phones)}")
            else:
                prob = model(batch).float().softmax(-1)[0]
                top = prob.topk(min(a.top, len(classes)))
                print(f"{path}: " + ", ".join(f"{classes[i]} {v:.3f}" for v, i in zip(top.values.tolist(),
                                                                                    top.indices.tolist())))


if __name__ == "__main__":
    main()
