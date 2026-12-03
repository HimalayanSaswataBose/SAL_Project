"""Data description for the paper (the user, 2026-12-03): per task and study, the dataset (with link), classes, and
train / test size in hours and in tokens, and the metric. Writes generated/tab_data.tex and prints the numbers.

Hours: audio the model reads (whole utterances or clips; for CPC's 1.28 s test windows, the windows).
Tokens: encoder tokens of our Conformer front end (the "tokeniser": 80-bin log-mel every 10 ms, two 3x3 stride-2
convolutions, one token per 40 ms; encoder/conformer.output_lengths: ((T - 1) // 2 - 1) // 2 for T frames). The
patch front end gives the same count; the 20 ms baselines give about twice as many. Phoneme targets are also counted
in phone tokens (MFA ARPAbet, 39 phones, silence removed).

    python paper/data_stats.py      # CPU, reads data/tasks/*/{train,test}.npz and data/features/*/index.parquet
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

TASKS = Path("/share6/saswata.bose/SAL_Project/data/tasks")
FEAT = Path.home() / "SAL_Project/data/features"
OUT = Path(__file__).resolve().parent / "generated" / "tab_data.tex"

def L(url, name):
    """A hyperlinked dataset name."""
    return r"\href{" + url + "}{" + name + "}"


def U(url):
    """A visible link (without the scheme), in tiny typewriter type."""
    show = url.split("://", 1)[1].replace("_", r"\_").replace("huggingface.co", "hf.co").removeprefix("www.")
    return r"\href{" + url + r"}{\texttt{\tiny " + show + "}}"


LSU, MFAU = "https://www.openslr.org/12", "https://huggingface.co/datasets/anyspeech/librispeech_MFA_alignments"
CREMAU, SCU = "https://github.com/CheyneyComputerScience/CREMA-D", \
    "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
CPCU, SUPERBU = "https://github.com/facebookresearch/CPC_audio", "https://superbbenchmark.org"
LS, MFA, CREMA = L(LSU, "LibriSpeech"), L(MFAU, "MFA"), L(CREMAU, "CREMA-D")

# study, task, split dir, test file, source corpora (train, test), dataset cell, classes cell, metric, unit
ROWS = [
    ("A", "Phoneme", "phoneme", "test", ("librispeech/train-clean-100", "librispeech/test-clean"),
     LS + " train-clean-100 / test-clean, " + MFA + r" phone segments\newline " + U(LSU) + r"\enspace " + U(MFAU),
     "39 phones", "macro-F1", "utt"),
    ("A", "Speaker", "speaker_id", "test", ("librispeech/train-clean-100",) * 2,
     LS + r" train-clean-100, one held-out session per speaker\newline " + U(LSU), "209 speakers", "macro-F1", "utt"),
    ("A", "Emotion", "emotion", "test", ("cremad/all",) * 2,
     CREMA + r", split by actor (71 / 10 / 10 actors)\newline " + U(CREMAU), "6 emotions", "macro-F1", "utt"),
    ("B", "Phoneme", "phoneme_ctc", "test", ("librispeech/train-clean-100", "librispeech/test-clean"),
     L(SUPERBU, "SUPERB PR") + ": " + LS + " train-clean-100 / test-clean, " + MFA + r" phones (CTC)\newline "
     + U(SUPERBU) + r"\enspace " + U(LSU), "39 phones${}+{}$blank", "PER", "utt"),
    ("B", "Speaker", "speaker_cpc", "test", ("librispeech/train-clean-100",) * 2,
     L(CPCU, "CPC split") + " of " + LS + r" train-clean-100; test in 1.28\,s windows\newline " + U(CPCU),
     "251 speakers", "accuracy", "item"),
    ("B", "Emotion", "emotion_random", "test", ("cremad/all",) * 2,
     CREMA + r", random 70 / 15 / 15 split of clips\newline " + U(CREMAU), "6 emotions", "accuracy", "utt"),
    ("B", "Keywords", "kws", "test", ("speech_commands/v0.02",) * 2,
     L(SCU, "Speech Commands v2") + r", official lists\newline " + U(SCU), "35 words", "accuracy", "utt"),
]


def out_len(t):
    return np.maximum(((t - 1) // 2 - 1) // 2, 0)


def split_stats(task, split, corpus, unit):
    z = np.load(TASKS / task / f"{split}.npz")
    idx = pd.read_parquet(FEAT / corpus / "index.parquet")
    utt, start, end = z["utt"], z["start"], z["end"]
    assert utt.max() < len(idx), (task, split, corpus)
    if unit == "item":  # windows: the model reads each item's span
        frames = (end - start).astype(np.int64)
        hours = frames.sum() * 0.01 / 3600
        tokens = int(out_len(frames).sum())
    else:  # the model reads whole utterances or clips, once each
        u = np.unique(utt)
        n = idx["n_frames"].to_numpy()[u].astype(np.int64)
        hours = float(idx["duration"].to_numpy()[u].sum()) / 3600
        tokens = int(out_len(n).sum())
    out = {"items": int(len(utt)), "utterances": int(len(np.unique(utt))), "hours": hours, "tokens": tokens}
    if "phones" in z.files:
        out["phone_tokens"] = int(len(z["phones"]))
    elif task == "phoneme":
        out["phone_tokens"] = int(len(utt))
    return out


def fmt_tok(n):
    return f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n / 1e3:.0f}k"


def main():
    res, lines = {}, []
    for study, task, d, test, (ctr, cte), dataset, classes, metric, unit in ROWS:
        tr, te = split_stats(d, "train", ctr, unit if d != "speaker_cpc" else "utt"), split_stats(d, test, cte, unit)
        res[f"{study}/{task}"] = {"train": tr, "test": te}
        cell = lambda s: (f"{s['hours']:.1f}" if s["hours"] >= 10 else f"{s['hours']:.2f}") + " & " + fmt_tok(s["tokens"])
        lines.append(f"{study} & {task} & {dataset} & {classes} & {cell(tr)} & {cell(te)} & {metric}\\\\")
    print(json.dumps(res, indent=1))
    body = [r"\begin{tabular}{@{}llp{7.2cm}lrrrrl@{}}", r"\toprule",
            r" & & & & \multicolumn{2}{c}{Train} & \multicolumn{2}{c}{Test} & \\ \cmidrule(lr){5-6}\cmidrule(lr){7-8}",
            r"St. & Task & Dataset (link) and split & Classes & hours & tokens & hours & tokens & Metric\\", r"\midrule"]
    body += lines[:3] + [r"\midrule"] + lines[3:] + [r"\bottomrule", r"\end{tabular}"]
    OUT.write_text("% generated by paper/data_stats.py: do not edit\n" + "\n".join(body) + "\n")
    (OUT.parent / "data_stats.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
