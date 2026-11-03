"""Precompute log-mel filterbanks and pitch for every corpus split, straight from the archives.

    python -m precompute.features [--workers N] librispeech:dev-clean librispeech:test-clean \
        librispeech:train-clean-100 cremad

Output per split under data/features/<corpus>/<split>/:
  fbank.npy      float16 (N_frames, 80)  Kaldi-compatible log-mel (precompute/fbank.py), unnormalised
  pitch.npy      float16 (N_frames, 2)   [F0 Hz (0 = unvoiced), Praat voicing strength], same frames
  index.parquet  one row per utterance: utt_id, speaker, offset, n_frames, ... + corpus fields
  stats.json     per-dim mean/std over all frames, per-speaker pitch ranges, pitch failures

Speakers are processed independently: --workers 1 streams in one process (the login node
allows 1 core / 2 GiB); on a compute node, N workers each take a speaker while the main
process reads the archive and writes. Output is flushed after every speaker and the run
resumes from progress.json if it is interrupted.
"""
import argparse
import gzip
import hashlib
import io
import json
import re
import tarfile
import time
import zipfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

from . import fbank, pitch

ROOT = Path(__file__).resolve().parents[1]
RAW, FEAT = ROOT / "data" / "raw", ROOT / "data" / "features"
SR = fbank.SR


# ---------------------------------------------------------------- corpus readers
# Each reader returns (rows, groups, ceiling_factor). `rows` carries n_samples per
# utterance so output offsets are known up front; groups(skip) yields
# (speaker, [(row_index, int16 samples)]) one speaker at a time.

def librispeech(split):
    root = RAW / "librispeech_ipapack" / split
    rows = []
    for line in gzip.open(root / "cuts.000000.jsonl.gz", "rt"):
        cut = json.loads(line)
        sup = cut["supervisions"][0]
        speaker, chapter, _ = sup["recording_id"].split("-")
        rows.append({"utt_id": sup["recording_id"], "cut_id": cut["id"], "speaker": speaker,
                     "chapter": chapter, "n_samples": cut["recording"]["num_samples"],
                     "duration": cut["duration"], "ipa": sup["custom"]["clean"].strip(),
                     "text": sup["custom"]["orthographic"]})
    pos = {r["cut_id"]: i for i, r in enumerate(rows)}

    def groups(skip):
        current, buf, seen = None, [], set()
        with tarfile.open(root / "recording.000000.tar", "r|") as tf:
            for m in tf:
                if not m.name.endswith(".flac"):
                    continue
                i = pos[m.name[: -len(".flac")]]
                speaker = rows[i]["speaker"]
                if speaker != current:
                    if buf:
                        yield current, buf
                    assert speaker not in seen, f"{speaker} is not contiguous in the tar"
                    current, buf = speaker, []
                    seen.add(speaker)
                if speaker in skip:
                    continue
                x, sr = sf.read(io.BytesIO(tf.extractfile(m).read()), dtype="int16")
                assert sr == SR and len(x) == rows[i]["n_samples"], m.name
                buf.append((i, x))
        if buf:
            yield current, buf

    return rows, groups, 1.5


def cremad_official_pointers():
    """git-lfs pointers in the official repo snapshot: stem -> (sha256, size)."""
    out = {}
    with zipfile.ZipFile(RAW / "cremad" / "CREMA-D-master.zip") as z:
        for n in z.namelist():
            if "/AudioWAV/" in n and n.endswith(".wav"):
                text = z.read(n).decode("utf-8", "replace")
                oid, size = re.search(r"oid sha256:([0-9a-f]{64})", text), re.search(r"size (\d+)", text)
                if oid and size:
                    out[Path(n).stem] = (oid.group(1), int(size.group(1)))
    return out


def cremad(_split=None):
    z = zipfile.ZipFile(RAW / "cremad" / "crema-d.zip")
    official = cremad_official_pointers()
    names = sorted(n for n in z.namelist() if n.endswith(".wav"))
    rows = []
    for n in names:
        data = z.read(n)
        info = sf.info(io.BytesIO(data))
        assert info.samplerate == SR and info.channels == 1, n
        stem = Path(n).stem
        actor, sentence, emotion, level = stem.split("_")
        expected = official.get(stem)
        rows.append({"utt_id": stem, "member": n, "speaker": actor, "sentence": sentence,
                     "emotion": emotion, "level": level, "n_samples": info.frames,
                     "duration": info.frames / SR,
                     "sha256_matches_official": expected == (hashlib.sha256(data).hexdigest(), len(data))})

    def groups(skip):
        by_actor = {}
        for i, r in enumerate(rows):
            by_actor.setdefault(r["speaker"], []).append(i)
        for actor, idx in by_actor.items():
            if actor not in skip:
                yield actor, [(i, sf.read(io.BytesIO(z.read(rows[i]["member"])), dtype="int16")[0])
                              for i in idx]

    return rows, groups, 2.0


def speech_commands(_split=None):
    """Speech Commands v0.02 (Warden, 2018), straight from the .tar.gz: the 35 word folders (the
    _background_noise_ recordings are left out), with the official validation and testing lists.
    utt_id is '<word>/<file>' and speaker the file's speaker hash. Groups are word folders (the tar's
    order); no pitch is computed (ceiling None), since keyword spotting does not use it."""
    path = RAW / "speech_commands" / "speech_commands_v0.02.tar.gz"
    lists, rows = {}, []
    with tarfile.open(path, "r|gz") as tf:
        for m in tf:
            name = m.name[2:] if m.name.startswith("./") else m.name
            if name in ("validation_list.txt", "testing_list.txt"):
                lists[name.split("_")[0]] = set(tf.extractfile(m).read().decode().split())
            elif m.isfile() and name.endswith(".wav") and not name.startswith("_background_noise_"):
                info = sf.info(io.BytesIO(tf.extractfile(m).read()))
                assert info.samplerate == SR and info.channels == 1, name
                word, file = name.split("/")
                rows.append({"utt_id": name, "word": word, "speaker": file.split("_nohash_")[0],
                             "n_samples": info.frames, "duration": info.frames / SR})
    for r in rows:
        r["split"] = ("validation" if r["utt_id"] in lists["validation"]
                      else "testing" if r["utt_id"] in lists["testing"] else "train")
    pos = {r["utt_id"]: i for i, r in enumerate(rows)}

    def groups(skip):
        current, buf = None, []
        with tarfile.open(path, "r|gz") as tf:
            for m in tf:
                name = m.name[2:] if m.name.startswith("./") else m.name
                if name not in pos:
                    continue
                word = name.split("/")[0]
                if word != current:
                    if buf:
                        yield current, buf
                    current, buf = word, []
                if word in skip:
                    continue
                x, sr = sf.read(io.BytesIO(tf.extractfile(m).read()), dtype="int16")
                buf.append((pos[name], x))
        if buf:
            yield current, buf

    return rows, groups, None


READERS = {"librispeech": librispeech, "cremad": cremad, "speech_commands": speech_commands}


# ---------------------------------------------------------------- writer

def process_speaker(speaker, items, ceiling_factor):
    """Pitch range from pass 1, then fbank + pass-2 pitch for every utterance of one speaker."""
    if ceiling_factor is None:  # a corpus without pitch (speech_commands): zeros = unvoiced
        return speaker, 0.0, 0.0, [(i, f, np.zeros((len(f), 2), np.float16))
                                   for i, x in items for f in [fbank.fbank(x)]], 0
    lo, hi = pitch.speaker_range([x for _, x in items], SR, ceiling_factor)
    out, failures = [], 0
    for i, x in items:
        f = fbank.fbank(x)
        res = pitch.praat_f0(x, SR, lo, hi)
        failures += res is None
        out.append((i, f, pitch.to_fbank_frames(res, len(f))))
    return speaker, lo, hi, out, failures


def processed(groups, ceiling_factor, workers):
    """Yield process_speaker results; with workers > 1, at most 2 * workers speakers in flight."""
    if workers <= 1:
        for speaker, items in groups:
            yield process_speaker(speaker, items, ceiling_factor)
        return
    with ProcessPoolExecutor(workers) as pool:
        pending = set()
        for speaker, items in groups:
            pending.add(pool.submit(process_speaker, speaker, items, ceiling_factor))
            if len(pending) >= 2 * workers:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                yield from (f.result() for f in done)
        yield from (f.result() for f in as_completed(pending))


def run(corpus, split, workers=1):
    out = FEAT / corpus / split
    if (out / "stats.json").exists():
        print(f"[{corpus}/{split}] already complete")
        return
    out.mkdir(parents=True, exist_ok=True)
    rows, groups, ceiling_factor = READERS[corpus](split)
    nf = np.array([fbank.n_frames(r["n_samples"]) for r in rows], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(nf)[:-1]])
    total = int(nf.sum())

    prog_path = out / "progress.json"
    resume = prog_path.exists()
    prog = json.loads(prog_path.read_text()) if resume else {
        "done": [], "sum": [0.0] * fbank.N_MELS, "sumsq": [0.0] * fbank.N_MELS,
        "frames": 0, "ranges": {}, "pitch_failures": 0}
    mode = "r+" if resume else "w+"
    fb = np.lib.format.open_memmap(out / "fbank.npy", mode=mode, dtype=np.float16, shape=(total, fbank.N_MELS))
    pt = np.lib.format.open_memmap(out / "pitch.npy", mode=mode, dtype=np.float16, shape=(total, 2))
    s, ss = np.array(prog["sum"]), np.array(prog["sumsq"])

    n_speakers = len({r["speaker"] for r in rows})
    t0, done_now = time.time(), 0
    print(f"[{corpus}/{split}] {len(rows)} utterances, {n_speakers} speakers, {total:,} frames"
          + (f" (resuming after {len(prog['done'])} speakers)" if resume else ""), flush=True)
    for speaker, lo, hi, utts, failures in processed(groups(set(prog["done"])), ceiling_factor, workers):
        for i, f, p in utts:
            assert len(f) == nf[i], (rows[i]["utt_id"], len(f), nf[i])
            a, b = offsets[i], offsets[i] + nf[i]
            fb[a:b] = f
            pt[a:b] = p
            s += f.sum(axis=0)
            ss += (f.astype(np.float64) ** 2).sum(axis=0)
            prog["frames"] += len(f)
        prog["pitch_failures"] += failures
        fb.flush()
        pt.flush()
        prog["ranges"][speaker] = [round(lo, 1), round(hi, 1)]
        prog["done"].append(speaker)
        prog["sum"], prog["sumsq"] = s.tolist(), ss.tolist()
        prog_path.write_text(json.dumps(prog))
        done_now += 1
        left = n_speakers - len(prog["done"])
        eta = (time.time() - t0) / done_now * left / 60
        print(f"  {len(prog['done'])}/{n_speakers} speakers  ({time.time() - t0:6.0f}s, ETA {eta:5.1f} min)",
              flush=True)

    assert prog["frames"] == total, (prog["frames"], total)
    for r, o, n in zip(rows, offsets, nf):
        r["offset"], r["n_frames"] = int(o), int(n)
        r.pop("member", None)
    pq.write_table(pa.Table.from_pylist(rows), out / "index.parquet")
    mean = s / total
    stats = {"frames": total, "hours": total / 360000, "mean": mean.tolist(),
             "std": np.sqrt(np.maximum(ss / total - mean ** 2, 0)).tolist(),
             "pitch_ceiling_factor": ceiling_factor, "speaker_pitch_range_hz": prog["ranges"],
             "pitch_failures": prog["pitch_failures"],
             "frame_centre_ms": "12.5 + 10 * k", "fbank": "precompute/fbank.py"}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    prog_path.unlink()
    print(f"[{corpus}/{split}] done: {total / 360000:.2f} h, {prog['pitch_failures']} pitch failures, "
          f"{time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="+", help="corpus[:split], e.g. librispeech:dev-clean or cremad")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    for spec in args.specs:
        corpus, _, split = spec.partition(":")
        run(corpus, split or "all", args.workers)


if __name__ == "__main__":
    main()
