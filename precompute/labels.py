"""Build every task's label tables and train/dev/test splits from the precomputed features.

    python -m precompute.labels

Writes data/tasks/<task>/<split>.npz plus data/tasks/<task>/meta.json (class names,
feature source per split, split rules, counts). Row fields:
  utt          row in data/features/<source>/index.parquet
  start, end   input-frame span [start, end) at 10 ms (frame k centred at 12.5 + 10k ms)
  label        class id (see meta.json); -1 rows are already filtered out

Split rules (seed 1234):
  phoneme, place_manner, intonation   LibriSpeech train-clean-100 / dev-clean / test-clean
                                      (speaker-disjoint by construction)
  speaker_id   train-clean-100 speakers with >= 2 chapters; one chapter per speaker is held out
               (cross-session): test = 20 of its utterances, dev = 5 others, train = the
               speaker's other chapters, so no dev or test session is seen in training
  emotion      CREMA-D split by actor, sex-stratified (5M+5F test, 5M+5F dev, rest train)
"""
import csv
import io
import json
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.signal import medfilt

from common.phonetics import MANNER, MANNERS, PHONES, PLACE, PLACES, VOICELESS

ROOT = Path(__file__).resolve().parents[1]
RAW, FEAT, TASKS = ROOT / "data" / "raw", ROOT / "data" / "features", ROOT / "data" / "tasks"
SEED = 1234
LS_SPLITS = {"train": "train-clean-100", "dev": "dev-clean", "test": "test-clean"}
SIL = -2  # alignment code for [SIL]; [UNK] is -1 and counts as speech when cutting phrases

# Intonation: final F0 movement over the last 300 ms of voicing in each pause-delimited phrase.
PAUSE_S = 0.15          # internal [SIL] at least this long ends a phrase
FINAL_WINDOW = 30       # frames (300 ms) ending at the phrase's last voiced frame
MIN_VOICED = 10         # voiced frames needed inside that window
RISE_FALL_ST = 1.0      # |movement| >= 1 st -> rise / fall (about 2x the glissando threshold at 300 ms)
LEVEL_ST = 0.5          # |movement| < 0.5 st -> level; in between is ambiguous and dropped
MAX_CROP = 800          # keep at most the final 8 s of a phrase
INTONATION = ["fall", "level", "rise"]

TEST_PER_SPEAKER, DEV_PER_SPEAKER = 20, 5  # equal per speaker, so accuracy = mean per-speaker accuracy

EMOTIONS = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]
CREMAD_BAD = {"1076_MTI_SAD_XX"}                                # README: WAV has no audio


def frames_at(t):
    """First input frame whose centre (12.5 + 10k ms) is at or after time t (seconds)."""
    return np.maximum(0, np.ceil(np.asarray(t) * 100 - 1.25 - 1e-6)).astype(np.int64)


def load_index(source):
    return pq.read_table(FEAT / source / "index.parquet").to_pandas()


def save(task, split, **arrays):
    out = TASKS / task
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{split}.npz", **arrays)


def counts(labels, names):
    c = np.bincount(labels, minlength=len(names))
    return {n: int(v) for n, v in zip(names, c)}


# ---------------------------------------------------------------- segment tasks

def alignments(split):
    """utt_id -> (phone ids, start s, end s) as flat numpy slices; phone id -1 = [SIL]/[UNK].

    Columnar on purpose: 3.5M phones as Python objects would need ~0.5 GB on a 2 GiB node.
    """
    t = pq.read_table(RAW / "librispeech_mfa" / f"{LS_SPLITS[split]}.parquet",
                      columns=["identifier", "phones", "start", "end"])
    phones, start, end = (t[c].combine_chunks() for c in ("phones", "start", "end"))
    offsets = phones.offsets.to_numpy()
    assert (offsets == start.offsets.to_numpy()).all() and (offsets == end.offsets.to_numpy()).all()
    codes = pc.dictionary_encode(phones.flatten())
    lookup = np.array([PHONES.index(v) if v in PHONES else (SIL if v == "[SIL]" else -1)
                       for v in codes.dictionary.to_pylist()], np.int16)
    ids = lookup[codes.indices.to_numpy()]
    st, en = start.flatten().to_numpy(), end.flatten().to_numpy()
    return {uid: (ids[a:b], st[a:b], en[a:b])
            for uid, a, b in zip(t["identifier"].to_pylist(), offsets[:-1], offsets[1:])}


def segment_tasks():
    meta_ph = {"classes": PHONES, "unit": "phone segment", "sources": {}, "counts": {}}
    meta_pm = {"manner_classes": MANNERS, "place_classes": PLACES, "voicing_classes": ["voiced", "voiceless"],
               "place_note": "place = -1 for vowels (no place of articulation)",
               "unit": "phone segment", "sources": {}, "counts": {}}
    for split, ls in LS_SPLITS.items():
        index, ali = load_index(f"librispeech/{ls}"), alignments(split)
        utt, start, end, lab = [], [], [], []
        for row, (uid, nf) in enumerate(zip(index.utt_id, index.n_frames)):
            if uid not in ali:
                continue
            ph, st, en = ali[uid]
            keep = ph >= 0
            s = np.minimum(frames_at(st[keep]), nf - 1)
            e = np.maximum(np.minimum(frames_at(en[keep]), nf), s + 1)
            utt.append(np.full(int(keep.sum()), row, np.int32))
            start.append(s.astype(np.int32))
            end.append(e.astype(np.int32))
            lab.append(ph[keep].astype(np.int16))
        utt, start, end, lab = map(np.concatenate, (utt, start, end, lab))
        manner = np.array([MANNERS.index(MANNER[p]) for p in PHONES], np.int8)[lab]
        place = np.array([PLACES.index(PLACE[p]) if PLACE[p] else -1 for p in PHONES], np.int8)[lab]
        voicing = np.array([int(p in VOICELESS) for p in PHONES], np.int8)[lab]
        save("phoneme", split, utt=utt, start=start, end=end, label=lab)
        save("place_manner", split, utt=utt, start=start, end=end, manner=manner, place=place, voicing=voicing)
        for m in (meta_ph, meta_pm):
            m["sources"][split] = f"librispeech/{ls}"
        meta_ph["counts"][split] = counts(lab, PHONES)
        meta_pm["counts"][split] = {"manner": counts(manner, MANNERS), "place": counts(place[place >= 0], PLACES)}
        print(f"  phoneme/place_manner {split}: {len(lab):,} segments from {len(set(utt.tolist())):,} utterances")
    (TASKS / "phoneme" / "meta.json").write_text(json.dumps(meta_ph, indent=1))
    (TASKS / "place_manner" / "meta.json").write_text(json.dumps(meta_pm, indent=1))


# ---------------------------------------------------------------- intonation

def phrases(a):
    """Pause-delimited phrases [(start_s, end_s)] from one utterance's alignment."""
    out, cur = [], None
    for p, s, e in zip(*a):
        if p == SIL:
            if cur and e - s >= PAUSE_S:
                out.append(cur)
                cur = None
            continue
        cur = [cur[0] if cur else s, e]
    if cur:
        out.append(cur)
    return out


def final_movement(f0):
    """Semitone change of a line fit over the final 300 ms of voicing, or None."""
    voiced = np.flatnonzero(f0 > 0)
    if len(voiced) == 0:
        return None, 0
    win = voiced[voiced > voiced[-1] - FINAL_WINDOW]
    if len(win) < MIN_VOICED:
        return None, len(win)
    st = medfilt(12 * np.log2(f0[win].astype(np.float64)), kernel_size=5)
    t = win * 0.01
    slope = np.polyfit(t, st, 1)[0]
    return float(slope * (t[-1] - t[0])), len(win)


def intonation_label(delta):
    if delta is None:
        return -1
    if delta >= RISE_FALL_ST:
        return 2
    if delta <= -RISE_FALL_ST:
        return 0
    return 1 if abs(delta) < LEVEL_ST else -1


def intonation():
    meta = {"classes": INTONATION, "unit": "pause-delimited phrase",
            "rule": {"pause_s": PAUSE_S, "final_window_ms": FINAL_WINDOW * 10, "min_voiced_frames": MIN_VOICED,
                     "rise_fall_st": RISE_FALL_ST, "level_st": LEVEL_ST, "max_crop_s": MAX_CROP / 100,
                     "f0": "two-pass speaker-adaptive Praat (precompute/pitch.py), 5-point median filter"},
            "sources": {}, "counts": {}, "dropped": {}}
    for split, ls in LS_SPLITS.items():
        index, ali = load_index(f"librispeech/{ls}"), alignments(split)
        pitch = np.load(FEAT / "librispeech" / ls / "pitch.npy", mmap_mode="r")
        rows = {"utt": [], "start": [], "end": [], "delta_st": [], "n_voiced": [], "label": []}
        dropped = {"unvoiced_end": 0, "ambiguous": 0}
        for row, (uid, off, nf) in enumerate(zip(index.utt_id, index.offset, index.n_frames)):
            a = ali.get(uid)
            if a is None:
                continue
            f0_utt = np.asarray(pitch[off:off + nf, 0], dtype=np.float32)
            for s_t, e_t in phrases(a):
                s, e = int(frames_at(s_t)), int(min(frames_at(e_t), nf))
                if e - s < 10:
                    continue
                delta, nv = final_movement(f0_utt[s:e])
                lab = intonation_label(delta)
                if lab < 0:
                    dropped["unvoiced_end" if delta is None else "ambiguous"] += 1
                    continue
                rows["utt"].append(row)
                rows["start"].append(max(s, e - MAX_CROP))
                rows["end"].append(e)
                rows["delta_st"].append(delta)
                rows["n_voiced"].append(nv)
                rows["label"].append(lab)
        dtypes = {"utt": np.int32, "start": np.int32, "end": np.int32, "delta_st": np.float32,
                  "n_voiced": np.int16, "label": np.int8}
        arrays = {k: np.array(v, dtypes[k]) for k, v in rows.items()}
        save("intonation", split, **arrays)
        meta["sources"][split] = f"librispeech/{ls}"
        meta["counts"][split] = counts(arrays["label"], INTONATION)
        meta["dropped"][split] = dropped
        print(f"  intonation {split}: {meta['counts'][split]}  dropped {dropped}")
    (TASKS / "intonation" / "meta.json").write_text(json.dumps(meta, indent=1))


# ---------------------------------------------------------------- speaker identification

def librispeech_sex():
    with tarfile.open(RAW / "librispeech_meta" / "raw-metadata.tar.gz") as tf:
        text = tf.extractfile("LibriSpeech/SPEAKERS.TXT").read().decode()
    sex = {}
    for line in text.splitlines():
        if line.startswith(";") or "|" not in line:
            continue
        fields = [f.strip() for f in line.split("|")]
        sex[fields[0]] = fields[1]
    return sex


def speaker_id():
    rng = np.random.default_rng(SEED)
    index = load_index("librispeech/train-clean-100")
    sex = librispeech_sex()
    chapters = index.groupby("speaker").chapter.unique()
    speakers = sorted(s for s, ch in chapters.items() if len(ch) >= 2)
    label_of = {s: i for i, s in enumerate(speakers)}
    split_rows = {"train": [], "dev": [], "test": []}
    held_out = {}
    for s in speakers:
        rows = index.index[index.speaker == s].to_numpy()
        per_ch = index.loc[rows].groupby("chapter").size()
        # Hold out the smallest chapter that can supply both the test and the dev utterances, so
        # training keeps as much audio as possible; chapter size says nothing about the voice.
        # Dev comes from the held-out session too: dev drawn from the training chapters shares
        # their sessions and reaches macro-F1 1.0 early, so it could not pick checkpoints.
        eligible = per_ch[per_ch >= TEST_PER_SPEAKER + DEV_PER_SPEAKER]
        assert len(eligible), f"speaker {s}: no chapter with {TEST_PER_SPEAKER + DEV_PER_SPEAKER} utterances"
        test_ch = eligible.sort_values(kind="stable").index[0]
        held_out[s] = test_ch
        in_test_ch = index.chapter.to_numpy()[rows] == test_ch
        held = rng.permutation(rows[in_test_ch])  # beyond test + dev, the rest of that chapter is unused
        split_rows["test"].extend(held[:TEST_PER_SPEAKER])
        split_rows["dev"].extend(held[TEST_PER_SPEAKER:TEST_PER_SPEAKER + DEV_PER_SPEAKER])
        split_rows["train"].extend(rows[~in_test_ch])
    meta = {"classes": speakers, "sex": [sex[s] for s in speakers], "unit": "utterance",
            "source": "librispeech/train-clean-100", "test_chapter": held_out,
            "rule": f"one held-out chapter per speaker (cross-session; the speaker's smallest chapter with >= "
                    f"{TEST_PER_SPEAKER + DEV_PER_SPEAKER} utterances): test = {TEST_PER_SPEAKER} of its utterances, "
                    f"dev = {DEV_PER_SPEAKER} others, the rest of it unused; train = the speaker's other chapters",
            "excluded_single_chapter_speakers": sorted(s for s, ch in chapters.items() if len(ch) < 2),
            "sources": {}, "counts": {}}
    for split, rows in split_rows.items():
        rows = np.sort(np.array(rows, np.int64))
        lab = np.array([label_of[s] for s in index.speaker.to_numpy()[rows]], np.int16)
        save("speaker_id", split, utt=rows.astype(np.int32), start=np.zeros(len(rows), np.int32),
             end=index.n_frames.to_numpy()[rows].astype(np.int32), label=lab)
        meta["sources"][split] = "librispeech/train-clean-100"
        meta["counts"][split] = {"utterances": int(len(rows)),
                                 "hours": round(float(index.duration.to_numpy()[rows].sum() / 3600), 2),
                                 "min_per_speaker": int(np.bincount(lab, minlength=len(speakers)).min())}
        print(f"  speaker_id {split}: {meta['counts'][split]}")
    (TASKS / "speaker_id" / "meta.json").write_text(json.dumps(meta, indent=1))


# ---------------------------------------------------------------- emotion

def cremad_csv(name):
    with zipfile.ZipFile(RAW / "cremad" / "CREMA-D-master.zip") as z:
        return list(csv.DictReader(io.StringIO(z.read(f"CREMA-D-master/{name}").decode("utf-8-sig"))))


def emotion():
    rng = np.random.default_rng(SEED)
    index = load_index("cremad/all")
    demo = {r["ActorID"]: r for r in cremad_csv("VideoDemographics.csv")}
    letter = {"A": "ANG", "D": "DIS", "F": "FEA", "H": "HAP", "N": "NEU", "S": "SAD"}  # ties look like "N:S"
    votes = {r["FileName"]: letter.get(r["VoiceVote"], "") for r in cremad_csv("processedResults/summaryTable.csv")}
    ok = (index.sha256_matches_official & ~index.utt_id.isin(CREMAD_BAD) & (index.duration >= 0.5)).to_numpy()

    actors = sorted(index.speaker.unique())
    by_sex = {sx: rng.permutation([a for a in actors if demo[a]["Sex"] == sx]).tolist() for sx in ("Male", "Female")}
    split_of = {}
    for sx, group in by_sex.items():
        for i, a in enumerate(group):
            split_of[a] = "test" if i < 5 else "dev" if i < 10 else "train"

    meta = {"classes": EMOTIONS, "unit": "utterance (whole clip)", "label": "intended (displayed) emotion",
            "extra": "voice_vote = audio-only crowd majority (-1 if missing or tied)",
            "actors": {s: sorted(a for a, v in split_of.items() if v == s) for s in ("train", "dev", "test")},
            "excluded": index.utt_id[~ok].tolist(), "sources": {}, "counts": {}}
    voice = np.array([EMOTIONS.index(v) if v in EMOTIONS else -1
                      for v in (votes.get(u, "") for u in index.utt_id)], np.int8)
    label = np.array([EMOTIONS.index(e) for e in index.emotion], np.int8)
    for split in ("train", "dev", "test"):
        rows = np.flatnonzero(ok & index.speaker.map(split_of).eq(split).to_numpy())
        save("emotion", split, utt=rows.astype(np.int32), start=np.zeros(len(rows), np.int32),
             end=index.n_frames.to_numpy()[rows].astype(np.int32), label=label[rows], voice_vote=voice[rows])
        meta["sources"][split] = "cremad/all"
        sexes = [demo[a]["Sex"] for a in meta["actors"][split]]
        meta["counts"][split] = {**counts(label[rows], EMOTIONS), "clips": int(len(rows)),
                                 "actors": len(sexes), "male": sexes.count("Male"), "female": sexes.count("Female")}
        print(f"  emotion {split}: {meta['counts'][split]}")

    (TASKS / "emotion" / "meta.json").write_text(json.dumps(meta, indent=1))


# ---------------------------------------------------------------- one-to-one protocols (2026-11-03)
# The user asked for baselines matched in size (~100M) and training data, and for our models to be
# scored on each baseline's own protocol, leakage included. Each builder below writes a separate task.

CPC_WINDOW = 128  # frames = 20480 samples = 1.28 s, the CPC_audio evaluation window


def phoneme_ctc():
    """Phone sequences per utterance for CTC (SUPERB phoneme recognition protocol: train-clean-100 /
    dev-clean / test-clean, no boundaries, PER). Phones are the MFA alignment's 39 ARPAbet phones in
    order, [SIL] and [UNK] dropped; rows are whole utterances (start 0, end n_frames)."""
    meta = {"classes": PHONES, "unit": "utterance (phone sequence)", "blank": len(PHONES),
            "rule": "MFA phones in order, [SIL]/[UNK] removed; SUPERB PR splits", "sources": {}, "counts": {}}
    for split, ls in LS_SPLITS.items():
        index, ali = load_index(f"librispeech/{ls}"), alignments(split)
        rows, seqs = [], []
        for row, uid in enumerate(index.utt_id):
            if uid in ali:
                ph = ali[uid][0]
                ph = ph[ph >= 0]
                if len(ph):
                    rows.append(row)
                    seqs.append(ph.astype(np.int16))
        rows = np.array(rows, np.int64)
        offsets = np.concatenate([[0], np.cumsum([len(q) for q in seqs])]).astype(np.int64)
        save("phoneme_ctc", split, utt=rows.astype(np.int32), start=np.zeros(len(rows), np.int32),
             end=index.n_frames.to_numpy()[rows].astype(np.int32), label=np.zeros(len(rows), np.int16),
             phones=np.concatenate(seqs), phone_offsets=offsets)
        meta["sources"][split] = f"librispeech/{ls}"
        meta["counts"][split] = {"utterances": int(len(rows)), "phones": int(offsets[-1])}
        print(f"  phoneme_ctc {split}: {meta['counts'][split]}")
    (TASKS / "phoneme_ctc" / "meta.json").write_text(json.dumps(meta, indent=1))


def windows(rows, n_frames, size=CPC_WINDOW):
    """Non-overlapping `size`-frame windows of each row (a final partial window is dropped)."""
    utt, start = [], []
    for r in rows:
        for s in range(0, int(n_frames[r]) - size + 1, size):
            utt.append(r)
            start.append(s)
    return np.array(utt, np.int64), np.array(start, np.int64)


def speaker_cpc():
    """CPC's LibriSpeech-100 split (van den Oord et al., 2018): 251 speakers, utterances drawn at random,
    so every test speaker and session is also in training. Dev = 10% of the CPC train utterances per
    speaker (the CPC readme asks for a validation set from the training files). Train rows are whole
    utterances; dev and test rows are non-overlapping 1.28 s windows (CPC_audio's evaluation unit);
    test_utt keeps the whole test utterances."""
    rng = np.random.default_rng(SEED)
    index = load_index("librispeech/train-clean-100")
    row_of = {u: i for i, u in enumerate(index.utt_id)}
    lists = {k: (RAW / "cpc_split" / f"{k}_split.txt").read_text().split() for k in ("train", "test")}
    speakers = sorted({u.split("-")[0] for u in lists["train"]}, key=int)
    label_of = {s: i for i, s in enumerate(speakers)}
    train_rows = np.array([row_of[u] for u in lists["train"]], np.int64)
    dev_rows = []
    for s in speakers:
        mine = train_rows[index.speaker.to_numpy()[train_rows] == s]
        dev_rows.extend(rng.permutation(mine)[: max(1, round(0.1 * len(mine)))])
    dev_rows = np.sort(np.array(dev_rows, np.int64))
    train_rows = np.sort(np.setdiff1d(train_rows, dev_rows))
    test_rows = np.sort(np.array([row_of[u] for u in lists["test"]], np.int64))
    nf = index.n_frames.to_numpy()
    lab = lambda rows: np.array([label_of[s] for s in index.speaker.to_numpy()[rows]], np.int16)
    meta = {"classes": speakers, "unit": "utterance (train, test_utt); 1.28 s window (dev, test)",
            "source": "librispeech/train-clean-100", "window_frames": CPC_WINDOW,
            "rule": "CPC train/test split (CPC_audio Google Drive); dev = 10% of CPC train per speaker",
            "leakage": "random utterance split: test speakers and recording sessions also occur in training",
            "sources": {}, "counts": {}}
    for split, rows in (("train", train_rows), ("dev", dev_rows), ("test", test_rows), ("test_utt", test_rows)):
        if split in ("dev", "test"):
            utt, start = windows(rows, nf)
            end = start + CPC_WINDOW
        else:
            utt, start, end = rows, np.zeros(len(rows), np.int64), nf[rows]
        save("speaker_cpc", split, utt=utt.astype(np.int32), start=start.astype(np.int32),
             end=end.astype(np.int32), label=lab(utt))
        meta["sources"][split] = "librispeech/train-clean-100"
        meta["counts"][split] = {"items": int(len(utt)), "utterances": int(len(rows))}
        print(f"  speaker_cpc {split}: {meta['counts'][split]}")
    (TASKS / "speaker_cpc" / "meta.json").write_text(json.dumps(meta, indent=1))


def phone_cpc():
    """CPC's phone-classification protocol (van den Oord et al., 2018; the user, 2026-11-04): the Kaldi
    phone alignments released with CPC (converted_aligned_phones.zip: 41 classes, one label per 10 ms;
    their frame counts equal our feature frames for every train-clean-100 utterance) on CPC's train/test
    split, with speaker_cpc's dev utterances (10% of CPC train per speaker), so both CPC protocols share
    one split. Train rows are whole utterances (training takes random 1.28 s crops); dev and test rows are
    non-overlapping 1.28 s windows (CPC_audio's evaluation unit); test_utt keeps whole test utterances.
    Row arrays as speaker_cpc, plus frame_labels (int8, every row's [start, end) frames back to back)
    and label_offsets. Metric: frame accuracy (CPC: linear probe 64.6%, supervised 74.6%)."""
    index = load_index("librispeech/train-clean-100")
    nf = index.n_frames.to_numpy()
    row_of = {u: i for i, u in enumerate(index.utt_id)}
    split_rows = {}
    for split, src in (("train", "train"), ("dev", "dev"), ("test", "test_utt")):
        with np.load(TASKS / "speaker_cpc" / f"{src}.npz") as z:
            split_rows[split] = np.unique(z["utt"]).astype(np.int64)
    split_rows["test_utt"] = split_rows["test"]
    labels = {}
    with zipfile.ZipFile(RAW / "cpc_split" / "converted_aligned_phones.zip") as z:
        with z.open("converted_aligned_phones.txt") as f:
            for line in io.TextIOWrapper(f):
                uid, _, rest = line.partition(" ")
                lab = np.array(rest.split(), np.int8)
                row = row_of[uid]
                assert len(lab) == nf[row], f"{uid}: {len(lab)} labels for {nf[row]} frames"
                labels[row] = lab
    n_classes = 1 + max(int(v.max()) for v in labels.values())
    freq = np.bincount(np.concatenate([labels[r] for r in split_rows["train"]]), minlength=n_classes)
    meta = {"classes": [f"ph{i:02d}" for i in range(n_classes)],
            "unit": "10 ms frame; items are whole utterances (train, test_utt) or 1.28 s windows (dev, test)",
            "source": "librispeech/train-clean-100", "window_frames": CPC_WINDOW,
            "rule": "CPC train/test split; dev = speaker_cpc's dev (10% of CPC train per speaker)",
            "labels": "CPC's Kaldi alignments (converted_aligned_phones.txt); class ids as released "
                      f"(the most frequent, {int(freq.argmax())}, is silence)",
            "leakage": "random utterance split: test speakers and sessions also occur in training",
            "train_class_frames": freq.tolist(), "sources": {}, "counts": {}}
    for split, rows in split_rows.items():
        if split in ("dev", "test"):
            utt, start = windows(rows, nf)
            end = start + CPC_WINDOW
        else:
            utt, start, end = rows, np.zeros(len(rows), np.int64), nf[rows]
        frames = [labels[u][s:e] for u, s, e in zip(utt, start, end)]
        offsets = np.concatenate([[0], np.cumsum([len(x) for x in frames])]).astype(np.int64)
        save("phone_cpc", split, utt=utt.astype(np.int32), start=start.astype(np.int32), end=end.astype(np.int32),
             label=np.zeros(len(utt), np.int16), frame_labels=np.concatenate(frames), label_offsets=offsets)
        meta["sources"][split] = "librispeech/train-clean-100"
        meta["counts"][split] = {"items": int(len(utt)), "utterances": int(len(rows)), "frames": int(offsets[-1])}
        print(f"  phone_cpc {split}: {meta['counts'][split]}")
    (TASKS / "phone_cpc" / "meta.json").write_text(json.dumps(meta, indent=1))


def emotion_random():
    """CREMA-D split at random into 70 / 15 / 15 % of clips, stratified by emotion, as in SepTr
    (Ristea et al., 2022), whose split files are not published: actors are shared across splits.
    Same clips, labels and exclusions as the emotion task."""
    rng = np.random.default_rng(SEED)
    index = load_index("cremad/all")
    ok = (index.sha256_matches_official & ~index.utt_id.isin(CREMAD_BAD) & (index.duration >= 0.5)).to_numpy()
    label = np.array([EMOTIONS.index(e) for e in index.emotion], np.int8)
    split_rows = {"train": [], "dev": [], "test": []}
    for c in range(len(EMOTIONS)):
        rows = rng.permutation(np.flatnonzero(ok & (label == c)))
        n_test = n_dev = round(0.15 * len(rows))
        split_rows["test"].extend(rows[:n_test])
        split_rows["dev"].extend(rows[n_test:n_test + n_dev])
        split_rows["train"].extend(rows[n_test + n_dev:])
    meta = {"classes": EMOTIONS, "unit": "utterance (whole clip)", "label": "intended (displayed) emotion",
            "rule": "random 70/15/15 of clips, stratified by emotion (SepTr protocol; its split is unpublished)",
            "leakage": "random clip split: every actor (and sentence) occurs in train, dev and test",
            "sources": {}, "counts": {}}
    for split, rows in split_rows.items():
        rows = np.sort(np.array(rows, np.int64))
        save("emotion_random", split, utt=rows.astype(np.int32), start=np.zeros(len(rows), np.int32),
             end=index.n_frames.to_numpy()[rows].astype(np.int32), label=label[rows])
        meta["sources"][split] = "cremad/all"
        meta["counts"][split] = {**counts(label[rows], EMOTIONS), "clips": int(len(rows)),
                                 "actors": int(index.speaker.iloc[rows].nunique())}
        print(f"  emotion_random {split}: {meta['counts'][split]}")
    (TASKS / "emotion_random" / "meta.json").write_text(json.dumps(meta, indent=1))


KWS_SOURCE = "speech_commands/v0.02"


def kws():
    """Keyword spotting, Speech Commands v0.02 (Warden, 2018): the 35 words, official validation and
    testing lists (by speaker hash, so speakers do not cross splits); _background_noise_ unused."""
    index = load_index(KWS_SOURCE)
    words = sorted(index.word.unique())
    meta = {"classes": words, "unit": "clip (about 1 s)", "rule": "official validation_list / testing_list",
            "sources": {}, "counts": {}}
    for split in ("train", "dev", "test"):
        rows = np.flatnonzero(index.split.eq({"dev": "validation", "test": "testing"}.get(split, split)).to_numpy())
        lab = np.array([words.index(w) for w in index.word.to_numpy()[rows]], np.int16)
        save("kws", split, utt=rows.astype(np.int32), start=np.zeros(len(rows), np.int32),
             end=index.n_frames.to_numpy()[rows].astype(np.int32), label=lab)
        meta["sources"][split] = KWS_SOURCE
        meta["counts"][split] = {"clips": int(len(rows)), "speakers": int(index.speaker.iloc[rows].nunique())}
        print(f"  kws {split}: {meta['counts'][split]}")
    (TASKS / "kws" / "meta.json").write_text(json.dumps(meta, indent=1))


BUILDERS = {f.__name__: f for f in (segment_tasks, intonation, speaker_id, emotion,
                                    phoneme_ctc, speaker_cpc, emotion_random, kws, phone_cpc)}


def main():
    """python -m precompute.labels [builder ...]  (default: the original four)"""
    import sys
    names = sys.argv[1:] or ["segment_tasks", "intonation", "speaker_id", "emotion"]
    for name in names:
        print(name)
        BUILDERS[name]()


if __name__ == "__main__":
    main()
