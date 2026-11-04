"""Download every raw dataset the five tasks need, verified against published checksums.

Archives are never extracted: /share6 has a 10k-file quota, and the corpora would
exceed it if unpacked. Everything downstream reads straight from these archives.

    python -m precompute.download            # download + verify everything
    python -m precompute.download --verify   # re-hash what is on disk
"""
import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST = RAW / "MANIFEST.json"

HF = "https://huggingface.co/datasets"
LS_SPLITS = ["train-clean-100", "dev-clean", "test-clean"]
MFA_FILES = {
    "train-clean-100": "data/train.clean.100-00000-of-00001-5b3234239fcb3b9d.parquet",
    "dev-clean": "data/dev.clean-00000-of-00001-2989bd68edb9ffdb.parquet",
    "test-clean": "data/test.clean-00000-of-00001-35bbc6f2952efd6e.parquet",
}


def hf_files():
    """(url, dest, algo, digest, size) for Hugging Face files; digests come from the Hub API."""
    out = []
    for split in LS_SPLITS:
        for name in ["cuts.000000.jsonl.gz", "recording.000000.tar"]:
            out.append(("anyspeech/ipapack_plus_2", f"librispeech_shar/{split}/{name}",
                        RAW / "librispeech_ipapack" / split / name))
    for split, path in MFA_FILES.items():
        out.append(("anyspeech/librispeech_MFA_alignments", path,
                    RAW / "librispeech_mfa" / f"{split}.parquet"))
    out.append(("confit/cremad", "crema-d.zip", RAW / "cremad" / "crema-d.zip"))

    entries, listings = [], {}
    for repo, path, dest in out:
        folder = path.rsplit("/", 1)[0] if "/" in path else ""
        key = (repo, folder)
        if key not in listings:
            api = f"https://huggingface.co/api/datasets/{repo}/tree/main/{folder}"
            with urllib.request.urlopen(api, timeout=60) as r:
                listings[key] = {f["path"]: f for f in json.load(r)}
        meta = listings[key][path]
        lfs = meta.get("lfs")
        algo, digest = ("sha256", lfs["oid"]) if lfs else (None, None)
        size = lfs["size"] if lfs else meta["size"]
        entries.append((f"{HF}/{repo}/resolve/main/{path}", dest, algo, digest, size))
    return entries


def other_files():
    entries = []
    # CREMA-D official repo snapshot: label CSVs + git-lfs pointers (sha256 of every WAV),
    # used to verify the mirror's audio. No published checksum for the snapshot itself.
    entries.append(("https://codeload.github.com/CheyneyComputerScience/CREMA-D/zip/refs/heads/master",
                    RAW / "cremad" / "CREMA-D-master.zip", None, None, None))
    # LibriSpeech speaker metadata (SPEAKERS.TXT: sex per speaker) for split audits.
    entries.append(("https://www.openslr.org/resources/12/raw-metadata.tar.gz",
                    RAW / "librispeech_meta" / "raw-metadata.tar.gz", None, None, 33373768))
    # Speech Commands v0.02 (Warden, 2018; CC-BY 4.0): keyword spotting, which replaced intonation
    # (the user, 2026-11-03). One archive with the official validation/testing lists inside.
    entries.append(("http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz",
                    RAW / "speech_commands" / "speech_commands_v0.02.tar.gz", None, None, None))
    # The CPC paper's LibriSpeech-100 train/test split (van den Oord et al., 2018; CPC_audio's Google
    # Drive folder 1BhJ2umKH3whguxMwifaKtSra0TgAbtfb): the speaker-ID baseline's protocol (2026-11-03),
    # and its Kaldi phone alignments (41 classes, one label per 10 ms) for CPC's phone-classification
    # protocol (phone_cpc, 2026-11-04).
    drive = "https://drive.google.com/uc?export=download&id="
    for name, file_id, size in (("train_split.txt", "1ubREoLQu47_ZDn39YWv1wvVPe2ZlIZAb", 370218),
                                ("test_split.txt", "1vSHmncPsRY7VWWAd_BtoWs9-fQ5cBrEB", 92589),
                                ("Readme.txt", "1Kg4EEVK_bS9OyrPl3Vn8YqPdKy7CMs7I", 819),
                                ("converted_aligned_phones.zip", "1bLuDkapGBERG_VYPS7fNZl5GXsQ9z3p2", 7042402)):
        entries.append((drive + file_id, RAW / "cpc_split" / name, None, None, size))
    return entries


def file_digest(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dest, size, retries=20):
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        if size is not None and have == size:
            break
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                mode = "ab" if (have and r.status == 206) else "wb"
                with open(part, mode) as f:
                    while chunk := r.read(1 << 22):
                        f.write(chunk)
            if size is None:
                break
        except Exception as e:  # network hiccup: resume from where we stopped
            print(f"  retry {attempt + 1}/{retries} for {dest.name}: {e}", flush=True)
            time.sleep(min(60, 5 * (attempt + 1)))
    if size is not None and part.stat().st_size != size:
        sys.exit(f"FAILED: {dest} has {part.stat().st_size} bytes, expected {size}")
    part.rename(dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="re-hash files already on disk")
    args = ap.parse_args()

    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    for url, dest, algo, digest, size in hf_files() + other_files():
        rel = str(dest.relative_to(ROOT))
        done = manifest.get(rel)
        if dest.exists() and done and not args.verify:
            print(f"ok (cached)  {rel}")
            continue
        if not dest.exists():
            mb = f"{size / 1e6:,.0f} MB" if size else "size unknown"
            print(f"downloading  {rel}  ({mb})", flush=True)
            fetch(url, dest, size)
        got = file_digest(dest, algo or "sha256")
        if digest and got != digest:
            sys.exit(f"CHECKSUM MISMATCH: {rel}\n  expected {algo}:{digest}\n  got      {got}")
        manifest[rel] = {"url": url, "bytes": dest.stat().st_size,
                         "algo": algo or "sha256", "digest": got,
                         "verified_against_published": bool(digest)}
        MANIFEST.write_text(json.dumps(manifest, indent=1))
        print(f"verified     {rel}  ({'published ' + algo if digest else 'recorded sha256'})", flush=True)
    print("all downloads complete")


if __name__ == "__main__":
    main()
