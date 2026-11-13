"""Copy the project (code + data + run results + the Claude session bundle) to a private Hugging Face dataset
repo, from which any server can fetch it (portable/hf_download.sh). Checkpoints (*.pt) are left out: the
user (2026-11-04) regenerates them.

    huggingface-cli login                                   # the user, in their own terminal (write token)
    bash portable/make_session_bundle.sh                    # refresh the session bundle first
    ~/.venvs/sal/bin/python portable/hf_upload.py <hf-user>/SAL_Project [--only data/raw,portable] [--dry-run]

Re-running is safe: large files already on the Hub are not sent again, so an interrupted upload resumes.
Repo layout (mirrors the project tree):
    code/SAL_Project.bundle   git bundle of every branch (git clone code/SAL_Project.bundle SAL_Project)
    data/raw/                 public corpora as downloaded (LibriSpeech IPAPack shards + MFA, CREMA-D, RAVDESS,
                              Speech Commands v0.02, CPC split)            <- /share6 data/raw
    data/features/            log-mel + pitch features, waveforms, k-means targets  <- home data/features
    data/tasks/, data/reports/  labels, splits, audits                     <- home data
    runs/                     every run's small files: configs, logs, results, chain log + registry <- home runs
    runs_share6/              small files of the runs kept on /share6 (old pilots, seed-0 full-rank dirs)
    portable/                 these scripts, requirements-lock.txt and session/ (Claude Code sessions + memory)
"""
import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]           # /share6/saswata.bose/SAL_Project
HOME_REPO = Path.home() / "SAL_Project"
NO_CKPT = ["*.pt", "*.pth", "*.ckpt", "*.tar", "*.tar.*", ".batch_rc/*", "**/.batch_rc/*", "*.lock", "**/__pycache__/*"]
PARTS = {  # part -> (local folder, ignore patterns[, path in repo when it is not the part's name])
    "data/raw": (ROOT / "data/raw", []),
    "data/features": (HOME_REPO / "data/features", []),
    "data/tasks": (HOME_REPO / "data/tasks", []),
    "data/reports": (HOME_REPO / "data/reports", []),
    "runs": (HOME_REPO / "runs", NO_CKPT),
    "runs_share6": (ROOT / "runs", NO_CKPT),
    "portable": (ROOT / "portable", ["**/__pycache__/*"]),
    # 2026-11-13: data not needed by queued runs left home for /share6 (analysis/results/home_cleanup.py); on the
    # Hub it goes back under data/features and data/tasks, so a download restores the full data/ tree
    "data/features_offline": (ROOT / "data/features_offline", [], "data/features"),
    "data/tasks_share6": (ROOT / "data/tasks", [], "data/tasks"),  # real files only: upload_folder skips symlinks
}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("repo_id", help="<hf user or org>/<name>, created as a private dataset repo if missing")
    p.add_argument("--only", default="", help="comma-separated parts (code and/or keys of PARTS)")
    p.add_argument("--dry-run", action="store_true", help="list what would be sent")
    args = p.parse_args()
    from huggingface_hub import HfApi
    from huggingface_hub.utils import filter_repo_objects
    only = [x for x in args.only.split(",") if x]
    # small parts first, so code, session and results land before the 30 GiB of data
    parts = only or ["code", "portable", "data/tasks", "data/tasks_share6", "data/reports", "runs", "runs_share6",
                     "data/raw", "data/features_offline", "data/features"]
    api = HfApi()
    if not args.dry_run:
        print(f"logged in as {api.whoami()['name']}", flush=True)
        api.create_repo(args.repo_id, repo_type="dataset", private=True, exist_ok=True)
    for part in parts:
        if part == "code":
            with tempfile.TemporaryDirectory() as tmp:
                bundle = Path(tmp) / "SAL_Project.bundle"
                subprocess.run(["git", "-C", str(ROOT), "bundle", "create", str(bundle), "--all"], check=True)
                print(f"code: git bundle {bundle.stat().st_size / 2**20:.1f} MB", flush=True)
                if not args.dry_run:
                    api.upload_file(path_or_fileobj=str(bundle), path_in_repo="code/SAL_Project.bundle",
                                    repo_id=args.repo_id, repo_type="dataset", commit_message="code: git bundle")
            continue
        folder, ignore, *repo_path = PARTS[part]
        repo_path = repo_path[0] if repo_path else part
        files = [f for f in filter_repo_objects((q.relative_to(folder).as_posix() for q in folder.rglob("*")
                                                 if q.is_file()), ignore_patterns=ignore)]
        size = sum((folder / f).stat().st_size for f in files)
        print(f"{part}: {len(files)} files, {size / 2**30:.2f} GiB from {folder}", flush=True)
        if args.dry_run:
            continue
        for attempt in range(1, 4):  # files already on the Hub are skipped on a retry
            try:
                api.upload_folder(folder_path=str(folder), path_in_repo=repo_path, repo_id=args.repo_id,
                                  repo_type="dataset", ignore_patterns=ignore, commit_message=f"{part} from {folder}")
                print(f"{part}: uploaded ({time.strftime('%H:%M:%S')})", flush=True)
                break
            except Exception as e:  # network or Hub hiccup
                print(f"{part}: attempt {attempt} failed: {type(e).__name__}: {e}", flush=True)
                if attempt == 3:
                    raise
                time.sleep(60 * attempt)


if __name__ == "__main__":
    sys.exit(main())
