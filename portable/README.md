# Moving the project to another server

The code lives on GitHub (`HimalayanSaswataBose/SAL_Project`, private). Data, run results and the Claude Code sessions go to a **private Hugging Face dataset repo**, which is git + LFS underneath. Checkpoints are not copied; they are regenerated (the user, 2026-11-04).

| What | Size | Where it comes from |
|---|---|---|
| `code/SAL_Project.bundle` | 75 MB | `git bundle --all`: every branch with full history |
| `data/raw` | 9.7 GiB | public corpora as downloaded (checksums in `data/raw/MANIFEST.json`) |
| `data/features` | 20.1 GiB | `precompute/` output: log-mel, pitch, waveforms, k-means targets |
| `data/tasks`, `data/reports` | 0.1 GiB | labels, splits, audits |
| `runs`, `runs_share6` | 1.0 GiB | every run's config, logs, results, chain log and registry (no `*.pt`) |
| `portable/` | 0.1 GiB | these scripts, `requirements-lock.txt`, `session/` |

## Why Hugging Face rather than GitHub LFS
- **Cost.** GitHub Free and Pro include 10 GiB of LFS storage and 10 GiB of downloads a month. Our ~31 GiB would need a paid LFS budget, and every full download is billed. Hugging Face gives free accounts 100 GB of private storage and does not bill downloads.
- **File size.** GitHub LFS reportedly caps files at 2 GB on Free and Pro (not in GitHub's own docs). `wave.npy` (10.8 GiB), `fbank.npy` (5.4 GiB) and the LibriSpeech shard (6.0 GiB) would have to be split. Hugging Face accepts files up to 500 GB.
- **No local copy.** `hf_upload.py` streams files from where they are. A git-lfs push first copies everything into `.git/lfs` (another ~31 GiB), which the `/share6` and home quotas cannot hold.

## Upload (on the Ada cluster)
```bash
~/.venvs/sal/bin/huggingface-cli login          # you, in your terminal: a write token (never pasted to Claude)
bash portable/make_session_bundle.sh            # refresh the Claude session bundle
~/.venvs/sal/bin/python portable/hf_upload.py <hf-user>/SAL_Project --dry-run   # list what would be sent
~/.venvs/sal/bin/python portable/hf_upload.py <hf-user>/SAL_Project             # resumable; rerun after an interruption
```

## Download (on any server)
```bash
huggingface-cli login                           # a read token
bash hf_download.sh <hf-user>/SAL_Project ~/work    # fetch, git clone the bundle, place data/runs, venv, restore sessions
cd ~/work/SAL_Project && claude --resume 4d62b6d8-47b3-432f-82f7-2762f1ba376b
```
`hf_download.sh` comes from `portable/` in the repo, or from `https://huggingface.co/datasets/<hf-user>/SAL_Project/blob/main/portable/hf_download.sh`. Where git-lfs is installed, `git clone https://huggingface.co/datasets/<hf-user>/SAL_Project` gets the same files.

## The Claude Code session (`portable/session/`)
`make_session_bundle.sh` copies:
- this project's `~/.claude/projects/<slug>/`: all 9 session transcripts, their tool outputs, and the auto-memory;
- Claude's file history;
- the untracked session scratch `analysis/results/`: the chain drivers, GPU watcher and logs;
- the chain log and registry.

`restore_session.sh` puts them under the new server's project path. Claude Code finds sessions by that path, every non-alphanumeric character becoming `-`. After that, `claude --resume <id>` reopens the same conversation with the same memory.

Transcripts and memory still name the Ada paths (`/share6/saswata.bose/SAL_Project`, `~/SAL_Project`, `/scratch/saswata.bose`) and the Ada Slurm setup. Tell Claude the new layout after resuming. `chain.py` takes `SAL_REPO` for the code location. The chain registry is not restored, because it names processes on the old login nodes.
