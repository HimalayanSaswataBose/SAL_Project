#!/usr/bin/env bash
# Rebuild the project on a new server from the private Hugging Face copy (made by portable/hf_upload.py).
#
#   bash hf_download.sh <hf-user>/SAL_Project /path/to/workdir      # after: huggingface-cli login (read token)
#
# Result: /path/to/workdir/SAL_Project = the git repo (all branches) with data/, runs/ and portable/session/
# in place, a venv at /path/to/workdir/SAL_Project/.venv, and the Claude Code sessions restored for that path.
# Needs: git, python3 (3.11 was used), ~31 GB of disk. Plain git also works where git-lfs is installed:
#   git clone https://huggingface.co/datasets/<hf-user>/SAL_Project
set -euo pipefail
REPO_ID="${1:?usage: hf_download.sh <hf-user>/SAL_Project <workdir>}"
WORK="$(mkdir -p "${2:?workdir}" && cd "$2" && pwd -P)"
HF="$WORK/_hf"

python3 -m pip install --user -q "huggingface_hub>=0.32" 2>/dev/null || true
python3 -m huggingface_hub.commands.huggingface_cli download "$REPO_ID" --repo-type dataset --local-dir "$HF"

git clone "$HF/code/SAL_Project.bundle" "$WORK/SAL_Project"
P="$WORK/SAL_Project"
git -C "$P" remote rename origin bundle
mkdir -p "$P/data" "$P/runs"
for d in raw features tasks reports; do
    [ -d "$HF/data/$d" ] && cp -a --reflink=auto "$HF/data/$d/." "$P/data/$d/"
done
cp -a "$HF/runs/." "$P/runs/"
[ -d "$HF/runs_share6" ] && mkdir -p "$P/runs_share6" && cp -a "$HF/runs_share6/." "$P/runs_share6/"
mkdir -p "$P/portable" && cp -a -n "$HF/portable/." "$P/portable/"

# environment: torch 2.6.0 + CUDA 12.4 wheels, then the rest pinned as on the Ada cluster
python3 -m venv "$P/.venv"
"$P/.venv/bin/pip" install -q --upgrade pip
"$P/.venv/bin/pip" install -q torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
grep -vE '^(torch|torchaudio|torchvision)==' "$P/portable/requirements-lock.txt" > "$WORK/req.txt"
"$P/.venv/bin/pip" install -q -r "$WORK/req.txt" || echo "some pinned packages failed; see $WORK/req.txt"

(cd "$P" && bash portable/restore_session.sh)
echo
echo "Done. Delete $HF to free ~31 GB once the copy is checked. Then: cd $P && claude --resume <id above>"
