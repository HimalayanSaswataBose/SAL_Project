#!/usr/bin/env bash
# Build portable/session/: everything needed to reopen this project's Claude Code sessions on another
# server (the user, 2026-11-04: "a special folder to obtain this exact same session in any other server").
#
#   bash portable/make_session_bundle.sh          # rebuild from the live files (run it again right before copying)
#
# Contents of portable/session/:
#   claude_project/    ~/.claude/projects/<slug>/ of this project: every session transcript (*.jsonl), their
#                      tool-result folders and the auto-memory (memory/). Claude Code finds sessions by the
#                      project's path, so restore_session.sh puts them under the new server's path.
#   file-history/      Claude Code's per-session copies of edited files (used by /rewind)
#   analysis_results/  analysis/results: the untracked session scratch (chain drivers, registry, GPU watcher,
#                      logs, one-off scripts); git tracks only its phase2/ and runlist.md
#   home_runs_meta/    the chain log and chain registry from ~/SAL_Project/runs
#   MANIFEST.txt       what was copied, from where, when; the session id to resume
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
SRC_PROJECT="${SRC_PROJECT:-/share6/saswata.bose/SAL_Project}"   # the path the sessions were recorded under
SLUG="$(printf '%s' "$SRC_PROJECT" | sed 's/[^A-Za-z0-9]/-/g')"
CLAUDE_DIR="${CLAUDE_CONFIG_DIR:-$HOME/.claude}"
HOME_REPO="${HOME_REPO:-$HOME/SAL_Project}"
OUT="$ROOT/portable/session"
MAIN_SESSION="${MAIN_SESSION:-4d62b6d8-47b3-432f-82f7-2762f1ba376b}"

[ -d "$CLAUDE_DIR/projects/$SLUG" ] || { echo "no Claude project folder $CLAUDE_DIR/projects/$SLUG" >&2; exit 1; }
rm -rf "$OUT.tmp" && mkdir -p "$OUT.tmp"

cp -a "$CLAUDE_DIR/projects/$SLUG" "$OUT.tmp/claude_project"
mkdir -p "$OUT.tmp/file-history"
for f in "$OUT.tmp"/claude_project/*.jsonl; do
    sid="$(basename "$f" .jsonl)"
    [ -d "$CLAUDE_DIR/file-history/$sid" ] && cp -a "$CLAUDE_DIR/file-history/$sid" "$OUT.tmp/file-history/"
done
# the untracked session scratch, without lock files and stale chain.py backups
tar -C "$ROOT/analysis" --exclude='*.lock' --exclude='chain.py.bak-*' --exclude='__pycache__' -cf - results \
    | (mkdir -p "$OUT.tmp/analysis_results" && tar -C "$OUT.tmp/analysis_results" --strip-components=1 -xf -)
mkdir -p "$OUT.tmp/home_runs_meta"
[ -f "$HOME_REPO/runs/chain.log" ] && cp -a "$HOME_REPO/runs/chain.log" "$OUT.tmp/home_runs_meta/"
[ -d "$HOME_REPO/runs/chains" ] && cp -a "$HOME_REPO/runs/chains" "$OUT.tmp/home_runs_meta/"

# Redact access tokens from every copied text file (2026-11-04: an HF write token was pasted into the chat).
# The patterns cannot match base64 data (which has no '_'), so images and PDFs in transcripts stay intact.
python3 - "$OUT.tmp" <<'PY'
import re, sys
from pathlib import Path
PAT = re.compile(rb"(hf_|ghp_|gho_|github_pat_|sk-ant-)[A-Za-z0-9_\-]{20,}")
# 2026-11-12: also a passphrase typed into the chat ("passphrase: ...") and the content of any tool call that
# tried to write one to a file under ~/.cache/sshp/ (matched by context, so no secret appears in this script)
PASS = re.compile(rb"(?i)(pass ?phrase\s*[:=]\s*)[^\s\"\\]+")
SSHP = re.compile(rb'("file_path"\s*:\s*"[^"]*/\.cache/sshp/[^"]*"\s*,\s*"content"\s*:\s*")((?:[^"\\]|\\.)*)(")')
n = 0
for f in Path(sys.argv[1]).rglob("*"):
    if not f.is_file() or f.is_symlink():
        continue
    data = f.read_bytes()
    data, k1 = PASS.subn(lambda m: m.group(1) + b"REDACTED", data)
    data, k2 = SSHP.subn(lambda m: m.group(1) + b"REDACTED" + m.group(3), data)
    new, k = PAT.subn(lambda m: m.group(1) + b"REDACTED", data)
    k += k1 + k2
    if k:
        f.write_bytes(new)
        n += k
print(f"redacted {n} token(s)")
PY

{
    echo "built:            $(date '+%F %T %Z') on $(hostname -s)"
    echo "source project:   $SRC_PROJECT  (Claude slug $SLUG)"
    echo "home code copy:   $HOME_REPO"
    echo "git HEAD:         $(git -C "$ROOT" rev-parse HEAD) ($(git -C "$ROOT" log -1 --format=%s))"
    echo "claude code:      $(claude --version 2>/dev/null || echo unknown)"
    echo "resume:           claude --resume $MAIN_SESSION   (the main session; earlier ones are listed by 'claude --resume')"
    echo
    echo "sessions (newest first):"
    ls -t "$OUT.tmp"/claude_project/*.jsonl | while read -r f; do
        printf '  %s  %6s  last write %s\n' "$(basename "$f" .jsonl)" "$(du -h --apparent-size "$f" | cut -f1)" \
            "$(date -d @"$(stat -c %Y "$f")" '+%F %T')"
    done
    echo
    echo "files: $(find "$OUT.tmp" -type f | wc -l), $(du -sh --apparent-size "$OUT.tmp" | cut -f1)"
} > "$OUT.tmp/MANIFEST.txt"

rm -rf "$OUT" && mv "$OUT.tmp" "$OUT"
cat "$OUT/MANIFEST.txt"
