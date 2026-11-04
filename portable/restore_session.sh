#!/usr/bin/env bash
# Reopen this project's Claude Code sessions on a new server. Run from the restored project folder:
#
#   cd /path/to/SAL_Project && bash portable/restore_session.sh [--force]
#   claude --resume <session id printed below>
#
# Claude Code keys sessions and auto-memory by the project's absolute path (every character other than
# a letter or digit becomes '-'), so the copied files go under the slug of *this* path, whatever it is.
# --force overwrites files already there (e.g. a session continued on this server).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
B="$ROOT/portable/session"
[ -f "$B/MANIFEST.txt" ] || { echo "no session bundle at $B (build it with make_session_bundle.sh on the old server)" >&2; exit 1; }
FORCE="${1:-}"
CP=(cp -a -n); [ "$FORCE" = "--force" ] && CP=(cp -a)
CLAUDE_DIR="${CLAUDE_CONFIG_DIR:-$HOME/.claude}"
SLUG="$(printf '%s' "$ROOT" | sed 's/[^A-Za-z0-9]/-/g')"
DEST="$CLAUDE_DIR/projects/$SLUG"

mkdir -p "$DEST" "$CLAUDE_DIR/file-history" "$ROOT/analysis/results"
"${CP[@]}" "$B/claude_project/." "$DEST/"
"${CP[@]}" "$B/file-history/." "$CLAUDE_DIR/file-history/"
"${CP[@]}" "$B/analysis_results/." "$ROOT/analysis/results/"
mkdir -p "$ROOT/runs"
[ -f "$B/home_runs_meta/chain.log" ] && "${CP[@]}" "$B/home_runs_meta/chain.log" "$ROOT/runs/"
# the chain registry is not restored: its entries name processes on the old login nodes

echo "sessions and memory -> $DEST"
echo "session scratch     -> $ROOT/analysis/results"
echo
sed -n '/^resume:/p' "$B/MANIFEST.txt"
echo
echo "Note: transcripts and memory name the old paths (/share6/saswata.bose/SAL_Project, ~/SAL_Project,"
echo "/scratch/saswata.bose on the Ada nodes) and Slurm settings of the Ada cluster; tell Claude the new"
echo "layout after resuming. chain.py's REPO honours \$SAL_REPO."
