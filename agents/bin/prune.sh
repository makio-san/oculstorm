#!/usr/bin/env bash
# Remove agent worktrees that no run is using, and data a crashed run left behind.
#
# Usage: bash agents/bin/prune.sh [hours]
# A worktree is removed when its index has not been written for [hours] (default 24).
# (OCULSTORM_AGENTS_ROOT as in workspace.sh.)
#
# Worktrees are disposable: workspace.sh resets and cleans one every time an agent sets it
# up, so nothing of value lives in them between runs. Work that matters is on a pushed branch.
# Reviewers get one worktree per pull request, so without this they pile up.
set -euo pipefail

HOURS="${1:-24}"
ROOT="${OCULSTORM_AGENTS_ROOT:-/Users/esma/Projects/oculstorm-agents}"
BASE="$ROOT/base"
[ -d "$BASE/.git/worktrees" ] || { echo "no worktrees under $ROOT"; exit 0; }

removed=0
kept=0
for meta in "$BASE"/.git/worktrees/*/; do
  [ -d "$meta" ] || continue
  name=$(basename "$meta")
  work="$ROOT/work/$name"
  stamp="$meta/index"
  [ -f "$stamp" ] || stamp="$meta/HEAD"
  if [ -n "$(find "$stamp" -mmin "+$((HOURS * 60))" 2>/dev/null)" ]; then
    git -C "$BASE" worktree remove --force "$work" 2>/dev/null || rm -rf "$work"
    removed=$((removed + 1))
  else
    # still in use or recent: only drop downloaded data that a finished run forgot
    if [ -z "$(find "$stamp" -mmin -360 2>/dev/null)" ]; then
      rm -f "$work/data/kaggle/omni2_hourly.parquet" "$work/data/raw/omni2_all_years.dat"
    fi
    kept=$((kept + 1))
  fi
done
git -C "$BASE" worktree prune
echo "worktrees removed: $removed, kept: $kept, size now: $(du -sh "$ROOT" | cut -f1)"
