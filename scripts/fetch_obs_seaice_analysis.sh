#!/usr/bin/env bash
set -euo pipefail

REPO_URL="https://github.com/willrhobbs/Obs-seaice-analysis.git"
TARGET_DIR="external/Obs-seaice-analysis"

if [[ -d "$TARGET_DIR/.git" ]]; then
  echo "Updating existing Obs-seaice-analysis checkout..."
  git -C "$TARGET_DIR" pull --ff-only
else
  echo "Cloning Obs-seaice-analysis into $TARGET_DIR ..."
  git clone "$REPO_URL" "$TARGET_DIR"
fi

echo "Done. Python and NCL scripts are available in $TARGET_DIR"
