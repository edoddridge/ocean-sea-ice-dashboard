#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/plot_from_ncl.sh <script.ncl>"
  exit 1
fi

SCRIPT="$1"

if ! command -v ncl >/dev/null 2>&1; then
  echo "ncl command not found. Install NCL before running this wrapper."
  exit 1
fi

ncl "$SCRIPT"
