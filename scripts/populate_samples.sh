#!/usr/bin/env bash
# Copy a small curated set of WAV samples from the MIMII dataset into samples/.
# Streamlit "Try a sample" tab reads from this folder when SAMPLE_DIR is unset
# or pointed at the bundled samples/ directory.
#
# Usage:
#   bash scripts/populate_samples.sh
#   DATASET=/path/to/pump bash scripts/populate_samples.sh

set -euo pipefail

DATASET="${DATASET:-/home/arsham/code/pump/0_dbpump/pump}"
DEST="samples"
PER_LABEL=2   # 2 normal + 2 abnormal per pump = 16 clips total

if [[ ! -d "$DATASET" ]]; then
  echo "ERROR: dataset not found at $DATASET" >&2
  echo "  Override with DATASET=/path/to/pump bash $0" >&2
  exit 1
fi

echo "==> Populating $DEST/ from $DATASET"
for pump in id_00 id_02 id_04 id_06; do
  for label in normal abnormal; do
    src="$DATASET/$pump/$label"
    dst="$DEST/$pump/$label"
    if [[ ! -d "$src" ]]; then
      echo "  skip (missing): $src"
      continue
    fi
    mkdir -p "$dst"
    # Pick first N files — deterministic, small total size.
    count=0
    for f in "$src"/*.wav; do
      [[ -f "$f" ]] || continue
      cp -n "$f" "$dst/"
      count=$((count+1))
      [[ $count -ge $PER_LABEL ]] && break
    done
    echo "  $dst — $count file(s)"
  done
done

TOTAL=$(find "$DEST" -name '*.wav' | wc -l)
SIZE=$(du -sh "$DEST" 2>/dev/null | cut -f1)
echo ""
echo "==> Done. $TOTAL files, $SIZE total."
