#!/usr/bin/env bash
# Regenerate submission 1075051 from the released weights and check it against the submitted file.
# Needs: the environment, data/ and the feature caches of README steps 0-2, runs/<name>/model.pt, submission/test.zip.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} PYTHONPATH=$PWD
POOL='runs/mirvlm_all-tta+mir_all-tta+mir_all+all_v5_s0+all_v5_s1'
SUBMITTED=${1:-submission/test.zip}
if [ ! -f "$SUBMITTED" ]; then SUBMITTED="$POOL/test.zip.submitted"; fi
[ -f "$POOL/test.zip" ] && [ ! -f "$POOL/test.zip.submitted" ] && cp "$POOL/test.zip" "$POOL/test.zip.submitted"   # keep the original
python -m worldnav.predict --runs mirvlm_all:tta mir_all:tta mir_all all_v5_s0 all_v5_s1 --counts 128 128 128 64 64 --refs 128 --splits test
python -m worldnav.compare "$SUBMITTED" "$POOL/test.json"
