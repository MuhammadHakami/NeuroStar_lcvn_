#!/usr/bin/env bash
# Out-of-distribution protocols for one core (cmm or gru), no retrieval. Each run trains the same recipe and
# prints its held-out scores per source at the end; `python -m worldnav.ood` collects them into one table.
#   base        the dev protocol (clips of a held-out drive's neighbours are in training)
#   rec         TartanDrive folds keep whole drives together   -> unseen drives
#   day         TartanDrive folds keep whole days together     -> unseen days
#   no_<src>    one source removed from training               -> unseen robot / environment (zero-shot)
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} PYTHONPATH=$PWD
CORE=${1:-cmm}
RUN="python -m worldnav.train --core $CORE --mirror --memory 0 --handover 0 --epochs 10 --eval-every 10 --eval-seen 0"
mkdir -p logs
one() {   # one <protocol> [ENV=value]; a protocol whose log already ends with its scores is skipped, so the chain can be resumed
  grep -q "test estimate" logs/ood_${CORE}_$1.log 2>/dev/null || env ${2:-_=} $RUN --name ood_${CORE}_$1 > logs/ood_${CORE}_$1.log 2>&1
}
one base
one rec WORLDNAV_FOLDS=recording
one day WORLDNAV_FOLDS=day
for s in tartan huron recon gostanford scand; do one no_$s WORLDNAV_EXCLUDE=$s; done
