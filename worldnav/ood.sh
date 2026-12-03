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
$RUN --name ood_${CORE}_base > logs/ood_${CORE}_base.log 2>&1
WORLDNAV_FOLDS=recording $RUN --name ood_${CORE}_rec > logs/ood_${CORE}_rec.log 2>&1
WORLDNAV_FOLDS=day $RUN --name ood_${CORE}_day > logs/ood_${CORE}_day.log 2>&1
for s in tartan huron recon gostanford scand; do
  WORLDNAV_EXCLUDE=$s $RUN --name ood_${CORE}_no_$s > logs/ood_${CORE}_no_$s.log 2>&1
done
