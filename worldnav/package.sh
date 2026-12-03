#!/usr/bin/env bash
# Assemble the organizer package: original code, weights, submission and logs. Never copies .env.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=release/neurostars_worldnav
POOL='runs/mirvlm_all-tta+mir_all-tta+mir_all+all_v5_s0+all_v5_s1'
rm -rf "$OUT" && mkdir -p "$OUT"/{submission,logs}
rsync -a --exclude __pycache__ worldnav "$OUT"/
cp README.md README_LCVN.md "$OUT"/          # story page; the technical reference stays at worldnav/README.md
for r in mirvlm_all mir_all all_v5_s0 all_v5_s1; do
  mkdir -p "$OUT/runs/$r" && cp runs/$r/model.pt runs/$r/history.json "$OUT/runs/$r/"
  cp logs/$r.log "$OUT/logs/"
done
cp "$POOL/test.zip" "$OUT/submission/test.zip"
cp logs/predict_final.log "$OUT/logs/"
cp -r logs/repro "$OUT/logs/"
# post-deadline variant without retrieval: kept apart from the original weights and submission
PD="$OUT/post_deadline"
for r in c_q6 c_vlm c_mir c_mird c_t5; do
  [ -f "runs/${r}_all/model.pt" ] || continue
  mkdir -p "$PD/runs/${r}_all" "$PD/dev/$r" "$PD/logs"
  cp "runs/${r}_all/model.pt" "$PD/runs/${r}_all/"
  cp "runs/$r/history.json" "$PD/dev/$r/"
  cp "logs/$r.log" "logs/${r}_all.log" "$PD/logs/"
done
PDPOOL='runs/c_q6_all+c_vlm_all+td.c_mir_all+td.c_mird_all+td.c_t5_all'
if [ -f "$PDPOOL/test.zip" ]; then cp "$PDPOOL/test.zip" "$PD/test.zip"; cp logs/pool_final.log logs/predict_post_deadline.log "$PD/logs/"; fi
echo 'edc714e84867b5097ee7d1b6b65f80f028f176a1f4eabf603c2ae913b7455f90  submission/test.zip' | (cd "$OUT" && sha256sum -c -)
(cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
# refuse to ship credentials
if find "$OUT" -name '.env*' | grep -q . || grep -rIlE 'CODABENCH_TOKEN=[A-Za-z0-9]|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}' "$OUT"; then echo 'CREDENTIALS FOUND' >&2; exit 1; fi
(cd release && rm -f neurostars_worldnav.zip && zip -qr neurostars_worldnav.zip neurostars_worldnav)
du -sh "$OUT" release/neurostars_worldnav.zip; find "$OUT" -type f | wc -l
