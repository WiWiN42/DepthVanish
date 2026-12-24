#!/usr/bin/env bash
# =============================================================================
# Strict-determinism 300-round repeat test (branch strict-determinism)
#
# Runs two copies each of two old-code B1 conditions, all with strict +
# grid_sample-on-CPU deterministic mode (cuDNN still enabled):
#   stdet_s1_a, stdet_s1_b : seed 1, plain env
#   stdet_s2_a, stdet_s2_b : seed 2, plain env
# If strict determinism works, the two copies of each seed should agree on
# losses, effect.csv and final unit; compare with the local report command.
#
# Usage:
#   bash launch_strict_full_repeat_4gpu.sh <gpu_s1a> <gpu_s1b> <gpu_s2a> <gpu_s2b>
#   bash launch_strict_full_repeat_4gpu.sh --report
# =============================================================================
set -euo pipefail

REPO="${REPO:-/data3/luqi/yxing/stereo_PhysicalAttack}"
PY="${PY:-/data3/luqi/yxing/conda_env/dpa/bin/python}"
SAVE="results/temporal/scale_multiplex/strict_full_repeat"
MIN_FREE_MIB="${MIN_FREE_MIB:-22000}"
MIN_DISK_MB="${MIN_DISK_MB:-6000}"
ROUNDS=300
cd "$REPO"
mkdir -p "$SAVE/logs"

report() {
  "$PY" - "$REPO/$SAVE" <<'PY'
import csv, sys
from pathlib import Path
save=Path(sys.argv[1]); bands=(("far",270,285),("mid",286,300),("near",301,306))
for d in sorted(p for p in save.iterdir() if p.is_dir() and p.name.startswith("d3stdet_")):
    eff=d/'effect.csv'
    if not eff.exists(): continue
    rows=list(csv.DictReader(open(eff))); rounds=sorted({int(float(r['round'])) for r in rows})
    sel=[r for r in rows if int(float(r['round']))==rounds[-1]]
    print(f"=== {d.name} last r{rounds[-1]}")
    for name,lo,hi in bands:
        v=[float(r['suppression']) for r in sel if lo<=int(float(r['frame']))<=hi]
        if v: print(f"    {name:4s} mean={sum(v)/len(v):+.3f} cov@0.3={sum(x>=.3 for x in v)/len(v):.2f} min={min(v):+.3f} max={max(v):+.3f}")
PY
}
if [ "${1:-}" = "--report" ]; then report; exit 0; fi
if [ $# -lt 4 ]; then echo "usage: bash $0 <gpu_s1a> <gpu_s1b> <gpu_s2a> <gpu_s2b>"; exit 1; fi
G1A="$1"; G1B="$2"; G2A="$3"; G2B="$4"

BR="$(git rev-parse --abbrev-ref HEAD)"
[ "$BR" = "strict-determinism" ] || { echo "!! switch to strict-determinism"; exit 1; }
if grep -q "lr_schedule" src/config/temporal/deeppruner.py; then echo "!! D3 key"; exit 1; fi
if grep -q "empty_cache" src/utils/deploy.py; then echo "!! empty_cache in deploy"; exit 1; fi
for dep in src/model/DeepPruner/deeppruner/models/deeppruner.py src/model/aanet/nets/deform.py src/model/_checkpoints/DeepPruner-best-kitti.tar assets/masks/scene18_frame296_som_id5_mask.jpg.png; do
  [ -e "$dep" ] || { echo "!! missing $dep"; exit 1; }
done
DFREE="$(df -Pm "$REPO/$SAVE" 2>/dev/null | awk 'NR==2 {print $4}' || true)"
echo "==> branch=$BR git=$(git rev-parse --short HEAD)  disk_free=${DFREE:-?} MiB"
[ -n "$DFREE" ] && [ "$DFREE" -ge "$MIN_DISK_MB" ] || { echo "!! insufficient disk ($MIN_DISK_MB needed)"; exit 1; }

free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" 2>/dev/null | tr -d ' ' | head -1; }
for g in "$G1A" "$G1B" "$G2A" "$G2B"; do
  fr="$(free_mib "$g")"; [ -n "$fr" ] && [ "$fr" -ge "$MIN_FREE_MIB" ] || { echo "!! GPU $g free=${fr:-?} MiB < $MIN_FREE_MIB"; exit 1; }
done

COMMON=(
  "exp.gpu=0"
  "exp.save_dir=$REPO/$SAVE"
  "exp.round=$ROUNDS"
  "exp.deterministic=true"
  "exp.strict_deterministic=true"
  "exp.equalize_frames=true"
  "exp.min_cell_board_px=4.0"
  "exp.far_rounds=0"
  "patch.size=128,181"
  "patch.unit_size=32,45"
  "patch.leaf_size=8,9"
  "patch.init_noise=0.02"
  "model.loss.period_k=1"
  "deploy.train_frames=270,306"
  "deploy.holdout_frames=277,280,291,294"
  "deploy.set_cuts=285,300"
  "deploy.area_samples=4"
)
# name | seed | gpu
ARMS=(
  "d3stdet_s1_a|1|$G1A"
  "d3stdet_s1_b|1|$G1B"
  "d3stdet_s2_a|2|$G2A"
  "d3stdet_s2_b|2|$G2B"
)

# preflight strict+gridcpu 2 rounds on first GPU
PRE_DIR="$REPO/$SAVE/_preflight"; PRE_LOG="$REPO/$SAVE/logs/preflight_strict.log"
rm -rf "$PRE_DIR"; mkdir -p "$PRE_DIR"
echo "==> preflight strict+gridcpu on GPU $G1A"
if ! env -u PYTORCH_CUDA_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 \
      OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
      DPA_STRICT_GRID_SAMPLE_CPU=1 PYTHONPATH="$REPO/src" CUDA_VISIBLE_DEVICES="$G1A" "$PY" \
      "$REPO/src/opt_video_case_video.py" --cfg "$REPO/src/config/temporal/deeppruner.py" \
      --set "${COMMON[@]}" "patch.init_seed=1" "exp.save_dir=$PRE_DIR" "exp.name=preflight_strict" \
            exp.round=2 exp.n_checkpoint=1 >"$PRE_LOG" 2>&1; then
  echo "!! preflight failed"; tail -50 "$PRE_LOG"; exit 1
fi
grep -q "Round 002 completed" "$PRE_LOG" || { echo "!! preflight no Round2"; tail -30 "$PRE_LOG"; exit 1; }
echo "    preflight OK"; rm -rf "$PRE_DIR"

declare -a PIDS=()
for spec in "${ARMS[@]}"; do
  IFS='|' read -r name seed gpu <<< "$spec"
  if [ -f "$REPO/$SAVE/$name/log.log" ] && grep -q "Round 300 completed" "$REPO/$SAVE/$name/log.log"; then echo "==> $name complete; skip"; continue; fi
  if [ -e "$REPO/$SAVE/$name" ]; then
    stamp="$(date +%Y%m%d-%H%M%S)"; mkdir -p "$REPO/$SAVE/_incomplete"; mv "$REPO/$SAVE/$name" "$REPO/$SAVE/_incomplete/${name}_${stamp}"
    echo "==> moved incomplete $name"
  fi
  log="$REPO/$SAVE/logs/${name}.log"
  nohup env -u PYTORCH_CUDA_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    DPA_STRICT_GRID_SAMPLE_CPU=1 PYTHONPATH="$REPO/src" CUDA_VISIBLE_DEVICES="$gpu" "$PY" \
    "$REPO/src/opt_video_case_video.py" --cfg "$REPO/src/config/temporal/deeppruner.py" \
    --set "${COMMON[@]}" "patch.init_seed=$seed" "exp.name=$name" >"$log" 2>&1 &
  pid=$!; echo "$pid" > "$REPO/$SAVE/logs/${name}.pid"; PIDS+=("$pid")
  echo "==> launched $name seed=$seed GPU=$gpu pid=$pid"
done
rc=0; for pid in "${PIDS[@]}"; do wait "$pid" || rc=1; done
echo "==> strict full repeat wave done (launched ${#PIDS[@]}, rc=$rc)"
[ "$rc" = "0" ] || echo "!! some run failed; inspect logs; re-run same command to resume"

cat <<MSG

Analyse:
  bash experiments/probes/scale_multiplex/launch_strict_full_repeat_4gpu.sh --report
  python experiments/probes/scale_multiplex/d3_analyze.py --d3-dir results/temporal/scale_multiplex/strict_full_repeat

Compare pairs (same seed):
  shasum results/temporal/scale_multiplex/strict_full_repeat/d3stdet_s*_*/round300/_unit.npy
  diff -u .../d3stdet_s1_a/effect.csv .../d3stdet_s1_b/effect.csv
  diff -u .../d3stdet_s2_a/effect.csv .../d3stdet_s2_b/effect.csv
If both pairs agree, strict full-run determinism is confirmed.
MSG
