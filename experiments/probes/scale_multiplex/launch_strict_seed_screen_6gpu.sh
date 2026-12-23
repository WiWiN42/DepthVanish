#!/usr/bin/env bash
# =============================================================================
# Strict-determinism pre-registered seed screen -- 6 GPU version (branch strict-determinism)
#
# Seeds 1 and 2 already ran in strict_full_repeat (both deterministic, both far=0).
# Pre-registered panel extended to seeds 1-8 before running: this runs seeds
# 3,4,5,6,7,8 (one run each, 300 rounds) on six GPUs in one wave, all strict +
# grid_sample-on-CPU deterministic mode (cuDNN enabled).
# Purpose: measure whether the strict numerical path can reach the far basin at
# all; do NOT pick a seed post hoc.
#
# Usage:
#   bash launch_strict_seed_screen_6gpu.sh <gpu_s3> <gpu_s4> <gpu_s5> <gpu_s6> <gpu_s7> <gpu_s8>
#   bash launch_strict_seed_screen_6gpu.sh --report
# =============================================================================
set -euo pipefail

REPO="${REPO:-/data3/luqi/yxing/stereo_PhysicalAttack}"
PY="${PY:-/data3/luqi/yxing/conda_env/dpa/bin/python}"
SAVE="results/temporal/scale_multiplex/strict_seed_screen"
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
for d in sorted(p for p in save.iterdir() if p.is_dir() and p.name.startswith("d3stscan_")):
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
if [ $# -lt 6 ]; then echo "usage: bash $0 <gpu_s3> <gpu_s4> <gpu_s5> <gpu_s6> <gpu_s7> <gpu_s8>"; exit 1; fi
G3="$1"; G4="$2"; G5="$3"; G6="$4"; G7="$5"; G8="$6"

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
for g in "$G3" "$G4" "$G5" "$G6" "$G7" "$G8"; do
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
  "d3stscan_s3|3|$G3"
  "d3stscan_s4|4|$G4"
  "d3stscan_s5|5|$G5"
  "d3stscan_s6|6|$G6"
  "d3stscan_s7|7|$G7"
  "d3stscan_s8|8|$G8"
)

# preflight strict+gridcpu 2 rounds on first GPU
PRE_DIR="$REPO/$SAVE/_preflight"; PRE_LOG="$REPO/$SAVE/logs/preflight_strict_screen.log"
rm -rf "$PRE_DIR"; mkdir -p "$PRE_DIR"
echo "==> preflight strict+gridcpu on GPU $G3"
if ! env -u PYTORCH_CUDA_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 \
      OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
      DPA_STRICT_GRID_SAMPLE_CPU=1 PYTHONPATH="$REPO/src" CUDA_VISIBLE_DEVICES="$G3" "$PY" \
      "$REPO/src/opt_video_case_video.py" --cfg "$REPO/src/config/temporal/deeppruner.py" \
      --set "${COMMON[@]}" "patch.init_seed=1" "exp.save_dir=$PRE_DIR" "exp.name=preflight_strict_screen" \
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
echo "==> strict seed screen 6-GPU wave done (launched ${#PIDS[@]}, rc=$rc)"
[ "$rc" = "0" ] || echo "!! some run failed; inspect logs; re-run same command to resume"

cat <<MSG

Analyse the pre-registered strict seed panel (seeds 1-2 from strict_full_repeat; 3-8 here):
  bash experiments/probes/scale_multiplex/launch_strict_seed_screen_6gpu.sh --report
  python experiments/probes/scale_multiplex/d3_analyze.py --d3-dir results/temporal/scale_multiplex/strict_seed_screen
Do NOT pick a successful seed post hoc; report success count and per-seed far/mid/near.
MSG
