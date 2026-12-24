#!/usr/bin/env bash
# =============================================================================
# Strict-determinism 2-round probe on branch strict-determinism
#
# Runs the exact B1/old-code config TWICE on the SAME GPU with:
#   exp.deterministic=true exp.strict_deterministic=true
#   CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 OMP/MKL threads=1
#   torch.use_deterministic_algorithms(True, warn_only=False), TF32 off,
#   torch/CUDA/numpy/cv2 seeds fixed.
# It prints Round-001/002 losses and compares effect.csv + _unit.npy hashes.
# If strict mode raises on an op without a deterministic kernel, send the log tail.
#
# Usage: bash launch_strict_determinism_probe.sh <gpu>
# =============================================================================
set -euo pipefail

REPO="${REPO:-/data3/luqi/yxing/stereo_PhysicalAttack}"
PY="${PY:-/data3/luqi/yxing/conda_env/dpa/bin/python}"
SAVE="${SAVE:-results/temporal/scale_multiplex/strict_determinism_probe}"
MIN_FREE_MIB="${MIN_FREE_MIB:-22000}"
MIN_DISK_MB="${MIN_DISK_MB:-6000}"
ROUNDS=2
cd "$REPO"
mkdir -p "$SAVE/logs"

if [ $# -lt 1 ]; then echo "usage: bash $0 <gpu>"; exit 1; fi
GPU="$1"

BR="$(git rev-parse --abbrev-ref HEAD)"
[ "$BR" = "strict-determinism" ] || { echo "!! current branch '$BR', expected strict-determinism"; exit 1; }
if grep -q "lr_schedule" src/config/temporal/deeppruner.py; then echo "!! D3 key in config"; exit 1; fi
if grep -q "empty_cache" src/utils/deploy.py; then echo "!! empty_cache in deploy.py"; exit 1; fi
for dep in \
  src/model/DeepPruner/deeppruner/models/deeppruner.py \
  src/model/aanet/nets/deform.py \
  src/model/_checkpoints/DeepPruner-best-kitti.tar \
  assets/masks/scene18_frame296_som_id5_mask.jpg.png; do
  [ -e "$dep" ] || { echo "!! missing dependency $dep"; exit 1; }
done
echo "==> branch=$BR git=$(git rev-parse --short HEAD); strict diffstat vs 56db8fd:"
git diff --stat 56db8fd -- src/ || true

DFREE="$(df -Pm "$REPO/$SAVE" 2>/dev/null | awk 'NR==2 {print $4}' || true)"
echo "==> disk free: ${DFREE:-?} MiB (need >= $MIN_DISK_MB)"
[ -n "$DFREE" ] && [ "$DFREE" -ge "$MIN_DISK_MB" ] || { echo "!! insufficient disk"; exit 1; }
FR="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" 2>/dev/null | tr -d ' ' | head -1)"
echo "==> save dir: $SAVE"
echo "==> DPA_STRICT_NO_CUDNN=${DPA_STRICT_NO_CUDNN:-0}  DPA_STRICT_GRID_SAMPLE_CPU=${DPA_STRICT_GRID_SAMPLE_CPU:-0}"
echo "==> GPU $GPU free=${FR:-?} MiB (need >= $MIN_FREE_MIB)"
[ -n "$FR" ] && [ "$FR" -ge "$MIN_FREE_MIB" ] || { echo "!! GPU too busy"; exit 1; }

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

rm -rf "$SAVE/_probe"; mkdir -p "$SAVE/_probe"
for rep in 1 2; do
  PDIR="$REPO/$SAVE/_probe/rep${rep}"
  LOG="$REPO/$SAVE/logs/strict_rep${rep}.log"
  rm -rf "$PDIR"; mkdir -p "$PDIR"
  echo "==> strict probe rep$rep on GPU $GPU"
  if ! env -u PYTORCH_CUDA_ALLOC_CONF \
        CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 \
        OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        PYTHONPATH="$REPO/src" CUDA_VISIBLE_DEVICES="$GPU" "$PY" \
        "$REPO/src/opt_video_case_video.py" --cfg "$REPO/src/config/temporal/deeppruner.py" \
        --set "${COMMON[@]}" "patch.init_seed=1" "exp.save_dir=$PDIR" "exp.name=strict_rep${rep}" \
              exp.round=2 exp.n_checkpoint=1 >"$LOG" 2>&1; then
    echo "!! strict probe rep$rep FAILED -- tail:"; tail -60 "$LOG"; exit 1
  fi
  grep -m1 "Round 001 completed" "$LOG" || { echo "!! no Round 001"; tail -30 "$LOG"; exit 1; }
  grep -m1 "Round 002 completed" "$LOG" || { echo "!! no Round 002"; tail -30 "$LOG"; exit 1; }
done

echo "=== Round first/second losses ==="
grep -m1 "Round 001 completed" "$SAVE/logs/strict_rep1.log"
grep -m1 "Round 001 completed" "$SAVE/logs/strict_rep2.log"
grep -m1 "Round 002 completed" "$SAVE/logs/strict_rep1.log"
grep -m1 "Round 002 completed" "$SAVE/logs/strict_rep2.log"

echo "=== file hash compare ==="
for rel in _unit.npy; do
  for rep in 1 2; do
    f="$SAVE/_probe/rep${rep}/strict_rep${rep}/round001/$rel"
    [ -f "$f" ] && echo "$(shasum "$f")"
  done
done

"$PY" - "$SAVE/_probe" <<'PY'
import csv, sys
from pathlib import Path
p = Path(sys.argv[1])
files = sorted(p.glob('rep*/strict_rep*/effect.csv'))
print("effect files:", files)
if len(files) == 2:
    a=list(csv.DictReader(open(files[0]))); b=list(csv.DictReader(open(files[1])))
    key=lambda r:(int(float(r['round'])), int(float(r['frame'])))
    da={key(r):float(r['suppression']) for r in a}; db={key(r):float(r['suppression']) for r in b}
    common=sorted(set(da)&set(db)); diffs=[abs(da[k]-db[k]) for k in common]
    print("rows", len(common), "max abs diff", max(diffs) if diffs else None,
          "num>1e-6", sum(d>1e-6 for d in diffs), "num>1e-3", sum(d>1e-3 for d in diffs))
PY
