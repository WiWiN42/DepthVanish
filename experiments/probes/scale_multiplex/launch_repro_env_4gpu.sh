#!/usr/bin/env bash
# =============================================================================
# Reproducibility ENV A/B -- same archived B1 script, same day/GPU count,
# only the launcher environment variables differ.
#
# Why: old-code runs (Dec 15, manual `python archived_script.py`) succeeded 2/2
# while the paired A/B (Dec 16, launcher with PYTORCH_CUDA_ALLOC_CONF /
# CUBLAS_WORKSPACE_CONFIG exported) had the exact same script fail 0/2.
# The remaining controlled difference is the environment:
#   plain   : no PYTORCH_CUDA_ALLOC_CONF, no CUBLAS_WORKSPACE_CONFIG in the shell
#             (the script sets CUBLAS_WORKSPACE_CONFIG itself, default only)
#   launcher: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True and
#             CUBLAS_WORKSPACE_CONFIG=:4096:8 exported before Python starts
#
# Four runs, one wave, same archived script (hash 475b9df5), same interpreter,
# same PYTHONPATH, same seeds:
#   d3env_plain_seed1    : GPU A, seed 1, plain env
#   d3env_plain_seed2    : GPU B, seed 2, plain env
#   d3env_launcher_seed1 : GPU C, seed 1, launcher env
#   d3env_launcher_seed2 : GPU D, seed 2, launcher env
#
# Usage:
#   bash experiments/probes/scale_multiplex/launch_repro_env_4gpu.sh <gpuA> <gpuB> <gpuC> <gpuD>
#   bash experiments/probes/scale_multiplex/launch_repro_env_4gpu.sh --report
# =============================================================================
set -euo pipefail

REPO="${REPO:-/data3/luqi/yxing/stereo_PhysicalAttack}"
PY="${PY:-/data3/luqi/yxing/conda_env/dpa/bin/python}"
CFG="src/config/temporal/deeppruner.py"
SAVE="results/temporal/scale_multiplex/repro_env"
OLD_SCRIPT="results/temporal/scale_multiplex/D1b/d1b_allframe/opt_video_case_video.py"
CKPT="src/model/_checkpoints/DeepPruner-best-kitti.tar"
MASK="assets/masks/scene18_frame296_som_id5_mask.jpg.png"
DATA="/data3/luqi/yxing/dataset/Virtual_KITTI2/Scene18/clone"

cd "$REPO"
mkdir -p "$SAVE/logs"

report() {
  local rp="$PY"; [ -x "$rp" ] || rp="$(command -v python3 || true)"
  [ -z "$rp" ] && { echo "!! no python"; exit 1; }
  "$rp" - "$SAVE" <<'PY'
import csv, sys
from pathlib import Path
save = Path(sys.argv[1])
bands = (("far", 270, 285), ("mid", 286, 300), ("near", 301, 306))
for d in sorted(p for p in save.iterdir() if p.is_dir() and p.name.startswith("d3env_")):
    eff = d / "effect.csv"
    if not eff.exists():
        continue
    rows = list(csv.DictReader(open(eff)))
    rounds = sorted({int(float(r["round"])) for r in rows})
    sel = [r for r in rows if int(float(r["round"])) == rounds[-1]]
    print(f"=== {d.name}  (final r{rounds[-1]})")
    for name, lo, hi in bands:
        v = [float(r["suppression"]) for r in sel if lo <= int(float(r["frame"])) <= hi]
        if not v:
            continue
        print(f"    {name:4s} mean={sum(v)/len(v):+.3f} "
              f"cov@0.3={sum(1 for x in v if x >= 0.3)/len(v):.2f} "
              f"min={min(v):+.3f} max={max(v):+.3f}")
PY
}
if [ "${1:-}" = "--report" ]; then report; exit 0; fi
if [ $# -lt 4 ]; then
  echo "usage: bash $0 <gpuA> <gpuB> <gpuC> <gpuD>   (or: bash $0 --report)"; exit 1
fi
GPU_A="$1"; GPU_B="$2"; GPU_C="$3"; GPU_D="$4"

for f in "$PY" "$CFG" "$CKPT" "$MASK" "$OLD_SCRIPT"; do
  [ -e "$f" ] || { echo "!! missing $f"; exit 1; }
done
[ -d "$DATA" ] || { echo "!! missing dataset $DATA"; exit 1; }

echo "==> repo=$REPO  git=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "==> python resolution:"
echo "   command -v python: $(command -v python || true)"
echo "   readlink python  : $(readlink -f "$(command -v python)" 2>/dev/null || true)"
echo "   PY               : $PY"
echo "==> interpreter/env:"
"$PY" - <<'PY' || true
import sys, torch
print("   python:", sys.executable, sys.version.split()[0])
print("   torch :", torch.__version__, "cuda:", torch.version.cuda)
PY
echo "==> env vars (current shell):"
env | grep -E '^(CUBLAS|PYTORCH|PYTHONPATH|CUDA)' || true
echo "==> GPUs:"
nvidia-smi --query-gpu=index,name,uuid,memory.used --format=csv 2>/dev/null || true

# NOTE: config deliberately mirrors the Dec-15 old-code command: no
# exp.lr_schedule override, no launcher env exported for the plain arms.
COMMON=(
  "exp.gpu=0"
  "exp.save_dir=$REPO/$SAVE"
  "exp.round=300"
  "exp.deterministic=true"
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

# name | seed | gpu | envmode
ARMS=(
  "d3env_plain_seed1|1|$GPU_A|plain"
  "d3env_plain_seed2|2|$GPU_B|plain"
  "d3env_launcher_seed1|1|$GPU_C|launcher"
  "d3env_launcher_seed2|2|$GPU_D|launcher"
)

declare -a PIDS=()
for spec in "${ARMS[@]}"; do
  IFS='|' read -r name seed gpu mode <<< "$spec"
  if [ -e "$REPO/$SAVE/$name" ]; then echo "!! $SAVE/$name exists; abort"; exit 1; fi
  log="$REPO/$SAVE/logs/${name}.log"
  if [ "$mode" = "plain" ]; then
    nohup env -u PYTORCH_CUDA_ALLOC_CONF -u CUBLAS_WORKSPACE_CONFIG \
      PYTHONPATH="$REPO/src" CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$OLD_SCRIPT" \
      --cfg "$CFG" --set "${COMMON[@]}" "patch.init_seed=$seed" "exp.name=$name" >"$log" 2>&1 &
  else
    nohup env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH="$REPO/src" CUDA_VISIBLE_DEVICES="$gpu" \
      "$PY" "$OLD_SCRIPT" --cfg "$CFG" --set "${COMMON[@]}" \
      "patch.init_seed=$seed" "exp.name=$name" >"$log" 2>&1 &
  fi
  pid=$!; echo "$pid" > "$REPO/$SAVE/logs/${name}.pid"; PIDS+=("$pid")
  echo "==> launched $name mode=$mode GPU=$gpu seed=$seed pid=$pid"
done
rc_all=0
for pid in "${PIDS[@]}"; do wait "$pid" || rc_all=1; done
echo "==> ENV A/B wave done (rc=$rc_all)"

cat <<MSG

Analyse:
  python experiments/probes/scale_multiplex/d3_analyze.py --d3-dir results/temporal/scale_multiplex/repro_env

Reading:
  * plain 2/2 success and launcher 0/2 -> the exported PYTORCH_CUDA_ALLOC_CONF /
    CUBLAS_WORKSPACE_CONFIG (or another launcher env) is hurting; remove it and re-test.
  * both arms mixed/fail -> same-code run nondeterminism; proceed to recipe stabilisation.
  * both 2/2 success -> the Dec-16 failure was day/run luck; still need success-rate screen.
MSG
