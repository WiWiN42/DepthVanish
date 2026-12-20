#!/usr/bin/env bash
# =============================================================================
# Reproducibility A/B PLAIN ENV -- B1-exact script vs D3 fork, PYTORCH_CUDA_ALLOC_CONF removed
#
# Context: the env A/B (repro_env) showed plain-env old-code 1/2 far success vs
# launcher-env 0/2, and across history plain-env runs were 4/8 far successes while
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True runs were 1/20 (Fisher p=0.015).
# This batch repeats the paired D1-vs-D3 A/B with the allocator env removed
# (CUBLAS_WORKSPACE_CONFIG remains exported): same interpreter, same PYTHONPATH,
# same config, same day, four GPUs in parallel:
#   d3abp_d1_seed1 : src/opt_video_case_video.py (exact B1 script)  GPU A, seed 1
#   d3abp_d3_seed1 : src/opt_video_case_d3.py   (D3 fork)           GPU B, seed 1
#   d3abp_d1_seed2 : exact B1 script                                 GPU C, seed 2
#   d3abp_d3_seed2 : D3 fork                                         GPU D, seed 2
#
# Usage:
#   bash experiments/probes/scale_multiplex/launch_repro_ab_4gpu.sh <gpuA> <gpuB> <gpuC> <gpuD>
#   bash experiments/probes/scale_multiplex/launch_repro_ab_4gpu.sh --report
# =============================================================================
set -euo pipefail

REPO="${REPO:-/data3/luqi/yxing/stereo_PhysicalAttack}"
PY="${PY:-/data3/luqi/yxing/conda_env/dpa/bin/python}"
CFG="src/config/temporal/deeppruner.py"
SAVE="results/temporal/scale_multiplex/repro_ab_plain"
D1_SCRIPT="src/opt_video_case_video.py"
D3_SCRIPT="src/opt_video_case_d3.py"
CKPT="src/model/_checkpoints/DeepPruner-best-kitti.tar"
MASK="assets/masks/scene18_frame296_som_id5_mask.jpg.png"
DATA="/data3/luqi/yxing/dataset/Virtual_KITTI2/Scene18/clone"

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
# Do NOT export PYTORCH_CUDA_ALLOC_CONF: across history plain-env runs were 4/8
# far successes while allocator-export runs were 1/20 (Fisher p=0.015); see D3 doc §8.14.
# Memory is handled by the window-only render, not by expandable_segments.
unset PYTORCH_CUDA_ALLOC_CONF
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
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
for d in sorted(p for p in save.iterdir() if p.is_dir() and p.name.startswith("d3abp_")):
    eff = d / "effect.csv"
    if not eff.exists():
        continue
    rows = list(csv.DictReader(open(eff)))
    rounds = sorted({int(float(r["round"])) for r in rows})
    print(f"=== {d.name}  (final r{rounds[-1]})")
    sel = [r for r in rows if int(float(r["round"])) == rounds[-1]]
    for name, lo, hi in bands:
        v = [float(r["suppression"]) for r in sel if lo <= int(float(r["frame"])) <= hi]
        if not v:
            continue
        print(f"    {name:4s} n={len(v):2d} mean={sum(v)/len(v):+.3f} "
              f"cov@0.3={sum(1 for x in v if x >= 0.3)/len(v):.2f} "
              f"min={min(v):+.3f} max={max(v):+.3f}")
PY
}

if [ "${1:-}" = "--report" ]; then report; exit 0; fi
if [ $# -lt 4 ]; then
  echo "usage: bash $0 <gpuA> <gpuB> <gpuC> <gpuD>   (or: bash $0 --report)"; exit 1
fi
GPU_A="$1"; GPU_B="$2"; GPU_C="$3"; GPU_D="$4"
ROUNDS=300

for f in "$PY" "$CFG" "$CKPT" "$MASK" "$D1_SCRIPT" "$D3_SCRIPT"; do
  [ -e "$f" ] || { echo "!! missing $f"; exit 1; }
done
[ -d "$DATA" ] || { echo "!! missing dataset $DATA"; exit 1; }

echo "==> repo=$REPO  git=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "==> interpreter/env:"
"$PY" - <<'PY' || true
import sys, torch
print("   python:", sys.executable, sys.version.split()[0])
print("   torch :", torch.__version__, "cuda:", torch.version.cuda)
PY
echo "==> GPUs:"
nvidia-smi --query-gpu=index,name,uuid,memory.used --format=csv 2>/dev/null || true

COMMON=(
  "exp.gpu=0"
  "exp.save_dir=$REPO/$SAVE"
  "exp.round=$ROUNDS"
  "exp.deterministic=true"
  "exp.equalize_frames=true"
  "exp.min_cell_board_px=4.0"
  "exp.far_rounds=0"
  "exp.lr_schedule=const"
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
# name | script | gpu | seed
ARMS=(
  "d3abp_d1_seed1|$D1_SCRIPT|$GPU_A|1"
  "d3abp_d3_seed1|$D3_SCRIPT|$GPU_B|1"
  "d3abp_d1_seed2|$D1_SCRIPT|$GPU_C|2"
  "d3abp_d3_seed2|$D3_SCRIPT|$GPU_D|2"
)

preflight_one() {
  local name="$1" script="$2" gpu="$3" seed="$4"
  local pdir="$REPO/$SAVE/_preflight" log="$REPO/$SAVE/logs/preflight_${name}.log"
  rm -rf "$pdir/$name"; mkdir -p "$pdir"
  echo "==> preflight $name ($script, seed=$seed) on GPU $gpu"
  if ! env CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$script" --cfg "$CFG" \
        --set "${COMMON[@]}" "patch.init_seed=$seed" "exp.save_dir=$pdir" "exp.name=$name" \
              exp.round=2 exp.n_checkpoint=1 >"$log" 2>&1; then
    echo "!! preflight FAILED -- tail:"; tail -40 "$log"; return 1
  fi
  grep -q "Round 002 completed" "$log" \
    || { echo "!! round 2 did not complete"; tail -30 "$log"; return 1; }
  grep -q "Traceback" "$log" && { echo "!! traceback"; tail -30 "$log"; return 1; }
  echo "    preflight OK"
  rm -rf "$pdir/$name"
}

preflight_one "ab_d1" "$D1_SCRIPT" "$GPU_A" 1
preflight_one "ab_d3" "$D3_SCRIPT" "$GPU_A" 1

declare -a PIDS=()
for spec in "${ARMS[@]}"; do
  IFS='|' read -r name script gpu seed <<< "$spec"
  if [ -e "$REPO/$SAVE/$name" ]; then echo "!! $SAVE/$name exists; abort"; exit 1; fi
  log="$REPO/$SAVE/logs/${name}.log"
  nohup env CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$script" --cfg "$CFG" \
    --set "${COMMON[@]}" "patch.init_seed=$seed" "exp.name=$name" >"$log" 2>&1 &
  pid=$!; echo "$pid" > "$REPO/$SAVE/logs/${name}.pid"; PIDS+=("$pid")
  echo "==> launched $name  script=$script  GPU=$gpu  seed=$seed  pid=$pid"
done

rc_all=0
for pid in "${PIDS[@]}"; do wait "$pid" || rc_all=1; done
echo "==> A/B wave done (rc=$rc_all)"
[ "$rc_all" = "0" ] || echo "!! at least one run failed -- inspect logs"

cat <<MSG

Analyse the paired result:
  python experiments/probes/scale_multiplex/d3_analyze.py --d3-dir results/temporal/scale_multiplex/repro_ab_plain

Reading: compare d3abp_d1_seed1 vs d3abp_d3_seed1 and d3abp_d1_seed2 vs d3abp_d3_seed2.
  * both succeed -> removing the allocator env unlocked both scripts; rerun D3a plain env.
  * D1 succeeds, D3 fails -> script/runtime difference after B1; bisect D3 additions.
  * both fail -> allocator env was not the (only) cause; continue recipe stabilisation.
MSG
