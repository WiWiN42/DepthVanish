#!/usr/bin/env bash
# =============================================================================
# D3s -- seed / reproducibility screen for the B1 constant-lr recipe
# (docs/scale_multiplex/04_D3_trajectory_objective.md §8.7/§8.8)
#
# D3a's control did not reproduce B1 despite the same config/seed/GPU class and
# identical deployment masks. Before any objective/schedule comparison, measure
# the run-to-run and seed distribution:
#
#   d3s_seed1_a : seed 1, run A (GPU A, same GPU as the original B1)
#   d3s_seed1_b : seed 1, run B (GPU B) -> same-config repeat
#   d3s_seed2   : patch.init_seed=2
#   d3s_seed3   : patch.init_seed=3
#
# All runs: B1 base (N=4, unit 32x45, leaf 8x9, period_k=1, all-frame,
# area4, constant lr 0.1, 300 rounds, holdout 277-280/291-294).
#
# Usage:
#   bash experiments/probes/scale_multiplex/launch_d3s_4gpu.sh <gpuA> <gpuB> <gpuC> <gpuD> [rounds]
#   SKIP_PREFLIGHT=1 bash experiments/probes/scale_multiplex/launch_d3s_4gpu.sh 0 4 6 7
#   bash experiments/probes/scale_multiplex/launch_d3s_4gpu.sh --report
#
# Results: results/temporal/scale_multiplex/D3s/<arm>/
# Logs   : results/temporal/scale_multiplex/D3s/logs/
# =============================================================================
set -euo pipefail

REPO="${REPO:-/data3/luqi/yxing/stereo_PhysicalAttack}"
PY="${PY:-/data3/luqi/yxing/conda_env/dpa/bin/python}"
CFG="src/config/temporal/deeppruner.py"
SAVE="results/temporal/scale_multiplex/D3s"
CKPT="src/model/_checkpoints/DeepPruner-best-kitti.tar"
MASK="assets/masks/scene18_frame296_som_id5_mask.jpg.png"
DATA="/data3/luqi/yxing/dataset/Virtual_KITTI2/Scene18/clone"

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
# Do NOT export PYTORCH_CUDA_ALLOC_CONF: across history plain-env runs were 4/8
# far successes while allocator-export runs were 1/20 (Fisher p=0.015); see D3 doc §8.14.
# Memory is handled by the window-only render, not by expandable_segments.
unset PYTORCH_CUDA_ALLOC_CONF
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
for d in sorted(p for p in save.iterdir() if p.is_dir() and p.name.startswith("d3s_")):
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
  echo "usage: bash $0 <gpuA> <gpuB> <gpuC> <gpuD> [rounds]   (or: bash $0 --report)"; exit 1
fi
GPU_A="$1"; GPU_B="$2"; GPU_C="$3"; GPU_D="$4"; ROUNDS="${5:-300}"

for f in "$PY" "$CFG" "$CKPT" "$MASK"; do [ -e "$f" ] || { echo "!! missing $f"; exit 1; }; done
[ -d "$DATA" ] || { echo "!! missing dataset $DATA"; exit 1; }
echo "==> repo=$REPO  git=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "==> python=$PY  rounds=$ROUNDS  GPUs A=$GPU_A B=$GPU_B C=$GPU_C D=$GPU_D"
for g in "$GPU_A" "$GPU_B" "$GPU_C" "$GPU_D"; do
  used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" 2>/dev/null || true)"
  echo "    GPU $g memory.used=${used:-?} MiB"
done

COMMON=(
  "exp.gpu=0"
  "exp.save_dir=$REPO/$SAVE"
  "exp.round=$ROUNDS"
  "exp.deterministic=true"
  "exp.min_cell_board_px=4.0"
  "exp.far_rounds=0"
  "exp.equalize_frames=true"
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
# name | gpu | seed
ARMS=(
  "d3s_seed1_a|$GPU_A|1"
  "d3s_seed1_b|$GPU_B|1"
  "d3s_seed2|$GPU_C|2"
  "d3s_seed3|$GPU_D|3"
)

# ---------------------------------------------------------------- preflight (one representative arm)
preflight() {
  local gpu="$1" name="$2" seed="$3"
  local pdir="$REPO/$SAVE/_preflight" log="$REPO/$SAVE/logs/preflight_${name}.log"
  rm -rf "$pdir/$name"; mkdir -p "$pdir"
  echo "==> preflight $name (seed=$seed) on GPU $gpu"
  if ! env CUDA_VISIBLE_DEVICES="$gpu" "$PY" src/opt_video_case_d3.py --cfg "$CFG" \
        --set "${COMMON[@]}" "patch.init_seed=$seed" "exp.save_dir=$pdir" "exp.name=$name" \
              exp.round=2 exp.n_checkpoint=1 >"$log" 2>&1; then
    echo "!! preflight FAILED -- tail:"; tail -50 "$log"; return 1
  fi
  grep -q "Unit size: (32, 45), Board size: (128, 181)" "$log" \
    || { echo "!! unexpected geometry"; grep -n "Unit size\|Tiles" "$log" || true; return 1; }
  grep -q "D1 LEGALITY: leaf (8, 9) -> cells 4x5" "$log" \
    || { echo "!! legality log missing"; grep -n "D1 LEGALITY" "$log" || true; return 1; }
  grep -q "D3 LR SCHEDULE: const" "$log" \
    || { echo "!! const schedule missing"; grep -n "D3 LR" "$log" || true; return 1; }
  grep -q "give gradient 270-276,281-290,295-306 (29)" "$log" \
    || { echo "!! all-frame set wrong"; grep -n "give gradient" "$log" || true; return 1; }
  grep -q "Round 002 completed" "$log" \
    || { echo "!! round 2 did not complete"; tail -40 "$log"; return 1; }
  if grep -q "Traceback" "$log"; then echo "!! traceback"; tail -40 "$log"; return 1; fi
  echo "    preflight OK"
  rm -rf "$pdir/$name"
}

if [ "${SKIP_PREFLIGHT:-0}" = "1" ]; then
  echo "==> SKIP_PREFLIGHT=1"
else
  preflight "$GPU_A" "d3s_seed1_a" 1
fi

# ---------------------------------------------------------------- four parallel runs
declare -a PIDS=()
launch_arm() {
  local gpu="$1" name="$2" seed="$3"
  local log="$REPO/$SAVE/logs/${name}.log"
  if [ -e "$REPO/$SAVE/$name" ]; then echo "!! $SAVE/$name exists; abort"; return 1; fi
  nohup env CUDA_VISIBLE_DEVICES="$gpu" "$PY" src/opt_video_case_d3.py --cfg "$CFG" \
    --set "${COMMON[@]}" "patch.init_seed=$seed" "exp.name=$name" >"$log" 2>&1 &
  local pid=$!
  echo "$pid" > "$REPO/$SAVE/logs/${name}.pid"
  PIDS+=("$pid")
  echo "==> launched $name on GPU $gpu (seed=$seed) pid=$pid log=$log"
}

for spec in "${ARMS[@]}"; do
  IFS='|' read -r name gpu seed <<< "$spec"
  launch_arm "$gpu" "$name" "$seed"
done

rc_all=0
for pid in "${PIDS[@]}"; do wait "$pid" || rc_all=1; done
echo "==> D3s wave done (rc=$rc_all)"
[ "$rc_all" = "0" ] || echo "!! at least one run failed -- inspect logs"

cat <<MSG

D3s finished. Summarise final rounds:
  bash experiments/probes/scale_multiplex/launch_d3s_4gpu.sh --report

Full frozen selection + B1 comparison:
  python experiments/probes/scale_multiplex/d3_analyze.py --d3-dir results/temporal/scale_multiplex/D3s

Read the distribution, not one run: success = far c03 >= 0.75, far min >= 0.20, mid c03 >= 0.60
on the selected checkpoint. Same-seed runs (d3s_seed1_a/b) must agree if the pipeline were
deterministic; if they diverge, the next step is recipe stabilisation before D3 objectives/D3b.
MSG
