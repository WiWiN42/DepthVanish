#!/usr/bin/env bash
# =============================================================================
# D3a -- constant-lr objective comparison (amendment after the D3 schedule confound)
# (docs/scale_multiplex/04_D3_trajectory_objective.md §8.4; runs BEFORE D2)
#
# Base recipe = D1b B1: N=4, unit 32x45, leaf 8x9 (4x5 board px), period_k=1,
# all-frame from round 1 (exp.far_rounds=0, deploy.train_frames=270,306),
# area_samples=4, equalisation ON, 300 rounds, deterministic, init seed 1.
#
# Four arms, ALL with constant lr = 0.1 (B1's schedule):
#   d3a_const      : control, expected to reproduce B1
#   d3a_deficit    : + coverage-aware per-frame weights
#                    (tau far/mid/near 0.30/0.50/0.60, lambda 2, cap 3)
#   d3a_disttarget : + distance-dependent target
#                    s_target = c_band * (w/B), c = 0.60/0.75/1.00 far/mid/near
#   d3a_noeq       : frame equalisation OFF (equalisation ablation)
#
# The pre-registered checkpoint selection is done AFTER the runs by
# experiments/probes/scale_multiplex/d3_analyze.py (training frames only; far floor then max mid).
#
# Usage:
#   bash experiments/probes/scale_multiplex/launch_d3a_2gpu.sh <gpuA> <gpuB> [rounds]
#   SKIP_PREFLIGHT=1 bash experiments/probes/scale_multiplex/launch_d3a_2gpu.sh 5 6
#   bash experiments/probes/scale_multiplex/launch_d3a_2gpu.sh --report
#
# Results: results/temporal/scale_multiplex/D3/<arm>/
# Logs   : results/temporal/scale_multiplex/D3/logs/
# =============================================================================
set -euo pipefail

REPO="${REPO:-/data3/luqi/yxing/stereo_PhysicalAttack}"
PY="${PY:-/data3/luqi/yxing/conda_env/dpa/bin/python}"
CFG="src/config/temporal/deeppruner.py"
SAVE="results/temporal/scale_multiplex/D3a"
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

# ---------------------------------------------------------------- report mode
report() {
  local rp="$PY"; [ -x "$rp" ] || rp="$(command -v python3 || true)"
  [ -z "$rp" ] && { echo "!! no python"; exit 1; }
  "$rp" - "$SAVE" <<'PY'
import csv, sys
from pathlib import Path
save = Path(sys.argv[1])
bands = (("far", 270, 285), ("mid", 286, 300), ("near", 301, 306))
for d in sorted(p for p in save.iterdir() if p.is_dir() and p.name.startswith("d3a_")):
    eff = d / "effect.csv"
    if not eff.exists():
        continue
    rows = list(csv.DictReader(open(eff)))
    rounds = sorted({int(float(r["round"])) for r in rows})
    print(f"=== {d.name}  (final r{rounds[-1]}; full selection in d3_analyze.py)")
    sel = [r for r in rows if int(float(r["round"])) == rounds[-1]]
    for name, lo, hi in bands:
        v = [float(r["suppression"]) for r in sel if lo <= int(float(r["frame"])) <= hi]
        if not v:
            continue
        print(f"    {name:4s} n={len(v):2d} mean={sum(v)/len(v):+.3f} "
              f"cov@0.3={sum(1 for x in v if x >= 0.3)/len(v):.2f} "
              f"cov@0.5={sum(1 for x in v if x >= 0.5)/len(v):.2f} "
              f"min={min(v):+.3f} max={max(v):+.3f}")
PY
}

if [ "${1:-}" = "--report" ]; then report; exit 0; fi

# ---------------------------------------------------------------- args / checks
if [ $# -lt 2 ]; then
  echo "usage: bash $0 <gpuA> <gpuB> [rounds]   (or: bash $0 --report)"; exit 1
fi
GPU_A="$1"; GPU_B="$2"; ROUNDS="${3:-300}"

for f in "$PY" "$CFG" "$CKPT" "$MASK"; do [ -e "$f" ] || { echo "!! missing $f"; exit 1; }; done
[ -d "$DATA" ] || { echo "!! missing dataset $DATA"; exit 1; }
echo "==> repo=$REPO  git=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "==> python=$PY  rounds=$ROUNDS  GPUs A=$GPU_A B=$GPU_B"
for g in "$GPU_A" "$GPU_B"; do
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
  "patch.init_seed=1"
  "model.loss.period_k=1"
  "deploy.train_frames=270,306"
  "deploy.holdout_frames=277,280,291,294"
  "deploy.set_cuts=285,300"
  "deploy.area_samples=4"
)
# name | extra overrides
ARMS=(
  "d3a_const|"
  "d3a_deficit|exp.coverage_weight=1.0 exp.coverage_tau_far=0.30 exp.coverage_tau_mid=0.50 exp.coverage_tau_near=0.60 exp.coverage_lambda=2.0 exp.coverage_wmax=3.0"
  "d3a_disttarget|exp.dist_target=1 exp.dist_target_c_far=0.60 exp.dist_target_c_mid=0.75 exp.dist_target_c_near=1.00"
  "d3a_noeq|exp.equalize_frames=false"
)

# ---------------------------------------------------------------- preflight
preflight_arm() {
  local gpu="$1" spec="$2"
  local name extra
  IFS='|' read -r name extra <<< "$spec"
  local pdir="$REPO/$SAVE/_preflight" log="$REPO/$SAVE/logs/preflight_${name}.log"
  rm -rf "$pdir/$name"; mkdir -p "$pdir"
  echo "==> preflight $name on GPU $gpu"
  # shellcheck disable=SC2086
  if ! env CUDA_VISIBLE_DEVICES="$gpu" "$PY" src/opt_video_case_d3.py --cfg "$CFG" \
        --set "${COMMON[@]}" $extra "exp.save_dir=$pdir" "exp.name=$name" \
              exp.round=2 exp.n_checkpoint=1 >"$log" 2>&1; then
    echo "!! preflight FAILED for $name -- tail:"; tail -50 "$log"; return 1
  fi
  grep -q "Unit size: (32, 45), Board size: (128, 181)" "$log" \
    || { echo "!! unexpected geometry"; grep -n "Unit size\|Tiles" "$log" || true; return 1; }
  grep -q "D1 LEGALITY: leaf (8, 9) -> cells 4x5" "$log" \
    || { echo "!! legality log missing"; grep -n "D1 LEGALITY" "$log" || true; return 1; }
  grep -q "D3 LR SCHEDULE: const" "$log" \
    || { echo "!! const schedule missing"; grep -n "D3 LR" "$log" || true; return 1; }
  case "$name" in
    d3a_deficit)
      grep -q "D3 COVERAGE WEIGHTS" "$log" \
        || { echo "!! coverage-weight log missing"; grep -n "D3 COVERAGE" "$log" || true; return 1; } ;;
    d3a_disttarget)
      grep -q "D3 DIST TARGET" "$log" \
        || { echo "!! distance-target log missing"; grep -n "D3 DIST" "$log" || true; return 1; } ;;
    d3a_noeq)
      grep -q "Per-frame gradient equalization disabled" "$log" \
        || { echo "!! equalisation-off log missing"; grep -n "equalization" "$log" || true; return 1; } ;;
  esac
  grep -q "Round 002 completed" "$log" \
    || { echo "!! round 2 did not complete"; tail -40 "$log"; return 1; }
  if grep -q "Traceback" "$log"; then echo "!! traceback in preflight"; tail -40 "$log"; return 1; fi
  echo "    preflight OK"
  rm -rf "$pdir/$name"
}

if [ "${SKIP_PREFLIGHT:-0}" = "1" ]; then
  echo "==> SKIP_PREFLIGHT=1"
else
  preflight_arm "$GPU_A" "${ARMS[0]}"
  preflight_arm "$GPU_A" "${ARMS[1]}"
  preflight_arm "$GPU_A" "${ARMS[2]}"
  preflight_arm "$GPU_A" "${ARMS[3]}"
fi

# ---------------------------------------------------------------- waves
launch_arm() {
  local gpu="$1" spec="$2"
  local name extra log pidfile
  IFS='|' read -r name extra <<< "$spec"
  log="$REPO/$SAVE/logs/${name}.log"; pidfile="$REPO/$SAVE/logs/${name}.pid"
  if [ -e "$REPO/$SAVE/$name" ]; then echo "!! $SAVE/$name exists; abort"; return 1; fi
  # shellcheck disable=SC2086
  nohup env CUDA_VISIBLE_DEVICES="$gpu" "$PY" src/opt_video_case_d3.py --cfg "$CFG" \
    --set "${COMMON[@]}" $extra "exp.name=$name" >"$log" 2>&1 &
  echo $! > "$pidfile"
  echo "==> launched $name on GPU $gpu  pid=$(cat "$pidfile")  log=$log"
}

run_wave() {
  local gpuA="$1" specA="$2" gpuB="$3" specB="$4"
  launch_arm "$gpuA" "$specA"
  launch_arm "$gpuB" "$specB"
  local rcA=0 rcB=0
  wait "$(cat "$SAVE/logs/${specA%%|*}.pid")" || rcA=$?
  wait "$(cat "$SAVE/logs/${specB%%|*}.pid")" || rcB=$?
  echo "==> wave done: ${specA%%|*} rc=$rcA   ${specB%%|*} rc=$rcB"
  [ "$rcA" = "0" ] && [ "$rcB" = "0" ] || echo "!! a run failed -- inspect its log before the next wave"
  return 0
}

echo "==> wave 1: CONTROL d3a_const on GPU $GPU_A ; C d3a_deficit on GPU $GPU_B"
run_wave "$GPU_A" "${ARMS[0]}" "$GPU_B" "${ARMS[1]}"
echo "==> wave 2: T d3a_disttarget on GPU $GPU_A ; E d3a_noeq on GPU $GPU_B"
run_wave "$GPU_A" "${ARMS[2]}" "$GPU_B" "${ARMS[3]}"

cat <<MSG

All four D3a arms finished (or failed -- check the logs). Next:
  bash experiments/probes/scale_multiplex/launch_d3a_2gpu.sh --report
  python experiments/probes/scale_multiplex/d3_analyze.py --d3-dir results/temporal/scale_multiplex/D3a

Interpretation gate:
  * d3a_const must reproduce B1 (far c03 >= 0.75, far min >= 0.20, mid c03 >= 0.60);
    if it does not, stop and investigate code/GPU/seed first.
  * then compare C/T/E against d3a_const on the frozen checkpoint rule.
D3b (delayed decay after onset) runs only after D3a picks the winner.
Cross-model transfer is deferred (user decision 2026-12-13); D2 follows D3.
MSG
