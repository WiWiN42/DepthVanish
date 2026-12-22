#!/usr/bin/env bash
# =============================================================================
# Reproducibility A/B NO-EMPTY-CACHE -- B1-exact script vs D3 fork, plain env, DPA_RENDER_EMPTY_CACHE=0
#
# Context: the exact Dec-13 worktree (old deploy.py WITHOUT empty_cache) reproduced far
# 2/4 (oldenv seed1 + plain seed2) on 2026-12-21, while current-repo D1-exact/D3 pairs
# were 0/4 with the 2026-12-20 per-frame empty_cache change active. This paired A/B
# tests whether empty_cache is the cause: same current scripts, plain env, but
# DPA_RENDER_EMPTY_CACHE=0 restores the old no-empty_cache memory behavior.
#
# Memory: without expandable_segments our render peak is ~18 GiB per process. The
# first attempt OOM'd on GPU 0 because two other jobs held 26.7 GiB of its 44.7 GiB.
# This launcher therefore:
#   * requires >= MIN_FREE_MIB (default 22000) free before using a GPU;
#   * runs a 2-round preflight on the freest GPU;
#   * automatically SKIPS completed runs (log.log has "Round 300 completed");
#   * moves incomplete run dirs to _incomplete/<name>_<stamp> and relaunches them;
#   * assigns missing arms to the available GPUs (not fixed arm->GPU order).
# Re-running the same command is therefore a safe resume.
#
# Usage:
#   bash experiments/probes/scale_multiplex/launch_repro_ab_plain_4gpu.sh <gpuA> <gpuB> <gpuC> <gpuD>
#   MIN_FREE_MIB=20000 bash ... 0 4 6 7
#   bash experiments/probes/scale_multiplex/launch_repro_ab_plain_4gpu.sh --report
# =============================================================================
set -euo pipefail

REPO="${REPO:-/data3/luqi/yxing/stereo_PhysicalAttack}"
PY="${PY:-/data3/luqi/yxing/conda_env/dpa/bin/python}"
CFG="src/config/temporal/deeppruner.py"
SAVE="results/temporal/scale_multiplex/repro_noempty_ab"
D1_SCRIPT="src/opt_video_case_video.py"
D3_SCRIPT="src/opt_video_case_d3.py"
CKPT="src/model/_checkpoints/DeepPruner-best-kitti.tar"
MASK="assets/masks/scene18_frame296_som_id5_mask.jpg.png"
DATA="/data3/luqi/yxing/dataset/Virtual_KITTI2/Scene18/clone"
MIN_FREE_MIB="${MIN_FREE_MIB:-22000}"
ROUNDS=300

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
# Match the exact-old worktree's memory behavior (old deploy.py had no empty_cache).
export DPA_RENDER_EMPTY_CACHE=0
# Plain env; allocator export stays off. DPA_RENDER_EMPTY_CACHE=0 is the tested variable.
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
for d in sorted(p for p in save.iterdir() if p.is_dir() and p.name.startswith("d3ne_")):
    eff = d / "effect.csv"
    log = d / "log.log"
    if not eff.exists():
        continue
    rows = list(csv.DictReader(open(eff)))
    rounds = sorted({int(float(r["round"])) for r in rows})
    done = log.exists() and "Round 300 completed" in log.read_text(errors="ignore")
    print(f"=== {d.name}  (last r{rounds[-1]}, complete={done})")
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
GPU_ARGS=("$1" "$2" "$3" "$4")

for f in "$PY" "$CFG" "$CKPT" "$MASK" "$D1_SCRIPT" "$D3_SCRIPT"; do
  [ -e "$f" ] || { echo "!! missing $f"; exit 1; }
done
[ -d "$DATA" ] || { echo "!! missing dataset $DATA"; exit 1; }

free_mib() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" 2>/dev/null \
    | tr -d ' ' | head -1
}

echo "==> repo=$REPO  git=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "==> interpreter/env:"
"$PY" - <<'PY' || true
import sys, torch
print("   python:", sys.executable, sys.version.split()[0])
print("   torch :", torch.__version__, "cuda:", torch.version.cuda)
PY
echo "==> GPUs (need >= ${MIN_FREE_MIB} MiB free):"
nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.free --format=csv 2>/dev/null || true

AVAILABLE_GPUS=()
for g in "${GPU_ARGS[@]}"; do
  fr="$(free_mib "$g")"
  if [ -n "$fr" ] && [ "$fr" -ge "$MIN_FREE_MIB" ]; then
    AVAILABLE_GPUS+=("$g")
    echo "    GPU $g: free=${fr} MiB -> available"
  else
    echo "    GPU $g: free=${fr:-?} MiB < ${MIN_FREE_MIB} -> SKIP (other jobs / fragmentation); rerun later or pass another GPU"
  fi
done
if [ "${#AVAILABLE_GPUS[@]}" -eq 0 ]; then
  echo "!! no GPU has >= ${MIN_FREE_MIB} MiB free; not launching. Check nvidia-smi / wait for other jobs."
  [ -e "$SAVE/result_manifest.txt" ] && cat "$SAVE/result_manifest.txt" || true
  exit 1
fi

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
# name | script | seed  (GPU assigned dynamically)
ARMS=(
  "d3ne_d1_seed1|$D1_SCRIPT|1"
  "d3ne_d3_seed1|$D3_SCRIPT|1"
  "d3ne_d1_seed2|$D1_SCRIPT|2"
  "d3ne_d3_seed2|$D3_SCRIPT|2"
)

run_complete() {
  [ -f "$SAVE/$1/log.log" ] && grep -q "Round 300 completed" "$SAVE/$1/log.log"
}

# Refuse to move/relaunch while a previous wave still has live processes.
RUNNING=""
if [ -d "$SAVE/logs" ]; then
  for pf in "$SAVE"/logs/*.pid; do
    [ -f "$pf" ] || continue
    pid="$(cat "$pf" 2>/dev/null || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null \
       && ps -p "$pid" -o args= 2>/dev/null | grep -q "opt_video_case"; then
      RUNNING="$RUNNING $(basename "$pf" .pid)=$pid"
    fi
  done
fi
if [ -n "$RUNNING" ]; then
  echo "!! previous wave still running:$RUNNING"
  echo "!! wait for it to finish, then re-run this command (resume is automatic)"
  exit 1
fi

declare -a TODO=()
COMPLETE=0
for spec in "${ARMS[@]}"; do
  IFS='|' read -r name script seed <<< "$spec"
  if run_complete "$name"; then
    echo "==> $name already complete; skipping"
    COMPLETE=$((COMPLETE+1))
  else
    TODO+=("$spec")
  fi
done
if [ "${#TODO[@]}" -eq 0 ]; then
  echo "==> all four arms complete; nothing to launch"
  report
  exit 0
fi

# Preflight on the freest available GPU (2 rounds each script).
PRE_GPU="${AVAILABLE_GPUS[0]}"
for g in "${AVAILABLE_GPUS[@]}"; do
  [ "$(free_mib "$g")" -gt "$(free_mib "$PRE_GPU")" ] && PRE_GPU="$g"
done
preflight_one() {
  local name="$1" script="$2" seed="$3"
  local pdir="$REPO/$SAVE/_preflight" log="$REPO/$SAVE/logs/preflight_${name}.log"
  rm -rf "$pdir/$name"; mkdir -p "$pdir"
  echo "==> preflight $name ($script, seed=$seed) on GPU $PRE_GPU"
  if ! env CUDA_VISIBLE_DEVICES="$PRE_GPU" "$PY" "$script" --cfg "$CFG" \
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
preflight_one "ab_d1" "$D1_SCRIPT" 1
preflight_one "ab_d3" "$D3_SCRIPT" 1

declare -a PIDS=()
declare -a LAUNCHED=()
declare -a MISSING=()
idx=0
for spec in "${TODO[@]}"; do
  IFS='|' read -r name script seed <<< "$spec"
  run_dir="$REPO/$SAVE/$name"
  if [ -e "$run_dir" ]; then
    stamp="$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$REPO/$SAVE/_incomplete"
    mv "$run_dir" "$REPO/$SAVE/_incomplete/${name}_${stamp}"
    echo "==> moved incomplete $name to $SAVE/_incomplete/${name}_${stamp}"
  fi
  if [ "$idx" -ge "${#AVAILABLE_GPUS[@]}" ]; then
    MISSING+=("$name")
    echo "!! no free GPU left for $name -- will need a resume run"
    continue
  fi
  gpu="${AVAILABLE_GPUS[$idx]}"; idx=$((idx+1))
  log="$REPO/$SAVE/logs/${name}.log"
  nohup env CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$script" --cfg "$CFG" \
    --set "${COMMON[@]}" "patch.init_seed=$seed" "exp.name=$name" >"$log" 2>&1 &
  pid=$!; echo "$pid" > "$REPO/$SAVE/logs/${name}.pid"; PIDS+=("$pid"); LAUNCHED+=("$name")
  echo "==> launched $name  script=$script  GPU=$gpu  seed=$seed  pid=$pid"
done

rc_all=0
for pid in "${PIDS[@]}"; do wait "$pid" || rc_all=1; done
echo "==> plain-env A/B wave done (launched ${#LAUNCHED[@]}, skipped-complete $COMPLETE, rc=$rc_all)"
for name in "${MISSING[@]}"; do echo "!! not launched (no free GPU): $name"; done
if [ "${#MISSING[@]}" -gt 0 ]; then
  echo "==> Re-run the same command when a GPU frees up; completed arms are skipped automatically."
fi
[ "$rc_all" = "0" ] || echo "!! at least one run failed -- inspect logs and rerun (resume is automatic)"

cat <<MSG

Analyse the paired result:
  python experiments/probes/scale_multiplex/d3_analyze.py --d3-dir results/temporal/scale_multiplex/repro_noempty_ab
  bash experiments/probes/scale_multiplex/launch_repro_ab_plain_4gpu.sh --report

Reading: compare d3ne_d1_seed1 vs d3ne_d3_seed1 and d3ne_d1_seed2 vs d3ne_d3_seed2.
  * D1 succeeds, D3 fails -> the D3 fork (not empty_cache) is the problem; bisect D3 additions.
  * both succeed -> per-frame empty_cache was the culprit; keep it off / retest.
  * both fail -> empty_cache is not the (only) cause; compare against the old worktree again.
MSG
