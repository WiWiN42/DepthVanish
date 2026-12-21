#!/usr/bin/env bash
# =============================================================================
# EXACT Dec-13 (B1) restoration reproduction -- clean git worktree at 56db8fd
#
# User request: restore the *entire* Dec-13 code (not just the entry script) and
# rerun the B1 recipe. This launcher creates a detached git worktree at the B1
# commit 56db8fd, runs the worktree's own opt_video_case_video.py with the
# worktree's own config / utils / model code (old code, no current src on
# PYTHONPATH), and runs four arms in one wave:
#
#   d3b1x_oldenv_seed1  old commit, old D1b launcher env (CUBLAS + expandable_segments), seed 1
#   d3b1x_oldenv_seed2  old commit, old env, seed 2
#   d3b1x_plain_seed1   old commit, plain env (no allocator/CUBLAS exports), seed 1
#   d3b1x_plain_seed2   old commit, plain env, seed 2
#
# Both env modes are included because the old code succeeded on Dec 13 with the
# old D1b launcher env (B1) and on Dec 15 with the plain manual command. The
# resolved B1 config is identical in both modes: N=4, unit 32x45, leaf 8x9,
# period_k=1, all-frame (270,306), area4, equalisation ON, round 300, seed 1/2.
#
# Gate: if old code still fails in BOTH env modes (0/4), stop code-diff hunting
# and proceed to recipe stabilisation / multi-restart (user 2026-12-21).
#
# Disk: the previous wave hit "No space left on device" at r290. This launcher
# requires >= MIN_DISK_MB (default 6000) free on the results filesystem and
# aborts early otherwise. Free space before running.
#
# Usage:
#   bash experiments/probes/scale_multiplex/launch_b1_exact_dec13_4gpu.sh <gpuA> <gpuB> <gpuC> <gpuD>
#   bash experiments/probes/scale_multiplex/launch_b1_exact_dec13_4gpu.sh --report
# =============================================================================
set -euo pipefail

REPO="${REPO:-/data3/luqi/yxing/stereo_PhysicalAttack}"
PY="${PY:-/data3/luqi/yxing/conda_env/dpa/bin/python}"
COMMIT="56db8fd027d3da34b4f6620f6644a126b5e8fe15"
WT="${WT:-/data3/luqi/yxing/stereo_PhysicalAttack_worktrees/b1_56db8fd}"
SAVE="results/temporal/scale_multiplex/B1_exact_56db8fd"
SAVE_ABS="$REPO/$SAVE"   # absolute for commands that cd into the old worktree
MIN_FREE_MIB="${MIN_FREE_MIB:-22000}"
MIN_DISK_MB="${MIN_DISK_MB:-6000}"
ROUNDS=300

cd "$REPO"
mkdir -p "$SAVE_ABS/logs"

# ---------------------------------------------------------------- report
report() {
  local rp="$PY"; [ -x "$rp" ] || rp="$(command -v python3 || true)"
  [ -z "$rp" ] && { echo "!! no python"; exit 1; }
  "$rp" - "$SAVE" <<'PY'
import csv, sys
from pathlib import Path
save = Path(sys.argv[1])
bands = (("far", 270, 285), ("mid", 286, 300), ("near", 301, 306))
for d in sorted(p for p in save.iterdir() if p.is_dir() and p.name.startswith("d3b1x_")):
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

# ---------------------------------------------------------------- disk + GPU guards
echo "==> repo=$REPO  HEAD=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
DISK_FREE_MB="$(df -Pm "$SAVE_ABS" 2>/dev/null | awk 'NR==2 {print $4}' || true)"
echo "==> disk free on results filesystem: ${DISK_FREE_MB:-?} MiB (need >= $MIN_DISK_MB)"
if [ -n "$DISK_FREE_MB" ] && [ "$DISK_FREE_MB" -lt "$MIN_DISK_MB" ]; then
  echo "!! insufficient disk space: free ${DISK_FREE_MB} MiB < ${MIN_DISK_MB} MiB."
  echo "!! Free space first (e.g. archive/delete obsolete round images); the last wave died at r290 with No space left."
  exit 1
fi
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" 2>/dev/null | tr -d ' ' | head -1; }
echo "==> GPUs (need >= ${MIN_FREE_MIB} MiB free):"
nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.free --format=csv 2>/dev/null || true
AVAILABLE_GPUS=()
for g in "${GPU_ARGS[@]}"; do
  fr="$(free_mib "$g")"
  if [ -n "$fr" ] && [ "$fr" -ge "$MIN_FREE_MIB" ]; then
    AVAILABLE_GPUS+=("$g"); echo "    GPU $g: free=${fr} MiB -> available"
  else
    echo "    GPU $g: free=${fr:-?} MiB < ${MIN_FREE_MIB} -> SKIP"
  fi
done
if [ "${#AVAILABLE_GPUS[@]}" -eq 0 ]; then
  echo "!! no GPU has >= ${MIN_FREE_MIB} MiB free; not launching."; exit 1
fi

# ---------------------------------------------------------------- create/verify exact worktree
mkdir -p "$(dirname "$WT")"
if [ ! -e "$WT/.git" ] && [ ! -f "$WT/.git" ]; then
  echo "==> creating detached worktree $WT at $COMMIT"
  git worktree add --detach "$WT" "$COMMIT"
fi
WT_HEAD="$(git -C "$WT" rev-parse HEAD 2>/dev/null || true)"
[ "$WT_HEAD" = "$COMMIT" ] || { echo "!! worktree HEAD is $WT_HEAD, expected $COMMIT"; exit 1; }
if [ -n "$(git -C "$WT" status --porcelain --untracked-files=no 2>/dev/null)" ]; then
  echo "!! worktree has tracked modifications; refusing to call it exact old code"; git -C "$WT" status --short; exit 1
fi
WT_SCRIPT="$WT/src/opt_video_case_video.py"
WT_CFG="$WT/src/config/temporal/deeppruner.py"
for f in "$WT_SCRIPT" "$WT_CFG" "$WT/src/utils/deploy.py" "$WT/src/model/stereo_model.py"; do
  [ -e "$f" ] || { echo "!! missing $f in worktree"; exit 1; }
done
SCRIPT_HASH="$(shasum "$WT_SCRIPT" | awk '{print $1}')"
[ "$SCRIPT_HASH" = "475b9df559dc178c59c6841679690ced4df6036a" ] \
  || { echo "!! old script hash $SCRIPT_HASH != B1 archived 475b9df5"; exit 1; }
if grep -q "lr_schedule" "$WT_CFG"; then echo "!! D3 keys present in old config -- not Dec-13 code"; exit 1; fi
echo "==> EXACT old worktree verified: HEAD=$WT_HEAD  script=$SCRIPT_HASH (B1 archived)"
echo "    old config has no D3 lr_schedule key; PYTHONPATH will be only $WT/src"

# Git-ignored dependencies that the old training path needs but git worktree does not copy:
#   src/model/DeepPruner  -- nested third-party repo (imported relatively by deeppruner_model.py)
#   src/model/_checkpoints -- camera model weights (config points at the main absolute path)
#   assets                 -- masks/assets (config points at the main absolute path)
# Symlink them into the worktree from the main checkout. These are unchanged shared
# dependencies, not source edits; the worktree's tracked code is still exactly 56db8fd.
link_untracked() {
  local rel="$1"
  local src="$REPO/$rel"
  local dst="$WT/$rel"
  [ -e "$src" ] || { echo "!! missing shared dependency $src"; exit 1; }
  mkdir -p "$(dirname "$dst")"
  if [ -e "$dst" ] || [ -L "$dst" ]; then
    echo "    dependency already present: $dst"
  else
    ln -s "$src" "$dst"
    echo "    linked ignored dependency: $dst -> $src"
  fi
}
link_untracked "src/model/DeepPruner"
link_untracked "src/model/_checkpoints"
link_untracked "assets"
# Import check: old deeppruner_model.py imports model.DeepPruner relatively.
( cd "$WT" && PYTHONPATH="$WT/src" "$PY" - <<'PY'
import os, sys
sys.path.insert(0, os.path.join(os.getcwd(), 'src', 'model', 'DeepPruner'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src', 'model', 'DeepPruner', 'deeppruner'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src', 'model', 'DeepPruner', 'deeppruner', 'models'))
from model.DeepPruner.deeppruner.models.deeppruner import DeepPruner
print("    old-worktree import check: DeepPruner OK")
PY
) || { echo "!! old-worktree import check failed"; exit 1; }

echo "==> interpreter/env:"
"$PY" - <<'PY' || true
import sys, torch
print("   python:", sys.executable, sys.version.split()[0])
print("   torch :", torch.__version__, "cuda:", torch.version.cuda)
PY

# ---------------------------------------------------------------- old B1 command
# Exact resolved B1 config (old launcher common + d1b_allframe extra):
COMMON=(
  "exp.gpu=0"
  "exp.save_dir=$REPO/$SAVE"
  "exp.round=$ROUNDS"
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
# name | envmode | seed
ARMS=(
  "d3b1x_oldenv_seed1|oldenv|1"
  "d3b1x_oldenv_seed2|oldenv|2"
  "d3b1x_plain_seed1|plain|1"
  "d3b1x_plain_seed2|plain|2"
)

run_complete() { [ -f "$SAVE/$1/log.log" ] && grep -q "Round 300 completed" "$SAVE/$1/log.log"; }
declare -a TODO=(); COMPLETE=0
for spec in "${ARMS[@]}"; do
  IFS='|' read -r name mode seed <<< "$spec"
  if run_complete "$name"; then echo "==> $name already complete; skipping"; COMPLETE=$((COMPLETE+1)); else TODO+=("$spec"); fi
done
if [ "${#TODO[@]}" -eq 0 ]; then echo "==> all four exact-old arms complete"; report; exit 0; fi

# Guard against relaunch while previous wave still runs.
RUNNING=""
for pf in "$SAVE"/logs/*.pid; do
  [ -f "$pf" ] || continue
  pid="$(cat "$pf" 2>/dev/null || true)"
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null \
     && ps -p "$pid" -o args= 2>/dev/null | grep -q "opt_video_case_video.py"; then
    RUNNING="$RUNNING $(basename "$pf" .pid)=$pid"
  fi
done
if [ -n "$RUNNING" ]; then echo "!! previous wave still running:$RUNNING"; echo "!! wait, then re-run (resume is automatic)"; exit 1; fi

# Preflight the exact old code in plain env on the freest GPU.
PRE_GPU="${AVAILABLE_GPUS[0]}"
for g in "${AVAILABLE_GPUS[@]}"; do [ "$(free_mib "$g")" -gt "$(free_mib "$PRE_GPU")" ] && PRE_GPU="$g"; done
PRE_DIR="$SAVE_ABS/_preflight"; PRE_LOG="$SAVE_ABS/logs/preflight_old_worktree.log"
rm -rf "$PRE_DIR"; mkdir -p "$PRE_DIR"
echo "==> preflight exact old worktree (plain env) on GPU $PRE_GPU"
if ! ( cd "$WT" && env -u PYTORCH_CUDA_ALLOC_CONF -u CUBLAS_WORKSPACE_CONFIG \
        PYTHONPATH="$WT/src" CUDA_VISIBLE_DEVICES="$PRE_GPU" "$PY" "$WT_SCRIPT" \
        --cfg "$WT_CFG" --set "${COMMON[@]}" "patch.init_seed=1" \
        "exp.save_dir=$PRE_DIR" "exp.name=preflight_old" exp.round=2 exp.n_checkpoint=1 \
        >"$PRE_LOG" 2>&1 ); then
  echo "!! preflight FAILED -- tail:"; tail -40 "$PRE_LOG"; exit 1
fi
grep -q "Round 002 completed" "$PRE_LOG" || { echo "!! old-code preflight did not reach r2"; tail -30 "$PRE_LOG"; exit 1; }
grep -q "Traceback" "$PRE_LOG" && { echo "!! old-code preflight traceback"; tail -30 "$PRE_LOG"; exit 1; }
echo "    old-code preflight OK"
rm -rf "$PRE_DIR"

# Launch missing arms in one wave, dynamically assigning available GPUs.
declare -a PIDS=(); MISSING=(); idx=0
for spec in "${TODO[@]}"; do
  IFS='|' read -r name mode seed <<< "$spec"
  if [ -e "$REPO/$SAVE/$name" ]; then
    stamp="$(date +%Y%m%d-%H%M%S)"; mkdir -p "$SAVE_ABS/_incomplete"
    mv "$SAVE_ABS/$name" "$SAVE_ABS/_incomplete/${name}_${stamp}"
    echo "==> moved incomplete $name to $SAVE/_incomplete/${name}_${stamp}"
  fi
  if [ "$idx" -ge "${#AVAILABLE_GPUS[@]}" ]; then MISSING+=("$name"); echo "!! no free GPU for $name"; continue; fi
  gpu="${AVAILABLE_GPUS[$idx]}"; idx=$((idx+1))
  log="$REPO/$SAVE/logs/${name}.log"
  if [ "$mode" = "oldenv" ]; then
    nohup env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUBLAS_WORKSPACE_CONFIG=:4096:8 \
      PYTHONPATH="$WT/src" CUDA_VISIBLE_DEVICES="$gpu" bash -c 'cd "$0" && exec "$1" --cfg "$2" --set "${@:3}"' \
      "$WT" "$PY" "$WT_CFG" "${COMMON[@]}" "patch.init_seed=$seed" "exp.name=$name" \
      >"$log" 2>&1 &
  else
    nohup env -u PYTORCH_CUDA_ALLOC_CONF -u CUBLAS_WORKSPACE_CONFIG \
      PYTHONPATH="$WT/src" CUDA_VISIBLE_DEVICES="$gpu" bash -c 'cd "$0" && exec "$1" --cfg "$2" --set "${@:3}"' \
      "$WT" "$PY" "$WT_CFG" "${COMMON[@]}" "patch.init_seed=$seed" "exp.name=$name" \
      >"$log" 2>&1 &
  fi
  pid=$!; echo "$pid" > "$SAVE/logs/${name}.pid"; PIDS+=("$pid")
  echo "==> launched $name  old-worktree=$WT  env=$mode  GPU=$gpu  seed=$seed  pid=$pid"
done

rc_all=0
for pid in "${PIDS[@]}"; do wait "$pid" || rc_all=1; done
echo "==> exact-old wave done (launched ${#PIDS[@]}, skipped $COMPLETE, rc=$rc_all)"
for nm in "${MISSING[@]}"; do echo "!! not launched (no free GPU): $nm"; done
[ "$rc_all" = "0" ] || echo "!! at least one run failed -- inspect logs; rerun to resume"

cat <<MSG

Analyse the exact-old reproduction:
  python experiments/probes/scale_multiplex/d3_analyze.py --d3-dir results/temporal/scale_multiplex/B1_exact_56db8fd
  bash experiments/probes/scale_multiplex/launch_b1_exact_dec13_4gpu.sh --report

Gate (user 2026-12-21):
  * old code succeeds in either env mode -> old code is sufficient; investigate why the current repo differs.
  * old code fails 0/4 in BOTH env modes -> stop code-diff hunting; proceed to recipe stabilisation / multi-restart.
MSG
