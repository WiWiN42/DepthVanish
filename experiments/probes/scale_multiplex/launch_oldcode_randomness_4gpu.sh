#!/usr/bin/env bash
# =============================================================================
# Old-code far-success randomness test (branch repro-oldcode)
#
# Pre-registered test-retest:
#   Wave A: oldenv seed1, oldenv seed2, plain seed1, plain seed2
#   Wave B: repeat the EXACT same four conditions on the SAME four GPUs.
# A condition that succeeds in one wave and fails in the other proves
# run-level randomness (same old code, config, seed, env, GPU).
#
# Also supports a cheap first-round numerical probe:
#   bash launch_oldcode_randomness_4gpu.sh --probe <gpu>
# which runs the same 2-round old-code job twice on the same GPU and prints the
# two Round-001 losses for comparison.
#
# This script lives ONLY on repro-oldcode; it does not change src/. Training
# code is verified to be exactly 56db8fd (B1 commit).
#
# Usage:
#   bash launch_oldcode_randomness_4gpu.sh <gpu_oldenv_s1> <gpu_oldenv_s2> <gpu_plain_s1> <gpu_plain_s2> <A|B>
#   bash launch_oldcode_randomness_4gpu.sh --probe <gpu>
#   bash launch_oldcode_randomness_4gpu.sh --report
# =============================================================================
set -euo pipefail

REPO="${REPO:-/data3/luqi/yxing/stereo_PhysicalAttack}"
PY="${PY:-/data3/luqi/yxing/conda_env/dpa/bin/python}"
SAVE="results/temporal/scale_multiplex/oldcode_randomness"
MIN_FREE_MIB="${MIN_FREE_MIB:-22000}"
MIN_DISK_MB="${MIN_DISK_MB:-6000}"
ROUNDS=300
cd "$REPO"
mkdir -p "$SAVE/logs"

FREE_GPU_CHECK=1

free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" 2>/dev/null | tr -d ' ' | head -1; }

verify_oldcode() {
  local br; br="$(git rev-parse --abbrev-ref HEAD)"
  [ "$br" = "repro-oldcode" ] || { echo "!! current branch is '$br', expected repro-oldcode"; exit 1; }
  if [ -n "$(git diff --name-only 56db8fd -- src/ 2>/dev/null)" ]; then
    echo "!! src/ differs from 56db8fd; refusing to call this old code"; git diff --name-only 56db8fd -- src/; exit 1
  fi
  local h; h="$(shasum src/opt_video_case_video.py | awk '{print $1}')"
  [ "$h" = "475b9df559dc178c59c6841679690ced4df6036a" ] || { echo "!! unexpected old script hash $h"; exit 1; }
  if grep -q "lr_schedule" src/config/temporal/deeppruner.py; then echo "!! D3 key in old config"; exit 1; fi
  if grep -q "empty_cache" src/utils/deploy.py; then echo "!! empty_cache in old deploy.py"; exit 1; fi
  for dep in \
    src/model/DeepPruner/deeppruner/models/deeppruner.py \
    src/model/aanet/nets/deform.py \
    src/model/_checkpoints/DeepPruner-best-kitti.tar \
    assets/masks/scene18_frame296_som_id5_mask.jpg.png; do
    [ -e "$dep" ] || { echo "!! missing shared dependency $dep (run from the main checkout on repro-oldcode with untracked deps present)"; exit 1; }
  done
  echo "==> OLD CODE VERIFIED: branch=$br git=$(git rev-parse --short HEAD) script=$h src diff vs 56db8fd: empty"
}

check_disk_gpus() {
  local dfree; dfree="$(df -Pm "$REPO/$SAVE" 2>/dev/null | awk 'NR==2 {print $4}' || true)"
  echo "==> disk free on results filesystem: ${dfree:-?} MiB (need >= $MIN_DISK_MB)"
  [ -n "$dfree" ] && [ "$dfree" -ge "$MIN_DISK_MB" ] || { echo "!! insufficient disk"; exit 1; }
}

# ---------------------------------------------------------------- report
report() {
  "$PY" - "$REPO/$SAVE" <<'PY'
import csv, sys
from pathlib import Path
save = Path(sys.argv[1])
bands = (("far", 270, 285), ("mid", 286, 300), ("near", 301, 306))
for d in sorted(p for p in save.iterdir() if p.is_dir() and p.name.startswith("d3rnd")):
    eff = d / "effect.csv"
    if not eff.exists():
        continue
    rows = list(csv.DictReader(open(eff)))
    rounds = sorted({int(float(r["round"])) for r in rows})
    complete = (d / "log.log").exists() and "Round 300 completed" in (d / "log.log").read_text(errors="ignore")
    sel = [r for r in rows if int(float(r["round"])) == rounds[-1]]
    print(f"=== {d.name}  last r{rounds[-1]} complete={complete}")
    for name, lo, hi in bands:
        v = [float(r["suppression"]) for r in sel if lo <= int(float(r["frame"])) <= hi]
        if v:
            print(f"    {name:4s} mean={sum(v)/len(v):+.3f} cov@0.3={sum(x>=0.3 for x in v)/len(v):.2f} min={min(v):+.3f} max={max(v):+.3f}")
PY
}
if [ "${1:-}" = "--report" ]; then report; exit 0; fi

# ---------------------------------------------------------------- config (exact B1)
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

# ---------------------------------------------------------------- probe mode
if [ "${1:-}" = "--probe" ]; then
  GPU="${2:-0}"
  verify_oldcode
  check_disk_gpus
  fr="$(free_mib "$GPU")"
  [ -n "$fr" ] && [ "$fr" -ge "$MIN_FREE_MIB" ] || { echo "!! GPU $GPU free=${fr:-?} MiB < $MIN_FREE_MIB"; exit 1; }
  echo "==> probe: same old code + seed1 + plain env + GPU $GPU, two 2-round runs"
  rm -rf "$SAVE/_probe"; mkdir -p "$SAVE/_probe"
  for rep in 1 2; do
    pdir="$REPO/$SAVE/_probe/rep${rep}"
    log="$REPO/$SAVE/logs/probe_rep${rep}.log"
    rm -rf "$pdir"; mkdir -p "$pdir"
    echo "==> probe rep$rep on GPU $GPU"
    if ! env -u PYTORCH_CUDA_ALLOC_CONF -u CUBLAS_WORKSPACE_CONFIG \
          PYTHONPATH="$REPO/src" CUDA_VISIBLE_DEVICES="$GPU" "$PY" \
          "$REPO/src/opt_video_case_video.py" --cfg "$REPO/src/config/temporal/deeppruner.py" \
          --set "${COMMON[@]}" "patch.init_seed=1" "exp.save_dir=$pdir" "exp.name=probe_rep${rep}" \
                exp.round=2 exp.n_checkpoint=1 >"$log" 2>&1; then
      echo "!! probe rep$rep failed -- tail:"; tail -30 "$log"; exit 1
    fi
    grep -m1 "Round 001 completed" "$log" || { echo "!! no Round 001 in probe rep$rep"; tail -20 "$log"; exit 1; }
    cp "$pdir/effect.csv" "$SAVE/_probe/effect_rep${rep}.csv" 2>/dev/null || true
  done
  echo "==> probe round-001 losses:"
  grep -m1 "Round 001 completed" "$SAVE/logs/probe_rep1.log"
  grep -m1 "Round 001 completed" "$SAVE/logs/probe_rep2.log"
  echo "==> probe effect compare (round 1 rows):"
  "$PY" - "$SAVE/_probe" <<'PY'
import csv, sys
from pathlib import Path
p = Path(sys.argv[1])
for f in sorted(p.glob("effect_rep*.csv")):
    rows = list(csv.DictReader(open(f)))
    r1 = [r for r in rows if int(float(r["round"])) == 1]
    print(f.name, "r1_rows=", len(r1), "far_mean=", round(sum(float(r["suppression"]) for r in r1 if 270 <= int(float(r["frame"])) <= 285)/16, 6))
PY
  exit 0
fi

# ---------------------------------------------------------------- wave mode
if [ $# -lt 5 ]; then
  echo "usage: bash $0 <gpu_oldenv_s1> <gpu_oldenv_s2> <gpu_plain_s1> <gpu_plain_s2> <A|B>"
  echo "       bash $0 --probe <gpu>   |   bash $0 --report"; exit 1
fi
G1="$1"; G2="$2"; G3="$3"; G4="$4"; WAVE="$5"
case "$WAVE" in A|B) ;; *) echo "!! wave must be A or B"; exit 1;; esac

verify_oldcode
check_disk_gpus
echo "==> GPUs:"
nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.free --format=csv 2>/dev/null || true

ARMS=(
  "d3rnd${WAVE}_oldenv_seed1|oldenv|1|$G1"
  "d3rnd${WAVE}_oldenv_seed2|oldenv|2|$G2"
  "d3rnd${WAVE}_plain_seed1|plain|1|$G3"
  "d3rnd${WAVE}_plain_seed2|plain|2|$G4"
)
for spec in "${ARMS[@]}"; do
  IFS='|' read -r name mode seed gpu <<< "$spec"
  fr="$(free_mib "$gpu")"
  [ -n "$fr" ] && [ "$fr" -ge "$MIN_FREE_MIB" ] || { echo "!! GPU $gpu (arm $name) free=${fr:-?} MiB < $MIN_FREE_MIB; choose free GPUs"; exit 1; }
done

# preflight (2 rounds, plain env) on arm 1 GPU
PRE_DIR="$REPO/$SAVE/_preflight"; PRE_LOG="$REPO/$SAVE/logs/preflight_oldcode.log"
rm -rf "$PRE_DIR"; mkdir -p "$PRE_DIR"
echo "==> preflight old code (plain env) on GPU $G1"
if ! env -u PYTORCH_CUDA_ALLOC_CONF -u CUBLAS_WORKSPACE_CONFIG \
      PYTHONPATH="$REPO/src" CUDA_VISIBLE_DEVICES="$G1" "$PY" \
      "$REPO/src/opt_video_case_video.py" --cfg "$REPO/src/config/temporal/deeppruner.py" \
      --set "${COMMON[@]}" "patch.init_seed=1" "exp.save_dir=$PRE_DIR" "exp.name=preflight_oldcode" \
            exp.round=2 exp.n_checkpoint=1 >"$PRE_LOG" 2>&1; then
  echo "!! preflight failed -- tail:"; tail -40 "$PRE_LOG"; exit 1
fi
grep -q "Round 002 completed" "$PRE_LOG" || { echo "!! preflight did not finish r2"; tail -30 "$PRE_LOG"; exit 1; }
echo "    old-code preflight OK"; rm -rf "$PRE_DIR"

declare -a PIDS=()
for spec in "${ARMS[@]}"; do
  IFS='|' read -r name mode seed gpu <<< "$spec"
  if [ -f "$REPO/$SAVE/$name/log.log" ] && grep -q "Round 300 completed" "$REPO/$SAVE/$name/log.log"; then
    echo "==> $name already complete; skipping"; continue
  fi
  if [ -e "$REPO/$SAVE/$name" ]; then
    stamp="$(date +%Y%m%d-%H%M%S)"; mkdir -p "$REPO/$SAVE/_incomplete"
    mv "$REPO/$SAVE/$name" "$REPO/$SAVE/_incomplete/${name}_${stamp}"
    echo "==> moved incomplete $name"
  fi
  log="$REPO/$SAVE/logs/${name}.log"
  if [ "$mode" = "oldenv" ]; then
    nohup env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUBLAS_WORKSPACE_CONFIG=:4096:8 \
      PYTHONPATH="$REPO/src" CUDA_VISIBLE_DEVICES="$gpu" "$PY" \
      "$REPO/src/opt_video_case_video.py" --cfg "$REPO/src/config/temporal/deeppruner.py" \
      --set "${COMMON[@]}" "patch.init_seed=$seed" "exp.name=$name" >"$log" 2>&1 &
  else
    nohup env -u PYTORCH_CUDA_ALLOC_CONF -u CUBLAS_WORKSPACE_CONFIG \
      PYTHONPATH="$REPO/src" CUDA_VISIBLE_DEVICES="$gpu" "$PY" \
      "$REPO/src/opt_video_case_video.py" --cfg "$REPO/src/config/temporal/deeppruner.py" \
      --set "${COMMON[@]}" "patch.init_seed=$seed" "exp.name=$name" >"$log" 2>&1 &
  fi
  pid=$!; echo "$pid" > "$REPO/$SAVE/logs/${name}.pid"; PIDS+=("$pid")
  echo "==> launched $name mode=$mode GPU=$gpu seed=$seed pid=$pid"
done

rc=0
for pid in "${PIDS[@]}"; do wait "$pid" || rc=1; done
echo "==> wave $WAVE done (launched ${#PIDS[@]}, rc=$rc)"
[ "$rc" = "0" ] || echo "!! some run failed -- inspect logs; re-run same command to resume"

cat <<MSG

Summarise:
  bash experiments/probes/scale_multiplex/launch_oldcode_randomness_4gpu.sh --report
  python experiments/probes/scale_multiplex/d3_analyze.py --d3-dir results/temporal/scale_multiplex/oldcode_randomness

Next: run the SAME command again with wave B (same GPU argument order):
  bash experiments/probes/scale_multiplex/launch_oldcode_randomness_4gpu.sh $G1 $G2 $G3 $G4 B
Then compare A vs B per arm. Same condition flipping between A and B = run-level randomness.
MSG
