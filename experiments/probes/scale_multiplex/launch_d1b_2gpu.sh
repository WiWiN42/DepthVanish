#!/usr/bin/env bash
# =============================================================================
# D1b -- two follow-up arms after D1's C1 partial pass
# (docs/scale_multiplex/02_D1_legal_envelope.md §10)
#
# Fixed: N=4, unit 32x45, leaf 8x9 (4x5 board px), period_k=1, area4, equalisation ON,
# init_noise 0.02 seed 1, deterministic, 300 rounds, holdout 277-280/291-294,
# set_cuts 285/300, exp.min_cell_board_px=4.0.
#
#   B1 d1b_allframe    : all-frame training FROM ROUND 1 (exp.far_rounds=0,
#                        deploy.train_frames=270,306). CAP81-style schedule, k=1 target.
#                        Question: was D1's weak mid band caused by the short phase 2?
#   B2 d1b_farprotect  : far-only 200 rounds, then phase 2 trains ONLY mid/near frames
#                        (deploy.phase2_frames=286,306) with a lower LR (exp.phase2_lr=0.02).
#                        Question: can mid be improved without forgetting far?
#
# Both arms run in one wave on two GPUs (~1.5-2 h each), after a 2-round preflight.
#
# Usage:
#   bash experiments/probes/scale_multiplex/launch_d1b_2gpu.sh <gpuA> <gpuB> [rounds]
#   SKIP_PREFLIGHT=1 bash experiments/probes/scale_multiplex/launch_d1b_2gpu.sh 0 1
#   bash experiments/probes/scale_multiplex/launch_d1b_2gpu.sh --report
#
# Results: results/temporal/scale_multiplex/D1b/<arm>/
# Logs   : results/temporal/scale_multiplex/D1b/logs/<arm>.log
# =============================================================================
set -euo pipefail

REPO="${REPO:-/data3/luqi/yxing/stereo_PhysicalAttack}"
PY="${PY:-/data3/luqi/yxing/conda_env/dpa/bin/python}"
CFG="src/config/temporal/deeppruner.py"
SAVE="results/temporal/scale_multiplex/D1b"
CKPT="src/model/_checkpoints/DeepPruner-best-kitti.tar"
MASK="assets/masks/scene18_frame296_som_id5_mask.jpg.png"
DATA="/data3/luqi/yxing/dataset/Virtual_KITTI2/Scene18/clone"

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
# Reduce allocator fragmentation on cards that report plenty of free memory but OOM at the
# checkpoint peak (the pre-fix fork held every clip frame at checkpoint rounds).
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
for d in sorted(p for p in save.iterdir() if p.is_dir() and p.name.startswith("d1b_")):
    eff = d / "effect.csv"
    if not eff.exists():
        continue
    rows = list(csv.DictReader(open(eff)))
    rounds = sorted({int(float(r["round"])) for r in rows})
    print(f"=== {d.name}")
    for tag, rnd in (("final", rounds[-1]), ("best-far", None)):
        if rnd is None:
            best = None
            for rr in rounds:
                v = [float(r["suppression"]) for r in rows if int(float(r["round"])) == rr
                     and 270 <= int(float(r["frame"])) <= 285]
                if v and (best is None or sum(x >= 0.3 for x in v) > best[0]):
                    best = (sum(x >= 0.3 for x in v), rr, v)
            if best is None:
                continue
            rnd, v, cov = best[1], best[2], best[0] / len(best[2])
            print(f"  [{tag} r{rnd}] far cov@0.3={cov:.2f}")
        else:
            print(f"  [{tag} r{rnd}]")
        sel = [r for r in rows if int(float(r["round"])) == rnd]
        for name, lo, hi in bands:
            v = [float(r["suppression"]) for r in sel if lo <= int(float(r["frame"])) <= hi]
            if not v:
                continue
            print(f"    {name:4s} n={len(v):2d} mean={sum(v)/len(v):+.3f} "
                  f"cov@0.3={sum(1 for x in v if x >= 0.3)/len(v):.2f} "
                  f"cov@0.5={sum(1 for x in v if x >= 0.5)/len(v):.2f} "
                  f"min={min(v):+.3f} max={max(v):+.3f}")
        if rnd == rounds[-1] and tag == "final":
            continue
PY
}

if [ "${1:-}" = "--report" ]; then report; exit 0; fi

# ---------------------------------------------------------------- args / checks
if [ $# -lt 2 ]; then
  echo "usage: bash $0 <gpuA> <gpuB> [rounds]   (or: bash $0 --report)"; exit 1
fi
GPU_A="$1"; GPU_B="$2"; ROUNDS="${3:-300}"
FAR_ROUNDS=200
if [ "$FAR_ROUNDS" -ge "$ROUNDS" ]; then echo "!! rounds must be > $FAR_ROUNDS"; exit 1; fi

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
  "exp.equalize_frames=true"
  "exp.min_cell_board_px=4.0"
  "patch.size=128,181"
  "patch.unit_size=32,45"
  "patch.leaf_size=8,9"
  "patch.init_noise=0.02"
  "patch.init_seed=1"
  "model.loss.period_k=1"
  "deploy.train_frames=270,285"
  "deploy.holdout_frames=277,280,291,294"
  "deploy.set_cuts=285,300"
  "deploy.area_samples=4"
)
# name | extra overrides (space separated)
ARMS=(
  "d1b_allframe|exp.far_rounds=0 deploy.train_frames=270,306"
  "d1b_farprotect|exp.far_rounds=200 deploy.phase2_frames=286,306 exp.phase2_lr=0.02"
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
  if ! env CUDA_VISIBLE_DEVICES="$gpu" "$PY" src/opt_video_case_video.py --cfg "$CFG" \
        --set "${COMMON[@]}" $extra "exp.save_dir=$pdir" "exp.name=$name" \
              exp.round=2 exp.n_checkpoint=1 \
              $([ "$name" = "d1b_farprotect" ] && echo "exp.far_rounds=1" || echo "exp.far_rounds=0") \
        >"$log" 2>&1; then
    echo "!! preflight FAILED for $name -- tail:"; tail -40 "$log"; return 1
  fi
  grep -q "Unit size: (32, 45), Board size: (128, 181)" "$log" \
    || { echo "!! unexpected geometry"; grep -n "Unit size\|Tiles" "$log" || true; return 1; }
  grep -q "D1 LEGALITY: leaf (8, 9) -> cells 4x5" "$log" \
    || { echo "!! legality log missing"; grep -n "D1 LEGALITY" "$log" || true; return 1; }
  if [ "$name" = "d1b_allframe" ]; then
    grep -q "give gradient 270-276,281-290,295-306 (29)" "$log" \
      || { echo "!! all-frame set wrong"; grep -n "give gradient" "$log" || true; return 1; }
  else
    grep -q "D1 PHASE2 SET" "$log" \
      || { echo "!! phase-2 set log missing"; grep -n "D1 PHASE2\|phase 2" "$log" || true; return 1; }
    grep -q "D1 round phase 2: gradient frames 286-290,295-306 (17 frames)" "$log" \
      || { echo "!! phase-2 frames wrong"; grep -n "D1 round phase" "$log" || true; return 1; }
    grep -q "D1 phase 2 learning-rate change: 0.1 -> 0.02" "$log" \
      || { echo "!! phase-2 lr change missing"; grep -n "learning-rate" "$log" || true; return 1; }
  fi
  grep -q "Round 002 completed" "$log" \
    || { echo "!! round 2 did not complete"; tail -30 "$log"; return 1; }
  if grep -q "Traceback" "$log"; then echo "!! traceback in preflight"; tail -30 "$log"; return 1; fi
  echo "    preflight OK"
  rm -rf "$pdir/$name"
}

if [ "${SKIP_PREFLIGHT:-0}" = "1" ]; then
  echo "==> SKIP_PREFLIGHT=1"
else
  preflight_arm "$GPU_A" "${ARMS[0]}"
  preflight_arm "$GPU_A" "${ARMS[1]}"
fi

# ---------------------------------------------------------------- one wave
launch_arm() {
  local gpu="$1" spec="$2"
  local name extra log pidfile
  IFS='|' read -r name extra <<< "$spec"
  log="$REPO/$SAVE/logs/${name}.log"; pidfile="$REPO/$SAVE/logs/${name}.pid"
  if [ -e "$REPO/$SAVE/$name" ]; then echo "!! $SAVE/$name exists; abort"; return 1; fi
  # shellcheck disable=SC2086
  nohup env CUDA_VISIBLE_DEVICES="$gpu" "$PY" src/opt_video_case_video.py --cfg "$CFG" \
    --set "${COMMON[@]}" $extra "exp.name=$name" \
    >"$log" 2>&1 &
  echo $! > "$pidfile"
  echo "==> launched $name on GPU $gpu  pid=$(cat "$pidfile")  log=$log"
}

echo "==> D1b wave: B1 d1b_allframe on GPU $GPU_A ; B2 d1b_farprotect on GPU $GPU_B"
launch_arm "$GPU_A" "${ARMS[0]}"
launch_arm "$GPU_B" "${ARMS[1]}"
rcA=0; rcB=0
wait "$(cat "$SAVE/logs/d1b_allframe.pid")" || rcA=$?
wait "$(cat "$SAVE/logs/d1b_farprotect.pid")" || rcB=$?
echo "==> wave done: d1b_allframe rc=$rcA   d1b_farprotect rc=$rcB"
[ "$rcA" = "0" ] && [ "$rcB" = "0" ] || echo "!! a run failed -- inspect its log"

cat <<MSG

D1b done. Summarise with:
  bash experiments/probes/scale_multiplex/launch_d1b_2gpu.sh --report

Success criteria (pre-registered in 02_D1_legal_envelope.md §10):
  * far: not below D1 A3 (far cov@0.3 >= 0.75; all far frames >= 0.2),
  * mid: far cov@0.3 >= 0.6 (and ideally >= 0.7 vs CAP81's 0.87),
  * no catastrophic drop at the phase-2 boundary, best-far checkpoint reported.
MSG
