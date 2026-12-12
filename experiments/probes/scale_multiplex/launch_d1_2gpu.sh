#!/usr/bin/env bash
# =============================================================================
# D1 -- legal-envelope decisive retraining (docs/scale_multiplex/02_D1_legal_envelope.md)
#
# Four mandatory arms, 2x2 factorial: N in {5,4} x period_k in {1,0}, cell = 4 board px,
# area-integrated forward, frame-equalized MSE with a far-only -> full-window curriculum:
#
#   A1  N=5  unit 32x36  leaf 8x9  cells 4x4  period@15m 13.4 px  w/B 0.524  k=1
#   A2  N=5  unit 32x36  leaf 8x9  cells 4x4  period@15m 13.4 px  w/B 0.524  k=0
#   A3  N=4  unit 32x45  leaf 8x9  cells 4x5  period@15m 16.8 px  w/B 0.655  k=1
#   A4  N=4  unit 32x45  leaf 8x9  cells 4x5  period@15m 16.8 px  w/B 0.655  k=0
#
# Fixed: 300 rounds (200 far-only + 100 full window), equalization ON, init_noise 0.02 seed 1,
# deterministic, holdout 277-280/291-294, set_cuts 285/300, area_samples=4,
# exp.min_cell_board_px=4.0 (3.1 cm legality floor).
#
# Usage:
#   bash experiments/probes/scale_multiplex/launch_d1_2gpu.sh <gpuA> <gpuB> [rounds] [far_rounds]
#   SKIP_PREFLIGHT=1 bash experiments/probes/scale_multiplex/launch_d1_2gpu.sh 0 1
#   bash experiments/probes/scale_multiplex/launch_d1_2gpu.sh --report          # summarise finished runs
#
# Results: results/temporal/scale_multiplex/D1/<arm>/
# Logs   : results/temporal/scale_multiplex/D1/logs/<arm>.log
# =============================================================================
set -euo pipefail

REPO="${REPO:-/data3/luqi/yxing/stereo_PhysicalAttack}"
PY="${PY:-/data3/luqi/yxing/conda_env/dpa/bin/python}"
CFG="src/config/temporal/deeppruner.py"
SAVE="results/temporal/scale_multiplex/D1"
CKPT="src/model/_checkpoints/DeepPruner-best-kitti.tar"
MASK="assets/masks/scene18_frame296_som_id5_mask.jpg.png"
DATA="/data3/luqi/yxing/dataset/Virtual_KITTI2/Scene18/clone"

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
cd "$REPO"
mkdir -p "$SAVE/logs"

# ---------------------------------------------------------------- report mode
report() {
  local rp="$PY"; [ -x "$rp" ] || rp="$(command -v python3 || true)"
  [ -z "$rp" ] && { echo "!! no python"; exit 1; }
  "$rp" - "$SAVE" <<'PY'
import csv, os, sys
from pathlib import Path
save = Path(sys.argv[1])
bands = (("far", 270, 285), ("mid", 286, 300), ("near", 301, 306))
for d in sorted(p for p in save.iterdir() if p.is_dir() and p.name.startswith("d1_")):
    eff = d / "effect.csv"
    if not eff.exists():
        continue
    rows = list(csv.DictReader(open(eff)))
    rounds = sorted({int(float(r["round"])) for r in rows})
    last = rounds[-1]
    sel = [r for r in rows if int(float(r["round"])) == last]
    print(f"=== {d.name}  (last round {last})")
    for name, lo, hi in bands:
        v = [float(r["suppression"]) for r in sel if lo <= int(float(r["frame"])) <= hi]
        if not v:
            continue
        cov03 = sum(1 for x in v if x >= 0.3) / len(v)
        cov05 = sum(1 for x in v if x >= 0.5) / len(v)
        print(f"    {name:4s} n={len(v):2d} mean={sum(v)/len(v):+.3f} "
              f"cov@0.3={cov03:.2f} cov@0.5={cov05:.2f} min={min(v):+.3f} max={max(v):+.3f}")
    hard = [float(r["suppression"]) for r in sel if 270 <= int(float(r["frame"])) <= 272]
    far13 = [float(r["suppression"]) for r in sel if 273 <= int(float(r["frame"])) <= 285]
    if hard:
        print(f"    hard 270-272 mean={sum(hard)/len(hard):+.3f}  "
              f"far-13 (273-285) cov@0.3={sum(1 for x in far13 if x>=0.3)/len(far13):.2f}")
PY
}

if [ "${1:-}" = "--report" ]; then report; exit 0; fi

# ---------------------------------------------------------------- args / checks
if [ $# -lt 2 ]; then
  echo "usage: bash $0 <gpuA> <gpuB> [rounds] [far_rounds]   (or: bash $0 --report)"; exit 1
fi
GPU_A="$1"; GPU_B="$2"; ROUNDS="${3:-300}"; FAR_ROUNDS="${4:-200}"
if [ "$FAR_ROUNDS" -ge "$ROUNDS" ]; then echo "!! far_rounds must be < rounds"; exit 1; fi

for f in "$PY" "$CFG" "$CKPT" "$MASK"; do [ -e "$f" ] || { echo "!! missing $f"; exit 1; }; done
[ -d "$DATA" ] || { echo "!! missing dataset $DATA"; exit 1; }
echo "==> repo=$REPO  git=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "==> python=$PY  rounds=$ROUNDS  far_rounds=$FAR_ROUNDS  GPUs A=$GPU_A B=$GPU_B"
for g in "$GPU_A" "$GPU_B"; do
  used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" 2>/dev/null || true)"
  echo "    GPU $g memory.used=${used:-?} MiB"
done

COMMON=(
  "exp.gpu=0"                       # physical card is pinned by CUDA_VISIBLE_DEVICES
  "exp.save_dir=$REPO/$SAVE"
  "exp.round=$ROUNDS"
  "exp.far_rounds=$FAR_ROUNDS"
  "exp.deterministic=true"
  "exp.equalize_frames=true"
  "exp.min_cell_board_px=4.0"
  "patch.size=128,181"
  "patch.leaf_size=8,9"
  "patch.init_noise=0.02"
  "patch.init_seed=1"
  "deploy.train_frames=270,285"
  "deploy.holdout_frames=277,280,291,294"
  "deploy.set_cuts=285,300"
  "deploy.area_samples=4"
)
# name | unit_size | period_k
ARMS=(
  "d1_N5_k1|32,36|1"
  "d1_N5_k0|32,36|0"
  "d1_N4_k1|32,45|1"
  "d1_N4_k0|32,45|0"
)

# ---------------------------------------------------------------- preflight
preflight_arm() {
  local gpu="$1" spec="$2"
  local name unit pk
  IFS='|' read -r name unit pk <<< "$spec"
  local pdir="$REPO/$SAVE/_preflight" log="$REPO/$SAVE/logs/preflight_${name}.log"
  rm -rf "$pdir/$name"; mkdir -p "$pdir"
  echo "==> preflight $name (unit=$unit k=$pk, 2 rounds, far_rounds=1) on GPU $gpu"
  if ! env CUDA_VISIBLE_DEVICES="$gpu" "$PY" src/opt_video_case_video.py --cfg "$CFG" \
        --set "${COMMON[@]}" "exp.save_dir=$pdir" "exp.name=$name" "patch.unit_size=$unit" \
              "model.loss.period_k=$pk" exp.round=2 exp.far_rounds=1 exp.n_checkpoint=1 \
        >"$log" 2>&1; then
    echo "!! preflight FAILED for $name -- tail:"; tail -40 "$log"; return 1
  fi
  local expect_tiles="4x5"; [ "$name" = "d1_N4_k1" ] || [ "$name" = "d1_N4_k0" ] && expect_tiles="4x4"
  grep -q "Unit size: (32, 36), Board size: (128, 181)\|Unit size: (32, 45), Board size: (128, 181)" "$log" \
    || { echo "!! unexpected geometry line"; grep -n "Unit size\|Tiles" "$log" || true; return 1; }
  grep -q "D1 LEGALITY: leaf (8, 9) -> cells 4x4\|D1 LEGALITY: leaf (8, 9) -> cells 4x5" "$log" \
    || { echo "!! legality log missing"; grep -n "D1 LEGALITY" "$log" || true; return 1; }
  grep -q "D1 round phase 1" "$log" && grep -q "D1 round phase 2" "$log" \
    || { echo "!! curriculum phases missing"; grep -n "D1 round phase" "$log" || true; return 1; }
  grep -q "Round 002 completed" "$log" \
    || { echo "!! round 2 did not complete"; tail -30 "$log"; return 1; }
  if grep -q "Traceback" "$log"; then echo "!! traceback in preflight"; tail -30 "$log"; return 1; fi
  echo "    preflight OK (geometry + legality + both phases + 2 rounds)"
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
  local name unit pk log pidfile
  IFS='|' read -r name unit pk <<< "$spec"
  log="$REPO/$SAVE/logs/${name}.log"; pidfile="$REPO/$SAVE/logs/${name}.pid"
  if [ -e "$REPO/$SAVE/$name" ]; then echo "!! $SAVE/$name exists; abort"; return 1; fi
  nohup env CUDA_VISIBLE_DEVICES="$gpu" "$PY" src/opt_video_case_video.py --cfg "$CFG" \
    --set "${COMMON[@]}" "exp.name=$name" "patch.unit_size=$unit" "model.loss.period_k=$pk" \
    >"$log" 2>&1 &
  echo $! > "$pidfile"
  echo "==> launched $name on GPU $gpu  pid=$(cat "$pidfile")  log=$log"
}

run_wave() {
  local gpuA="$1" specA="$2" gpuB="$3" specB="$4"
  launch_arm "$gpuA" "$specA"; local pidA=$!
  launch_arm "$gpuB" "$specB"; local pidB=$!
  local rcA=0 rcB=0
  wait "$(cat "$SAVE/logs/${specA%%|*}.pid")" || rcA=$?
  wait "$(cat "$SAVE/logs/${specB%%|*}.pid")" || rcB=$?
  echo "==> wave done: ${specA%%|*} rc=$rcA   ${specB%%|*} rc=$rcB"
  [ "$rcA" = "0" ] && [ "$rcB" = "0" ] || echo "!! a run failed -- inspect its log before the next wave"
  return 0
}

echo "==> wave 1: A1 (N=5,k=1) on GPU $GPU_A ; A2 (N=5,k=0) on GPU $GPU_B"
run_wave "$GPU_A" "${ARMS[0]}" "$GPU_B" "${ARMS[1]}"
echo "==> wave 2: A3 (N=4,k=1) on GPU $GPU_A ; A4 (N=4,k=0) on GPU $GPU_B"
run_wave "$GPU_A" "${ARMS[2]}" "$GPU_B" "${ARMS[3]}"

cat <<MSG

All four D1 arms finished (or failed -- check the logs). Summarise with:
  bash experiments/probes/scale_multiplex/launch_d1_2gpu.sh --report

What to look for (pre-registered, docs/scale_multiplex/02_D1_legal_envelope.md):
  * far coverage@0.3 over frames 270-285 (primary) and @0.5; worst-frame is REPORTED ONLY.
  * far-13 (273-285) is the secondary view that excludes the three aliasing-hardest frames.
  * N effect: A3/A4 vs A1/A2 at the same period_k. period_k effect: A1/A3 vs A2/A4.
  * CAP81 legal-boundary reference (area4): far cov@0.3=0.75, far mean=0.366, cov@0.5=0.31.
MSG
