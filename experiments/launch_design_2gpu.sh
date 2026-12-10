#!/usr/bin/env bash
# =============================================================================
# Pre-E4 design run: does the E1-E3 geometry law hold under optimization?
#
# Two arms, one per GPU. Both share unit / leaf / recipe; ONLY the number of
# tiling periods (and therefore the physical print width) differs, so the pair
# isolates the "repeat count / footprint" term at fixed w/B:
#
#   arm A   N=3   unit 32x66   board 128x198   print 1.53 m   w/B = 0.956
#   arm B   N=5   unit 32x66   board 128x330   print 2.55 m   w/B = 0.956
#
# Recipe (the far-only cell that transitioned 3/3 in Batch 2): frames 270-285
# give gradient, 277-280 and 291-294 are held out, leaf 8x11 (= 6x4 board-px
# cells, 2.3x1.5 image px at 14.5 m), 300 rounds, frame-equalized gradients,
# init_noise 0.02 / seed 1, deterministic.
#
# Expected from E2.1 (s ~ 0.6-0.8 * w/B): far suppression ~0.55-0.80 in both
# arms if the law holds; A vs B then separates "w/B dominates" (A ~ B) from
# "repeat count dominates" (B > A).
#
# Usage:
#   bash experiments/launch_design_2gpu.sh <gpuA> <gpuB> [rounds]
#   SKIP_PREFLIGHT=1 bash experiments/launch_design_2gpu.sh 0 1 300
#   bash experiments/launch_design_2gpu.sh --report    # read finished runs
#
# Outputs : results/temporal/design/<name>/  (effect.csv, metrics.csv,
#           roundNNN/{image,depth,mask}, effect_evolution.gif, effect_curve.png)
# Logs    : results/temporal/design/logs/<name>.log
# =============================================================================
set -euo pipefail

REPO="${REPO:-/data3/luqi/yxing/stereo_PhysicalAttack}"
PY="${PY:-/data3/luqi/yxing/conda_env/dpa/bin/python}"
CFG="src/config/temporal/deeppruner.py"
SAVE="results/temporal/design"
CKPT="src/model/_checkpoints/DeepPruner-best-kitti.tar"
MASK="assets/masks/scene18_frame296_som_id5_mask.jpg.png"
DATA="/data3/luqi/yxing/dataset/Virtual_KITTI2/Scene18/clone"

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

cd "$REPO"
mkdir -p "$SAVE/logs"

# ---------------------------------------------------------------- report mode
report() {
  local rp="$PY"
  [ -x "$rp" ] || rp="$(command -v python3 || true)"
  [ -z "$rp" ] && { echo "!! no python interpreter found"; exit 1; }
  for d in "$SAVE"/deeppruner_*/; do
    [ -f "$d/effect.csv" ] || continue
    echo "=== $d"
    "$rp" - "$d/effect.csv" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
if not rows:
    print("  (empty)"); raise SystemExit
rounds = sorted({int(float(r["round"])) for r in rows})
last = rounds[-1]
sel = [r for r in rows if int(float(r["round"])) == last]
def band(lo, hi):
    v = [float(r["suppression"]) for r in sel if lo <= int(float(r["frame"])) <= hi]
    if not v: return "n=0"
    return (f"n={len(v):2d} mean={sum(v)/len(v):+.3f} "
            f"cover(>=0.3)={sum(1 for s in v if s >= 0.3)/len(v):.2f} "
            f"cover(>=0.5)={sum(1 for s in v if s >= 0.5)/len(v):.2f} "
            f"min={min(v):+.3f} max={max(v):+.3f}")
print(f"  round {last}:")
for lo, hi, name in ((270, 285, "far "), (286, 300, "mid "), (301, 306, "near")):
    print(f"    {name} {band(lo, hi)}")
# best checkpoint by mean over far frames (useful when onset is late)
best = None
for rnd in rounds:
    r = [x for x in rows if int(float(x["round"])) == rnd
         and 270 <= int(float(x["frame"])) <= 285]
    if not r: continue
    m = sum(float(x["suppression"]) for x in r) / len(r)
    if best is None or m > best[0]: best = (m, rnd)
if best:
    print(f"  best far mean {best[0]:+.3f} at round {best[1]}")
PY
  done
}

if [ "${1:-}" = "--report" ]; then report; exit 0; fi

# ---------------------------------------------------------------- args / checks
if [ $# -lt 2 ]; then
  echo "usage: bash $0 <gpuA> <gpuB> [rounds]   (or: bash $0 --report)"; exit 1
fi
GPU_A="$1"; GPU_B="$2"; ROUNDS="${3:-300}"

for f in "$PY" "$CFG" "$CKPT" "$MASK"; do
  [ -e "$f" ] || { echo "!! missing $f"; exit 1; }
done
[ -d "$DATA" ] || { echo "!! missing dataset $DATA"; exit 1; }
echo "==> repo    : $REPO"
echo "==> git     : $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "==> python  : $PY"
echo "==> rounds  : $ROUNDS"
echo "==> GPUs    : A=$GPU_A  B=$GPU_B"
for g in "$GPU_A" "$GPU_B"; do
  used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" 2>/dev/null || true)"
  echo "    GPU $g memory.used = ${used:-?} MiB (a few hundred MiB is a leftover context, that is fine)"
done

COMMON=(
  "exp.gpu=0"                       # CUDA_VISIBLE_DEVICES pins the physical card (see 2026-12-10 GPU fix)
  "exp.save_dir=$REPO/$SAVE"
  "exp.round=$ROUNDS"
  "exp.deterministic=true"
  "patch.unit_size=32,66"           # N = 3 or 5, w/B = 0.956 in both arms
  "patch.leaf_size=8,11"            # 6x4 board-px cells
  "patch.init_noise=0.02"
  "patch.init_seed=1"
  "deploy.train_frames=270,285"
  "deploy.holdout_frames=277,280,291,294"
  "deploy.set_cuts=285,300"
)

# arm A: N=3, board 128x198 (print 1.53 m);  arm B: N=5, board 128x330 (print 2.55 m)
ARM_A=( "deeppruner_N3_wB0956_leaf8x11_far" 128 198 3 )
ARM_B=( "deeppruner_N5_wB0956_leaf8x11_far" 128 330 5 )

# ---------------------------------------------------------------- preflight
preflight_arm() {
  local gpu="$1" name="$2" bh="$3" bw="$4" ntiles="$5"
  local pdir="$REPO/$SAVE/_preflight"
  local log="$REPO/$SAVE/logs/preflight_${name}.log"
  rm -rf "$pdir/$name"
  mkdir -p "$pdir"
  echo "==> preflight $name on GPU $gpu (1 round; catches --set parsing, leaf divisibility, geometry)"
  if ! env CUDA_VISIBLE_DEVICES="$gpu" "$PY" src/opt_video_case_eot.py --cfg "$CFG" \
        --set "${COMMON[@]}" "exp.save_dir=$pdir" "exp.name=$name" \
              "patch.size=${bh},${bw}" exp.round=1 exp.n_checkpoint=1 \
        >"$log" 2>&1; then
    echo "!! preflight FAILED for $name -- last lines of $log:"; tail -30 "$log"; return 1
  fi
  grep -q "Unit size: (32, 66), Board size: (${bh}, ${bw})" "$log" \
    || { echo "!! unexpected geometry line in $log"; grep -n "Unit size\|Tiles" "$log" || true; return 1; }
  grep -q "Tiles: 4x${ntiles}" "$log" \
    || { echo "!! unexpected tile count in $log"; grep -n "Unit size\|Tiles" "$log" || true; return 1; }
  grep -q "Mean Loss" "$log" \
    || { echo "!! no round-1 loss in $log"; tail -20 "$log"; return 1; }
  echo "    preflight OK (geometry + one full round)"
  rm -rf "$pdir/$name"
}

if [ "${SKIP_PREFLIGHT:-0}" = "1" ]; then
  echo "==> SKIP_PREFLIGHT=1, skipping the 1-round smoke test"
else
  preflight_arm "$GPU_A" "${ARM_A[@]}"
  preflight_arm "$GPU_B" "${ARM_B[@]}"
fi

# ---------------------------------------------------------------- launch
launch_arm() {
  local gpu="$1" name="$2" bh="$3" bw="$4"
  local log="$REPO/$SAVE/logs/${name}.log" pidfile="$REPO/$SAVE/logs/${name}.pid"
  if [ -e "$REPO/$SAVE/$name" ]; then
    echo "!! $SAVE/$name already exists -- pick a fresh exp.name or remove it first"; return 1
  fi
  nohup env CUDA_VISIBLE_DEVICES="$gpu" "$PY" src/opt_video_case_eot.py --cfg "$CFG" \
    --set "${COMMON[@]}" "exp.name=$name" "patch.size=${bh},${bw}" \
    >"$log" 2>&1 &
  echo $! > "$pidfile"
  echo "==> launched $name on GPU $gpu  pid=$(cat "$pidfile")  log=$log"
}

launch_arm "$GPU_A" "${ARM_A[0]}" "${ARM_A[1]}" "${ARM_A[2]}"
launch_arm "$GPU_B" "${ARM_B[0]}" "${ARM_B[1]}" "${ARM_B[2]}"

cat <<MSG

Both arms are running in parallel (~3.5-4 h each). Monitor with:
  tail -f $SAVE/logs/${ARM_A[0]}.log
  tail -f $SAVE/logs/${ARM_B[0]}.log

When they finish (last log line contains "==> wrote" / final round), summarise with:
  bash experiments/launch_design_2gpu.sh --report

What to look for in the report:
  * far  (frames 270-285): arm A expected ~0.55-0.80 if s ~ k*w/B holds with 3 repeats;
    arm B should be >= A if the repeat count is the binding term (it has the same w/B
    but 5 repeats and a 1.67x larger footprint).
  * if both land below ~0.45, the "3-5 repeats" regime is not enough at this footprint
    and the next lever is print size (E4), not w/B.
Visualisations: $SAVE/<name>/effect_evolution.gif and roundNNN/image/*.jpg
MSG
