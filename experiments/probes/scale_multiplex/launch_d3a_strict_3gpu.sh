#!/usr/bin/env bash
# =============================================================================
# D3a -- strict-determinism, constant-lr objective comparison (3-GPU launcher)
#
# Pre-registered questions (docs/scale_multiplex/04_D3_trajectory_objective.md
# sections 8.4, 8.20-8.24, 8.25):
#   * Does a coverage-aware objective lift mid coverage without losing far?
#   * Does a distance-dependent target lift mid without losing far?
#   * Does frame equalisation help (ablation)?
#   * Does the strict control reproduce the archived strict seed-panel results?
#
# Fixed base: B1 / D1b all-frame (N=4, unit 32x45, leaf 8x9, period_k=1,
# area4, all-frame, 300 rounds, constant lr 0.1, init_noise 0.02).
# Development seeds: 2024 (primary) + 4 (replication), chosen from the
# pre-registered strict seed panels before seeing any D3 objective result.
#
# Arms (4 arms x 2 seeds = 8 runs after the control wave):
#   d3as_const_s2024 / d3as_const_s4
#   d3as_deficit_s2024 / d3as_deficit_s4
#   d3as_disttarget_s2024 / d3as_disttarget_s4
#   d3as_noeq_s2024 / d3as_noeq_s4
#
# Control gate (run first; the launcher stops before the arms if it fails):
#   d3as_const_s2024        == strict_famous_seed_screen/d3fame_s2024
#   d3as_const_s4           == strict_seed_screen/d3stscan_s4
#   repro/..._s2024_rep     == d3as_const_s2024
# All checkpoint _unit.npy files and effect.csv must be bitwise identical.
#
# Usage:
#   bash experiments/probes/scale_multiplex/launch_d3a_strict_3gpu.sh 0 1 6 all
#   bash experiments/probes/scale_multiplex/launch_d3a_strict_3gpu.sh 0 1 6 control
#   bash experiments/probes/scale_multiplex/launch_d3a_strict_3gpu.sh 0 1 6 verify
#   bash experiments/probes/scale_multiplex/launch_d3a_strict_3gpu.sh 0 1 6 arms
#   bash experiments/probes/scale_multiplex/launch_d3a_strict_3gpu.sh 0 1 6 preflight
#
# `all` = preflight -> control wave (3 GPUs) -> bitwise control gate ->
#         arm waves (6 runs on 3 GPUs, 2 waves).  Completed runs are skipped on
#         re-run; incomplete runs are moved to _incomplete/ before restarting.
# `arms` first re-checks the control gate; it will not start if the gate fails.
#
# Outputs: results/temporal/scale_multiplex/D3a_strict/<run>/
# Logs   : results/temporal/scale_multiplex/D3a_strict/logs/
# =============================================================================
set -euo pipefail

REPO="${REPO:-/data3/luqi/yxing/stereo_PhysicalAttack}"
PY="${PY:-/data3/luqi/yxing/conda_env/dpa/bin/python}"
SAVE="results/temporal/scale_multiplex/D3a_strict"
ROUNDS="${ROUNDS:-300}"
MIN_FREE_MIB="${MIN_FREE_MIB:-22000}"
MIN_DISK_MB="${MIN_DISK_MB:-6000}"
DATA="${DATA:-/data3/luqi/yxing/dataset/Virtual_KITTI2/Scene18/clone}"

ARCHIVE_S2024="${ARCHIVE_S2024:-$REPO/results/temporal/scale_multiplex/strict_famous_seed_screen/d3fame_s2024}"
ARCHIVE_S4="${ARCHIVE_S4:-$REPO/results/temporal/scale_multiplex/strict_seed_screen/d3stscan_s4}"

usage() {
  cat <<'MSG'
usage:
  bash experiments/probes/scale_multiplex/launch_d3a_strict_3gpu.sh <gpuA> <gpuB> <gpuC> [mode]

modes:
  all        preflight -> control wave -> control gate -> two arm waves (default)
  control    preflight -> control wave -> control gate
  verify     control gate only (no GPU jobs)
  arms       verify control gate, then two arm waves (6 runs, 3 GPUs)
  preflight  four 2-round preflight runs only

examples:
  bash experiments/probes/scale_multiplex/launch_d3a_strict_3gpu.sh 0 1 6 all
  bash experiments/probes/scale_multiplex/launch_d3a_strict_3gpu.sh 0 1 6 verify
MSG
}

log() { printf '%s\n' "==> $*"; }
die() { printf '!! %s\n' "$*" >&2; exit 1; }

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then usage; exit 0; fi
if [ $# -lt 3 ]; then usage >&2; exit 1; fi

GPU_A="$1"; GPU_B="$2"; GPU_C="$3"; MODE="${4:-all}"
case "$MODE" in
  all|control|arms|verify|preflight) ;;
  *) usage >&2; die "unknown mode: $MODE" ;;
esac

cd "$REPO"
mkdir -p "$SAVE/logs" "$SAVE/repro" "$SAVE/_preflight" "$SAVE/_incomplete"
SAVE_ABS="$(cd "$SAVE" && pwd -P)"
LOG_DIR="$SAVE_ABS/logs"
PRE_ABS="$SAVE_ABS/_preflight"
REPRO_ABS="$SAVE_ABS/repro"

CFG="$REPO/src/config/temporal/deeppruner.py"
ENTRY="$REPO/src/opt_video_case_d3.py"
CKPT="$REPO/src/model/_checkpoints/DeepPruner-best-kitti.tar"
MASK="$REPO/assets/masks/scene18_frame296_som_id5_mask.jpg.png"

# Plain env except the determinism knobs.  In particular:
#   DPA_STRICT_GRID_SAMPLE_CPU=1 : deterministic CPU grid_sample backward path
#   DPA_RENDER_EMPTY_CACHE=0     : match the archived strict seed-panel numeric path
#   no PYTORCH_CUDA_ALLOC_CONF   : keep the plain allocator setting
BASE_ENV=(
  env -u PYTORCH_CUDA_ALLOC_CONF
  CUBLAS_WORKSPACE_CONFIG=:4096:8
  PYTHONHASHSEED=0
  OMP_NUM_THREADS=1
  MKL_NUM_THREADS=1
  OPENBLAS_NUM_THREADS=1
  NUMEXPR_NUM_THREADS=1
  DPA_STRICT_GRID_SAMPLE_CPU=1
  DPA_RENDER_EMPTY_CACHE=0
  PYTHONPATH="$REPO/src"
  PYTHONUNBUFFERED=1
)

COMMON=(
  "exp.gpu=0"
  "exp.save_dir=$SAVE_ABS"
  "exp.round=$ROUNDS"
  "exp.deterministic=true"
  "exp.strict_deterministic=true"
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

ARM_NAMES=(d3as_const d3as_deficit d3as_disttarget d3as_noeq)
ARM_EXTRAS=(
  ""
  "exp.coverage_weight=1.0 exp.coverage_tau_far=0.30 exp.coverage_tau_mid=0.50 exp.coverage_tau_near=0.60 exp.coverage_lambda=2.0 exp.coverage_wmax=3.0"
  "exp.dist_target=1 exp.dist_target_c_far=0.60 exp.dist_target_c_mid=0.75 exp.dist_target_c_near=1.00"
  "exp.equalize_frames=false"
)

free_mib() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" 2>/dev/null | tr -d ' ' | head -1
}

check_setup() {
  local br gitrev f dfree
  br="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
  gitrev="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  log "repo=$REPO  branch=$br  git=$gitrev  rounds=$ROUNDS"
  [ "$br" = "main" ] || die "must be on main (strict D3 fork lives on main); switch to main and pull first"
  if ! git diff --quiet -- src/opt_video_case_d3.py src/config/temporal/deeppruner.py src/utils/deploy.py; then
    die "uncommitted edits in the D3/config/deploy source; commit or restore them before a strict run"
  fi
  for f in "$PY" "$CFG" "$ENTRY" "$CKPT" "$MASK" \
           "$REPO/src/model/DeepPruner/deeppruner/models/deeppruner.py" \
           "$ARCHIVE_S2024" "$ARCHIVE_S4"; do
    [ -e "$f" ] || die "missing required path: $f"
  done
  [ -d "$DATA" ] || die "missing dataset: $DATA"
  grep -q "strict_deterministic" "$CFG" || die "config has no strict_deterministic key; wrong branch/pull?"
  grep -q "DPA_STRICT_GRID_SAMPLE_CPU" "$ENTRY" || die "D3 fork has no CPU grid_sample strict path"
  grep -q "DPA_RENDER_EMPTY_CACHE" "$REPO/src/utils/deploy.py" || die "deploy has no DPA_RENDER_EMPTY_CACHE switch"
  grep -q "coverage_weight" "$ENTRY" || die "D3 fork has no coverage_weight option"
  grep -q "dist_target" "$ENTRY" || die "D3 fork has no dist_target option"
  dfree="$(df -Pm "$SAVE_ABS" 2>/dev/null | awk 'NR==2 {print $4}' || true)"
  case "$dfree" in ''|*[!0-9]*) die "cannot determine free disk for $SAVE_ABS" ;; esac
  [ "$dfree" -ge "$MIN_DISK_MB" ] || die "insufficient disk: ${dfree} MiB < ${MIN_DISK_MB} MiB (free space before running)"
  log "disk_free=${dfree} MiB"
}

check_gpus() {
  local g fr
  [ "$GPU_A" != "$GPU_B" ] && [ "$GPU_A" != "$GPU_C" ] && [ "$GPU_B" != "$GPU_C" ] \
    || die "the three GPU ids must be distinct (got $GPU_A $GPU_B $GPU_C)"
  for g in "$GPU_A" "$GPU_B" "$GPU_C"; do
    fr="$(free_mib "$g" || true)"
    case "$fr" in ''|*[!0-9]*) die "cannot read memory.free for GPU $g" ;; esac
    log "GPU $g memory.free=${fr} MiB"
    [ "$fr" -ge "$MIN_FREE_MIB" ] || die "GPU $g free=${fr} MiB < ${MIN_FREE_MIB} MiB; free it or pass another GPU trio"
  done
}

# ---------------------------------------------------------------- preflight
preflight_one() {
  local i="$1" base extra name logf
  base="${ARM_NAMES[$i]}"
  extra="${ARM_EXTRAS[$i]}"
  name="preflight_${base#d3as_}"
  logf="$LOG_DIR/${name}.log"
  rm -rf "$PRE_ABS/$name"; mkdir -p "$PRE_ABS/$name"
  log "preflight $base (2 rounds, seed2024, GPU $GPU_A)"
  # shellcheck disable=SC2086
  if ! "${BASE_ENV[@]}" CUDA_VISIBLE_DEVICES="$GPU_A" "$PY" "$ENTRY" --cfg "$CFG" \
        --set "${COMMON[@]}" $extra patch.init_seed=2024 \
              "exp.save_dir=$PRE_ABS" "exp.name=$name" exp.round=2 exp.n_checkpoint=1 \
        >"$logf" 2>&1; then
    echo "!! preflight FAILED for $base; tail of $logf:"; tail -50 "$logf"; return 1
  fi
  grep -q "STRICT deterministic mode: F.grid_sample on CPU" "$logf" \
    || { echo "!! strict grid-sample-CPU log missing for $base"; grep -n "STRICT" "$logf" | head || true; return 1; }
  grep -q "Unit size: (32, 45), Board size: (128, 181)" "$logf" \
    || { echo "!! unexpected geometry for $base"; grep -n "Unit size\|Tiles" "$logf" | head || true; return 1; }
  grep -q "D1 LEGALITY: leaf (8, 9) -> cells 4x5" "$logf" \
    || { echo "!! legality log missing for $base"; return 1; }
  grep -q "D3 LR SCHEDULE: const" "$logf" \
    || { echo "!! constant-lr log missing for $base"; return 1; }
  case "$base" in
    d3as_const)
      grep -q "Per-frame gradient EQUALIZATION enabled" "$logf" \
        || { echo "!! equalisation-on log missing for $base"; return 1; } ;;
    d3as_deficit)
      grep -q "D3 COVERAGE WEIGHTS" "$logf" \
        || { echo "!! coverage-weight log missing for $base"; return 1; } ;;
    d3as_disttarget)
      grep -q "D3 DIST TARGET" "$logf" \
        || { echo "!! distance-target log missing for $base"; return 1; } ;;
    d3as_noeq)
      grep -q "Per-frame gradient equalization disabled" "$logf" \
        || { echo "!! equalisation-off log missing for $base"; return 1; } ;;
  esac
  grep -q "Round 002 completed" "$logf" \
    || { echo "!! round 2 did not complete for $base"; tail -40 "$logf"; return 1; }
  if grep -q "Traceback" "$logf"; then echo "!! traceback in preflight $base"; tail -40 "$logf"; return 1; fi
  log "preflight OK: $base"
  rm -rf "$PRE_ABS/$name"
}

preflight_all() {
  local i
  for i in 0 1 2 3; do preflight_one "$i" || return 1; done
}

# ---------------------------------------------------------------- run one / waves
LAST_PID=""

run_spec() {
  local gpu="$1" spec="$2" save_root="$3"
  local name seed extra run_dir logf stamp
  IFS='|' read -r name seed extra <<< "$spec"
  run_dir="$save_root/$name"
  logf="$LOG_DIR/${name}.log"
  LAST_PID=""

  if [ -f "$run_dir/log.log" ] && grep -q "Round ${ROUNDS} completed" "$run_dir/log.log"; then
    log "$name already complete; skip"
    return 0
  fi
  if [ -e "$run_dir" ]; then
    stamp="$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$SAVE_ABS/_incomplete"
    mv "$run_dir" "$SAVE_ABS/_incomplete/${name}_${stamp}"
    log "moved incomplete $name -> _incomplete/${name}_${stamp}"
  fi

  # shellcheck disable=SC2086
  nohup "${BASE_ENV[@]}" CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$ENTRY" --cfg "$CFG" \
    --set "${COMMON[@]}" "patch.init_seed=$seed" "exp.save_dir=$save_root" "exp.name=$name" $extra \
    >"$logf" 2>&1 &
  LAST_PID=$!
  echo "$LAST_PID" > "$LOG_DIR/${name}.pid"
  log "launched $name  seed=$seed  GPU=$gpu  pid=$LAST_PID  log=$logf"
}

run_wave3() {
  local g0="$1" s0="$2" r0="$3" g1="$4" s1="$5" r1="$6" g2="$7" s2="$8" r2="$9"
  local pids=() p rc=0

  run_spec "$g0" "$s0" "$r0" || return 1
  [ -n "$LAST_PID" ] && pids+=("$LAST_PID")
  run_spec "$g1" "$s1" "$r1" || return 1
  [ -n "$LAST_PID" ] && pids+=("$LAST_PID")
  run_spec "$g2" "$s2" "$r2" || return 1
  [ -n "$LAST_PID" ] && pids+=("$LAST_PID")

  if [ "${#pids[@]}" -gt 0 ]; then
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
  fi
  if [ "$rc" -eq 0 ]; then
    log "wave complete (${#pids[@]} active jobs at launch)"
  else
    echo "!! a run in this wave failed (rc=$rc); inspect the per-run logs before continuing"
  fi
  return "$rc"
}

verify_control() {
  log "checking bitwise control gate"
  "$PY" "$REPO/experiments/probes/scale_multiplex/d3a_control_gate.py" \
    --save-dir "$SAVE_ABS" \
    --archive-2024 "$ARCHIVE_S2024" \
    --archive-s4 "$ARCHIVE_S4"
}

run_control_wave() {
  log "control wave: seed2024 + seed4 + seed2024 repeat on GPUs $GPU_A $GPU_B $GPU_C"
  run_wave3 \
    "$GPU_A" "d3as_const_s2024|2024|" "$SAVE_ABS" \
    "$GPU_B" "d3as_const_s4|4|" "$SAVE_ABS" \
    "$GPU_C" "d3as_const_s2024_rep|2024|" "$REPRO_ABS"
}

run_arm_waves() {
  log "arm wave 1: deficit seed2024, deficit seed4, disttarget seed2024"
  run_wave3 \
    "$GPU_A" "d3as_deficit_s2024|2024|${ARM_EXTRAS[1]}" "$SAVE_ABS" \
    "$GPU_B" "d3as_deficit_s4|4|${ARM_EXTRAS[1]}" "$SAVE_ABS" \
    "$GPU_C" "d3as_disttarget_s2024|2024|${ARM_EXTRAS[2]}" "$SAVE_ABS" || return 1

  log "arm wave 2: disttarget seed4, noeq seed2024, noeq seed4"
  run_wave3 \
    "$GPU_A" "d3as_disttarget_s4|4|${ARM_EXTRAS[2]}" "$SAVE_ABS" \
    "$GPU_B" "d3as_noeq_s2024|2024|${ARM_EXTRAS[3]}" "$SAVE_ABS" \
    "$GPU_C" "d3as_noeq_s4|4|${ARM_EXTRAS[3]}" "$SAVE_ABS" || return 1
}

# ---------------------------------------------------------------- main modes
if [ "$MODE" != "verify" ]; then
  check_setup
  check_gpus
else
  check_setup
fi

case "$MODE" in
  preflight)
    preflight_all
    log "all four preflights passed"
    ;;
  control)
    preflight_all
    run_control_wave || die "control wave had a failed run; inspect logs before continuing"
    verify_control
    ;;
  arms)
    verify_control
    run_arm_waves || die "an arm run failed; inspect logs and re-run the same command to resume"
    ;;
  all)
    preflight_all
    run_control_wave || die "control wave had a failed run; inspect logs before continuing"
    verify_control
    run_arm_waves || die "an arm run failed; inspect logs and re-run the same command to resume"
    ;;
  verify)
    verify_control
    ;;
esac

cat <<MSG

D3a strict finished (completed runs are skipped if this command is re-run).

Analyse the 8-arm screen (training-frame checkpoint rule is implemented there):
  "$PY" experiments/probes/scale_multiplex/d3_analyze.py \\
      --d3-dir results/temporal/scale_multiplex/D3a_strict \\
      --outdir results/temporal/scale_multiplex/D3_analysis

Control gate:
  bash experiments/probes/scale_multiplex/launch_d3a_strict_3gpu.sh $GPU_A $GPU_B $GPU_C verify

Do not start D3b/D2 until the D3a winner and its control gate are understood.
MSG
