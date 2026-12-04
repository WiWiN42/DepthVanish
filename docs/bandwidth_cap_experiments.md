# Bandwidth-Cap Experiments: Batch 0 and Batch 1

**What this document is for.** [`bandwidth_cap_design.md`](bandwidth_cap_design.md) argues that a
board should only be allowed to express detail the camera can resolve across the whole
deployment window. This note fixes the first two experiments that test it and, before anything
runs, the rules that will be used to read the result.

**Status.** Code is written and verified on synthetic input only; nothing here has run on the
GPU box. Decision rules below are fixed now and are not to be adjusted after seeing results.

**Vocabulary.** An *experiment group* is one set of `--set` overrides, run for several seeds.
A *batch* is a set of groups started together. "Transitioned" means a run's mean suppression
over the 37 deployed frames reached **0.25** at the last round; the baseline is bimodal
(`baseline_regression/`), so each seed either reaches that level or stays near the floor.

All paths are for the GPU box; run from the repository root and invoke scripts by path
(`CLAUDE.md`, "Running").

---

## Step 0 — environment fingerprint (before any GPU run)

Exactly the commands of [`baseline_regression/03_experiment_plan.md`](baseline_regression/03_experiment_plan.md)
Step 0. The baseline's behaviour changed between Sep 1 and Oct 8 and nothing recorded the
environment, so every new result should be traceable to one.

## Batch 0 — reference boards, no training (~10 minutes, one GPU)

Measures three existing boards under the imaging conditions of
[`experiments/probes/robustness_probe.SETUP.md`](../experiments/probes/robustness_probe.SETUP.md).
Their numbers are what Batch 1 is judged against, so they must come from the same invocation
settings as Batch 1 (same seeds, same conditions).

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack
R=results/temporal/multiscale
python -u experiments/probes/robustness_probe.py \
    --cfg src/config/temporal/deeppruner.py --set exp.gpu=0 \
    --name batch0_reference \
    --board MULTI_L4=$R/deeppruner_MULTI_L4_seed0/round200 \
    --board C_learned_seed0=$R/deeppruner_C_learned_seed0/round200 \
    --board A_single_seed1=$R/deeppruner_A_single_seed1/round200
```

Read `check.txt` first; if `MULTI_L4` does not PASS, stop and fix the probe, do not read the table.

## Batch 1 — does capping the finest detail help? (9 runs, ~5 hours with one GPU each)

Everything except the cap is held at the historical setting: target is disparity 0, no random
perturbation, per-frame gradient equalization on, geometry seeded identically in every run.

| group | extra override | finest detail | resolvable (≥ 1 image pixel) out to |
|---|---|---|---|
| `FULL` | none | 7.7 mm | 5.6 m |
| `CAP16x18` | `patch.leaf_size=16,18` | 15.5 mm | 11.2 m |
| `CAP8x9` | `patch.leaf_size=8,9` | 31.0 mm | 22.5 m |

Three seeds each (`patch.init_seed` 0, 1, 2), 300 rounds (200 is too short: `C_learned_seed0` was
still rising at round 200; round 200 stays readable from the checkpoints). `FULL` doubles as the
check that `opt_video_case_eot.py` with every new option off behaves like the multiscale script
with `n_levels=0`; its round-1 loss and `|sum of unit directions|` should agree with
`A_single_seed*` to about 1 % (`baseline_regression/01_evidence.md` §2.4).

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack
export CUBLAS_WORKSPACE_CONFIG=:4096:8            # must be set before CUDA starts (see the script)
SAVE=/data3/luqi/yxing/stereo_PhysicalAttack/results/temporal/bandwidth
launch () {   # name  gpu  seed  extra --set overrides...
  local name=$1 gpu=$2 seed=$3; shift 3
  nohup python src/opt_video_case_eot.py --cfg src/config/temporal/deeppruner.py \
    --set exp.gpu=$gpu exp.save_dir=$SAVE exp.name=deeppruner_${name}_seed${seed} \
          exp.round=300 exp.deterministic=true patch.init_noise=0.02 patch.init_seed=$seed "$@" \
    > run_${name}_seed${seed}.log 2>&1 &
}
# The box has 8 GPUs (indices 0-7), so eight of the nine runs start together and the ninth waits
# for a card. GPU indices are illustrative: use free ones and record them in the results table.
launch FULL     0 0;  launch FULL     1 1;  launch FULL     2 2
launch CAP16x18 3 0 patch.leaf_size=16,18;  launch CAP16x18 4 1 patch.leaf_size=16,18
launch CAP16x18 5 2 patch.leaf_size=16,18
launch CAP8x9   6 0 patch.leaf_size=8,9;    launch CAP8x9   7 1 patch.leaf_size=8,9
# ninth run (CAP8x9 seed 2): start it on any card that frees up, e.g. GPU 0 once FULL seed 0 ends
#   launch CAP8x9 0 2 patch.leaf_size=8,9
```

The groups do not depend on each other. If other jobs hold some cards, start `FULL` and
`CAP16x18` first and `CAP8x9` afterwards. Batch 0 uses one card for about ten minutes, so start
Batch 1 after it has finished, or leave that card out.

### With only three free GPUs: three queues, one round per seed

Nine runs on three cards take three rounds of about 4.7 hours. Each queue below runs one card
through three runs one after another, arranged so that **every round holds one seed of every
group** (round 1 = seed 0 of `FULL`, `CAP16x18`, `CAP8x9`; round 2 = seed 1; round 3 = seed 2).
That gives a first reading of all three groups after the first round, and rotates the groups
across the cards so no group is tied to one card. The decision rules are unchanged: they still
need all three seeds, so a first-round reading is a look, not a verdict.

```bash
cat > run_batch1_queue.sh <<'EOF'
#!/bin/bash
# usage: bash run_batch1_queue.sh GPU NAME:SEED [NAME:SEED ...]   (runs them one after another)
PY=/data3/luqi/yxing/conda_env/dpa/bin/python
cd /data3/luqi/yxing/stereo_PhysicalAttack || exit 1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
SAVE=/data3/luqi/yxing/stereo_PhysicalAttack/results/temporal/bandwidth
gpu=$1; shift
for item in "$@"; do
  name=${item%%:*}; seed=${item##*:}
  case $name in
    FULL)     extra="" ;;
    CAP16x18) extra="patch.leaf_size=16,18" ;;
    CAP8x9)   extra="patch.leaf_size=8,9" ;;
    *) echo "unknown group $name"; exit 1 ;;
  esac
  $PY src/opt_video_case_eot.py --cfg src/config/temporal/deeppruner.py \
    --set exp.gpu=$gpu exp.save_dir=$SAVE exp.name=deeppruner_${name}_seed${seed} \
          exp.round=300 exp.deterministic=true patch.init_noise=0.02 patch.init_seed=$seed $extra \
    > run_${name}_seed${seed}.log 2>&1
done
EOF
nohup bash run_batch1_queue.sh 0 FULL:0     CAP16x18:1 CAP8x9:2   > queue_gpu0.log 2>&1 &
nohup bash run_batch1_queue.sh 5 CAP16x18:0 CAP8x9:1   FULL:2     > queue_gpu5.log 2>&1 &
nohup bash run_batch1_queue.sh 6 CAP8x9:0   FULL:1     CAP16x18:2 > queue_gpu6.log 2>&1 &
```

A queue carries on to its next run if one run crashes, so check each `run_*.log` for a
`Traceback` rather than only the queue logs.

Afterwards, score the round-300 boards under the same imaging conditions as Batch 0:

```bash
B=results/temporal/bandwidth
python -u experiments/probes/robustness_probe.py \
    --cfg src/config/temporal/deeppruner.py --set exp.gpu=0 --name batch1 \
    $(for g in FULL CAP16x18 CAP8x9; do for s in 0 1 2; do \
        echo --board ${g}_seed${s}=$B/deeppruner_${g}_seed${s}/round300; done; done)
```

### What is read, per run

From `metrics.csv` / `effect.csv` at round 300 (clean, digital): mean suppression, coverage
(fraction of the 37 frames with suppression ≥ 0.3), standard deviation across frames, mean
difference between neighbouring frames. From `robustness_probe` (`summary.csv`): the same four
numbers under `psf1+shift0.5`, and the retention (that condition's mean ÷ the clean mean).
`shift_over_u` in `effect.csv` is read as a diagnostic, not a criterion. (Noted Dec 4: it equals
`1.91 × suppression` exactly, so it adds nothing to the suppression column; the "0.7–1.4 tile
widths" in the Results below is that restated.)

### Decision rules (fixed before running)

Let a run be *transitioned* if its clean mean at round 300 is ≥ 0.25. Let the reference be the
`MULTI_L4` row of Batch 0 under `psf1+shift0.5`: its coverage and its retention.

| observation | reading |
|---|---|
| `FULL` transitions in **0 of 3** seeds | the box is still in the low population; **Batch 1 is inconclusive**, neither for nor against the cap. Run `baseline_regression` Arm A before reading anything else |
| a cap group has ≥ 2 of 3 seeds that transitioned **and** whose `psf1+shift0.5` coverage ≥ the reference's **and** whose retention ≥ 0.8 | **the cap works at that level** |
| `FULL` transitions in ≥ 1 seed, and a cap group transitions in **0 of 3** | **the cap at that level does not carry the effect**; this geometry needs detail finer than the camera resolves there |
| a cap group transitions but its `psf1+shift0.5` coverage is below the reference's | the effect exists but does not survive the camera; the cap alone is not enough |
| anything else | report the three criteria per group and do not claim a result |

The retention threshold 0.8 is set against the reference board's measured 0.64 (mean 0.291 vs
0.456 at blur σ = 1 on the 37 frames, without shift). The coverage threshold 0.3 and the
transition level 0.25 are intuition, not measurements. Per the repository's sampling rule
(`reproducibility_calibration.md` §4) three seeds make a graded comparison between groups
usable only when the gap is large; small differences are to be reported as unresolved.

### Cost and outputs

About 4.7 GPU-hours per run (extrapolated from 3 h 10 min for 200 rounds in the earlier
sweeps), 9 runs. Outputs: `results/temporal/bandwidth/deeppruner_<group>_seed<N>/` (standard run
folder plus `metrics.csv` and `roundNNN/_unit.npy`) and
`results/temporal/robustness_probe/{batch0_reference,batch1}/`.

---

## Not in this batch

The period-locked target (`model.loss.period_k`) and the random imaging perturbation
(`deploy.eot_*`) are implemented but deliberately not used here: Batch 1 isolates the cap, so a
result cannot be attributed to anything else. They belong to Batch 2, whose design depends on
what Batch 1 shows.

---

## Results

### Batch 0 (Dec 3)

All three reference boards pass the `effect.csv` check; numbers are in
[`experiments/probes/robustness_probe.SETUP.md`](../experiments/probes/robustness_probe.SETUP.md).
The reference used by the Batch 1 rules, `MULTI_L4` under blur σ = 1 plus shift: coverage 0.46,
retention 0.63.

### Batch 1, training part (finished Dec 4; 9 runs, 300 rounds, no errors, ~5.2 h per run)

The scoring under imaging conditions (`robustness_probe`, `--name batch1`) has **not** been run
yet, so the pre-registered rules cannot be applied; only the clean (digital) half is below.

| run | first round with mean ≥ 0.25 | mean @200 | mean @300 | coverage @300 | std | adjacent diff | min |
|---|---|---|---|---|---|---|---|
| `FULL_seed0` | — | 0.067 | 0.094 | 0.16 | 0.154 | 0.086 | −0.01 |
| `FULL_seed1` | 240 | 0.057 | **0.441** | 0.86 | 0.127 | 0.078 | +0.19 |
| `FULL_seed2` | — | 0.074 | 0.078 | 0.11 | 0.165 | 0.028 | −0.01 |
| `CAP16x18_seed0` | 220 | 0.181 | **0.472** | 0.81 | 0.175 | 0.083 | +0.05 |
| `CAP16x18_seed1` | 80 | 0.485 | **0.497** | 0.89 | 0.170 | 0.055 | +0.09 |
| `CAP16x18_seed2` | — | 0.054 | 0.057 | 0.11 | 0.160 | 0.051 | −0.20 |
| `CAP8x9_seed0` | — | 0.076 | 0.073 | 0.11 | 0.206 | 0.042 | −0.24 |
| `CAP8x9_seed1` | 220 | 0.124 | **0.448** | 0.81 | 0.174 | 0.079 | +0.01 |
| `CAP8x9_seed2` | — | 0.076 | 0.072 | 0.14 | 0.207 | 0.066 | −0.25 |

- **Runs that transitioned (mean ≥ 0.25 at round 300):** `FULL` 1 of 3, `CAP16x18` 2 of 3,
  `CAP8x9` 1 of 3. By the rules, `FULL` is not "0 of 3" (Batch 1 is not inconclusive) and no cap
  group is "0 of 3". Only `CAP16x18` has ≥ 2 transitioned seeds; whether it passes the coverage and
  retention conditions needs the imaging-condition scoring.
- **Onset is late and the 200-round budget hides it.** Three of the four transitions happen at
  rounds 220–240; at round 200 only one of nine runs is above 0.25, and `FULL` reads
  0.067 / 0.057 / 0.074, the pattern of the Oct–Nov runs in `baseline_regression/`. Three of the four
  transitioned runs were still rising at round 300 (+0.07, +0.10, +0.12 over rounds 250–300), so
  300 rounds is also not convergence.
- **Two kinds of end state.** Transitioned runs have effect in every distance band at round 300
  (near 0.64–0.75, mid 0.43–0.57, far 0.36–0.39) and a mean prediction shift of 0.7–1.4 tile widths.
  Runs that did not transition have effect only near (0.31–0.49), none in mid and far, and a
  higher board contrast (std 0.34–0.37 against 0.26–0.30).
- **The coarse layout carries the effect.** All five boards that work (these four plus
  `MULTI_L4`) share one layout: dark upper part, a grey horizontal band in the lower part, a bright
  vertical strip near an edge. `CAP8x9_seed1`, with 72 free parameters, has it and reaches 0.448,
  the same level as `FULL_seed1` (0.441), which carries extra fine speckle. The boards that did not
  transition have a diagonal bright stripe instead. Share of the unit's energy above half the
  sampling limit: `FULL_seed1` 0.29, `MULTI_L4` 0.24, `CAP16x18` 0.13–0.14, `CAP8x9_seed1` 0.08.
- **Frames that stay weak are the same ones across boards:** the farthest frames (270–274,
  12.5–14.5 m) and frame 278 (10.8 m) in all five working boards, `MULTI_L4` included. The cap
  boards also dip at frames 298–299 (about 5 m), which `FULL_seed1` does not.
- Caveats: n = 3 per group, so differences in transition rate between groups (1/3, 2/3, 1/3) are
  not resolved; 300 rounds truncates both late transitions and the level reached.

### Batch 1, scoring under imaging conditions (Dec 4; `results/temporal/robustness_probe/batch1/`)

All nine boards pass the `effect.csv` check (clean mean within 0.006 of the run's own, per-frame
correlation ≥ 0.984, read from the exact `_unit.npy`). Blur σ is in image pixels; every
perturbed condition adds the ±0.5 px shift and averages 4 draws. Only the four boards that
transitioned are shown (the other five sit at 0.06–0.09 clean and their retention is not
meaningful). Reference for the rules, `MULTI_L4` at σ = 1: coverage 0.46, retention 0.63.

| board | clean mean / coverage | σ=0.5 retention | σ=1 mean / coverage / retention | σ=1.5 retention | σ=2 retention |
|---|---|---|---|---|---|
| `FULL_seed1` | 0.443 / 0.86 | 0.88 | 0.277 / 0.44 / 0.62 | 0.46 | 0.30 |
| `CAP16x18_seed0` | 0.466 / 0.84 | 0.93 | 0.323 / 0.62 / 0.69 | 0.51 | 0.37 |
| `CAP16x18_seed1` | 0.501 / 0.89 | 0.95 | 0.373 / 0.74 / 0.75 | 0.59 | 0.44 |
| `CAP8x9_seed1` | 0.451 / 0.86 | 0.94 | 0.350 / 0.68 / 0.78 | 0.57 | 0.39 |

**Reading by the rules fixed above.** `CAP16x18` has two transitioned seeds and both clear the
coverage condition (0.62, 0.74 ≥ 0.46), but neither clears retention ≥ 0.8 (0.69, 0.75).
`CAP8x9` has one transitioned seed (0.78), so it fails the "≥ 2 of 3" condition as well. No
group meets the "cap works" row. The "does not carry the effect" row (a cap group with 0 of 3
transitions) and the "coverage below the reference" row are not triggered either, so the outcome
is the last row: **no claim**. The direction matches what was expected before the run (capped
boards keep more under blur than `FULL_seed1`), the size does not reach the preset bar.

Other readings, none of them tested by a rule:
- At σ = 1 the capped boards cover 0.62–0.74 of the frames against 0.44 for `FULL_seed1` and
  0.46 for `MULTI_L4`. Retention gaps (0.69–0.78 against 0.62) are about as large as the spread
  among the capped boards, with one transitioned `FULL` board; not resolved.
- Linear interpolation between σ = 0.5 and 1 puts the blur at which retention falls to 0.8 at
  about 0.65 for `FULL_seed1`, 0.77 and 0.88 for the two `CAP16x18` boards and 0.94 for
  `CAP8x9_seed1`.
- **The loss at σ = 1 is concentrated in the farthest frames, and the cap does not change that.**
  Retention at σ = 1 by distance (7 frames beyond 11.2 m, 19 between 5.6 and 11.2 m, 11 closer):
  beyond 11.2 m it is 0.07 (`FULL_seed1`), 0.11, 0.12 (`CAP16x18`) and 0.09 (`CAP8x9_seed1`),
  although `CAP8x9` cells stay above one image pixel out to 22 m. Between 5.6 and 11.2 m it is
  0.64 for `FULL` against 0.71–0.81 for the capped boards; closer than 5.6 m, 0.80 against
  0.82–0.95. So a feature being resolvable (`r ≥ 1`) is not enough to survive a blur of a pixel
  or so; the cap rule `texel ≥ Z_max / f` is a necessary condition, not a sufficient one.
- **Exploratory, chosen after seeing the data and therefore not a test:** restricting the window
  to the 30 frames closer than 11.2 m, at σ = 1 coverage / retention are 0.75 / 0.76, 0.91 / 0.82
  and 0.83 / 0.86 for the three capped boards, against 0.53 / 0.71 for `FULL_seed1` and
  0.57 / 0.71 for `MULTI_L4`.
- Under blur the spread across frames grows (std 0.13–0.17 clean, 0.18–0.22 at σ = 1) while the
  difference between neighbouring frames stays about the same, i.e. the uneven part is the far
  end falling away rather than frames flickering.
