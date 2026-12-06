# Batch 2: Cross-Distance Transfer (the first goal-centred experiment)

**What this document is for.** It fixes, before anything runs, the first set of training runs of
the far-range work, the code they need, how they are read, and the rules for reading them. The
ordering of the whole directory follows the goal ([`README.md`](README.md)): first *does a board
exist that covers the far frames*, then *what does sharing with the near frames cost*, then *how to
shrink that cost*. This batch answers the first two together.

**Status.** Plan. Code not yet written; nothing has run. The decision rules below are fixed now and
are not to be adjusted after seeing results; the numeric values marked *initial* are empirical
starting values to be revised only by a later, explicit decision.

## 0. The premise on physical survival

The patch must keep working in the physical world. No physical criterion is defined yet; the working
empirical belief, from the experiments so far, is that **clear, low-frequency-dominated textures**
survive better than fine, fragile ones (the capped boards lost less under blur than the uncapped
board; the far end dies at half a pixel of blur). This batch therefore:

- uses only the coarse **8×9 grid** (72 parameters, 31 mm cells), the lowest-frequency
  parameterization already known to reach the digital level of the 1152-parameter board;
- records two **proxies** for every board, computed from the saved unit and reported with every
  result. They are not a physical validation:
  - *high-frequency share*: fraction of the power (mean removed) of the 32×36 unit lying at
    radial frequency above half of the unit's Nyquist frequency;
  - *tone share*: fraction of unit values with |value| > 0.25 (how close to the extremes, i.e.
    how clear and high-contrast the board is), together with the unit's standard deviation;
- applies a **gate**: a board counts towards the goal only if its high-frequency share is at most
  **0.15** (*initial*). Calibration, with the definition implemented in `src/utils/proxies.py`
  and computed on the round-300 boards of Batch 1: `FULL_seed1` 0.32, `CAP16x18_seed0` 0.20,
  `CAP16x18_seed1` 0.17, `CAP8x9_seed1` 0.08, `CAP8x9_seed0` 0.09 (tone share 0.65–0.85, std
  0.26–0.37). So the gate passes the 8×9 grids and rejects the finer ones, which is its intent;
- finishes, for boards that pass, with a blur readout (`robustness_probe`: σ = 0.5 and 1 plus
  shift), reported by distance set. Blur *training* stays shelved.

## 1. Frame sets (from `effect.csv` of the Batch 1 runs; same geometry in every run)

`u_px` of a frame is the apparent width of one tile. Sets are cut by `u_px`:

| set | rule | frames | count |
|---|---|---|---|
| far | `u_px` < 24 | 270–285 (13.9–23.5) | 16 |
| mid | 24 ≤ `u_px` < 46 | 286–300 (24.3–44.1) | 15 |
| near | `u_px` ≥ 46 | 301–306 (46.6–65.4) | 6 |

(The far/mid/near cut was chosen after looking at the Batch 1 curves, so it is pre-registered
only against runs that have not been made yet, which this batch is.)

**Held-out frames**, identical in every run so that the measurement is comparable: one block of
four consecutive frames in the far set (**277–280**, `u_px` 18.0–20.1) and one in the mid set
(**291–294**, `u_px` 29.2–32.9). They are rendered and scored like the others but contribute no
gradient. Blocks, not alternate frames, because neighbouring frames are almost identical.

## 2. Runs

Everything is as in Batch 1 except the items listed: DeepPruner, scene 18 / frame 296 / id 5,
script `opt_video_case_eot.py`, `patch.leaf_size=8,9`, `exp.deterministic=true`,
`patch.init_noise=0.02`, `equalize_frames=True`, **300 rounds** (the Batch 1 budget, so the four
Batch 1 boards that transitioned are like-for-like anchors; the price is that onset is late, see
the bias note below).

| group | frames that give gradient | count | runs |
|---|---|---|---|
| `FAR` | far set minus held-out | 12 | seeds 0, 1, 2 |
| `ALL` | all 37 minus the held-out 8 | 29 | seed 0 |
| `NEAR` | near set | 6 | seed 0 |

**Why `FAR` has three seeds and the others one.** The seeds here are insurance, not a variance
estimate. The baseline transition is all-or-nothing (4 of 9 runs transitioned in Batch 1), so one
`FAR` run that does not transition cannot be told from a method that does not work; the question
"does a board that covers the far frames exist" is binary and one transitioned run answers it
(repository sampling rule). With a transition rate of about 0.44, the chance that at least one of
1, 2, 3 seeds transitions is 0.44, 0.69, 0.82. `FAR` is the cheap group, so it takes the seeds.
`ALL` is the expensive one and takes one; more seeds are added only where a decision needs them
(section 5). Graded comparisons from one `ALL` run are therefore only readable for large gaps,
and are marked provisional.

**Bias to keep in view.** `FAR` has fewer frames to satisfy and may transition earlier than `ALL`
within the same 300 rounds, so a gap between them can reflect onset time and not what the board can
reach. Onset rounds are reported, and an `ALL` run that has not transitioned is not used as the
comparison (the four Batch 1 boards, trained on all 37 frames at the same budget, serve then).

Every run scores all 37 frames at each checkpoint (every 10 rounds), forward only for frames that
give no gradient. Frames are labelled in the outputs as `train`, `held_out` (the 8 above) or
`untrained` (in the window but not in this run's set and not held out, e.g. the mid frames of
`FAR`).

`ALL` here is the comparison for everything in the batch. `CAP8x9` of Batch 1 is *not*: it had 300
rounds, 37 training frames and no held-out frames.

Cost, scaling Batch 1's 5.2 GPU-hours per 300-round run by trained frames (an **estimate**, and a wrong one, see the corrected cost under Results): `ALL` ≈ 4.1 h, `FAR` ≈ 1.7 h each, `NEAR` ≈ 0.8 h at 300 rounds; about 10 GPU-hours
in total, about 4 h on three cards (one card `ALL`; one `FAR` seed 0 then 1; one `FAR` seed 2 then
`NEAR`).

## 3. Code (written Dec 4; all new options default to the historical behaviour)

In `src/opt_video_case_eot.py`, `src/config/temporal/deeppruner.py`, and the new
`src/utils/proxies.py`. The frame sets are given as **frame numbers** in the config (inclusive
ranges), not re-derived from `u_px` at start-up: the `u_px` in `effect.csv` comes from the fitted
disparity inside the patch and a start-up derivation from surface depth differs from it by 1–2 %,
which is enough to move the frames next to the cut points (285/286, 300/301).

| key | meaning | default (= off) |
|---|---|---|
| `deploy.train_frames` | `(first, last)`: only window frames in this range give gradient | `(0, 0)` = all |
| `deploy.holdout_frames` | `(a0, a1, b0, b1)`: two blocks scored but never given gradient | `(0,0,0,0)` = none |
| `deploy.set_cuts` | `(far_last, mid_last)`: reporting sets far / mid / near | `(0, 0)` = no sets |

Behaviour: a frame that gives no gradient is rendered and scored (forward only) at checkpoint
rounds and skipped otherwise; the gradient loop, the equalization and `d1/epe` see only the frames
that give gradient. `effect.csv` gains a numeric `split` column (0 trained, 1 held out, 2 in the
window but untrained; numeric because `utils.plotting` reads the file with `genfromtxt`);
`metrics.csv` gains `train_mean, far_cov, mid_cov, near_cov, held_cov` (`nan` when empty);
`proxies.csv` holds the proxies per checkpoint. The start-up log lists the resulting frame sets.
The key values of this batch: `holdout_frames=277,280,291,294`, `set_cuts=285,300`,
`train_frames=270,285` (`FAR`) or `301,306` (`NEAR`), none for `ALL`. The log must then show
give-gradient frames `270-276,281-290,295-306` (29) for `ALL`, `270-276,281-285` (12) for `FAR`,
`301-306` (6) for `NEAR`, and held out `277-280,291-294` (8) in all three. The set logic was
checked offline on exactly these values; the full script has not run on this machine.

**Checks before launch** (GPU box, one card, a few minutes; output to a scratch folder):

1. *Defaults reproduce the earlier script.* `patch.leaf_size=8,9 patch.init_seed=1 exp.round=1
   exp.n_checkpoint=1` with none of the new keys. Reference from the `CAP8x9_seed1` log: round-1
   `|sum of unit directions|=7.23`, `Mean Loss: 2801.827` (37 frames). They should agree (the
   script is deterministic).
2. *The new path runs.* The same with `deploy.train_frames=270,285
   deploy.holdout_frames=277,280,291,294 deploy.set_cuts=285,300`: the start-up log lists FAR 12 /
   held out 8; `effect.csv` has 37 rows for round 1 with `split` 0 for 270–276 and 281–285, 1 for the
   held-out frames, 2 for the others; `metrics.csv` and `proxies.csv` have a row.

An analysis script `experiments/probes/transfer_matrix.py` (with a Chinese SETUP, per the probe
convention) reads the run folders and writes the matrix, the proxies and a side-by-side board
panel; written while the runs are going.

## 4. What is read

Per run, at the final round (and the best checkpoint, reported separately): coverage and mean for
{far, mid, near} × {train, held_out, untrained}, the minimum frame, the onset round (first
checkpoint at which the mean over the run's own trained frames reaches 0.25), and the proxies.
Across the batch: the 3×3 matrix (trained on {FAR, NEAR, ALL} × evaluated on {far, mid, near}),
averaged only over runs that transitioned and reported with the number of seeds that did.

Anchors from the four Batch 1 boards that transitioned (round 300, all 37 trained):

| | far coverage | mid | near |
|---|---|---|---|
| range over the four | 0.69–0.75 (4–5 of 16 fail) | 0.87–1.00 | 1.00 |
| mean suppression | 0.34–0.37 | 0.43–0.56 | 0.64–0.75 |

## 5. Decision rules (fixed before running)

*Transitioned*: the run's mean over its own trained frames is ≥ 0.25 at the final round. **Not
applied to `NEAR`**: the pre-launch check showed that near frames are already effective at
initialization (round 1, before any optimization: mean 0.45, 5 of the 6 near frames ≥ 0.3), so
`NEAR` is a control read only for what its board does on the mid and far frames.
A group with no transitioned run is uninformative (the baseline is all-or-nothing) and is
extended with more seeds before it is read. **Existence** (question A) is shown by any run, of any
group, that meets the far target below; reliability (≥ 2 of 3) is a later, graded question.

*Far target met* by a run: **all 16 far frames ≥ 0.3** (held-out ones included) and gate passed. A run still rising at round 300 is read at its level and labelled truncated.

| observation | reading | next |
|---|---|---|
| `FAR` has ≥ 1 transitioned seed, but in none does far coverage exceed the joint reference's (`ALL` if it transitioned, otherwise the Batch 1 range 0.69–0.75) by 0.1 | concentrating all effort on the far frames does not help; no frame reweighting can | triggered diagnostics: D2 (scene limit), far-only with a finer grid (capacity), O3 (gradient quality) |
| `FAR` far coverage exceeds the joint reference's by ≥ 0.2 in at least one transitioned seed (provisional with one `ALL` run), and its mid and near coverage stay within 0.15 of it | allocation is the lever and a single coarse scale suffices | O1 (deficit weighting, upper bound now known), O2 |
| same, but mid or near coverage falls by more than 0.15 | far and near want different structure; sharing has a real cost | T4 (structure with fixed roles), with D1 to decide the roles |
| `NEAR` board's far coverage ≥ `ALL`'s | contradicts the working picture | stop and revisit the hypotheses |
| far target met by any run | existence shown | goes to the cost question: how close `ALL` can get; add `ALL` seeds then |
| anything else | report the matrix; no claim | |

The held-out frames are read separately: if held-out coverage lies more than 0.15 below the trained
frames' within the same set, the result is described as *not shown to generalize* whatever the
trained-frame numbers say.

## 6. Launch and order of steps

1. Commit the docs. **Done** (`7f1c8fa`).
2. Write the code of section 3. **Done** (`b2d7982`); both checks passed.
3. Launch (below). **Done**, finished Dec 5.
4. While it runs: write the analysis script (`experiments/probes/transfer_matrix.py`).
5. Read by section 5; fill in *Results* below.
6. Blur readout (section 0) for the boards that pass.

### Launch commands (GPU box; assumes cards 0, 5, 6 are the free ones)

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack
git pull
cat > run_batch2_queue.sh <<'EOF'
#!/bin/bash
# usage: bash run_batch2_queue.sh GPU NAME:SEED [NAME:SEED ...]   (one after another)
PY=/data3/luqi/yxing/conda_env/dpa/bin/python
cd /data3/luqi/yxing/stereo_PhysicalAttack || exit 1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
SAVE=/data3/luqi/yxing/stereo_PhysicalAttack/results/temporal/transfer
gpu=$1; shift
for item in "$@"; do
  name=${item%%:*}; seed=${item##*:}
  case $name in
    ALL)  extra="" ;;
    FAR)  extra="deploy.train_frames=270,285" ;;
    NEAR) extra="deploy.train_frames=301,306" ;;
    *) echo "unknown group $name"; exit 1 ;;
  esac
  $PY src/opt_video_case_eot.py --cfg src/config/temporal/deeppruner.py \
    --set exp.gpu=$gpu exp.save_dir=$SAVE exp.name=deeppruner_${name}_seed${seed} \
          exp.round=300 exp.deterministic=true patch.init_noise=0.02 patch.init_seed=$seed \
          patch.leaf_size=8,9 deploy.holdout_frames=277,280,291,294 deploy.set_cuts=285,300 $extra \
    > run_${name}_seed${seed}.log 2>&1
done
EOF
nohup bash run_batch2_queue.sh 0 ALL:0          > queue2_gpu0.log 2>&1 &
nohup bash run_batch2_queue.sh 5 FAR:0 FAR:1    > queue2_gpu5.log 2>&1 &
nohup bash run_batch2_queue.sh 6 FAR:2 NEAR:0   > queue2_gpu6.log 2>&1 &
```

A queue carries on if one run crashes, so check each `run_*.log` for a `Traceback`. Round time in
Batch 1 was about 56 s for 37 frames, so expect roughly 3.7 h for `ALL`, 1.5 h for each `FAR`, 0.7 h
for `NEAR` (estimates).

## Pre-launch checks (run Dec 4 on GPU 0; `results/temporal/transfer_check/`)

- **Check 1 (defaults, same seed as `CAP8x9_seed1`):** round-1 loss 2797.28 against 2801.83
  (0.16 %), `|sum of unit directions|` 7.26 against 7.23 (0.4 %); geometry (patch corners) identical
  to 8 digits. Not bit-identical, inside the 1 % tolerance this repository has used for the same
  comparison (`baseline_regression/01_evidence.md` §2.4). The likely cause, seen in check 2, is that
  the victim's prediction on single frames is not stable to float noise: for one frame (295) the
  same board gave a mean predicted disparity of 61.95 in one run and 66.00 in the other (4 px,
  0.06 in suppression); the other 36 frames agree to a median of 0.0007. That is a measurement
  property to keep in view: a frame close to the 0.3 threshold can flip between runs on a board that
  has not changed.
- **Check 2 (`FAR` with hold-out):** start-up log lists 12 gradient frames (270–276, 281–285),
  8 held out (277–280, 291–294) and the three reporting sets as designed; `effect.csv` has 37 rows
  with `split` correct (12 / 8 / 17), `grad_norms.csv` only the 12 gradient frames, `metrics.csv`
  and `proxies.csv` write. No `Traceback`.
- Round time is not yet known: round 1 was a checkpoint round (images saved, victim run on all 37
  frames) and took about 115 s in both checks, so it says nothing about ordinary rounds.

## Results

> **Follow-up (Dec 6):** how these results were read afterwards, the retraction of the physical gate,
> and the plan that followed are in [`06_reframing_and_progress.md`](06_reframing_and_progress.md) and
> [`07_far_range_plan.md`](07_far_range_plan.md).

### Training results (finished Dec 5; 5 runs, 300 rounds, no errors; `results/temporal/transfer/`)

All numbers are read from `effect.csv` / `metrics.csv` / `proxies.csv` at round 300; "last 5" is the
mean over the last five checkpoints (rounds 260–300). Coverage = frames with suppression ≥ 0.3.

| run | onset (train mean ≥ 0.25) | train mean @300 | far cov (of 16) | mid cov (of 15) | near cov (of 6) | held out (of 8) | hf share / tone / std |
|---|---|---|---|---|---|---|---|
| `FAR_seed0` | 110 | 0.36 | 11 (0.69) | 9 (0.60) | 6 | 4 | 0.099 / 0.56 / 0.22 |
| `FAR_seed1` | 70 | 0.35 | 12 (0.75) | 12 (0.80) | 6 | 6 | 0.097 / 0.65 / 0.19 |
| `FAR_seed2` | 80 | 0.35 | 12 (0.75) | 8 (0.53) | 5 | 5 | 0.104 / 0.54 / 0.24 |
| `ALL_seed0` | 200 | 0.41 | 10 (0.62) | 13 (0.87) | 6 | 7 | 0.109 / 0.71 / 0.25 |
| `NEAR_seed0` | (not applied) | 0.59 | 0 | 0 | 5 | 0 | 0.124 / 0.64 / 0.35 |
| Batch 1 working boards (anchors, 37 trained) | 80–240 | | 11–12 (0.69–0.75) | 13–15 (0.87–1.00) | 6 | | |

Transfer matrix (coverage at round 300, trained on rows, scored on columns; `FAR` is three seeds):

| trained on | far | mid | near |
|---|---|---|---|
| `FAR` (12 frames) | 0.69 / 0.75 / 0.75 | 0.60 / 0.80 / 0.53 | 1.00 / 1.00 / 0.83 |
| `ALL` (29 frames) | 0.62 | 0.87 | 1.00 |
| `NEAR` (6 frames) | 0.00 | 0.00 | 0.83 |

Far frames that stay below 0.3 (round 300; T = trained, H = held out):

| frame | `u_px` | FAR0 | FAR1 | FAR2 | ALL | note |
|---|---|---|---|---|---|---|
| 270 | 13.9 | 0.27 T | 0.20 T | 0.24 T | 0.02 T | |
| 271 | 14.4 | 0.28 T | 0.24 T | 0.28 T | 0.12 T | |
| 272 | 14.9 | 0.17 T | 0.23 T | 0.26 T | 0.20 T | |
| 274 | 16.2 | 0.27 T | 0.32 T | 0.34 T | 0.26 T | |
| 278 | 18.7 | 0.26 H | 0.29 H | 0.20 H | 0.29 H | neighbours 277, 279 are 0.33–0.44 in every run |
| 298–299 | 40–42 | 0.11–0.17 | 0.03–0.10 | 0.00 | 0.27–0.28 | untrained in `FAR` |

**Reading by the rules of section 5.** No row fires, so the outcome is the last row (*report the
matrix; no claim*):
- *Far target met* (all 16 far frames ≥ 0.3): **no run, at no checkpoint**. The best any run reached is
  13 of 16 (`FAR_seed0` round 240, `FAR_seed2` round 120); at round 300, 10–12. Existence is not shown.
- Row 1 ("no gain over the joint reference") needs *no* FAR seed to exceed `ALL`'s far coverage by
  0.1; two do (0.75 against 0.62, two frames). Row 2 needs a gain of ≥ 0.2; none reaches it (largest 0.13
  at round 300, 0.19 at the best checkpoint). The gains lie between the two thresholds.
- `NEAR`'s far coverage is 0 (not ≥ `ALL`'s), so row 4 does not fire.
- The held-out rule: `ALL` held-out coverage 0.88 against 0.76 on trained frames, `FAR` held-out far
  block 3 of 4 in every seed; no gap larger than 0.15, so the result is not marked "not shown to
  generalize".

**What the data show, beyond the rules (each with its basis and its limit).**
1. **Concentrating all effort on the far frames does not rescue them.** Frames 270–272, trained by
   `FAR` and by nothing else, stay at 0.17–0.28. The mean of the five farthest frames rises from 0.14
   (`ALL`) to 0.25–0.28 (`FAR`), still under 0.3. So a bounded reweighting such as O1 has at most this
   much room: the farthest frames sit at the limit this board and this victim allow at `u_px` ≈ 14–16
   (the Batch 1 curves put the fall-off at the same place).
2. **Part of the far-end shortfall is frame-specific, not scale.** Frame 278 is held out in every run
   here and was weak in every Batch 1 board that did train on it, at 0.20–0.29, while its neighbours
   277 and 279 reach 0.33–0.44 at nearly the same `u_px`. Frames 298–299 dip in the `FAR` boards, sit
   at 0.27–0.28 in `ALL`, and were also noted as a dip in the Batch 1 capped boards. A dip that does not follow `u_px` is the
   pattern D2 (group 2) was written to look for.
3. **Transfer is one-directional.** A board trained on the far frames only works on the mid and near
   frames as well (mid 0.53–0.80, near 0.83–1.00); a board trained on the near frames only does nothing
   beyond them (suppression about 0 on all 31 other frames; far 0 of 16, mid 0 of 15). The working layout is therefore carried by the far frames,
   which supports the single-scale reading of T1: design for the far end, the near end follows. The
   mid frames are where the sharing costs something: `FAR` mid coverage is 0.53–0.80 against 0.87 for
   `ALL`, and it varies a lot between seeds.
4. **Far-only training reaches the working state early and every time.** All three `FAR` seeds
   transitioned, at rounds 70–110, and then plateau from about round 130. `ALL` transitioned at 200 and
   the Batch 1 runs at 70–240 in 4 of 9. Three of three against a base rate near 0.44 is suggestive
   (chance about 0.09 if the rate were the same), not established: fewer frames per round and the
   different budget are confounded, and the sampling rule asks for more seeds before calling a rate.
5. **The working layout is shared.** Visually all five boards that work (`FAR` ×3, `ALL`, and the Batch 1
   boards) have a dark upper part, a lighter lower band and a vertical strip (at different columns), the
   `NEAR` board a different arrangement. Pixel correlation between boards is low (0.06–0.70) because
   the strips sit in different places.
6. **Measurement noise limits what a one- or two-frame gap means.** Within one run the far coverage moves
   between checkpoints by up to 0.19 (`FAR_seed0` 0.62–0.81 over the last ten checkpoints), because
   frames 270–274 and 278 hover around 0.3. The pre-launch check had already shown a single frame jumping
   by 4 px between identical boards. A difference of one or two far frames between runs is not evidence.
7. **Physical-survival proxies.** All five boards pass the gate (hf share ≤ 0.15; 0.097–0.124). The
   `FAR` boards are lower in contrast and tone share than `ALL` and the Batch 1 boards (std 0.19–0.24 and
   tone 0.54–0.65 against 0.25 / 0.71 and 0.26–0.30 / 0.65–0.72), i.e. less "clear". Whether that
   matters for the real camera is not measured; the blur readout of section 0 is the first check.
   **Correction after looking at the rendered frames (Dec 5, the author's visual check):** the gate
   is not an adequate test of physical clarity. In the rendered frames (`round300/image/270_left.jpg`
   etc.) the boards that pass it are mostly near-black with thin light lines, 1–3 image pixels wide at
   the far end (one optimized cell of the 8×9 grid is about 1.6 px wide at `u_px` 14), repeated by the
   tiling into a grid; neighbouring grey levels differ little. That is not a texture a real camera
   would resolve clearly, whatever the high-frequency share says. The hf-share / tone-share proxies
   measure the unit's spectrum and histogram, not the size of its structures in the image or the
   contrast between them; they are to be replaced by quantities defined in the image plane at the far
   end (minimum structure width in pixels, contrast between distinct tones).

**Cost, corrected.** The estimate of section 2 (time proportional to the trained frames) was wrong.
A round took about 42 s (`NEAR`, 6 frames), 45 s (`FAR`, 12) and 51 s (`ALL`, 29): roughly 40 s of fixed
cost plus 0.4 s per trained frame, so the runs took 4.2–4.7 h each and the batch about 22 GPU-hours
(about 8.5 h of wall time on three cards), not 10 and 4. The fixed part is consistent with
`render_patch_stereo` rendering every frame of the clip every round, whatever the frame set;
restricting it to the frames needed that round is the obvious saving, and not yet done.

**Caveats.** One scene, one trajectory, one victim; one `ALL` and one `NEAR` run, so every
`FAR`-versus-`ALL` difference is provisional; 300 rounds (the `FAR` runs plateau, `ALL` was flat over its
last 20 rounds); the far/mid/near cut was chosen after Batch 1; nothing here is a printed patch.
