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

Cost, scaling Batch 1's 5.2 GPU-hours per 300-round run by trained frames (an **estimate**, not a
measurement): `ALL` ≈ 4.1 h, `FAR` ≈ 1.7 h each, `NEAR` ≈ 0.8 h at 300 rounds; about 10 GPU-hours
in total, about 4 h on three cards (one card `ALL`; one `FAR` seed 0 then 1; one `FAR` seed 2 then
`NEAR`).

## 3. Code (written Dec 5; all new options default to the historical behaviour)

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

*Transitioned*: the run's mean over its own trained frames is ≥ 0.25 at the final round.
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
2. Write the code of section 3. **Done**, uncommitted; run its two checks first.
3. Launch (below).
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

## Results

(not yet run)
