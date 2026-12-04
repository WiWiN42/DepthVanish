# Group 1: Evaluation Protocol

**Why this group comes first.** Every comparison in groups 3 and 4 is read through the numbers
defined here, and three things about them are currently unsettled: coverage is measured on the
same frames the board was optimized on; "far" has no definition, though the project now cares
about it most; and the end state is taken at a fixed last round although onset is late and
irregular. None of these needs a new idea, but changing them after seeing results would
contaminate the results.

## What is established now

- Coverage = fraction of window frames with suppression ≥ 0.3; the three criteria are coverage
  (first), stability (frame std, adjacent-frame difference) and mean. Defined in
  `experiments/probes/robustness_probe.SETUP.md` §3.
- All of it is measured on the 37 training frames. The only evidence about anything not trained on
  is that a random ±0.5 px shift costs at most 9 % (Batch 0/1). That is insensitivity to
  sub-pixel phase, **not** evidence of working at distances the board was not optimized at.
- Neighbouring frames are about 0.3 m apart, a few percent in `u_px`; a board fitted to every
  frame separately and one that generalizes are indistinguishable by this measurement.
- `metrics.csv` is written every checkpoint (30 per 300-round run), so the whole trajectory of
  coverage exists for the nine Batch 1 runs.

> **Decided (Dec 5):** far = `u_px` < 24 (frames 270–285, 16 frames); mid 24–46 (286–300, 15);
> near ≥ 46 (301–306, 6); both far definitions below are still reported. Hold-out: the blocks
> **277–280** (far) and **291–294** (mid), the same in every run (two blocks, not three as drafted
> in E2: the near set has only 6 frames). Initial, empirical values, to be revised only by an
> explicit decision. They are used first in [`05_batch2_transfer_matrix.md`](05_batch2_transfer_matrix.md).

## E1. Define "far" (a decision, no run)

The primary metric is coverage over the far part of the window. Candidates:

| definition | frames | note |
|---|---|---|
| farther than 11.2 m | 7 | physical; coverage moves in steps of 0.14, so one frame changes the verdict a lot |
| `u_px` < 24 | 16 | steps of 0.06; tied to the observed fall-off region (the 13.5–16 and 16–19 bins of the far-range note §2.1 are weak) |

Trade-off: 7 frames cannot separate methods under the sampling rule; 16 can, at the price of
including frames that are already reasonably covered. The `u_px < 24` cut was suggested by looking
at the Batch 1 curves, so it is *not* a clean pre-registration against those data. It can only be
pre-registered against **new** runs, and it should be fixed in writing before the first of them.
Both versions are reported, the chosen one is primary. Also reported: the **per-frame** minimum
and the number of frames below 0.3, because coverage alone hides how far a failing frame is below.

## E2. Hold-out frames (the one family of runs in this group)

**Question.** Does the coverage a board reaches survive on frames it was not optimized on?

**Design.** Hold out blocks of consecutive frames rather than every other frame: because
neighbours are nearly identical, interleaving tests almost nothing, whereas a block of four spans
roughly a 10–15 % change in `u_px`. Three blocks of four (one each in the far, middle and near
thirds of the window), 12 held out and 25 trained on; exact indices fixed in the script
docstring before the first run. Held-out frames are rendered and scored each checkpoint exactly
like training frames but contribute no gradient.

**Needs.** New default-off keys in `opt_video_case_eot.py` (the frames that take part in the loss
versus the frames that are scored); `effect.csv` and `metrics.csv` gain a `split` column; the
robustness probe scores both subsets.

**Run.** The `FULL`/`CAP16x18` configuration, three seeds (a board that never transitions says
nothing about generalization, so seeds are needed to get at least one that does), 500 rounds.
Reported: coverage on trained frames and on held-out frames, for the same board.

**Draft decision rule** (to be fixed before running): generalization is *adequate* if held-out
coverage is within 0.15 of trained coverage on the transitioned runs; *inadequate* if the gap is
larger. Either way every later experiment reports both numbers.

**Caveats.** The held-out far block removes training signal at the far end (fewer far frames), so
this experiment is not a clean statement about the final method; it is a statement about the
measurement. A different clip or scene would be a stronger test and is out of scope here.

## E3. Checkpoint selection (offline, no cost)

**Question.** Is "the board at the last round" a good reading of what a run reached?

**Method.** From `metrics.csv` of the nine Batch 1 runs: per run, the last-round coverage versus
the best coverage over rounds, the round at which the best was reached, and how much coverage moves
over the last 50 rounds.

**Why it matters.** Three of the four transitions occurred at rounds 220–240 and three were
still rising at round 300, so the answer decides whether end-of-run numbers should be replaced by
a selection rule, and what budget is needed.

**Caveat.** Selecting a round by coverage on the training frames is optimistic; the honest
version of a selection rule needs the held-out frames of E2. E3 only describes the trajectories.

## E4. Report format for every later experiment

Per run: onset round (first round with mean ≥ 0.25), coverage overall / far (E1) / held-out
(E2), mean, frame std, adjacent-frame difference, minimum frame, and for groups of seeds the
transition rate (not only the mean over seeds, which averages a bimodal outcome). Graded claims need
n ≥ 3 and are reported as unresolved when the gap is inside the seed spread.

**The scope the board achieves.** Since the window is a scope to be stated, every result also
gives the distance range over which the board works: the farthest distance such that all frames
closer than it have suppression ≥ 0.3, and the farthest distance at which a frame still passes, with
the coverage-versus-`u_px` curve (as in the far-range note §2.1) as the full picture. **Limit of
this clip:** the window ends at 14.5 m (frame 270), so a board that works at every frame cannot be
shown to work farther on this data; widening the scope beyond it needs another clip or scene, or
the rescaling diagnostic D3 of group 2. That limit should be stated whenever a "wider window" is
claimed.

## Order within this group

E1 is a one-line decision and is needed by everything. E3 is free and can be done any time. E2
costs three long runs and should be started early because later experiments should reuse its
holdout machinery rather than add it afterwards.
