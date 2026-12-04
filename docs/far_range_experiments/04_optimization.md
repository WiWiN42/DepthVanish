# Group 4: Optimization (Question 2)

**Question.** How should the optimization change so that it reliably finds a working texture and
spends its effort where coverage is lost?

The items below are ordered by how directly they follow from the findings so far. Several can be
studied offline first (O3 gradient quality, O4 dynamics) before any new training run.

## What the existing data already say

- The same settings give the working state in 4 of 9 runs, late (rounds 220–240), and three of the
  four were still rising at round 300 (`bandwidth_cap_experiments.md`, Results). The non-working runs end in a
  different state (a diagonal stripe, effect only near).
- Per-frame gradients are nearly orthogonal (mean pairwise cosine 0.008). Frames do not conflict
  but do not help one another either; the shared board's capacity is effectively partitioned among
  them, which is why *allocation across frames* is the real lever and gradient-conflict methods
  (projecting out opposing components) have nothing to remove.
- Frame equalization gives every frame the same step length (`frame_equalization.md`). Its text
  already reserves a `frame_weight` factor, left at 1.0, for deliberate prioritization.

## O1. Deficit-aware weighting together with a reachable target

**The mismatch.** Coverage asks whether each frame is above 0.3. The loss pushes every frame's
predicted disparity toward 0 (suppression 1) with the same step length, whether the frame is far
above or far below the threshold.

**The earlier attempt.** `opt_video_case.py` imported `lagging_frame_penalty`
(`utils/loss.py`): an extra squared penalty on frames whose mean prediction is above an EMA of the
mean over frames, i.e. frames *less effective than average*; the EMA moves with the run. Its
results are not recorded in `docs/`; the recollection is that it did not help, and that the
current handling of frames across the clip was the best of those compared. Possible reasons are
**guesses, to be checked against the old runs before designing**: the bar is relative (it keeps
moving as the board improves, so it keeps pressing frames that already work); the penalty is
a loss term added to a sum, not a weight on the per-frame direction, so it competes with
equalization; frames that never improve keep being penalized. Further candidates: any weight
built from loss or gradient *magnitude* favours the near frames (gradient norms span 59–254×
across the window), the opposite of the aim; unbounded weights oscillate; an EMA lags a board that
changes quickly; and whether the weight acts before or after the per-frame normalization decides
whether it does anything at all (after equalization every frame has a unit direction, so only a
weight applied to that direction changes the allocation). I have not re-read the code or the
old results for this.

**Proposed difference.** A per-frame weight `w_i` in the existing `frame_weight` slot of the
equalization step (so scale correction and prioritization stay separate), computed from the
suppression the forward pass has already measured, against the **fixed** coverage threshold with a
margin:

```
margin_i = suppression_i − (0.3 + m)          w_i = clip(−margin_i / s, w_min, w_max)
```

(`m`, `s`, `w_min`, `w_max` are the design parameters). Frames well above the bar fall to `w_min`,
failing frames rise toward `w_max`. Two required safeguards:

- **Bounded weights**, so nothing diverges; a floor above zero so that frames already working are
  not abandoned and do not drift back (near-orthogonality says they will, since nothing else holds them).
- **A rule for frames that never reach the bar.** With a fixed threshold and bounded weights, the
  hopeless frames hold `w_max` forever and take the allocation from the rest. A cap on how long a
  frame may stay at `w_max`, or a weight that falls again far below the bar, are the two candidates.

**The target.** The target is disparity 0, far past what coverage needs. A ratio target
`(1 − τ)·gt` with τ somewhat above 0.3 is reachable and removes the incentive to over-push. The
implemented `model.loss.period_k` is this with `τ = k/1.91` (see the README: no periodicity is
involved); `utils/loss.py` also has `disparity_ratio_loss`. Weighting and target are two factors
and are crossed, not combined.

**Design.** {uniform weights, deficit weights} × {target 0, ratio target}, three seeds each, 500
rounds, hold-out frames included: 12 runs, about 104 GPU-hours (about 35 hours on three cards).
A cheaper first step is the two cells that differ from the baseline in one factor only.
Reported per `01_evaluation_protocol.md` E4, with **transition rate and onset round** as
outcomes alongside coverage, because weighting may change whether and when the working state is
reached and not only its level.

**Reading (draft, to be fixed before running).** An improvement is claimed only if far coverage rises
by a margin larger than the seed spread, *and* the near/mid coverage does not drop below the
baseline by more than 0.1; otherwise unresolved.

## O2. A more reliable route to the working state

The working layout is shared across parameterizations (grids of 72 to 1152 parameters), and
reaching it is chance and late. Three candidates, in increasing order of how much they lean on
having seen a working board:

1. **Coarse-to-fine schedule.** Optimize only a coarse grid first (8×9), then refine to
   16×18 and 32×36 by upsampling, releasing detail only after the coarse structure is set. No learned
   per-pixel weights, so it is not the mixture. Needs a mid-run change of `leaf_size` (new
   code in the eot script, default off). Its premise is T1 showing that coarse structure can carry
   the far frames; run it after, or together with, T1.
2. **Restarts with early selection.** Several short runs and continue the one that is ahead on
   coverage by a fixed round. Treats the chance of transition as a quantity to exploit. Needs a
   criterion for "ahead" that is visible before onset (the early metrics of runs that later
   transitioned are available in the Batch 1 logs, so this can be examined offline first).
3. **Initialization from a known layout.** Not a method by itself since it borrows a result; useful
   only as a test of whether *starting* there is sufficient (reachability), and to be labelled as such.

**Reading (draft).** The transition rate over ≥ 6 seeds (binary question, but the baseline rate
is 4 of 9, so a few seeds do not separate rates), and the onset round.

## O3. Gradient quality at the far end (area-integrated rendering)

**Claim to test.** At long range an image pixel covers several board pixels but the renderer
samples one point, so the gradient reaching the board from a far frame is sparse and aliased.

**Measure first, no training.** For a fixed board and each frame, the gradient of the loss with
respect to the board under point sampling, and under a reference that averages over a fine
supersampling of each pixel. Report the cosine between them and how much the point-sample gradient
changes when the sub-pixel phase moves, against `u_px`. If the cosine falls at small `u_px`, the
claim holds and a better renderer is a real lever; if it stays high, it is not.

**Training version (only if the measurement says so).** `prefilter` in `render_patch_stereo`
exists and is a cheap first version (low-pass keyed to the minification factor; no optimization
script passes it); a proper version would supersample or use mip levels. Purpose is gradient quality, not
robustness, so it is a different thing from the shelved blur training. The comparison is the
renderer used in training only; evaluation stays on the existing point-sampling renderer
(or both are reported, since the renderer is also part of the "physical" model).

## O4. Optimizer dynamics and plateaus

**Offline first, from the Batch 1 runs.** `_unit.npy` is saved at every checkpoint and
`metrics.csv` gives coverage over rounds. For transitioned and non-transitioned runs: how the
fraction of pixels pinned at ±0.5 evolves, how much the board changes per checkpoint, and whether
these separate the two outcomes before the onset. If saturation precedes the diagnostic stripe state,
the box constraint and the learning rate are part of the cause.

**Then sweep, if warranted:** learning rate (0.05, 0.1, 0.2), a decay schedule, and the way values
are clamped (hard clamp versus a parameterization with a bounded activation), n ≥ 3 per cell.

**Choosing the end state.** Onset is late, so the last round is not necessarily the best board.
A selection rule that takes the checkpoint by coverage is cheap; `01` E3 describes the
trajectories, and an honest version of the rule needs the held-out frames of `01` E2 (selecting on
training coverage is optimistic). It belongs to the method once the held-out measurement exists.

## O5. Frame-subset schedules (curriculum)

Far frames first, then widen to all (or progressive widening from the far end). Uses the same
machinery as T1 (a set of frames that take part in the loss, changing over rounds), so it is
implemented once with T1. Interacts with O1 (weights are another way to emphasize the far end);
they are compared, not stacked.

## Dependencies and order

- O3's measurement and O4's offline analysis need no training and can start any time.
- O1 needs `01` E1/E2 settled first and a look at the old reweighting results.
- O2.1 and O5 share machinery with `03` T1; implement together.
- If T1 shows a single coarse scale is enough, O2 becomes the main lever (reliability of reaching
  it); if D1 shows a partition picture, O1's weighting is the natural fit.
