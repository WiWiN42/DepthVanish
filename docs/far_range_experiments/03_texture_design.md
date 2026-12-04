# Group 3: Texture Design (Question 1)

**Question.** What spatial structure on a board of fixed physical size keeps the prediction wrong
at every distance in the window, including the far end?

**Where it stands.** The direction agreed is a **scale-covariant** texture: each distance has
some scale of adversarial structure inside the usable band, with the role of each scale fixed by
physical quantities and not by a learned per-pixel weight (which is what the earlier learned
mixture did). That is a direction, not a design. This group lists what has to be decided to turn
it into one, in the order the evidence allows.

## What the existing data already say

- Boards that work share a coarse layout (dark upper part, grey lower band, bright vertical
  strip). A 72-parameter grid with 31 mm cells reaches the same digital level as the
  1152-parameter board, and its effect is present in the near, mid and far bands
  (0.64–0.75, 0.43–0.57, 0.36–0.39 for the transitioned runs; the far band includes the frames
  that stay below 0.3).
- The far end is weak without any blur, and the cap on detail is necessary, not sufficient.
- The learned pyramid did not beat the single tile; the **frozen uniform** pyramid was the lowest
  arm (mean 0.048 against 0.134 and 0.147). A pyramid with fixed weights is therefore not
  automatically good: summing levels with equal fixed weights cost something in the earlier
  sweep (reasons not established).
- Close frames are content-agnostic (flat grey or an untrained checkerboard keep most of the
  effect, measured on one board). That suggests the hard part is the far end and the near end
  mostly follows.

## Design factors to settle (discussion, not runs)

1. **Is one scale enough?** If a structure optimized for the far end also works near and mid, a
   multi-scale construction is not needed and "scale covariance" reduces to *designing for the
   worst scale and checking the rest*. T1 tests this directly.
2. **The usable band and the window.** The window spans `u_px` ≈ 14–65, a factor of about 4.7.
   Multi-scale structure is only needed if the usable band of structure sizes is narrower than that.
   The lower end is a hypothesis (H1, around a tile width of 14–16 px); the upper end is limited by
   the patch itself.
3. **The role of each part of the structure**, which depends on D1. Two roles are mixed in the
   working layout and may need to be told apart: a *carrier* (periodic or high-contrast structure
   that gives the matcher something to lock onto or be confused by) and a *low-frequency
   luminance layout* (dark top, grey band, bright strip) that works even where the carrier cannot
   be resolved. D1 says what the victim does; whether the layout alone carries the far frames is
   part of what T1 shows.
   The structure's size also has a floor and a ceiling in image pixels: a physical wavelength
   `λ` appears as `λ·f/Z` pixels, so each distance has one apparent size for each part of the
   board; the floor is set by camera and network resolution (H1), the ceiling by the patch and the
   matching neighbourhood.
4. **How the amplitude budget is spent.** Pixel values are limited to ±0.5. Fine-scale contrast
   uses budget that the camera removes at long range; allocate it where it survives.
5. **Consistency between the two views**: the point-sampling renderer shows the two cameras
   different textures at fine scale; coarse structure is more consistent. This couples to
   `04_optimization.md` O3.
6. **Structure inside a tile.** The tiling already scales exactly with distance in tile units;
   whether the inside of a tile needs sub-periods is part of this question and is separate from the
   (set-aside) question of how many tiles there are.

> **Superseded in scope by [`05_batch2_transfer_matrix.md`](05_batch2_transfer_matrix.md):** T1 is
> the `FAR` group there, run together with `NEAR` (this note's T2) and `ALL` as one transfer
> matrix, with the hold-out frames and the physical-survival proxies built in. The reading below
> is replaced by 05 §5.

## T1. Far-anchored coarse board (first, if D1 and D2 do not change the plan)

**Question.** If a coarse board is optimized using **only the far frames**, does it also work on
the middle and near frames and on held-out frames?

**Design.** Same optimization as Batch 1, with the loss frames restricted to the far set of
`01_evaluation_protocol.md` E1; every window frame is scored. Grid: 8×9 (72 parameters). Three
seeds, 500 rounds, with the hold-out of E2 included from the start. Fewer frames per round makes a run
cheaper (roughly in proportion, about 2–4 GPU-hours per 300 rounds).

**Reading (draft, to be fixed before running).**
- *Single scale suffices* if, on transitioned runs, coverage over the near and middle frames is
  within 0.15 of the Batch 1 working boards and far coverage is at least as high as theirs.
- *Single scale fails* if far coverage is high but near/mid collapse; then T4.
- *No effect even at the far end* if far-only training does not raise far coverage; then the
  limit is not about allocation across frames and group 4 changes in importance.

**Caveat.** Late and unreliable onset (4 of 9) applies to these runs too; "failure to transition"
is a possible outcome that should not be read as a negative result for the idea without more
seeds.

## T2. Near-anchored control (cheap, low priority)

Same as T1 but optimized on the near frames only. It shows what the far frames demand that the
near frames do not, and is the control that makes T1's reading meaningful. Run it only if T1 shows
something worth a control.

## T3. Which structure size suffices at the far end

Repeat T1 at grids 4×5 (20 parameters), 8×9 and 16×18, far frames only. This is the
within-training version of "what is the smallest structure the far frames can use", and bears on
H1 without needing other victims. It varies the optimized grid inside the tile, not the physical
tile.

## T4. Multi-scale with fixed roles (conditional: only if T1 says single scale fails)

Board as a sum of band-limited components whose amplitude budgets are set from the physical
quantities (the band each distance can use), not learned and not uniform. To be designed
after T1, D1 and D2; the frozen uniform arm of the earlier sweep is the cautionary comparison:
it is not enough to have several scales with fixed weights, the allocation needs a reason.

## T5. Tone: binary versus graded at the coarse scale (conditional, low priority)

Straight-through binarization failed at fine scale (0.12 against 0.447). At coarse scale it has not
been tried. Relevant to printing (fewer inks) and to the amplitude budget in factor 4. Not before
T1.

## Order within this group

T1 (with E2's hold-out) → decision by its three-way reading → T3 in parallel with whichever of
T2/T4 the reading calls for. T5 last.
