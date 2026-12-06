# Reframing and Progress (Dec 6)

**What this document is for.** It records the discussion that followed Batch 2: how the work was
reframed, what was retracted, which new considerations were added (the resolution chain and the
geometry parameters), and where things stand. The ordered plan that follows from it is in
[`07_far_range_plan.md`](07_far_range_plan.md). Nothing here is a new measurement except the one
table in section 3, which is a re-reading of Batch 1 data.

## 1. The reframing

The goal is the effect at the **far end** of the window; the near and middle frames are secondary
(near is effective even at initialization; middle is mostly carried by a far-trained board, with
dips). Far-end effect has two parts:

1. **The ceiling set by the setup**: for a given distance, print size, tile counts and camera, how
   much effect is available at all. Its geometry is analytic (`u_px = f·w_unit/Z`,
   `B/w_unit`, repeats, patch footprint), but its thresholds (minimum `u_px`, minimum tile count,
   minimum footprint) have to be measured on the victim, and what is measured is a *lower bound*
   on the ceiling because it is obtained with a finite optimizer. The two parts are therefore
   coupled: measuring the ceiling needs a strong optimizer.
2. **Reaching the ceiling with a physically clear texture**: optimize the texture so that, for a
   given setup, as much of the available effect as possible is realized, under constraints that
   make the texture recognisable by a real camera.

Evidence that part 1 binds at the far end: frames 270–272 (`u_px` 14–15) stay at 0.17–0.28 even when
a board is trained on the far frames only (three seeds), and the 1152-parameter board of Batch 1 is
also at 0.19–0.33 there.

## 2. What was missing from the reframing

| item | why it matters |
|---|---|
| A physically faithful forward model | the digital render point-samples, a real sensor integrates over the pixel; far-end effect loses about half under a 0.5 px blur, so part of it may be a rendering artefact |
| The mechanism (what the victim does inside the patch) | the analytic conditions of part 1 depend on it (shifted match, averaging, or partly fooled area) |
| Scene-specific versus setup-specific effects | frames 278 and 298–299 dip at nearly the same `u_px` as their neighbours; one trajectory cannot separate scale from frame |
| Tile count appears in both parts | it sets `u_far`, the shift requirement and the unit's capacity, so part 2 experiments must fix it |
| Generalization | thresholds should be expressed in units that transfer (feature cells per tile), not only image pixels of one victim |
| The form of the final product | a design relation (distance range as a function of print size, tile counts, camera) plus a texture method, then a check of the middle and near frames |

## 3. What was retracted or corrected

- `shift_over_u` equals `1.91 × suppression` exactly, so "the prediction shifts by about one tile"
  was never evidence about the mechanism (README of this directory).
- The proxy gate (high-frequency share ≤ 0.15) is not a test of physical clarity: boards that pass it
  are mostly near-black with thin light lines 1–3 px wide at the far end (`05`, Results item 7).
- **The cell-size clarity rule did not survive its first check.** A rule of the form "a structure
  cell must be at least 2.7σ pixels wide to keep half its contrast under blur σ" predicts that boards
  with coarser cells keep more of their effect at the far end. Batch 1 (σ = 1 plus shift, retention =
  blurred ÷ clean suppression, by `u_px` bin) shows no such dependence:

  | `u_px` | 8×9 board (cell 1.6 px at far) | 16×18 board (0.8 px) | full-resolution board (0.4 px) |
  |---|---|---|---|
  | 13.5–16 | −0.15 | −0.06 | −0.08 |
  | 16–19 | 0.34 | 0.44 | 0.32 |
  | 19–24 | 0.83 | 0.88 | 0.73 |
  | 24–32 | 0.80 | 0.79 | 0.59 |
  | 32–46 | 0.91 | 0.74 | 0.63 |
  | 46–70 | 0.96 | 0.90 | 0.89 |

  Retention follows `u_px` (the tile width in the image), not the cell size, for boards that share the
  same layout. So "the far end" is not defined by cell clarity; a clarity constraint cannot be derived
  from the cell width alone, and the earlier suggestion of a 3 px minimum structure width has no basis.
  (Limit: the boards share a layout and differ only in resolution.)
- The cost model of `05` §2 (time proportional to trained frames) was wrong: a round has about 40 s of
  fixed cost (all clip frames are rendered every round) plus about 0.4 s per trained frame.

## 4. The resolution chain

The texture's useful granularity is set by several stages, and none was chosen for this purpose:

| stage | granularity | source |
|---|---|---|
| optimized texture (leaf cell) | 4–36 values across a tile; current 8×9 | config |
| board pixel | 7.7 mm, inherited from the reference frame (1 board px = 1 image px at 5.6 m) | `bandwidth_cap_design.md` §1 |
| camera pixel | `Z/f`: 4.3 mm at 3.1 m, 20 mm at 14.5 m; real sensors integrate over the pixel, the renderer point-samples (about 2.6 board px per image px at the far end) | geometry |
| model input | the wrappers do not resize; they pad (PSMNet to a multiple of 16, DeepPruner to 8× its cost-aggregator scale; AANet not checked) | `psmnet_model.py`, `deeppruner_model.py` |
| feature stride and cost volume | strides 4 / 4 / 3 for PSMNet / DeepPruner / AANet were stated in `far_range_design.md` and are **not verified in code**; PSMNet maximum disparity 192 | code (partly) |

What the network ultimately sees per tile is about `u_px · ρ / s` feature cells (`ρ` = deployment
resampling factor, `s` = stride): about 3.5 at `u_px` = 14. Reasons to examine the chain: it gives the
useful texture granularity, a unit for thresholds that can transfer between networks and cameras, a
principled optimization grid instead of one inherited from the reference frame, and it couples to the
renderer (optimization resolution and render integration go together). Rescaling the stereo pair does
not separate "image pixels" from "feature cells" (both scale together); only networks with different
strides do.

## 5. Geometry as design variables

| given | design |
|---|---|
| print size W×H; camera focal length in pixels, baseline `B`, resolution; the distance range (a scope to report); the surface | horizontal and vertical tile counts `n`, `m`; tile shape and aspect; the optimization grid; the texture |

Dimensionless groups that carry the geometry: `u_far = W·f/(n·Z_max)` (tile width at the far end, in
pixels or feature cells); `B/w_unit = B·n/W` (VKITTI2: 1.91; a camera with a baseline of about 50 mm,
such as the RealSense D435 family, gives about 0.18 for the same board, to be checked against the
official specification); the number of repeats along x and y; the patch footprint in feature cells.
Two groups, not one: conclusions cannot be moved between cameras by `u_px` alone.

Tile count and texture are coupled, so they are chosen together, but not by gradients (integers
entering through the tiling, discontinuous when relaxed): an outer search over a few discrete
candidates (n = 1…6, m = 1, 2, 4), pruned by the analytic feasible region, with a short inner texture
optimization (far-only training reaches the working state in 70–110 rounds). With the print size fixed
this is not "a bigger board", it is how a given board is divided. Two further degrees of freedom are
not excluded by the data and depend on the mechanism: anisotropic tiles (matching ambiguity acts along
the horizontal epipolar line, so horizontal repeats may matter and vertical ones not) and non-uniform
tilings (large tiles containing small ones).

## 6. Texture-structure idea: nested zero-mean refinement

A candidate way to relate near structure to far structure: the texture is a coarse layer plus finer
layers whose values average to zero inside each coarse cell, so that where the camera cannot resolve
the fine layers the image equals the coarse layer and the far effect is set by it alone. Costs: the
coarse layer must keep headroom inside the ±0.5 range for the details; the training render must integrate
over pixels, otherwise the optimizer can still use aliased detail. What defines the coarse layer is
not settled (section 3): it is expected to be governed by the tile period and tile-level layout, not
by the cell width. Held as an option for stage 3 of the plan.

## 7. Progress, in one table

| | |
|---|---|
| Established (one scene, one victim) | near is effective from initialization; a board trained on the far frames also works on the middle and near frames, the reverse does not hold; the farthest frames (`u_px` 14–16) stay near 0.3 whatever the allocation or capacity; far-only training reaches the working state at rounds 70–110 in 3 of 3 seeds |
| Corrected or retracted | section 3 |
| Open | the mechanism; far-end effect under a faithful renderer; the thresholds of part 1; what "physically clear" should constrain; whether the setup (tile count, aspect) moves the ceiling |
