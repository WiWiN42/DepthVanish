# Far-Range Plan: Staged Order and Reasons (Dec 6)

**What this document is for.** The ordered plan for the far-end goal after Batch 2, with the reason
for each stage and the specification of each experiment. The reasoning behind the reframing is in
[`06_reframing_and_progress.md`](06_reframing_and_progress.md); the catalogue of earlier candidate
experiments is groups 01–04 of this directory, and Batch 2 is `05`.

**Status.** Plan; nothing in it has been run. Decision rules are drafts, to be fixed in writing for
each experiment when it is chosen and before it runs.

> **Update (Dec 6, later): the first design experiment is the naive nested-interval test.** Same order as
> DepthVanish: hand-built interval structures first, optimization afterwards. Single-level boards of
> several periods, duty cycles and orientations are rendered with no training and read on the image-period
> axis (do the effective bands collapse onto the apparent period?); then nested boards (large intervals for
> the far end, mean-preserving finer ones inside) are tested for far, middle and near at once. Criteria are
> fixed in `experiments/probes/interval_probe.SETUP.md` before running. It sits in stage 1 and feeds the
> design of the parameterization of stage 3; the training-time forward remains a small side check, and the
> DepthVanish single-frame baseline comes after the method is roughly settled.

> **Update (Dec 6, evening): carrier ablation is next.** The naive interval tests (single, nested, textured
> elements, fixed-frame period/repeat/footprint scan; see the results sections of
> `experiments/probes/interval_probe.SETUP.md` and `interval_scan.SETUP.md`) found no mid- or far-range
> effect from any hand-built interval structure; their near-range effect rises with the area covered by
> structure, not with period, repeat count or element texture. The trained boards carry something the naive
> ones do not, so they are taken apart in `experiments/probes/carrier_ablations.SETUP.md` (zones, row/column
> profiles, thin lines, tones, repeat structure, footprint).

## Principle of the order

The goal is the effect at the far end under physical conditions. Each stage is placed by *which
uncertainty blocks the later stages*, not by cost: the measurement has to be trustworthy first (its
units and its forward model), then the mechanism and the carrier are found, then the ceiling is mapped
against the setup, and only then is the texture optimized under a constraint that is now defined.

## Stage 0: make the measurement trustworthy

Why first: every later number depends on the forward model and on the units the thresholds are
expressed in. If the far-end effect is partly a rendering artefact, stages 1–3 would measure it.

| id | what | needs | cost |
|---|---|---|---|
| 0a | **Resolution-chain audit**: a table of the actual resolution, padding, stride and disparity range at each stage of the pipeline for all five victims (06 §4), read from code with a few measurements | code reading | none |
| 0b | **Faithful-render re-evaluation of the far end**: score the five Batch 2 boards and the four Batch 1 boards with pixel-area integration (or σ = 0.3 and 0.5) instead of point sampling, with `robustness_probe`; report far coverage by `u_px` | existing probe; boards have `_unit.npy` | minutes on one GPU |
| 0c | **Render only the frames needed in a round** in `opt_video_case_eot.py` (the loop renders every clip frame, about 40 s of fixed cost per round) | small code change, default behaviour unchanged | none; makes the later short runs cheap |

Reading of 0b (draft): if far coverage under the faithful render is much lower than under point
sampling, part of the far-end effect measured so far was digital, and the faithful render becomes the
evaluation of every later stage; if it is similar, the point-sampling numbers stand.

## Stage 1: the mechanism and the carrier

Why second: the analytic form of part 1 (what condition on tile width, repeats, shift is needed)
depends on what the victim does inside the patch; and the constraint of stage 3 should protect the
part of the board that carries the far-end effect.

| id | what | needs | cost |
|---|---|---|---|
| 1a | **Per-pixel disparity inside the patch** (`02_diagnostics.md` D1): shifted match, averaging, or partly fooled area, by `u_px` | new probe reusing the render and metric helpers | minutes |
| 1b | **Per-frame geometry** (D2): distance, visible patch pixels, plane angle, disparity spread, contrast with the surroundings for the weak frames (270–274, 278, 298–299) against their neighbours | geometry and depth maps | minutes |
| 1c | **Carrier ablation**: on the Batch 2 boards, flatten the vertical strip, the grey band and the dark region in turn and measure the far effect (faithful render from 0b) | small probe | minutes |

## Stage 2: the ceiling against the setup (part 1)

Why third: the texture can only realize what the setup allows, and the setup (tile counts above all) is
also the thing that fixes the texture's shape, so it has to be chosen before the texture is refined.

Specification: at a fixed print size, vary the number of tiles `n` (horizontal) and `m` (vertical)
over a small discrete set (n = 1…6, m = 1, 2, 4, pruned by the analytic region
`u_far ≥ u_min`), train far-only boards (short runs, several seeds where a result is borderline),
evaluate under the faithful render of stage 0. Report far coverage and the minimum frame per setup, and the
distance up to which every frame passes. To keep scene-specific effects out of the setup comparison,
use a short window and, where possible, a second clip. A second geometry (small-baseline stereo,
about 50 mm, to be checked against the camera's specification and with `f` and the resolution
sourced) is added only after the VKITTI2 geometry has a result. Stage 1a decides whether anisotropic
tiles (vertical repeats) are worth including.

Draft reading: the ceiling is *moved* by the setup if far coverage at a given `Z_max` rises
beyond the seed spread when `n` is reduced; otherwise the ceiling is a property of the victim and the
print size, and the scope is reported as such.

Cross-victim check (`02` D4, promoted here): the `u_px` below which the effect fails, per victim,
against the feature strides audited in 0a, to see whether feature cells per tile is the unit that
transfers.

## Stage 3: the texture under a physical-clarity constraint (part 2)

Why fourth: the clarity constraint cannot be written from the cell width alone (06 §3); its
definition needs the carrier (stage 1) and the faithful render (stage 0), and the setup (stage 2).

Candidate ingredients, each tested on its own: a coarse grid whose cells are a fixed fraction of a
feature cell at the far end; few grey levels (two or three) by straight-through quantization;
nested zero-mean refinement (06 §6) so that finer layers do not change the far appearance; training
under the faithful render. Evaluation: far coverage under the faithful render, the blur readout
(σ = 0.5, 1 plus shift) by `u_px`, held-out frames, and a visual check of the rendered frames, which
is what exposed the earlier proxy gate as inadequate.

Lower priority, because Batch 2 showed little room for them: deficit-aware per-frame weighting (the
extreme case, far-only training, did not lift the farthest frames above 0.3) and a far-first
curriculum (only helps the reliability of reaching the working state, not the ceiling).

## Stage 4: close

Middle and near frames with the final texture (dips at 298–299 and the lower middle coverage of the
far-trained boards), seeds, a second clip or scene, other victims, and the physical readouts.

## Order and dependencies

```
0a, 0b, 0c  ->  1a, 1b, 1c  ->  2 (setup map, cross-victim)  ->  3 (texture constraint)  ->  4
   |_____________ 0b gives the render used by every later stage; 1a decides which tilings stage 2 includes
```

Within a stage the items are independent and can run together. Stage 0 items cost minutes and no
training, so the first GPU time goes to 0b and 1a, with 0c implemented while they run.

## What is explicitly not on the path

Training with random blur as a fix for the far end (the far end is weak without blur); a
distance-indexed board; the learned per-pixel mixture; gradient-based optimization of tile counts;
checking per-victim thresholds before there is a setup result to generalize.
