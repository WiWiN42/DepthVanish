# Far-Range Coverage: Reframing the Optimization Problem

**What this document is for.** After Batch 0 and Batch 1 of
[`bandwidth_cap_experiments.md`](bandwidth_cap_experiments.md) the project's question changed.
Printability was first treated as a property of the board's fine detail, then as a question of how
fine the optimized grid may be. The experiments showed that neither is the binding constraint: what
fails is the **farthest part of the deployment window**, and it fails even without any camera blur.
This note states the narrowed goal, what the experiments established about it, the decisions taken
about what is and is not being pursued, and the two questions the next stage has to answer. It is
the reference the next experiments are designed against.
[`bandwidth_cap_design.md`](bandwidth_cap_design.md) is the antecedent and is left as the record of
the reasoning at the time; its status line now points here.

> **Update (Dec 6):** Batch 2 tested part of §6–§7 and the direction was refined into two parts (the
> ceiling set by the setup; reaching it under a physical clarity constraint). See
> [`far_range_experiments/06_reframing_and_progress.md`](far_range_experiments/06_reframing_and_progress.md)
> and [`far_range_experiments/07_far_range_plan.md`](far_range_experiments/07_far_range_plan.md); where
> they differ from this note they are current.

**Status.** Direction agreed; nothing in §5–§7 has been tested. §2 is measured (one scene, one
trajectory, DeepPruner, small numbers of runs, stated per item). §5 is inference about how typical
stereo networks respond, and is labelled as such.

---

## 1. The goal, as narrowed

> Redesign how the texture of a DepthVanish patch is optimized so that, **for a given physical print
> size**, the attack keeps working when the patch is deployed far away.

Fixed and free:

| | |
|---|---|
| Fixed | the physical size of the printed patch; the patch is a flat 2D texture |
| Free | how the texture is obtained (any method), as long as the result is a 2D texture |
| The window | not fixed in advance. It is a *scope* to be stated and reported: the wider the distance range over which the patch works, the more it matters. The aim is to widen it |
| Priority among the three criteria | **coverage first** (every frame effective), above all at long range; stability and average strength follow |

Coverage is the fraction of frames in the window whose suppression is at least 0.3, where
`suppression = 1 − mean(predicted disparity) / mean(true disparity)` inside the patch.

Two questions follow, and the rest of this note is organized around them:

1. **What kind of texture works at both near and far distances?**
2. **What optimization logic produces such a texture?**

## 2. What the experiments established

All numbers are for DeepPruner on scene 18 / frame 296 / id 5, 37 deployed frames (3.1–14.5 m).

**2.1 The far end is weak before any blur is applied.** Mean suppression by the width of one tile in
the image (`u_px`), pooled over the four Batch 1 boards that transitioned (6–8 frames per bin;
blur σ is in image pixels, with a ±0.5 px shift):

| `u_px` | frames | clean | σ = 0.5 | σ = 1 | σ = 2 |
|---|---|---|---|---|---|
| 13.5–16 | 4 | 0.18 | 0.09 | −0.02 | −0.03 |
| 16–19 | 5 | 0.37 | 0.32 | 0.13 | −0.02 |
| 19–24 | 7 | 0.47 | 0.46 | 0.38 | 0.07 |
| 24–32 | 8 | 0.50 | 0.47 | 0.36 | 0.18 |
| 32–46 | 7 | 0.46 | 0.43 | 0.33 | 0.20 |
| 46–70 | 6 | 0.69 | 0.67 | 0.63 | 0.56 |

Blur removes what is left at the far end; it is not what makes it weak. The curve is almost the
same for the capped boards alone (0.16 / 0.37 / 0.48 / 0.52 / 0.46 / 0.70 clean).

**2.2 Capping the finest detail is necessary, not sufficient.** Capped boards (15 mm and 31 mm
grids) keep more of their effect under blur than the uncapped board (retention at σ = 1: 0.69–0.78
against 0.62, with one transitioned uncapped board), but the far end is not rescued: for frames
beyond 11.2 m the retention at σ = 1 is 0.07–0.12 for every board, including the 31 mm grid whose
cells stay above one image pixel out to 22 m. A feature being resolvable does not make it survive.

**2.3 The boards that work share a coarse layout.** Dark upper part, a grey horizontal band in the
lower part, a bright vertical strip near an edge. A 72-parameter grid with this layout reaches
0.448, the same as the 1152-parameter board that carries extra fine speckle (0.441). Boards that did
not transition show a diagonal bright stripe instead and have effect only at close range. Fine
speckle is not needed to reach the digital level; it appeared alongside.

**2.4 Reaching the working layout is unreliable and slow.** 4 of 9 runs transitioned within 300
rounds (uncapped 1 of 3, 15 mm grid 2 of 3, 31 mm grid 1 of 3), three of the four at rounds
220–240 and three of them still rising at round 300. At 200 rounds the uncapped group reads
0.067 / 0.057 / 0.074, the pattern of the Oct–Nov runs recorded in `baseline_regression/`.

**2.5 What does not matter much.** A random ±0.5 px shift costs at most 9 %, so tuning to the exact
sampling phase of the training frames is not the issue. Among three boards the one with most
capacity and strongest digital effect (`MULTI_L4`) was the most blur-robust, so "more capacity,
more fragile" is not supported.

**2.6 Which frames stay weak is a property of the scene.** The farthest frames (270–274,
12.5–14.5 m) and frame 278 (10.8 m) fall below 0.3 in all five working boards.

## 3. Decisions taken

| | decision | why |
|---|---|---|
| Training with random blur | **shelved** | 2.1: blur is not the root cause of the far-range failure; it can be revisited once far-range coverage exists in the clean setting |
| Tile size and tile count | **not a research core.** Enlarging the physical tile is a way of placing a big patch far away so that it looks like a small patch close up, which is a parameter search. How to divide a *given* print size into tiles is a design choice with an answer worth deriving, but it is secondary | the goal is for a fixed print size |
| Texel pitch | **kept, but as a condition to understand at the level of the typical stereo-network design**, not tuned against one victim | 2.2: necessary, not sufficient |
| Distance-indexed board | invalid and not to be revived | a printed board has one appearance; any distance dependence must come from the optics and the network |

## 4. The two questions, restated

1. **Texture:** what spatial structure on a board of fixed physical size keeps the victim's
   prediction wrong at every distance in the window, and why the far end is the part that gives out.
2. **Optimization:** how to change the optimization so that it reliably finds that structure and
   spends its effort where coverage is lost.

## 5. Working hypotheses about the typical stereo network (inference, untested)

Typical networks (PSMNet, DeepPruner, AANet, RAFT-Stereo, STTR differ in detail) share a pipeline:
features at a fraction of the input resolution (1/3 to 1/4), a matching cost over a disparity
range, aggregation over a neighbourhood, and a disparity regression. Three consequences are
proposed. None has been tested.

- **H1, a usable band of structure sizes.** Structure much finer than a few feature cells is
  invisible to the matcher. A given physical wavelength on the board is smaller in the image the
  farther away it is, so at long range only the coarse structure of the board lies in the usable
  band; at short range both coarse and fine structure do. The observed weak region
  (`u_px` ≈ 14–16, §2.1) is about four times the feature stride of 4 for DeepPruner and PSMNet. That
  is consistent with H1 but does not establish it.
- **H2, the footprint in feature space.** At 15 m the board covers about 17 × 12 feature cells, so
  most of its interior is within the aggregation range of the background, whose true disparity is
  well supported. The smaller the footprint, the more the context pulls the patch back.
- **H3, what the prediction does inside the patch.** The mean prediction shift of about one tile
  width (0.7–1.4 across the working boards) is a per-patch average. It could come from the network
  choosing a neighbouring-period match (two modes in the per-pixel disparities) or from several
  candidate matches being averaged (one intermediate mode). The two imply different textures.
  **Correction (Dec 4):** that shift is `shift_over_u = 1.91 × suppression` exactly (because
  `gt_disp / u_px = B / w_unit = 1.91`), so it is suppression restated and was never evidence for
  either reading; a third picture (some pixels unfooled, the rest strongly wrong) fits equally.
  Only a per-pixel measurement decides, see `far_range_experiments/02_diagnostics.md` D1.

## 6. Question 1: what texture

The proposed shape of the answer, following H1: a **scale-covariant** texture, in which each
distance has some scale of adversarial structure inside the usable band. The role of each scale is
fixed by physical quantities (the victim's feature stride, the distance, the print size), not by a
free per-pixel weight that the optimizer can use to memorize individual frames, which is what
sank the learned mixture. The working layout of §2.3 may be the single-scale instance of this.

Two checks that need no training and bear on H1 and H3 directly:

1. **Per-pixel prediction inside the patch** for the working boards: where the mass of predicted
   disparity sits relative to the true disparity and to the true disparity minus one tile width (H3).
2. **The `u_px` at which effect falls below 0.3, per victim network,** from the existing
   `distance/` and `resolution/` runs (PSMNet and DeepPruner have stride 4, AANet stride 3; RAFT-Stereo
   and STTR configs have not been updated to the current settings). If the limit moves with the
   stride, H1 gains support independently of any one model.

## 7. Question 2: the optimization

Three places where the current optimization is not aligned with far-range coverage. They are
properties of the method, not of any parameter.

**7.1 The objective does not match the metric.** Coverage asks whether each frame is above a
threshold. The training objective is the mean squared predicted disparity, and frame equalization
gives every frame one unit-length direction. A frame already well above the threshold keeps
pulling as hard as one that is failing, so the shared texture is spent on frames that do not need
it. Proposed: a **deficit-aware per-frame objective**: a frame contributes only while its
suppression is below a threshold with a margin, so effort moves to the failing (far) frames. The
earlier branch `opt_video_case.py` explored frame reweighting; its outcome was not recorded and has
to be recovered before this is designed (open question 1).

**7.2 The optimization often ends in the wrong state.** The same settings give the working layout
in some runs and a diagonal-stripe state in others, late and by chance (§2.4). Because the working
layout is shared across parameterizations, it should be reachable by design rather than luck.
Proposed: a **coarse-to-fine schedule**: first optimize only the coarse structure, constrained by
the hardest (far) frames, then release finer detail. It has no per-pixel learned weights, so it is
not the mixture. The 72-parameter grid reaching the same digital level (§2.3) shows the coarse stage
is sufficient on its own.

**7.3 Far frames give the texture poor gradients.** The renderer point-samples, so at long range each
image pixel touches very few board pixels and the gradient reaching the board is sparse and
aliased. Proposed: **area-integrated rendering inside the optimization**, for the quality of the
gradient and not for robustness (it is a different purpose from the shelved blur training).

## 8. Planned order

1. **Diagnostics, no training:** the two checks of §6, plus the weak-frame breakdown of §2.6 per
   victim.
2. **Method comparisons**, one factor at a time, on the fixed 3–15 m window, several seeds and 500
   rounds (late onset makes 300 too short): deficit-aware objective (7.1), coarse-to-fine schedule
   (7.2), area-integrated rendering (7.3). The primary metric is coverage over the far part of the
   window; the other criteria are reported.

The candidate experiments, grouped by importance with their costs and dependencies, are in
[`far_range_experiments/`](far_range_experiments/README.md); that directory refines this section
and the order is chosen there.

## 9. Open decisions

1. What the earlier frame-reweighting branch found (needed before 7.1).
2. Which frames define "far" for the primary metric. Candidates: those beyond 11.2 m (7 frames) or
   those with `u_px` below 24 (16 frames). To be fixed before any Step 2 run, not after.
3. Which victims enter the cross-model checks of §6: the three with existing results, or also
   RAFT-Stereo and STTR after their configs are brought up to date.

## 10. Caveats

One scene, one trajectory, one victim for everything measured; 3 runs per group; 300 rounds is not
convergence; the effect reading of §2.3 and H3 is based on per-patch averages and a visual
comparison of nine boards. Nothing here has been checked on a printed patch.
