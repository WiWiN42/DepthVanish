# Group 2: Diagnostics (no training)

**Why this group ranks second.** These cost minutes of GPU time or none, and they decide what the
texture in group 3 should be built to do. Two open questions are involved: *what does the victim do
inside the patch*, and *is the far-frame weakness a matter of scale or of those particular frames*.
Both are currently answered only by per-patch averages and one trajectory.

## D1. What the victim predicts inside the patch (the most important item here)

**Question.** In the frames where the attack works, what does the predicted disparity look like
**pixel by pixel** inside the patch?

**Why it cannot be answered from what exists.** `shift_over_u` is `1.91 × suppression` by
construction (see the README), so the earlier reading "the prediction slides by about one tile"
was suppression restated. Three different pictures give the same per-patch mean:

| picture | what the per-pixel distribution looks like | texture implication |
|---|---|---|
| **shifted match** | mass concentrated near `gt − k·u_px` (k = 1, 2, …) | structure whose repetition the victim can be made to lock onto; its period must stay resolvable at every distance |
| **averaged / ambiguous** | one broad mode between 0 and `gt` | structure that makes matching ambiguous; period is irrelevant, contrast and band matter |
| **partition** | a share of pixels unfooled (near `gt`), the rest strongly wrong | suppression is the fooled *area fraction*; the design aim is area coverage, and the far-end loss is shrinkage of that fraction |

**Method.** A probe (new, in `experiments/probes/`, reusing the rendering and metric helpers of
`robustness_probe.py`) renders the clean (digital) window for a set of boards and saves, per frame, the predicted and true
(plane-fitted) disparity at every pixel of the patch mask. Reported per frame: histogram of
`(gt − pred) / u_px`, the mass within ±0.25 of 0, 1, 2 tile widths, the fraction of pixels with
`pred` above `0.8·gt`, and a bimodality measure. Plotted against `u_px`.

**Boards.** The five that work (`FULL_seed1`, `CAP16x18_seed0`, `CAP16x18_seed1`,
`CAP8x9_seed1`, `MULTI_L4`) and, as contrast, one that did not transition. All exist
(`_unit.npy`, or `_board.jpg` for `MULTI_L4`). Per the sampling rule this is a binary,
descriptive question, so one probe run is enough; there is no seed repetition to do.

**Cost.** Minutes on one GPU. The SETUP document for the probe is written in Chinese like the
others, with the reading table above fixed before it runs.

**What it decides.** Whether group 3 asks for *period-compatible* structure, *ambiguity-inducing*
structure or *area coverage*, and how the far-end loss should be described (the same pattern
shrinking, or a different mechanism disappearing).

## D2. Are the weak far frames weak because of scale or because of the frames?

**Question.** The same frames (270–274, 278) fall below 0.3 in all five working boards. With one
trajectory, distance and frame index move together, so scale and frame-specific conditions cannot
be separated by the suppression curves alone.

**Method (offline, from the deployment geometry and the depth maps).** For each of the 37 frames:
distance, `u_px`, number of visible patch pixels, angle between the patch plane and the
viewing direction, spread of true disparity inside the patch around the fitted plane, disparity of
the surface just outside the patch versus inside, fraction of the patch occluded or clipped.
Then ask whether the weak frames are outliers in any of them, and whether a board's suppression
is better predicted by `u_px` alone or by these in addition.

**Also free:** the older `results/temporal/` runs on other scenes (scene 01 and scene 20, plus
AANet on scene 18) hold per-frame `effect.csv`. If their suppression also falls at about the same
`u_px`, that favours scale; if it falls at a different `u_px`, that favours frame-specific causes.
These runs predate frame equalization and are not comparable in level, so only the *location* of
the fall-off is read.

**What it decides.** Whether the far-end target is a scale problem (then groups 3 and 4 address
it directly) or partly a scene feature (then the window should be reported with that stated, and
some of the far-end gap is not the method's to close).

**Bearing on H2** (the footprint in feature space: at 15 m the board covers about 17 × 12 feature
cells, so most of its interior is within the aggregation range of the background, whose true
disparity is well supported). The visible patch size in feature cells and the disparity contrast
with the surrounding surface are already in the per-frame table above, so this is a first look at
whether suppression follows the footprint and the contrast at a given `u_px`. It does not
establish a mechanism; it says whether H2 deserves its own test.

## D3. Scale versus frame, by rescaling the board (optional)

Render an existing board at several physical sizes in the same frames, so that the same frame is
seen at different `u_px`. If suppression follows `u_px` and not the frame, it is scale. It changes
the patch geometry (the mask grows or shrinks), so it is a causal diagnostic only; it is **not** a
method and does not revive tile size as a lever. Only if D2 leaves the question open.

## D4. Per-victim `u_px` threshold against the feature stride (deferred)

The earlier plan: from existing `distance/` and `resolution/` runs, the `u_px` below which effect
drops under 0.3 for PSMNet, DeepPruner, AANet, compared with their feature strides (4, 4, 3). It
tests whether the usable band is tied to the stride (H1) across networks. That bears on how
general the conclusions are and **not** on how to build the texture for the current victim, so it
waits until a texture design exists to be generalized. RAFT-Stereo and STTR configs have not been
brought up to date and are excluded until then. The per-victim breakdown of which frames stay weak
(far-range note §2.6, §8) belongs here as well.

## Order within this group

D1 first (minutes, highest value). D2 in parallel (offline). D3 only if needed. D4 later.
