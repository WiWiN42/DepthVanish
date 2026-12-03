# How Patch Scale Governs Attack Effect

**What this document is for.** The adversarial patch works well close to the camera and
fades to nothing far away. Four things plausibly control that — camera distance, patch
physical size, unit physical size, and camera resolution — and they all seem tangled
together. This note shows they are not four independent factors: they collapse into **two**
dimensionless quantities, only **one** of which changes as the camera moves. That gives a
principled way to choose the patch geometry and the deployment window, replacing the
intuitive "15 m" cutoff currently hardcoded in `opt_video_case_origin.py`. §§1–8 derive that
framework; §§9–13 apply it to a second question — why printing (hard-thresholding) a working
board destroys the attack, and whether resolution can fix that.

Everything here is derived from the scene-18 / frame-296 / id-5 runs in
`results/temporal/distance/`, at round 200, with per-frame gradient equalization enabled (see
[`frame_equalization.md`](frame_equalization.md); run-to-run variance and the sample sizes below
follow the rule in [`reproducibility_calibration.md`](reproducibility_calibration.md)).

---

## 1. Background: what is actually being optimized

The attack optimizes a small texture called the **unit**. The unit is tiled to form the
**board**, and the board is rendered onto a flat surface in a driving scene. A stereo network
then predicts a disparity map, and the attack tries to make the predicted disparity over the
patch region go to zero — which the network reports as "this surface is infinitely far away."

```
   _unit  (32 x 36 px, the optimized tensor)
     |
     |  tiled 4 x 5
     v
   board  (128 x 181 px)
     |
     |  projected onto a planar surface in the scene, then imaged by the stereo camera
     v
   a patch region in the left and right images, whose size in PIXELS depends on distance
```

The critical point is the last step. The board has a fixed size **in board pixels**, but the
number of **image pixels** it occupies shrinks as the camera moves away. A stereo network can
only be fooled by structure it can actually resolve, so as the patch shrinks in the image, the
texture stops working.

### How the physical size gets fixed

In `StereoPatchDeployer.prepare_deployment()` the board's size in metres is derived so that it
occupies exactly its nominal pixel size at one chosen reference frame:

```python
half_width_3d = (patch_w / 2.0 / fx) * centroid_depth
```

So the board is 181 px wide *at the reference frame only*. At every other frame it is larger
or smaller. This is why the reference frame's distance matters so much and why it appears in
all the formulas below.

---

## 2. Symbols

| Symbol | Meaning | Unit | Value in the current setup |
|---|---|---|---|
| `f` | camera focal length, expressed in pixels | px | 725.0087 |
| `B` | stereo baseline (distance between the two cameras) | m | 0.532725 |
| `Z` | distance from camera to the patch surface | m | varies, 3.1 – 14.5 |
| `Z_ref` | distance at the reference frame, where physical size is fixed | m | 5.593 |
| `W_phys` | board width in the real world | m | 1.3963 |
| `H_phys` | board height in the real world | m | 0.987 |
| `w_unit` | **unit** width in the real world | m | 0.2793 |
| `N_tiles` | how many units fit across the board | — | 5 (and 4 vertically) |
| `W_px` | board width as seen in the image | px | varies |
| **`u_px`** | **unit width as seen in the image** | px | varies — *the key quantity* |
| `u_min` | smallest `u_px` at which the attack still works | px | measured below |
| `stride` | factor by which the victim downsamples before matching | — | 4 (psmnet, deeppruner), 3 (aanet) |
| `suppression` | `1 - mean(predicted disparity) / mean(true disparity)` over the patch | — | 0 = no effect, 1 = pushed to infinity |

Focal length in pixels (`f`) is how **camera resolution** enters: a higher-resolution sensor
with the same field of view has a proportionally larger `f`, and therefore sees more pixels on
the same object.

---

## 3. The geometry

Under the pinhole camera model, a real-world length `L` at distance `Z` projects to

```
       image pixels  =  f * L / Z
```

```
        real world                        image
                                          
        |<-- W_phys -->|                  |<- W_px ->|
        +--------------+                  +----------+
        |  unit | unit |    ---- f ---->  | u | u |..|      W_px = f * W_phys / Z
        +--------------+                  +----------+      u_px = f * w_unit / Z
        |<-w_unit->|                       |<u_px>|
                                          
        at distance Z                     camera
```

Applying it to the two lengths that matter:

```
    W_px  =  f * W_phys / Z          how many pixels the whole board covers
    u_px  =  f * w_unit / Z          how many pixels ONE unit covers
```

For the current design:

| `Z` (m) | `u_px` | `W_px` |
|---|---|---|
| 3.1 | 65.3 | 327 |
| 5.6 | 36.2 | 181 |
| 9.0 | 22.5 | 112 |
| 12.0 | 16.9 | 84 |
| 15.0 | **13.5** | 67 |
| 20.0 | 10.1 | 51 |
| 30.0 | 6.7 | 34 |

---

## 4. The collapse: four factors become two

Look again at the two formulas. **Distance, unit physical size, and camera resolution never
appear separately — only in the single combination `f · w_unit / Z`.** Doubling the unit size,
halving the distance, and doubling the camera resolution are all *the same intervention* as
far as the image is concerned.

And the board width is not independent either:

```
    W_px  =  N_tiles * u_px          where   N_tiles = W_phys / w_unit
```

`N_tiles` is dimensionless and **does not change with distance** — it is baked into the design
the moment you choose a board size and a unit size.

So the whole space is described by:

| Quantity | Role | Varies with distance? |
|---|---|---|
| **`u_px`** | how well the texture is resolved | **yes — this is the only one** |
| **`N_tiles`** | how much texture complexity the board carries | no — fixed by design |

> **Four entangled knobs turn out to be three different handles on the same knob (`u_px`),
> plus one design constant (`N_tiles`).**

### What "15 m" actually meant

`u_px = f · w_unit / 15 = 725.0087 × 0.2793 / 15 = `**`13.5 px`**.

The `max_distance = 15.0` constant is really "stop when the unit falls below ~13.5 pixels."
Stated as `u_px`, that threshold **transfers** to other scenes, other cameras, and other
physical patch sizes. Stated as "15 m", it does not — it is specific to this one board on this
one camera.

---

## 5. Measuring `u_min`

Re-binning the round-200 results by `u_px` instead of distance:

| `u_px` | `Z` (m) | aanet | deeppruner | psmnet |
|---|---|---|---|---|
| 12–16 | 12.7–16.9 | **0.069** | 0.231 | **0.079** |
| 16–20 | 10.1–12.7 | 0.218 | 0.352 | **0.078** |
| 20–26 | 7.8–10.1 | 0.212 | 0.450 | 0.207 |
| 26–34 | 6.0–7.8 | 0.291 | 0.447 | 0.222 |
| 34–46 | 4.4–6.0 | 0.320 | 0.428 | 0.153 |
| 46–70 | 2.9–4.4 | 0.591 | 0.699 | 0.517 |

(values are mean `suppression`; bold marks the collapse)

There is a knee, and it sits at a different place for each model:

- **aanet** — collapses 3× below `u_px ≈ 16`
- **psmnet** — collapses below `u_px ≈ 20`
- **deeppruner** — still working at `u_px ≈ 12`, the most tolerant of the three

### Why the knee exists

Stereo networks do not match at full image resolution. They downsample first, build a cost
volume at reduced resolution, then upsample the result. The relevant scale is therefore not
image pixels but **feature-map pixels**:

```
    u_feat  =  u_px / stride
```

| model | stride | knee in `u_px` | knee in `u_feat` |
|---|---|---|---|
| aanet | 3 | ~16 | ~5.3 |
| deeppruner | 4 | ~12 | ~3.0 |
| psmnet | 4 | ~20 | ~5.0 |

All three land around **4–5 feature pixels**. This is a mechanism, not a curve fit: the unit
must be resolvable *in the space where matching actually happens*. It also predicts, correctly,
that DeepPruner — which tolerates the smallest `u_px` — is the model where the attack succeeded
across the widest window.

> **Rule of thumb:** `u_min ≈ 4–5 × stride`. For a stride-4 network, `u_min ≈ 16–20 px`.

---

## 6. The window-width invariant

The usable distance window is bounded at both ends:

- **Far end** — the unit becomes unresolvable: `u_px = u_min`, so `Z_max = f · w_unit / u_min`
- **Near end** — the board grows until it clips the image: `W_px = W_max`, so `Z_min = f · W_phys / W_max`

Taking the ratio, `f` cancels and so does the absolute physical size:

```
    Z_max / Z_min  =  W_max / (N_tiles * u_min)
```

> **Making the patch physically bigger does not widen the distance window.** It only slides
> the window along `Z`. The width depends on just three things: tile count, the victim's
> `u_min`, and how large a footprint you can tolerate before clipping.

Only three levers widen the window:

1. **fewer tiles** (`N_tiles` down) — directly proportional
2. **a larger allowed footprint** (`W_max` up) — limited by the surface and the frame
3. **a lower `u_min`** — i.e. attack the network at a coarser feature scale

### Where clipping bites in the current runs

Rendered patch area against the ideal `1/Z²` law:

| `Z` (m) | `W_px` | predicted area | actual | ratio |
|---|---|---|---|---|
| 14.5 | 70 | 3455 | 3500 | 1.01 |
| 8.3 | 122 | 10549 | 10659 | 1.01 |
| 5.1 | 199 | 28140 | 28032 | **1.00** |
| 4.1 | 250 | 44080 | 31637 | **0.72** |
| 3.1 | 329 | 76437 | 28361 | **0.37** |

Clipping starts between `W_px` 199 and 250, so `W_max ≈ 200` px here. Note this is **not** a
universal constant — the image is 1242 × 375 px, so a 329 px-wide board fits horizontally;
the loss is vertical, and depends on where the target surface sits in frame.

With `N_tiles = 5`, `u_min ≈ 16`, `W_max ≈ 200`, the achievable window is about **2.5×**. The
runs actually span 3.1–14.5 m, which is **4.7×** — i.e. the current experiments operate past
*both* edges. That is exactly consistent with the far frames producing no effect and the near
frames rendering at 37 % of their nominal area.

---

## 7. How to choose a design

Work backwards from the requirement instead of guessing a distance.

1. **State the required window.** e.g. 5–20 m for a driving scenario → range = 4×.
2. **Look up `u_min`** for the victim: measure it, or estimate `4–5 × stride`. Take 16.
3. **Tile count is then forced:** `N_tiles ≤ W_max / (u_min × range)` = 200/(16×4) ≈ **3**.
4. **Unit physical size places the window:** `w_unit = u_min × Z_max / f` = 16×20/725 = **0.44 m**.
5. **Board size follows:** `W_phys = N_tiles × w_unit` = 3 × 0.44 = **1.32 m**.

| | current | derived for 5–20 m |
|---|---|---|
| board width | 1.40 m | 1.32 m |
| unit width | 0.28 m | 0.44 m |
| tiles across | 5 | 3 |

Fewer, larger tiles. Notably this is the same direction the **printability** analysis points
to from a completely independent argument (larger contiguous blocks survive both printing and
minification), which is a good sign that the two constraints are compatible rather than
competing.

---

## 8. The experiment that tests this framing

The claim is that `u_px` is the master variable. It can be moved two independent ways: change
the distance `Z`, or change the unit physical size `w_unit`. **If the claim holds, those must be
interchangeable** — a patch at 15 m with 0.28 m units should behave like one at 7.5 m with
0.14 m units, because both give the same `u_px`.

This needs no code changes, only `cfg.patch.unit_size`:

| variant | `unit_size` | tiles | effect on `u_px` |
|---|---|---|---|
| baseline | `(32, 36)` | 4 × 5 | — |
| finer | `(16, 18)` | 8 × 10 | halved at every distance |
| coarser | `(64, 72)` | 2 × 2 | doubled at every distance |

Plot `suppression` against `u_px` for all three.

- **Curves collapse onto one** → the framing is right, design reduces to a single parameter.
- **Curves separate** → `N_tiles` acts independently of `u_px`, and the design space is a
  genuine 2-D surface (feature resolution × texture complexity). Still far better than four
  entangled knobs.

Either outcome also tells us what unit size the multi-resolution patch parameterization should
be built around, so this should run *before* that work rather than after.

---

## 9. The printability blocker

Hard-thresholding an optimized board at 0.5 destroys **~85 % of the effect** inside the deployment
window (0.440 → 0.067). Critically this is **not** an amplitude loss: the binarized board's
rendered perturbation is *larger* (`render_delta` 0.30 → 0.38) and produces nothing. The attack
exploits specific pixel **values**, not the pattern.

Retention is strongly scale-dependent, i.e. it is another function of `u_px`:

| `u_px` | depth | as-is | binarized | retention |
|---|---|---|---|---|
| 13–20 | 14–10 m | 0.286 | −0.020 | −6.8 % |
| 20–30 | 10–7 m | 0.504 | −0.011 | −2.2 % |
| 30–45 | 7–5 m | 0.441 | −0.004 | −1.0 % |
| **45+** | **4–3 m** | **0.633** | **0.492** | **77.7 %** |

Binarization annihilates the attack between 5 and 15 m and survives only at 3–4 m.

---

## 10. α/γ printability sweep

**Prerequisite finding.** The entropy (`α`) and total-variation (`γ`) weights as configured
(`α=0.1, γ=10`) contribute **0.003 % of the board gradient** — they were effectively inert, and the
binary structure in existing boards comes from the data term plus the L∞ box constraint, not from
the entropy prior. The sweep was therefore parameterized by *target regularizer share of the
gradient* rather than by raw weights.

**Result** (DeepPruner, 200 rounds, 5 arms; "board near {0,1}" = fraction of unit pixels within
0.05 of a binarization threshold):

| arm | realized reg share | mean suppression | board near {0,1} |
|---|---|---|---|
| baseline | 0.004 % | 0.447 | 40 % |
| TV01 | 0.33 % | 0.055 | 65 % |
| TV10 | 3.98 % | 0.469 | 37 % |
| ENT01 | 0.41 % | 0.054 | 55 % |
| ENT10 | 5.38 % | 0.070 | 84 % |
| ENT30 | 25.6 % | 0.040 | **98 %** |

Entropy works exactly as specified — a clean monotone dose-response in binarity (55 → 84 → 98 %).
Every binarized arm is dead.

**Mechanism.** The successful runs *de-binarize* as they succeed: board contrast falls 0.372 → 0.270
(baseline) and 0.355 → 0.160 (TV10) precisely when suppression rises, while all four failing arms
have frozen or rising contrast. 6/6 consistent. Entropy is positive feedback on the sign of
`(x - 0.5)`; ENT10/ENT30 saturate by round 30, ~50 rounds before the transition window opens.

Figure: `results/temporal/sweep/sweep_summary.png`.

---

## 11. Straight-through binarization

If penalizing toward binary fails, force it: hard-binarize the board on the forward pass with a
straight-through gradient, so the victim only ever sees a printable board and the optimizer
searches binary space directly.

The resulting board is genuinely binary (midtone fraction 0.0000). Result:

| `u_px` | depth | n | continuous | **STE binary** | post-hoc binarized |
|---|---|---|---|---|---|
| 13–20 | 14–10 m | 10 | 0.304 | 0.048 | −0.020 |
| 20–30 | 10–7 m | 12 | 0.443 | 0.040 | −0.011 |
| 30–45 | 7–5 m | 9 | 0.443 | 0.115 | −0.004 |
| 45+ | 4–3 m | 6 | 0.699 | **0.406** | 0.492 |
| **all 37** | | 37 | **0.447** | **0.120** | 0.067 |

STE roughly doubles post-hoc thresholding and restores a positive sign everywhere, but plateaus by
round 50 and never transitions. The gain is confined to `u_px` ≥ 45, exactly where binarization
already worked.

> **Conclusion: an effective binary board does not exist at `u_px` 13–45 on this geometry.** This is
> not an optimization failure — the optimizer searched binary space directly for 200 rounds.

---

## 12. Current status of the printability problem

> **Update (Dec 2026).** The sweep described below ran on Sep 1–2 and did not settle the question:
> it changed tile count and tile size at a constant 7.7 mm texel (and moved `B/w_unit`), so it
> never varied the texel-per-pixel ratio `r` that decides whether a texture is resolvable. See
> [`bandwidth_cap_design.md`](bandwidth_cap_design.md) §1 and §10; the text below is kept as the
> record of the reasoning at the time.

Both routes to binarity fail in the same band and succeed in the same band. The problem is
therefore one of **resolution**, not loss design. The decisive pending experiment is the
resolution sweep: `unit_size=(64,90)` holds `u_px` above 45 out to ~11 m, versus 4.5 m
for the current `(32,36)`. If that cell both transitions and retains under binarization,
printability is solved by geometry with no change to the objective.

**Contingency.** If `(64,90)` also fails to retain under binarization, the honest conclusion is
that this attack formulation is not physically realizable at useful distances, and the next move
is to reconsider the attack objective rather than the parameterization — or to try the multi-scale
mixture in [`multiscale_mixture.md`](multiscale_mixture.md), which routes far frames' inherently
low-frequency demands to a coarse level instead of asking a single resolution to serve every
frame in the window.

---

## 13. Caveats

- **`u_px` does not capture everything.** Surface albedo/texture, the matchability of the
  surrounding scene, and the viewing angle all matter and are not in these formulas.
- **Footprint is deliberately excluded from the metric.** `suppression` is averaged over the
  patch mask, so a larger patch does not mechanically score higher. That is what makes `u_px`
  a candidate single parameter — and what the collapse test puts to the question.
- **`W_max` is scene-specific.** It depends on where the target surface sits in the frame,
  not just on image size.
- **All numbers come from one scene, one surface, one trajectory** (scene 18, frame 296, id 5).
  `u_min` in particular should be re-measured on at least one more scene before being trusted
  as a model property rather than a scene coincidence.
- **The `u_min` estimates are coarse.** They come from 4–8 frames per bin at a single round;
  the collapse test will pin them down far better.
